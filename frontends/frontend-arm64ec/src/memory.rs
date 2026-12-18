use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use runtime::compile::{CodeImage, CodeSource, GuestRange, MemoryOrderOverride, StaticTarget};
use runtime::frontend::Frontend;
use runtime::memory::{ExecutableRange, FrontendMemoryError, MemoryPerms};
use spin::RwLock;

use crate::abi::x64_code_range;
use crate::ntdll::{self, MemoryBasicInformation};

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOPY: u32 = 0x08;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
const PAGE_GUARD: u32 = 0x100;
const MEM_IMAGE: u32 = 0x0100_0000;
const CODE_RANGE_CACHE_SIZE: usize = 256;
const PERMISSION_CACHE_SIZE: usize = 256;
const NATIVE_FFS_CACHE_SIZE: usize = 512;
const EXPORT_IMAGE_CACHE_SIZE: usize = 16;
const MAX_PE_EXPORTS: usize = 65_536;
const FAST_FORWARD_SEQUENCE: [u8; 10] =
    [0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9];
const NATIVE_LEAF_WORDS: usize = 1024;
const NATIVE_LEAF_BACKWARD_WORDS: usize = 256;
const NATIVE_LEAF_TOTAL_WORDS: usize = NATIVE_LEAF_WORDS + NATIVE_LEAF_BACKWARD_WORDS;
const NATIVE_LEAF_PATHS: usize = 64;
const NATIVE_LEAF_TRAMPOLINES: usize = 4;
const TEB_REGISTER: u32 = 18;
static LEAF_LOG_BUDGET: AtomicU32 = AtomicU32::new(256);

#[derive(Copy, Clone)]
struct CodeRangeCacheEntry {
    mapping_start: u64,
    mapping_end: u64,
    code_start: u64,
    code_end: u64,
    translated: bool,
    image_mapping: bool,
    entry_validated: bool,
    stamp: u64,
}

impl CodeRangeCacheEntry {
    const EMPTY: Self = Self {
        mapping_start: 0,
        mapping_end: 0,
        code_start: 0,
        code_end: 0,
        translated: false,
        image_mapping: false,
        entry_validated: false,
        stamp: 0,
    };
}

struct CodeRangeCache {
    entries: [CodeRangeCacheEntry; CODE_RANGE_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl CodeRangeCache {
    const fn new() -> Self {
        Self {
            entries: [CodeRangeCacheEntry::EMPTY; CODE_RANGE_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<CodeRangeCacheEntry> {
        let index = self.entries[..self.len].partition_point(|entry| entry.code_start <= address);
        let index = index.checked_sub(1)?;
        if address >= self.entries[index].code_end {
            return None;
        }
        Some(self.entries[index])
    }

    fn insert(&mut self, mut entry: CodeRangeCacheEntry) {
        if self.len == CODE_RANGE_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }

        let index =
            self.entries[..self.len].partition_point(|cached| cached.code_start < entry.code_start);
        self.entries.copy_within(index..self.len, index + 1);
        entry.stamp = self.next_stamp();
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) -> usize {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            let invalidate = range.is_none_or(|(start, end)| {
                ranges_overlap(start, end, entry.mapping_start, entry.mapping_end)
            });
            if !invalidate {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        let evicted = self.len - retained;
        self.len = retained;
        evicted
    }

    fn contains_entry_validated_range(&self, start: u64, end: u64) -> bool {
        let mut cursor = start;
        while cursor < end {
            let Some(entry) = self.find(cursor) else {
                return false;
            };
            if !entry.entry_validated || entry.code_end <= cursor {
                return false;
            }
            cursor = entry.code_end.min(end);
        }
        start < end
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1).max(1);
        self.clock
    }
}

#[derive(Copy, Clone)]
struct PermissionCacheEntry {
    start: u64,
    end: u64,
    perms: MemoryPerms,
    stamp: u64,
}

impl PermissionCacheEntry {
    const EMPTY: Self = Self {
        start: 0,
        end: 0,
        perms: MemoryPerms::empty(),
        stamp: 0,
    };
}

struct PermissionCache {
    entries: [PermissionCacheEntry; PERMISSION_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl PermissionCache {
    const fn new() -> Self {
        Self {
            entries: [PermissionCacheEntry::EMPTY; PERMISSION_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<MemoryPerms> {
        let index = self.entries[..self.len].partition_point(|entry| entry.start <= address);
        let entry = self.entries.get(index.checked_sub(1)?)?;
        (address < entry.end).then_some(entry.perms)
    }

    fn insert(&mut self, mut entry: PermissionCacheEntry) {
        self.invalidate(Some((entry.start, entry.end)));

        if self.len == PERMISSION_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }

        let index = self.entries[..self.len].partition_point(|cached| cached.start < entry.start);
        self.entries.copy_within(index..self.len, index + 1);
        self.clock = self.clock.wrapping_add(1).max(1);
        entry.stamp = self.clock;
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            if range.is_some_and(|(start, end)| !ranges_overlap(start, end, entry.start, entry.end))
            {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        self.len = retained;
    }
}

#[derive(Copy, Clone)]
struct NativeFfsCacheEntry {
    address: u64,
    resolved: Option<(u64, bool)>,
}

struct NativeFfsCache {
    sequence: u64,
    entries: [Option<NativeFfsCacheEntry>; NATIVE_FFS_CACHE_SIZE],
    next_victim: usize,
}

impl NativeFfsCache {
    const fn new() -> Self {
        Self {
            sequence: 0,
            entries: [None; NATIVE_FFS_CACHE_SIZE],
            next_victim: 0,
        }
    }

    fn find(&self, sequence: u64, address: u64) -> Option<Option<(u64, bool)>> {
        if self.sequence != sequence {
            return None;
        }
        for entry in self.entries.iter().flatten() {
            if entry.address == address {
                return Some(entry.resolved);
            }
        }
        None
    }

    fn insert(&mut self, sequence: u64, address: u64, resolved: Option<(u64, bool)>) {
        if self.sequence != sequence {
            self.entries = [None; NATIVE_FFS_CACHE_SIZE];
            self.next_victim = 0;
            self.sequence = sequence;
        }
        let new_entry = NativeFfsCacheEntry { address, resolved };
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|slot| slot.is_some_and(|entry| entry.address == address))
        {
            *slot = Some(new_entry);
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(new_entry);
            return;
        }
        let victim = self.next_victim % NATIVE_FFS_CACHE_SIZE;
        self.next_victim = (victim + 1) % NATIVE_FFS_CACHE_SIZE;
        self.entries[victim] = Some(new_entry);
    }
}

#[derive(Clone)]
struct ExportImageEntry {
    image_base: u64,
    exports: alloc::sync::Arc<[(u32, u32)]>,
}

struct ExportImageCache {
    sequence: u64,
    entries: [Option<ExportImageEntry>; EXPORT_IMAGE_CACHE_SIZE],
    next_victim: usize,
}

impl ExportImageCache {
    const fn new() -> Self {
        Self {
            sequence: 0,
            entries: [const { None }; EXPORT_IMAGE_CACHE_SIZE],
            next_victim: 0,
        }
    }

    fn find(&self, sequence: u64, image_base: u64) -> Option<alloc::sync::Arc<[(u32, u32)]>> {
        if self.sequence != sequence {
            return None;
        }
        for entry in self.entries.iter().flatten() {
            if entry.image_base == image_base {
                return Some(alloc::sync::Arc::clone(&entry.exports));
            }
        }
        None
    }

    fn insert(&mut self, sequence: u64, image_base: u64, exports: alloc::sync::Arc<[(u32, u32)]>) {
        if self.sequence != sequence {
            self.entries = [const { None }; EXPORT_IMAGE_CACHE_SIZE];
            self.next_victim = 0;
            self.sequence = sequence;
        }
        let new_entry = ExportImageEntry {
            image_base,
            exports,
        };
        if let Some(slot) = self.entries.iter_mut().find(|slot| {
            slot.as_ref()
                .is_some_and(|entry| entry.image_base == image_base)
        }) {
            *slot = Some(new_entry);
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(new_entry);
            return;
        }
        let victim = self.next_victim % EXPORT_IMAGE_CACHE_SIZE;
        self.next_victim = (victim + 1) % EXPORT_IMAGE_CACHE_SIZE;
        self.entries[victim] = Some(new_entry);
    }
}

static CODE_RANGE_SEQUENCE: AtomicU64 = AtomicU64::new(1);
static CODE_RANGE_CACHE: RwLock<CodeRangeCache> = RwLock::new(CodeRangeCache::new());
static PERMISSION_CACHE: RwLock<PermissionCache> = RwLock::new(PermissionCache::new());
static NATIVE_FFS_CACHE: RwLock<NativeFfsCache> = RwLock::new(NativeFfsCache::new());
static EXPORT_IMAGE_CACHE: RwLock<ExportImageCache> = RwLock::new(ExportImageCache::new());

#[derive(Copy, Clone, Debug, Default)]
pub struct Arm64EcFrontend;

impl CodeSource for Arm64EcFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let (start, end) =
            cached_x64_code_range(guest_rip)?.ok_or(FrontendMemoryError::NotExecutable)?;
        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        if copy_cached_code(guest_rip, dst) {
            return Ok(());
        }
        read_process_memory(guest_rip, dst)
    }

    fn supplies_static_executable_ranges(&self) -> bool {
        true
    }

    fn static_executable_range(&self, guest_address: u64) -> Option<ExecutableRange> {
        let (start, end) = cached_static_x64_code_range(guest_address).ok()??;
        Some(ExecutableRange { start, end })
    }

    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        crate::image_identity::query(guest_address)
    }

    fn cache_guest_profile(&self, image: CodeImage) -> Option<u64> {
        crate::volatile_metadata::cache_guest_profile(image)
    }

    fn cache_image_covers_source(&self, _image: CodeImage) -> bool {
        true
    }

    fn cache_artifact_ranges_are_portable(&self, image: CodeImage, ranges: &[GuestRange]) -> bool {
        crate::image_identity::ranges_are_portable(image, ranges)
    }

    fn classify_static_target(&self, guest_rip: u64) -> StaticTarget {
        match crate::abi::classify_code_target(guest_rip) {
            crate::abi::CodeTarget::Arm64Ec(_) => StaticTarget::Native,
            crate::abi::CodeTarget::X64(_) => StaticTarget::Translated,
        }
    }

    fn has_memory_order_overrides(&self) -> bool {
        true
    }

    fn memory_order_override(&self, guest_rip: u64) -> MemoryOrderOverride {
        crate::volatile_metadata::memory_order_override(guest_rip)
    }

    fn fill_memory_order_overrides(&self, guest_rips: &[u64], out: &mut [MemoryOrderOverride]) {
        crate::volatile_metadata::fill_memory_order_overrides(guest_rips, out);
    }

    fn has_read_only_data(&self) -> bool {
        true
    }

    fn is_read_only_data(&self, guest_address: u64) -> bool {
        crate::volatile_metadata::is_read_only_data(guest_address)
    }
}

impl Frontend for Arm64EcFrontend {
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        read_process_memory(guest_addr, dst)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        cached_memory_perms(guest_addr)
    }

    fn requires_code_validation(&self, guest_rip: u64) -> bool {
        cached_x64_code_range(guest_rip).is_ok_and(|range| range.is_some())
            && is_entry_validated_code_range(guest_rip, 1)
    }
}

pub(crate) fn resolve_native_ffs(address: u64) -> Option<(u64, bool)> {
    let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
    if let Some(cached) = NATIVE_FFS_CACHE.read().find(sequence, address)
        && CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence
    {
        return cached;
    }
    let resolved = resolve_native_ffs_uncached(address);
    if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence {
        NATIVE_FFS_CACHE.write().insert(sequence, address, resolved);
    }
    resolved
}

fn resolve_native_ffs_uncached(address: u64) -> Option<(u64, bool)> {
    let mut thunk = [0; 14];
    read_process_memory(address, &mut thunk).ok()?;
    if thunk[..FAST_FORWARD_SEQUENCE.len()] != FAST_FORWARD_SEQUENCE {
        return None;
    }
    let displacement = i32::from_le_bytes(thunk[10..14].try_into().ok()?);
    let body = address
        .checked_add(thunk.len() as u64)?
        .checked_add_signed(i64::from(displacement))?;
    if body & 3 != 0
        || crate::abi::classify_code_target(body) != crate::abi::CodeTarget::Arm64Ec(body)
    {
        return None;
    }
    let export = lookup_leaf_export(address);
    let allowed = export.is_some_and(|(matched, _)| matched);
    let log_enabled = crate::perf_map::transfer_log_enabled();
    if !allowed {
        if log_enabled {
            let name_prefix = export.map_or([0_u8; 16], |(_, prefix)| prefix);
            let diag = match walk_native_leaf_diagnosed(body, &read_leaf_word, &mut |_| {}) {
                Ok(()) => LeafDiagnostic {
                    reason: LeafRejectReason::NotAllowlisted,
                    pc: body,
                    word: 0,
                },
                Err(diag) => diag,
            };
            log_leaf_rejection(address, body, diag, name_prefix);
        }
        return Some((body, false));
    }
    match walk_native_leaf_diagnosed(body, &read_leaf_word, &mut |_| {}) {
        Ok(()) => {
            if log_enabled {
                let name_prefix = export.map_or([0_u8; 16], |(_, prefix)| prefix);
                log_leaf_accept(address, body, name_prefix);
            }
            Some((body, true))
        }
        Err(diag) => {
            if log_enabled {
                let name_prefix = export.map_or([0_u8; 16], |(_, prefix)| prefix);
                log_leaf_rejection(address, body, diag, name_prefix);
            }
            Some((body, false))
        }
    }
}

const LEAF_EXPORTS: &[&[u8]] = &[
    b"GetCurrentProcess",
    b"GetCurrentProcessId",
    b"GetCurrentProcessorNumber",
    b"GetCurrentProcessorNumberEx",
    b"GetCurrentThread",
    b"GetCurrentThreadId",
    b"GetLastError",
    b"GetTickCount",
    b"GetTickCount64",
    b"IsProcessorFeaturePresent",
    b"QueryPerformanceCounter",
    b"QueryPerformanceFrequency",
    b"RtlCompareMemory",
    b"RtlCopyMemory",
    b"RtlFillMemory",
    b"RtlGetCurrentPeb",
    b"RtlGetCurrentProcessorNumber",
    b"RtlGetCurrentProcessorNumberEx",
    b"RtlGetLastNtStatus",
    b"RtlGetLastWin32Error",
    b"RtlMoveMemory",
    b"RtlQueryPerformanceCounter",
    b"RtlQueryPerformanceFrequency",
    b"RtlSetLastNtStatus",
    b"RtlSetLastWin32Error",
    b"RtlZeroMemory",
    b"SetLastError",
    b"TlsGetValue",
    b"TlsSetValue",
    b"_byteswap_uint64",
    b"_byteswap_ulong",
    b"_byteswap_ushort",
    b"_finite",
    b"_isnan",
    b"_rotl",
    b"_rotl64",
    b"_rotr",
    b"_rotr64",
    b"abs",
    b"isalnum",
    b"isalpha",
    b"isdigit",
    b"islower",
    b"isspace",
    b"isupper",
    b"isxdigit",
    b"labs",
    b"llabs",
    b"lstrcmpA",
    b"lstrcmpW",
    b"lstrlenA",
    b"lstrlenW",
    b"memchr",
    b"memcmp",
    b"memcpy",
    b"memmove",
    b"memset",
    b"strcat",
    b"strchr",
    b"strcmp",
    b"strcpy",
    b"strlen",
    b"strncmp",
    b"strncpy",
    b"strnlen",
    b"strnlen_s",
    b"strrchr",
    b"strstr",
    b"tolower",
    b"toupper",
    b"wcscat",
    b"wcschr",
    b"wcscmp",
    b"wcscpy",
    b"wcslen",
    b"wcsncmp",
    b"wcsncpy",
    b"wcsnlen",
    b"wcsnlen_s",
    b"wcsrchr",
    b"wcsstr",
    b"wmemchr",
    b"wmemcmp",
    b"wmemcpy",
    b"wmemmove",
    b"wmemset",
];

const fn bytes_lt(left: &[u8], right: &[u8]) -> bool {
    let mut i = 0;
    while i < left.len() && i < right.len() {
        if left[i] != right[i] {
            return left[i] < right[i];
        }
        i += 1;
    }
    left.len() < right.len()
}

const _: () = {
    let mut i = 1;
    while i < LEAF_EXPORTS.len() {
        assert!(bytes_lt(LEAF_EXPORTS[i - 1], LEAF_EXPORTS[i]));
        i += 1;
    }
};

fn is_leaf_export_name(name: &[u8]) -> bool {
    let Some(nul) = name.iter().position(|&byte| byte == 0) else {
        return false;
    };
    let candidate = &name[..nul];
    LEAF_EXPORTS.binary_search(&candidate).is_ok()
}

fn load_image_exports(image: u64) -> Option<alloc::sync::Arc<[(u32, u32)]>> {
    let read_u32 = |rva: u64| {
        let mut bytes = [0; 4];
        read_process_memory(image.checked_add(rva)?, &mut bytes).ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let headers = u64::from(read_u32(0x3c)?);
    let directory = u64::from(read_u32(headers.checked_add(24 + 112)?)?);
    if directory == 0 {
        return Some(alloc::sync::Arc::from(alloc::vec::Vec::new()));
    }
    let field = |offset: u64| read_u32(directory.checked_add(offset)?).map(u64::from);
    let functions = usize::try_from(field(20)?).ok()?;
    let names = usize::try_from(field(24)?).ok()?;
    if functions == 0 || names == 0 || functions > MAX_PE_EXPORTS || names > MAX_PE_EXPORTS {
        return Some(alloc::sync::Arc::from(alloc::vec::Vec::new()));
    }
    let (function_table, name_table, ordinal_table) = (field(28)?, field(32)?, field(36)?);
    let mut func_bytes = alloc::vec![0_u8; functions.checked_mul(4)?];
    read_process_memory(image.checked_add(function_table)?, &mut func_bytes).ok()?;
    let mut name_bytes = alloc::vec![0_u8; names.checked_mul(4)?];
    read_process_memory(image.checked_add(name_table)?, &mut name_bytes).ok()?;
    let mut ord_bytes = alloc::vec![0_u8; names.checked_mul(2)?];
    read_process_memory(image.checked_add(ordinal_table)?, &mut ord_bytes).ok()?;

    let mut pairs = alloc::vec::Vec::with_capacity(names);
    for (ord_chunk, name_chunk) in ord_bytes
        .chunks_exact(2)
        .zip(name_bytes.chunks_exact(4))
    {
        let ordinal = usize::from(u16::from_le_bytes([ord_chunk[0], ord_chunk[1]]));
        let Some(func_offset) = ordinal.checked_mul(4) else {
            continue;
        };
        let Some(func_chunk) = func_bytes.get(func_offset..func_offset + 4) else {
            continue;
        };
        let func_rva = u32::from_le_bytes([
            func_chunk[0],
            func_chunk[1],
            func_chunk[2],
            func_chunk[3],
        ]);
        let name_rva = u32::from_le_bytes([
            name_chunk[0],
            name_chunk[1],
            name_chunk[2],
            name_chunk[3],
        ]);
        pairs.push((func_rva, name_rva));
    }
    pairs.sort_unstable_by_key(|&(func_rva, _)| func_rva);
    Some(alloc::sync::Arc::from(pairs))
}

fn cached_image_exports(image: u64) -> Option<alloc::sync::Arc<[(u32, u32)]>> {
    let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
    if let Some(cached) = EXPORT_IMAGE_CACHE.read().find(sequence, image)
        && CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence
    {
        return Some(cached);
    }
    let loaded = load_image_exports(image)?;
    if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence {
        EXPORT_IMAGE_CACHE
            .write()
            .insert(sequence, image, alloc::sync::Arc::clone(&loaded));
    }
    Some(loaded)
}

fn lookup_leaf_export(address: u64) -> Option<(bool, [u8; 16])> {
    let image = query(address).ok()?.allocation_base as u64;
    let target = u32::try_from(address.checked_sub(image)?).ok()?;
    let exports = cached_image_exports(image)?;
    if exports.is_empty() {
        return Some((false, [0; 16]));
    }
    let start = exports.partition_point(|&(rva, _)| rva < target);
    let mut first_prefix: Option<[u8; 16]> = None;
    for &(rva, name_rva) in &exports[start..] {
        if rva != target {
            break;
        }
        let Some(name_addr) = image.checked_add(u64::from(name_rva)) else {
            continue;
        };
        let mut name = [0_u8; 64];
        let page_avail = (4096 - (name_addr & 4095)) as usize;
        let read_len = page_avail.min(name.len());
        if read_process_memory(name_addr, &mut name[..read_len]).is_err() {
            continue;
        }
        if read_len < name.len() && !name[..read_len].contains(&0) {
            let _ = read_process_memory(name_addr + read_len as u64, &mut name[read_len..]);
        }
        let mut prefix = [0_u8; 16];
        for (dst, &byte) in prefix.iter_mut().zip(name.iter()) {
            if byte == 0 {
                break;
            }
            *dst = byte;
        }
        if is_leaf_export_name(&name) {
            return Some((true, prefix));
        }
        if first_prefix.is_none() {
            first_prefix = Some(prefix);
        }
    }
    first_prefix.map(|prefix| (false, prefix))
}

fn log_leaf_accept(address: u64, body: u64, name_prefix: [u8; 16]) {
    if LEAF_LOG_BUDGET
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
            budget.checked_sub(1)
        })
        .is_err()
    {
        return;
    }
    let name_lo = u64::from_le_bytes([
        name_prefix[0],
        name_prefix[1],
        name_prefix[2],
        name_prefix[3],
        name_prefix[4],
        name_prefix[5],
        name_prefix[6],
        name_prefix[7],
    ]);
    let name_hi = u64::from_le_bytes([
        name_prefix[8],
        name_prefix[9],
        name_prefix[10],
        name_prefix[11],
        name_prefix[12],
        name_prefix[13],
        name_prefix[14],
        name_prefix[15],
    ]);
    crate::perf_map::log_transfer_event(b"leaf_ok", &[address, body, name_lo, name_hi]);
}

fn log_leaf_rejection(address: u64, body: u64, diag: LeafDiagnostic, name_prefix: [u8; 16]) {
    if LEAF_LOG_BUDGET
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
            budget.checked_sub(1)
        })
        .is_err()
    {
        return;
    }
    let name_lo = u64::from_le_bytes([
        name_prefix[0],
        name_prefix[1],
        name_prefix[2],
        name_prefix[3],
        name_prefix[4],
        name_prefix[5],
        name_prefix[6],
        name_prefix[7],
    ]);
    let name_hi = u64::from_le_bytes([
        name_prefix[8],
        name_prefix[9],
        name_prefix[10],
        name_prefix[11],
        name_prefix[12],
        name_prefix[13],
        name_prefix[14],
        name_prefix[15],
    ]);
    crate::perf_map::log_transfer_event(
        b"leaf_rej",
        &[
            address,
            body,
            diag.reason as u64,
            diag.pc,
            u64::from(diag.word),
            name_lo,
            name_hi,
        ],
    );
}

fn read_leaf_word(address: u64) -> Option<u32> {
    let mut bytes = [0; 4];
    read_process_memory(address, &mut bytes)
        .ok()
        .map(|()| u32::from_le_bytes(bytes))
}

pub(crate) fn native_leaf_holds(entry: u64, pc: u64) -> bool {
    leaf_holds_in(entry, pc, &read_leaf_word)
}

fn leaf_holds_in(entry: u64, pc: u64, read: &impl Fn(u64) -> Option<u32>) -> bool {
    let mut held = false;
    walk_native_leaf(entry, read, &mut |address| held |= address == pc) && held
}

#[cfg(test)]
fn native_leaf_in(entry: u64, read: &impl Fn(u64) -> Option<u32>) -> bool {
    walk_native_leaf(entry, read, &mut |_| {})
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LeafRejectReason {
    TrampolineRead = 1,
    OutOfRange = 2,
    InstructionRead = 3,
    PathBudget = 4,
    Instruction = 5,
    NotAllowlisted = 6,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct LeafDiagnostic {
    reason: LeafRejectReason,
    pc: u64,
    word: u32,
}

fn walk_native_leaf(
    entry: u64,
    read: &impl Fn(u64) -> Option<u32>,
    visit: &mut impl FnMut(u64),
) -> bool {
    walk_native_leaf_diagnosed(entry, read, visit).is_ok()
}

fn walk_native_leaf_diagnosed(
    mut entry: u64,
    read: &impl Fn(u64) -> Option<u32>,
    visit: &mut impl FnMut(u64),
) -> Result<(), LeafDiagnostic> {
    for _ in 0..NATIVE_LEAF_TRAMPOLINES {
        match read(entry).map(leaf_step) {
            Some(LeafStep::Branch(delta)) => entry = entry.saturating_add_signed(delta),
            Some(_) => break,
            None => {
                return Err(LeafDiagnostic {
                    reason: LeafRejectReason::TrampolineRead,
                    pc: entry,
                    word: 0,
                });
            }
        }
    }
    let mut visited = [0_u64; NATIVE_LEAF_TOTAL_WORDS / 64];
    let mut pending = [0_i64; NATIVE_LEAF_PATHS];
    let mut paths = 1;
    while paths > 0 {
        paths -= 1;
        let mut offset = pending[paths];
        loop {
            let Some(index) = (offset / 4).checked_add(NATIVE_LEAF_BACKWARD_WORDS as i64) else {
                return Err(LeafDiagnostic {
                    reason: LeafRejectReason::OutOfRange,
                    pc: entry.saturating_add_signed(offset),
                    word: 0,
                });
            };
            if !(0..NATIVE_LEAF_TOTAL_WORDS as i64).contains(&index) {
                return Err(LeafDiagnostic {
                    reason: LeafRejectReason::OutOfRange,
                    pc: entry.saturating_add_signed(offset),
                    word: 0,
                });
            }
            let index = index as usize;
            let (word, bit) = (index / 64, 1_u64 << (index & 63));
            if visited[word] & bit != 0 {
                break;
            }
            visited[word] |= bit;
            let address = entry.saturating_add_signed(offset);
            visit(address);
            let Some(instruction) = read(address) else {
                return Err(LeafDiagnostic {
                    reason: LeafRejectReason::InstructionRead,
                    pc: address,
                    word: 0,
                });
            };
            match leaf_step(instruction) {
                LeafStep::Return => break,
                LeafStep::Next => offset += 4,
                LeafStep::Branch(delta) => offset += delta,
                LeafStep::Fork(delta) => {
                    if paths == pending.len() {
                        return Err(LeafDiagnostic {
                            reason: LeafRejectReason::PathBudget,
                            pc: address,
                            word: instruction,
                        });
                    }
                    pending[paths] = offset + delta;
                    paths += 1;
                    offset += 4;
                }
                LeafStep::Reject => {
                    return Err(LeafDiagnostic {
                        reason: LeafRejectReason::Instruction,
                        pc: address,
                        word: instruction,
                    });
                }
            }
        }
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LeafStep {
    Return,
    Next,
    Branch(i64),
    Fork(i64),
    Reject,
}

const fn sign_extended(value: u32, bits: u32) -> i64 {
    ((value as i64) << (64 - bits)) >> (64 - bits)
}

const fn leaf_if(allowed: bool, step: LeafStep) -> LeafStep {
    if allowed { step } else { LeafStep::Reject }
}

fn leaf_step(word: u32) -> LeafStep {
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    let rm = (word >> 16) & 31;
    let ra = (word >> 10) & 31;
    let next = |registers: &[u32]| {
        leaf_if(
            registers.iter().copied().all(allowed_leaf_register),
            LeafStep::Next,
        )
    };
    if word == 0xd65f_03c0 {
        return LeafStep::Return;
    }
    if word & 0xffff_f01f == 0xd503_201f || word & 0xffff_f09f == 0xd503_309f {
        return LeafStep::Next;
    }
    if word & 0xffff_ffe0 == 0xd53b_e000 || word & 0xffff_ffe0 == 0xd53b_e040 {
        return next(&[rd]);
    }
    if word & 0xfc00_0000 == 0x1400_0000 {
        return LeafStep::Branch(sign_extended(word & 0x03ff_ffff, 26) * 4);
    }
    if word & 0xff00_0010 == 0x5400_0000 {
        return LeafStep::Fork(sign_extended((word >> 5) & 0x7_ffff, 19) * 4);
    }
    if word & 0x7e00_0000 == 0x3400_0000 {
        return leaf_if(
            allowed_leaf_register(rd),
            LeafStep::Fork(sign_extended((word >> 5) & 0x7_ffff, 19) * 4),
        );
    }
    if word & 0x7e00_0000 == 0x3600_0000 {
        return leaf_if(
            allowed_leaf_register(rd),
            LeafStep::Fork(sign_extended((word >> 5) & 0x3fff, 14) * 4),
        );
    }
    // FMOV from a vector register reads it and depends on no FPCR state.
    if word & 0xffff_fc00 == 0x1e26_0000 || word & 0xffff_fc00 == 0x9e66_0000 {
        return next(&[rd]);
    }
    // DUP from a general register, which memset fills with.
    if word & 0xbfe0_fc00 == 0x0e00_0c00 {
        return leaf_if(
            allowed_leaf_vector(rd) && allowed_leaf_register(rn),
            LeafStep::Next,
        );
    }
    // ADR and ADRP.
    if word & 0x1f00_0000 == 0x1000_0000 {
        return next(&[rd]);
    }
    if let Some(step) = leaf_memory(word) {
        return step;
    }
    // Add and subtract: an immediate or extended form reads SP as register 31,
    // and writes it unless it sets flags. Only addressing reads the TEB register.
    let flag_setting = word & 0x2000_0000 != 0;
    let immediate = word & 0x1f00_0000 == 0x1100_0000;
    let extended = word & 0x1fe0_0000 == 0x0b20_0000;
    if immediate || extended {
        if rn == 31 || (rd == 31 && !flag_setting) {
            return LeafStep::Reject;
        }
        let base = if rn == TEB_REGISTER { 0 } else { rn };
        return if immediate {
            next(&[rd, base])
        } else {
            next(&[rd, base, rm])
        };
    }
    if word & 0x1f20_0000 == 0x0b00_0000 {
        return next(&[rd, rn, rm]);
    }
    // Move wide.
    if word & 0x1f80_0000 == 0x1280_0000 {
        return next(&[rd]);
    }
    // Logical immediate: register 31 is SP as a result unless flags are set.
    if word & 0x1f80_0000 == 0x1200_0000 {
        return leaf_if(
            rd != 31 || word & 0x6000_0000 == 0x6000_0000,
            next(&[rd, rn]),
        );
    }
    // Logical shifted register, extract, conditional select, two sources.
    if word & 0xffff_ffe0 == 0xaa12_03e0 {
        return next(&[rd]);
    }
    if word & 0x3fe0_0410 == 0x3a40_0000 {
        return if word & (1 << 11) != 0 {
            next(&[rn])
        } else {
            next(&[rn, rm])
        };
    }
    if word & 0x1f00_0000 == 0x0a00_0000
        || word & 0x1f80_0000 == 0x1380_0000
        || word & 0x1fe0_0000 == 0x1a80_0000
        || word & 0x5fe0_0000 == 0x1ac0_0000
    {
        return next(&[rd, rn, rm]);
    }
    // Bitfield, and one source: bit and byte reversal, count leading.
    if word & 0x1f80_0000 == 0x1300_0000 || word & 0x5fff_0000 == 0x5ac0_0000 {
        return next(&[rd, rn]);
    }
    // Three sources: multiply.
    if word & 0x1f00_0000 == 0x1b00_0000 {
        return next(&[rd, rn, rm, ra]);
    }
    LeafStep::Reject
}

/// Loads and stores, which take any base but SP. A base is written back only in
/// a volatile register. FPCR does not affect what they do to vector registers.
fn leaf_memory(word: u32) -> Option<LeafStep> {
    let rt = word & 31;
    let rn = (word >> 5) & 31;
    let rm = (word >> 16) & 31;
    let rt2 = (word >> 10) & 31;
    let vector = word & (1 << 26) != 0;
    let base_and_data = |write_back: bool, data: &[u32]| {
        let base = rn != 31 && (allowed_leaf_register(rn) || (rn == TEB_REGISTER && !write_back));
        let data = data.iter().copied().all(|register| {
            if vector {
                allowed_leaf_vector(register)
            } else {
                allowed_leaf_register(register)
            }
        });
        leaf_if(base && data, LeafStep::Next)
    };
    // Unsigned immediate.
    if word & 0x3b00_0000 == 0x3900_0000 {
        return Some(base_and_data(false, &[rt]));
    }
    // Register offset.
    if word & 0x3b20_0c00 == 0x3820_0800 {
        return Some(leaf_if(
            allowed_leaf_register(rm),
            base_and_data(false, &[rt]),
        ));
    }
    // Unscaled, post-indexed and pre-indexed; the remaining form is unprivileged.
    if word & 0x3b20_0000 == 0x3800_0000 {
        return Some(match (word >> 10) & 3 {
            0 => base_and_data(false, &[rt]),
            1 | 3 => base_and_data(true, &[rt]),
            _ => LeafStep::Reject,
        });
    }
    // Pairs: no-allocate and signed offset, post-indexed and pre-indexed.
    if word & 0x3a00_0000 == 0x2800_0000 {
        let write_back = (word >> 23) & 1 != 0;
        return Some(base_and_data(write_back, &[rt, rt2]));
    }
    None
}

/// The call/return stack pointer in x17 is saved around a leaf.
const fn allowed_leaf_register(register: u32) -> bool {
    matches!(register, 0..=17 | 31)
}

/// Vector registers a leaf may write: xmm0 to xmm5, volatile across x64 calls,
/// and the ones above the guest's.
const fn allowed_leaf_vector(register: u32) -> bool {
    matches!(register, 0..=5 | 16..=31)
}

fn executable_allocation_range(first: MemoryBasicInformation) -> (u64, u64) {
    use windows_aarch64::memory::{Region, executable_extent};

    let region = |info: MemoryBasicInformation| {
        let start = info.base_address as u64;
        Region {
            start,
            end: start.saturating_add(info.region_size as u64),
            allocation: info.allocation_base as u64,
            executable: is_executable(info.protection),
        }
    };
    executable_extent(region(first), 65_536, |address| {
        query(address).ok().map(region)
    })
}

fn cached_x64_code_range(address: u64) -> Result<Option<(u64, u64)>, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(entry) = entry {
            return Ok(entry
                .translated
                .then_some((entry.code_start, entry.code_end)));
        }
        drop(cache);

        let info = query(address)?;
        let image_mapping = info.kind == MEM_IMAGE;
        if !allows_x64_translation(
            info.protection,
            ntdll::uses_wine_synchronous_notifications(),
        ) {
            return Err(FrontendMemoryError::NotExecutable);
        }
        // SMC write windows can split one allocation into adjacent regions
        // whose protection differs even though an x86 instruction spans them.
        let (mapping_start, mapping_end) = executable_allocation_range(info);
        let Some((code_start, code_end)) = x64_code_range(address, mapping_start, mapping_end)
        else {
            let code_start = address & !0xfff;
            let code_end = code_start.saturating_add(0x1000).min(mapping_end);
            let mut cache = CODE_RANGE_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(CodeRangeCacheEntry {
                mapping_start,
                mapping_end,
                code_start,
                code_end,
                translated: false,
                image_mapping,
                entry_validated: false,
                stamp: 0,
            });
            return Ok(None);
        };
        {
            let mut cache = CODE_RANGE_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(CodeRangeCacheEntry {
                mapping_start,
                mapping_end,
                code_start,
                code_end,
                translated: true,
                image_mapping,
                // Wine reports x64 ARM64EC code through side metadata even when
                // the host mapping is writable or non-executable. Its memory
                // callbacks are synchronous, so translated entries should rely
                // on normal SMC write protection/invalidation rather than a
                // per-entry byte checksum on every hot block entry.
                entry_validated: false,
                stamp: 0,
            });
        }
        return Ok(Some((code_start, code_end)));
    }
}

fn cached_static_x64_code_range(address: u64) -> Result<Option<(u64, u64)>, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        return Ok(entry
            .filter(|entry| entry.image_mapping && entry.translated)
            .map(|entry| (entry.code_start, entry.code_end)));
    }
}

fn copy_cached_code(address: u64, dst: &mut [u8]) -> bool {
    let Some(end) = address.checked_add(dst.len() as u64) else {
        return false;
    };
    let cache = CODE_RANGE_CACHE.read();
    let Some(entry) = cache.find(address) else {
        return false;
    };
    if !entry.translated || end > entry.code_end {
        return false;
    }
    unsafe {
        // SAFETY: cache entries describe committed readable x64 code ranges.
        // Memory lifecycle events acquire the same lock before changing them,
        // while the engine's compilation guard excludes an unannounced remap.
        core::ptr::copy_nonoverlapping(address as *const u8, dst.as_mut_ptr(), dst.len());
    }
    true
}

pub(crate) fn invalidate_code_range_cache(range: Option<(u64, u64)>) {
    crate::aot_loader::invalidate_range(range);
    crate::image_identity::invalidate_under_lock(range, || {
        let mut cache = CODE_RANGE_CACHE.write();
        let mut permissions = PERMISSION_CACHE.write();
        CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
        cache.invalidate(range);
        permissions.invalidate(range);
    });
}

pub(crate) fn invalidate_code_range_cache_preserving_images(range: Option<(u64, u64)>) {
    crate::aot_loader::invalidate_range(range);
    let mut cache = CODE_RANGE_CACHE.write();
    let mut permissions = PERMISSION_CACHE.write();
    CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
    cache.invalidate(range);
    permissions.invalidate(range);
}

pub(crate) fn invalidate_permission_cache(range: Option<(u64, u64)>) {
    crate::image_identity::invalidate_under_lock(range, || {
        let mut permissions = PERMISSION_CACHE.write();
        CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
        permissions.invalidate(range);
    });
}

#[inline]
pub(crate) fn mapping_sequence() -> u64 {
    CODE_RANGE_SEQUENCE.load(Ordering::Acquire)
}

pub(crate) fn is_entry_validated_code_range(address: u64, size: usize) -> bool {
    let Some(end) = address.checked_add(size as u64) else {
        return false;
    };
    if address >= end {
        return false;
    }

    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let covered = cache.contains_entry_validated_range(address, end);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence {
            return covered;
        }
    }
}

fn cached_memory_perms(address: u64) -> Result<MemoryPerms, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = PERMISSION_CACHE.read();
        let cached = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(perms) = cached {
            return Ok(perms);
        }
        drop(cache);

        let info = query(address)?;
        let start = info.base_address as u64;
        let end = start.saturating_add(info.region_size as u64);
        let perms = protection(info.protection);
        let mut cache = PERMISSION_CACHE.write();
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            continue;
        }
        if let Some(perms) = cache.find(address) {
            return Ok(perms);
        }
        cache.insert(PermissionCacheEntry {
            start,
            end,
            perms,
            stamp: 0,
        });
        return Ok(perms);
    }
}

fn ranges_overlap(left_start: u64, left_end: u64, right_start: u64, right_end: u64) -> bool {
    left_start < right_end && right_start < left_end
}

pub(crate) fn read_process_memory(address: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
    if dst.is_empty() {
        return Ok(());
    }
    ntdll::read_memory(address, dst).map_err(|_| FrontendMemoryError::Fault)
}

fn query(address: u64) -> Result<MemoryBasicInformation, FrontendMemoryError> {
    let info = ntdll::query(address as usize).map_err(|_| FrontendMemoryError::Unmapped)?;
    if info.state != MEM_COMMIT || info.protection & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return Err(FrontendMemoryError::Unmapped);
    }
    Ok(info)
}

pub(crate) fn protection(value: u32) -> MemoryPerms {
    let base = value & 0xff;
    let mut perms = MemoryPerms::empty();
    if matches!(
        base,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::READ;
    }
    if matches!(
        base,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::WRITE;
    }
    if is_executable(base) {
        perms |= MemoryPerms::EXEC;
    }
    perms
}

fn is_executable(value: u32) -> bool {
    matches!(
        value & 0xff,
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

fn allows_x64_translation(value: u32, _wine_synchronous: bool) -> bool {
    is_executable(value)
}

#[cfg(test)]
mod tests {
    use super::{
        CodeRangeCache, CodeRangeCacheEntry, ExportImageCache, LeafStep, MemoryPerms,
        NativeFfsCache, PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PermissionCache, PermissionCacheEntry, allows_x64_translation, is_leaf_export_name,
        leaf_holds_in, leaf_step, native_leaf_in,
    };

    fn entry(start: u64, end: u64, perms: MemoryPerms) -> PermissionCacheEntry {
        PermissionCacheEntry {
            start,
            end,
            perms,
            stamp: 0,
        }
    }

    fn code_entry(
        start: u64,
        end: u64,
        translated: bool,
        entry_validated: bool,
    ) -> CodeRangeCacheEntry {
        CodeRangeCacheEntry {
            mapping_start: start,
            mapping_end: end,
            code_start: start,
            code_end: end,
            translated,
            image_mapping: false,
            entry_validated,
            stamp: 0,
        }
    }

    #[test]
    fn permission_cache_finds_region_interiors() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x3000, MemoryPerms::READ));

        assert_eq!(cache.find(0x1000), Some(MemoryPerms::READ));
        assert_eq!(cache.find(0x2fff), Some(MemoryPerms::READ));
        assert_eq!(cache.find(0x3000), None);
    }

    #[test]
    fn code_cache_requires_complete_entry_validated_coverage() {
        let mut cache = CodeRangeCache::new();
        cache.insert(code_entry(0x1000, 0x2000, true, true));
        cache.insert(code_entry(0x2000, 0x3000, true, true));
        cache.insert(code_entry(0x4000, 0x5000, true, false));

        assert!(cache.contains_entry_validated_range(0x1800, 0x2800));
        assert!(!cache.contains_entry_validated_range(0x1800, 0x3800));
        assert!(!cache.contains_entry_validated_range(0x4000, 0x4800));
        assert!(!cache.contains_entry_validated_range(0x2000, 0x2000));
    }

    #[test]
    fn code_cache_keeps_nontranslated_pages() {
        let mut cache = CodeRangeCache::new();
        cache.insert(code_entry(0x1000, 0x2000, false, false));

        let entry = cache.find(0x1800).unwrap_or_else(|| unreachable!());
        assert!(!entry.translated);
    }

    #[test]
    fn permission_cache_replaces_overlapping_regions() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x3000, MemoryPerms::READ));
        cache.insert(entry(0x2000, 0x4000, MemoryPerms::WRITE));

        assert_eq!(cache.len, 1);
        assert_eq!(cache.find(0x1800), None);
        assert_eq!(cache.find(0x2800), Some(MemoryPerms::WRITE));
    }

    #[test]
    fn permission_cache_invalidates_only_intersections() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x2000, MemoryPerms::READ));
        cache.insert(entry(0x3000, 0x4000, MemoryPerms::WRITE));

        cache.invalidate(Some((0x1800, 0x2800)));
        assert_eq!(cache.find(0x1000), None);
        assert_eq!(cache.find(0x3000), Some(MemoryPerms::WRITE));

        cache.invalidate(None);
        assert_eq!(cache.len, 0);
    }

    fn is_leaf(words: &[u32]) -> bool {
        native_leaf_in(0x1000, &|address| {
            words
                .get(usize::try_from(address.checked_sub(0x1000)? / 4).ok()?)
                .copied()
        })
    }

    #[test]
    fn native_leaf_accepts_integer_computation_and_flag_setting() {
        assert_eq!(leaf_step(0x8b09_0149), LeafStep::Next);
        assert_eq!(leaf_step(0xca00_0089), LeafStep::Next);
        assert_eq!(leaf_step(0xab09_0149), LeafStep::Next);
    }

    #[test]
    fn native_leaf_accepts_ucrtbase_finite() {
        // fmov x8, d0; ubfx x8, x8, #52, #11; cmp x8, #0x7ff; cset w0, lo; ret
        assert!(is_leaf(&[
            0x9e66_0008,
            0xd374_f908,
            0xf11f_fd1f,
            0x1a9f_27e0,
            0xd65f_03c0
        ]));
    }

    #[test]
    fn native_leaf_accepts_teb_accessors() {
        // ldr w0, [x18, #0x48]; ret
        assert!(is_leaf(&[0xb940_4a40, 0xd65f_03c0]));
        // str wzr, [x18, #0x68]; add x8, x18, w0, uxtw #3; ldr x0, [x8, #0x1480]; ret
        assert!(is_leaf(&[
            0xb900_6a5f,
            0x8b20_4e48,
            0xf94a_4100,
            0xd65f_03c0
        ]));
    }

    #[test]
    fn native_leaf_accepts_memory_copies() {
        // cbz x2, ret; ldrb w8, [x1], #1; strb w8, [x0], #1; sub x2, x2, #1;
        // cbnz x2, -12; ret
        assert!(is_leaf(&[
            0xb400_00a2,
            0x3840_1428,
            0x3800_1408,
            0xd100_0442,
            0xb5ff_ff82,
            0xd65f_03c0
        ]));
        // ldp x8, x9, [x1]; stp x8, x9, [x0]; ret
        assert!(is_leaf(&[0xa940_2428, 0xa900_2408, 0xd65f_03c0]));
        // dup v0.2d, x8; stp q0, q0, [x0]; ldr x17, [x8, #8]; ret
        assert!(is_leaf(&[
            0x4e08_0d00,
            0xad00_0000,
            0xf940_0511,
            0xd65f_03c0
        ]));
    }

    #[test]
    fn native_leaf_holds_only_the_instructions_of_its_paths() {
        // b.ne +8; ret; ldr w0, [x18, #0x48]; ret; udf
        let words = [
            0x5400_0041_u32,
            0xd65f_03c0,
            0xb940_4a40,
            0xd65f_03c0,
            0x0000_0000,
        ];
        let read = |address: u64| {
            words
                .get(usize::try_from(address.checked_sub(0x1000)? / 4).ok()?)
                .copied()
        };
        assert!(leaf_holds_in(0x1000, 0x1008, &read));
        assert!(!leaf_holds_in(0x1000, 0x1010, &read));
        assert!(!leaf_holds_in(0x2000, 0x2000, &read));
    }

    #[test]
    fn native_leaf_follows_a_trampoline_to_its_body() {
        // b +8; udf; ret
        assert!(is_leaf(&[0x1400_0002, 0x0000_0000, 0xd65f_03c0]));
    }

    #[test]
    fn native_leaf_rejects_what_it_cannot_run() {
        for word in [
            0xf81f_0ffe_u32, // str x30, [sp, #-16]!
            0xa9bf_7bfd,     // stp x29, x30, [sp, #-16]!
            0xf940_03e0,     // ldr x0, [sp]
            0xd100_43ff,     // sub sp, sp, #0x10
            0xf900_0113,     // str x19, [x8]: a preserved guest register
            0xf840_0652,     // ldr x18, [x18], #0: the TEB register
            0xd63f_0100,     // blr x8
            0x9400_0000,     // bl
            0xd61f_0100,     // br x8
            0x1e22_0000,     // scvtf s0, w0: depends on FPCR
            0x1e62_0000,     // scvtf d0, w0
            0x1e62_2820,     // fadd d0, d1, d2
            0xfd00_0106,     // str d6, [x8]: xmm6 is preserved
            0x4e08_0d06,     // dup v6.2d, x8
            0xd51b_4400,     // msr fpcr, x0
            0xd400_0001,     // svc
            0xaa00_03f3,     // mov x19, x0
        ] {
            assert_eq!(leaf_step(word), LeafStep::Reject, "{word:08x}");
        }
    }

    #[test]
    fn native_leaf_rejects_paths_that_leave_it() {
        // No return.
        assert!(!is_leaf(&[0xd503_201f]));
        // A reject on the branch taken only.
        assert!(!is_leaf(&[0x5400_0048, 0xd65f_03c0, 0xd63f_0100]));
    }

    #[test]
    fn native_leaf_terminates_on_loops() {
        // b.ne -0; ret
        assert!(is_leaf(&[0x5400_0001, 0xd65f_03c0]));
    }

    #[test]
    fn native_leaf_accepts_mov_teb_ccmp_and_backward_tail() {
        assert!(is_leaf(&[0xaa12_03e8, 0xb940_4900, 0xd65f_03c0]));
        assert!(is_leaf(&[0xfa4a_9120, 0xfa48_9840, 0xd65f_03c0]));
        assert_eq!(leaf_step(0xaa12_03f2), LeafStep::Reject);
        assert_eq!(leaf_step(0xaa12_03f3), LeafStep::Reject);
        assert_eq!(leaf_step(0xfa4a_9260), LeafStep::Reject);
        assert_eq!(leaf_step(0xfa53_9120), LeafStep::Reject);
        let words = [0xd65f_03c0_u32, 0xaa01_03e2, 0x17ff_fffe];
        let read = |address: u64| {
            words
                .get(usize::try_from(address.checked_sub(0x1000)? / 4).ok()?)
                .copied()
        };
        assert!(native_leaf_in(0x1004, &read));
        assert!(leaf_holds_in(0x1004, 0x1000, &read));
    }

    #[test]
    fn x64_translation_enforces_dep_on_wine_and_windows() {
        assert!(allows_x64_translation(PAGE_EXECUTE_READ, false));
        assert!(allows_x64_translation(PAGE_EXECUTE_READ, true));
        assert!(!allows_x64_translation(PAGE_READONLY, false));
        assert!(!allows_x64_translation(PAGE_READWRITE, false));
        assert!(!allows_x64_translation(PAGE_READONLY, true));
        assert!(!allows_x64_translation(PAGE_READWRITE, true));
        assert!(!allows_x64_translation(PAGE_NOACCESS, true));
    }

    #[test]
    fn native_leaf_accepts_counter_mrs_and_caches_ffs_by_sequence() {
        assert!(is_leaf(&[0xd53b_e040, 0xd53b_e001, 0xd65f_03c0]));
        assert_eq!(leaf_step(0xd53b_e053), LeafStep::Reject);
        let mut cache = NativeFfsCache::new();
        assert_eq!(cache.find(1, 0x1000), None);
        cache.insert(1, 0x1000, Some((0x2000, true)));
        assert_eq!(cache.find(1, 0x1000), Some(Some((0x2000, true))));
        assert_eq!(cache.find(2, 0x1000), None);
    }

    #[test]
    fn leaf_export_binary_search_and_image_cache_respect_sequence() {
        assert!(is_leaf_export_name(b"GetCurrentThreadId\0extra"));
        assert!(is_leaf_export_name(b"RtlGetLastNtStatus\0"));
        assert!(is_leaf_export_name(b"wmemset\0"));
        assert!(!is_leaf_export_name(b"VirtualAlloc\0"));
        assert!(!is_leaf_export_name(b"memcpy"));

        let mut cache = ExportImageCache::new();
        assert!(cache.find(1, 0x1_0000).is_none());
        let table: alloc::sync::Arc<[(u32, u32)]> =
            alloc::sync::Arc::from(alloc::vec![(0x100, 0x200), (0x100, 0x210), (0x300, 0x220)]);
        cache.insert(1, 0x1_0000, alloc::sync::Arc::clone(&table));
        let hit = cache
            .find(1, 0x1_0000)
            .unwrap_or_else(|| panic!("expected cached export table"));
        assert_eq!(hit.as_ref(), &[(0x100, 0x200), (0x100, 0x210), (0x300, 0x220)]);
        assert!(cache.find(2, 0x1_0000).is_none());
    }
}
