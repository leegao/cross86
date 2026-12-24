use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::ptr;
#[cfg(not(test))]
use core::sync::atomic::AtomicU32;
use core::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use code_cache::SharedWriter;
use runtime::code::CodeHeapPlatform;
use runtime::memory::{SmcPageProtection, SmcPlatform};

use crate::abi::{Arm64EcContext, CONTEXT_AMD64_CONTROL, CONTEXT_FLAGS, current_peb};
use crate::memory_events;
use crate::thread::CallbackGuard;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_RELEASE: u32 = 0x8000;
const MEM_TOP_DOWN: u32 = 0x0010_0000;
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

const CURRENT_PROCESS: *mut c_void = usize::MAX as *mut c_void;
const CURRENT_THREAD: *mut c_void = (usize::MAX - 1) as *mut c_void;
const OBJECT_BASIC_INFORMATION_CLASS: u32 = 0;
const THREAD_BASIC_INFORMATION_CLASS: u32 = 0;
const MEMORY_BASIC_INFORMATION_CLASS: u32 = 0;
const PROCESS_HARDWARE_TSO_INFORMATION_CLASS: u32 = 2000;
const MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS: u64 = 5;
const MEM_EXTENDED_PARAMETER_EC_CODE: u64 = 0x40;
const STATUS_ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
const STATUS_INVALID_CID: i32 = 0xc000_000b_u32 as i32;
const STATUS_PROCESS_IS_TERMINATING: i32 = 0xc000_010a_u32 as i32;
const STATUS_TIMEOUT: i32 = 0x0000_0102;
const STATUS_UNSUCCESSFUL: i32 = 0xc000_0001_u32 as i32;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const FILE_SHARE_READ: u32 = 0x01;
const FILE_SHARE_WRITE: u32 = 0x02;
const FILE_SHARE_DELETE: u32 = 0x04;
const FILE_OPEN: u32 = 0x01;
const FILE_OVERWRITE_IF: u32 = 0x05;
const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x20;
const FILE_NON_DIRECTORY_FILE: u32 = 0x40;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const SYNCHRONIZE: u32 = 0x0010_0000;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;
const SECTION_MAP_WRITE: u32 = 0x0002;
const SECTION_MAP_READ: u32 = 0x0004;
const SECTION_MAP_EXECUTE: u32 = 0x0008;
const PEB_LDR_OFFSET: usize = 0x18;
const LDR_LOAD_ORDER_LIST_OFFSET: usize = 0x10;

#[cfg(not(test))]
static PROCESS_HEAP: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static NT_FLUSH_INSTRUCTION_CACHE: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub static WineSyscallDispatcher: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());

/// Wine's `__wine_unix_call_dispatcher`, read by `cross86_wine_unix_call`.
#[unsafe(no_mangle)]
pub static WineUnixCallDispatcher: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
/// Handle of this module's Wine unix library, or zero when none is loaded.
static WINE_UNIX_LIB: AtomicU64 = AtomicU64::new(0);

const MEMORY_WINE_UNIX_FUNCS: u32 = 1000;
// Indices into `__wine_unix_call_funcs` in `unixlib-darwin.c`.
const UNIX_CALL_JIT_WRITE_BEGIN: u32 = 0;
const UNIX_CALL_JIT_WRITE_END: u32 = 1;
const UNIX_CALL_SYNC_INSTRUCTION_CACHE: u32 = 2;
const UNIX_CALL_PROBE_APPLE_APFLG: u32 = 3;
const UNIX_CALL_PROBE_APPLE_AFP: u32 = 4;

/// Layout must match `struct sync_icache_args` in `unixlib-darwin.c`.
#[repr(C)]
struct SyncInstructionCacheArgs {
    address: u64,
    size: u64,
}

/// Layout must match `struct apple_apflg_probe_result` in `unixlib-darwin.c`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct AppleApflgProbeResult {
    pub gates_passed: u32,
    pub active: u32,
    pub pf_bit_is_even: u32,
    pub reserved: u32,
    pub gate1_a: u64,
    pub gate1_b: u64,
    pub gate1_c: u64,
    pub gate4_handler: u64,
    pub gate4_after: u64,
}

/// Layout must match `struct apple_afp_probe_result` in `unixlib-darwin.c`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct AppleAfpProbeResult {
    pub active: u32,
    pub reserved: u32,
    pub fpcr_roundtrip: u64,
    pub fpcr_handler: u64,
    pub fpcr_after: u64,
}

pub(crate) fn has_wine_unix_lib() -> bool {
    WINE_UNIX_LIB.load(Ordering::Acquire) != 0
}

pub(crate) fn probe_apple_apflg() -> Option<AppleApflgProbeResult> {
    let mut result = AppleApflgProbeResult::default();
    if wine_unix_call(
        UNIX_CALL_PROBE_APPLE_APFLG,
        ptr::addr_of_mut!(result).cast(),
    ) {
        Some(result)
    } else {
        None
    }
}

pub(crate) fn probe_apple_afp() -> Option<AppleAfpProbeResult> {
    let mut result = AppleAfpProbeResult::default();
    if wine_unix_call(
        UNIX_CALL_PROBE_APPLE_AFP,
        ptr::addr_of_mut!(result).cast(),
    ) {
        Some(result)
    } else {
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MemoryNotificationModel {
    WindowsKernel,
    WineSynchronous,
}

const fn memory_notification_model_for(wine_dispatcher: *const c_void) -> MemoryNotificationModel {
    if wine_dispatcher.is_null() {
        MemoryNotificationModel::WindowsKernel
    } else {
        MemoryNotificationModel::WineSynchronous
    }
}

fn memory_notification_model() -> MemoryNotificationModel {
    memory_notification_model_for(WineSyscallDispatcher.load(Ordering::Acquire))
}

pub(crate) fn uses_wine_synchronous_notifications() -> bool {
    memory_notification_model() == MemoryNotificationModel::WineSynchronous
}

pub(crate) fn is_ec_code(address: usize) -> bool {
    unsafe { RtlIsEcCode(address) != 0 }
}

pub(crate) fn enable_hardware_tso() -> bool {
    let enabled = 1_u32;
    unsafe {
        NtSetInformationProcess(
            CURRENT_PROCESS,
            PROCESS_HARDWARE_TSO_INFORMATION_CLASS,
            ptr::from_ref(&enabled).cast_mut().cast(),
            size_of::<u32>() as u32,
        ) == 0
    }
}

#[unsafe(no_mangle)]
pub static WineNtContinueSyscallId: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub static WineNtAllocateVirtualMemorySyscallId: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub static WineNtAllocateVirtualMemoryExSyscallId: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub static WineNtFreeVirtualMemorySyscallId: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub static WineNtProtectVirtualMemorySyscallId: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub static WineNtQueryVirtualMemorySyscallId: AtomicU64 = AtomicU64::new(0);

const UNSET_SYSCALL_ID: u64 = u64::MAX;
static WINE_NT_QUERY_PERFORMANCE_COUNTER_SYSCALL_ID: AtomicU64 =
    AtomicU64::new(UNSET_SYSCALL_ID);
static WINE_NT_YIELD_EXECUTION_SYSCALL_ID: AtomicU64 = AtomicU64::new(UNSET_SYSCALL_ID);

#[repr(C)]
struct ExportDirectory {
    characteristics: u32,
    time_date_stamp: u32,
    major_version: u16,
    minor_version: u16,
    name: u32,
    base: u32,
    number_of_functions: u32,
    number_of_names: u32,
    address_of_functions: u32,
    address_of_names: u32,
    address_of_name_ordinals: u32,
}

#[repr(C)]
struct ListEntry {
    next: *const ListEntry,
    previous: *const ListEntry,
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    capacity: u16,
    buffer: *const u16,
}

#[repr(C)]
struct LdrDataTableEntry {
    in_load_order_links: ListEntry,
    in_memory_order_links: ListEntry,
    in_initialization_order_links: ListEntry,
    dll_base: *mut c_void,
    entry_point: *mut c_void,
    size_of_image: u32,
    _padding: u32,
    full_dll_name: UnicodeString,
    base_dll_name: UnicodeString,
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: *mut c_void,
    object_name: *const UnicodeString,
    attributes: u32,
    security_descriptor: *mut c_void,
    security_quality_of_service: *mut c_void,
}

#[repr(C)]
struct IoStatusBlock {
    status: usize,
    information: usize,
}

#[repr(C)]
struct RtlUserProcessInformation {
    length: u32,
    _padding: u32,
    process: *mut c_void,
    thread: *mut c_void,
    client_id: [*mut c_void; 2],
    image_information: [u8; 64],
}

pub(crate) struct PerfMapFile(usize);

#[derive(Debug)]
pub(crate) struct NamedPipe(usize);

impl NamedPipe {
    pub(crate) fn read_exact(&self, bytes: &mut [u8]) -> bool {
        let mut offset = 0;
        while offset < bytes.len() {
            let length = u32::try_from(bytes.len() - offset).unwrap_or(u32::MAX);
            let mut status = IoStatusBlock {
                status: 0,
                information: 0,
            };
            let result = unsafe {
                NtReadFile(
                    self.0 as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut status,
                    bytes[offset..].as_mut_ptr().cast(),
                    length,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if result < 0 || status.information == 0 || status.information > bytes.len() - offset {
                return false;
            }
            offset += status.information;
        }
        true
    }

    pub(crate) fn write_all(&self, bytes: &[u8]) -> bool {
        let mut offset = 0;
        while offset < bytes.len() {
            let length = u32::try_from(bytes.len() - offset).unwrap_or(u32::MAX);
            let mut status = IoStatusBlock {
                status: 0,
                information: 0,
            };
            let result = unsafe {
                NtWriteFile(
                    self.0 as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut status,
                    bytes[offset..].as_ptr().cast(),
                    length,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if result < 0 || status.information == 0 || status.information > bytes.len() - offset {
                return false;
            }
            offset += status.information;
        }
        true
    }
}

impl Drop for NamedPipe {
    fn drop(&mut self) {
        unsafe {
            NtClose(self.0 as *mut c_void);
        }
    }
}

/// Phase B2: Read a small UTF-8/ASCII text file (e.g. `.c86policy`) via `NtCreateFile`/`NtReadFile`.
/// Accepts a DOS path (`C:\...`) or NT path (`\??\...`), capped at `max_bytes`.
pub(crate) fn read_file_to_vec(dos_or_nt_path: &[u16], max_bytes: usize) -> Option<alloc::vec::Vec<u8>> {
    let nt = if dos_or_nt_path.starts_with(&[b'\\' as u16, b'?' as u16, b'?' as u16, b'\\' as u16]) {
        alloc::vec::Vec::from(dos_or_nt_path)
    } else {
        nt_path(dos_or_nt_path)?
    };
    let name = make_unicode_string(&nt)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let mut status = IoStatusBlock {
        status: 0,
        information: 0,
    };
    let result = unsafe {
        NtCreateFile(
            &mut handle,
            GENERIC_READ | SYNCHRONIZE,
            &attributes,
            &mut status,
            ptr::null(),
            FILE_ATTRIBUTE_NORMAL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_OPEN,
            FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
            ptr::null(),
            0,
        )
    };
    if result < 0 || handle.is_null() {
        return None;
    }
    let mut out = alloc::vec::Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < max_bytes {
        let to_read = buf.len().min(max_bytes - out.len()) as u32;
        let mut rstatus = IoStatusBlock {
            status: 0,
            information: 0,
        };
        let rr = unsafe {
            NtReadFile(
                handle,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut rstatus,
                buf.as_mut_ptr().cast(),
                to_read,
                ptr::null(),
                ptr::null(),
            )
        };
        if rr < 0 || rstatus.information == 0 {
            break;
        }
        let n = rstatus.information.min(buf.len());
        out.extend_from_slice(&buf[..n]);
    }
    unsafe {
        NtClose(handle);
    }
    Some(out)
}

pub(crate) fn open_named_pipe(path: &[u16]) -> Option<NamedPipe> {
    let name = make_unicode_string(path)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let mut status = IoStatusBlock {
        status: 0,
        information: 0,
    };
    let result = unsafe {
        NtCreateFile(
            &mut handle,
            GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE,
            &attributes,
            &mut status,
            ptr::null(),
            FILE_ATTRIBUTE_NORMAL,
            0,
            FILE_OPEN,
            FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
            ptr::null(),
            0,
        )
    };
    (result >= 0 && !handle.is_null()).then_some(NamedPipe(handle as usize))
}

pub(crate) fn spawn_process(path: &[u16]) -> Option<OwnedHandle> {
    const PROCESS_PARAMS_CURRENT_FORM: u32 = 1;

    let Some(path) = nt_path(path) else {
        return None;
    };
    let image = make_unicode_string(&path)?;
    let mut parameters = ptr::null_mut();
    let status = unsafe {
        RtlCreateProcessParametersEx(
            &mut parameters,
            &image,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            PROCESS_PARAMS_CURRENT_FORM,
        )
    };
    if status < 0 || parameters.is_null() {
        return None;
    }

    let mut information = RtlUserProcessInformation {
        length: size_of::<RtlUserProcessInformation>() as u32,
        _padding: 0,
        process: ptr::null_mut(),
        thread: ptr::null_mut(),
        client_id: [ptr::null_mut(); 2],
        image_information: [0; 64],
    };
    let status = unsafe {
        RtlCreateUserProcess(
            &image,
            0,
            parameters,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut information,
        )
    };
    unsafe {
        RtlDestroyProcessParameters(parameters);
    }
    if status < 0 || information.process.is_null() || information.thread.is_null() {
        close_handle(information.thread);
        close_handle(information.process);
        return None;
    }

    let resumed = unsafe { NtResumeThread(information.thread, ptr::null_mut()) } >= 0;
    close_handle(information.thread);
    if !resumed {
        close_handle(information.process);
        return None;
    }
    Some(OwnedHandle(information.process))
}

pub(crate) fn create_named_event(name: &[u16]) -> Option<OwnedHandle> {
    const EVENT_ALL_ACCESS: u32 = 0x001f_0003;
    const NOTIFICATION_EVENT: u32 = 0;

    let name = make_unicode_string(name)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let status = unsafe {
        NtCreateEvent(
            &mut handle,
            EVENT_ALL_ACCESS,
            &attributes,
            NOTIFICATION_EVENT,
            0,
        )
    };
    (status >= 0 && !handle.is_null()).then_some(OwnedHandle(handle))
}

pub(crate) fn create_event() -> Option<OwnedHandle> {
    const EVENT_ALL_ACCESS: u32 = 0x001f_0003;
    const NOTIFICATION_EVENT: u32 = 0;

    let mut handle = ptr::null_mut();
    let status = unsafe {
        NtCreateEvent(
            &mut handle,
            EVENT_ALL_ACCESS,
            ptr::null(),
            NOTIFICATION_EVENT,
            0,
        )
    };
    (status >= 0 && !handle.is_null()).then_some(OwnedHandle(handle))
}

pub(crate) fn set_event(event: &OwnedHandle) -> bool {
    unsafe { NtSetEvent(event.raw(), ptr::null_mut()) >= 0 }
}

pub(crate) fn wait_for_event(event: &OwnedHandle) -> bool {
    unsafe { NtWaitForSingleObject(event.raw(), 0, ptr::null()) >= 0 }
}

pub(crate) fn delay(milliseconds: u32) {
    let interval = -i64::from(milliseconds).saturating_mul(10_000);
    unsafe {
        NtDelayExecution(0, &interval);
    }
}

#[cfg(not(test))]
pub(crate) fn wait_on_u32(value: &AtomicU32, current: u32) {
    unsafe {
        RtlWaitOnAddress(
            value.as_ptr().cast_const().cast(),
            ptr::from_ref(&current).cast(),
            size_of::<u32>(),
            ptr::null(),
        );
    }
}

#[cfg(not(test))]
pub(crate) fn wake_all_on_u32(value: &AtomicU32) {
    unsafe { RtlWakeAddressAll(value.as_ptr().cast_const().cast()) }
}

pub(crate) fn spawn_thread(
    start: unsafe extern "system" fn(*mut c_void) -> u32,
    context: *mut c_void,
) -> bool {
    const THREAD_ALL_ACCESS: u32 = 0x001f_ffff;

    let mut thread = ptr::null_mut();
    let status = unsafe {
        NtCreateThreadEx(
            &mut thread,
            THREAD_ALL_ACCESS,
            ptr::null(),
            CURRENT_PROCESS,
            start as *const c_void,
            context,
            0,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    if status < 0 || thread.is_null() {
        return false;
    }
    close_handle(thread);
    true
}

pub(crate) fn current_cache_writer() -> SharedWriter {
    query_process_writer(CURRENT_PROCESS).unwrap_or_default()
}

pub(crate) fn cache_writer_is_alive(writer: SharedWriter) -> bool {
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    if writer == SharedWriter::default() {
        return true;
    }
    let attributes = ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: ptr::null_mut(),
        object_name: ptr::null(),
        attributes: 0,
        security_descriptor: ptr::null_mut(),
        security_quality_of_service: ptr::null_mut(),
    };
    let client = ClientId {
        process: writer.process as usize as *mut c_void,
        thread: ptr::null_mut(),
    };
    let mut process = ptr::null_mut();
    let status = unsafe {
        NtOpenProcess(
            &mut process,
            SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            &attributes,
            &client,
        )
    };
    if status < 0 || process.is_null() {
        return !matches!(status, STATUS_INVALID_CID | STATUS_PROCESS_IS_TERMINATING);
    }
    let process = OwnedHandle(process);
    if query_process_writer(process.raw()).is_some_and(|current| current != writer) {
        return false;
    }
    let no_wait = 0_i64;
    let status = unsafe { NtWaitForSingleObject(process.raw(), 0, &no_wait) };
    status == STATUS_TIMEOUT || status < 0
}

fn query_process_writer(process: *mut c_void) -> Option<SharedWriter> {
    const PROCESS_BASIC_INFORMATION: u32 = 0;
    const PROCESS_TIMES: u32 = 4;

    let mut basic = core::mem::MaybeUninit::<ProcessBasicInformation>::uninit();
    let status = unsafe {
        NtQueryInformationProcess(
            process,
            PROCESS_BASIC_INFORMATION,
            basic.as_mut_ptr().cast(),
            size_of::<ProcessBasicInformation>() as u32,
            ptr::null_mut(),
        )
    };
    if status < 0 {
        return None;
    }
    let mut times = core::mem::MaybeUninit::<ProcessTimes>::uninit();
    let status = unsafe {
        NtQueryInformationProcess(
            process,
            PROCESS_TIMES,
            times.as_mut_ptr().cast(),
            size_of::<ProcessTimes>() as u32,
            ptr::null_mut(),
        )
    };
    if status < 0 {
        return None;
    }
    let basic = unsafe { basic.assume_init() };
    let times = unsafe { times.assume_init() };
    Some(SharedWriter {
        process: basic.process_id as u64,
        started: times.created as u64,
    })
}

pub(crate) fn current_session_id() -> Option<u32> {
    const PROCESS_SESSION_INFORMATION: u32 = 24;

    let mut session_id = 0_u32;
    let status = unsafe {
        NtQueryInformationProcess(
            CURRENT_PROCESS,
            PROCESS_SESSION_INFORMATION,
            (&mut session_id as *mut u32).cast(),
            size_of::<u32>() as u32,
            ptr::null_mut(),
        )
    };
    (status >= 0).then_some(session_id)
}

pub(crate) fn reset_event(event: &OwnedHandle) -> bool {
    unsafe { NtResetEvent(event.raw(), ptr::null_mut()) >= 0 }
}

pub(crate) fn event_is_set(event: &OwnedHandle) -> bool {
    let no_wait = 0_i64;
    unsafe { NtWaitForSingleObject(event.raw(), 0, &no_wait) == 0 }
}

pub(crate) fn create_named_mutex(name: &[u16]) -> Option<OwnedHandle> {
    const MUTANT_ALL_ACCESS: u32 = 0x001f_0001;

    let name = make_unicode_string(name)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let status = unsafe { NtCreateMutant(&mut handle, MUTANT_ALL_ACCESS, &attributes, 0) };
    (status >= 0 && !handle.is_null()).then_some(OwnedHandle(handle))
}

pub(crate) fn acquire_mutex(mutex: &OwnedHandle) -> bool {
    unsafe { NtWaitForSingleObject(mutex.raw(), 0, ptr::null()) >= 0 }
}

pub(crate) fn release_mutex(mutex: &OwnedHandle) {
    unsafe {
        NtReleaseMutant(mutex.raw(), ptr::null_mut());
    }
}

pub(crate) fn wait_for_either(first: &OwnedHandle, second: &OwnedHandle) -> Option<usize> {
    const WAIT_ANY: u32 = 1;

    let handles = [first.raw(), second.raw()];
    let status = unsafe {
        NtWaitForMultipleObjects(
            handles.len() as u32,
            handles.as_ptr(),
            WAIT_ANY,
            0,
            ptr::null(),
        )
    };
    (0..handles.len() as i32)
        .contains(&status)
        .then_some(status as usize)
}

pub(crate) fn wait_named_pipe(basename: &[u16]) -> bool {
    const FILE_READ_ATTRIBUTES: u32 = 0x80;
    const FSCTL_PIPE_WAIT: u32 = 0x0011_0018;
    // FILE_PIPE_WAIT_FOR_BUFFER starts its variable UTF-16 name at byte 14.
    const PIPE_WAIT_NAME_OFFSET: usize = 14;

    let device = "\\??\\PIPE\\".bytes().map(u16::from).collect::<Vec<_>>();
    let Some(name) = make_unicode_string(&device) else {
        return false;
    };
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let mut status = IoStatusBlock {
        status: 0,
        information: 0,
    };
    let result = unsafe {
        NtCreateFile(
            &mut handle,
            FILE_READ_ATTRIBUTES | SYNCHRONIZE,
            &attributes,
            &mut status,
            ptr::null(),
            FILE_ATTRIBUTE_NORMAL,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            FILE_OPEN,
            FILE_SYNCHRONOUS_IO_NONALERT,
            ptr::null(),
            0,
        )
    };
    if result < 0 || handle.is_null() {
        return false;
    }
    let handle = OwnedHandle(handle);

    let Some(name_bytes) = basename.len().checked_mul(size_of::<u16>()) else {
        return false;
    };
    let Some(buffer_size) = name_bytes.checked_add(PIPE_WAIT_NAME_OFFSET) else {
        return false;
    };
    let Ok(name_length) = u32::try_from(name_bytes) else {
        return false;
    };
    let Ok(buffer_length) = u32::try_from(buffer_size) else {
        return false;
    };
    let mut buffer = vec![0_u8; buffer_size];
    buffer[..8].copy_from_slice(&i64::MAX.to_ne_bytes());
    buffer[8..12].copy_from_slice(&name_length.to_ne_bytes());
    buffer[12] = 1;
    for (index, unit) in basename.iter().copied().enumerate() {
        let offset = PIPE_WAIT_NAME_OFFSET + index * 2;
        buffer[offset..offset + 2].copy_from_slice(&unit.to_ne_bytes());
    }
    status = IoStatusBlock {
        status: 0,
        information: 0,
    };
    unsafe {
        NtFsControlFile(
            handle.raw(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut status,
            FSCTL_PIPE_WAIT,
            buffer.as_mut_ptr().cast(),
            buffer_length,
            ptr::null_mut(),
            0,
        ) >= 0
    }
}

fn make_unicode_string(name: &[u16]) -> Option<UnicodeString> {
    let length = u16::try_from(name.len().checked_mul(size_of::<u16>())?).ok()?;
    Some(UnicodeString {
        length,
        capacity: length,
        buffer: name.as_ptr(),
    })
}

fn object_attributes(name: &UnicodeString) -> ObjectAttributes {
    ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: ptr::null_mut(),
        object_name: name,
        attributes: OBJ_CASE_INSENSITIVE,
        security_descriptor: ptr::null_mut(),
        security_quality_of_service: ptr::null_mut(),
    }
}

impl PerfMapFile {
    pub(crate) fn create(path: &[u16]) -> Option<Self> {
        match Self::create_quiet(path) {
            Ok(file) => Some(file),
            Err(status) => {
                unsafe {
                    DbgPrint(
                        c"cross86: perf map NtCreateFile failed: %#x\n"
                            .as_ptr()
                            .cast(),
                        status as u32,
                    );
                }
                None
            }
        }
    }

    fn create_quiet(path: &[u16]) -> Result<Self, i32> {
        let name = make_unicode_string(path).ok_or(STATUS_UNSUCCESSFUL)?;
        let attributes = object_attributes(&name);
        let mut handle = ptr::null_mut();
        let mut status = IoStatusBlock {
            status: 0,
            information: 0,
        };
        let result = unsafe {
            NtCreateFile(
                &mut handle,
                GENERIC_WRITE | SYNCHRONIZE,
                &attributes,
                &mut status,
                ptr::null(),
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_DELETE,
                FILE_OVERWRITE_IF,
                FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
                ptr::null(),
                0,
            )
        };
        if result < 0 {
            return Err(result);
        }
        if handle.is_null() {
            return Err(STATUS_UNSUCCESSFUL);
        }
        Ok(Self(handle as usize))
    }

    #[cfg(any(not(test), target_os = "windows"))]
    pub(crate) fn write(&self, bytes: &[u8]) -> bool {
        let mut offset = 0;
        while offset < bytes.len() {
            let length = u32::try_from(bytes.len() - offset).unwrap_or(u32::MAX);
            let mut status = IoStatusBlock {
                status: 0,
                information: 0,
            };
            let result = unsafe {
                NtWriteFile(
                    self.0 as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut status,
                    bytes[offset..].as_ptr().cast(),
                    length,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if result < 0 || status.information == 0 || status.information > bytes.len() - offset {
                return false;
            }
            offset += status.information;
        }
        true
    }

    #[cfg(all(test, not(target_os = "windows")))]
    pub(crate) fn write(&self, _bytes: &[u8]) -> bool {
        false
    }
}

impl Drop for PerfMapFile {
    fn drop(&mut self) {
        unsafe {
            NtClose(self.0 as *mut c_void);
        }
    }
}

/// Write raw bytes to a Windows/Wine DOS path (converted to an NT `\??\...` path)
/// via `NtCreateFile` / `NtWriteFile`. Used by `aot_trace` to flush `.pftrace` files.
pub(crate) fn write_dos_file(dos_path: &[u16], bytes: &[u8]) -> Result<(), i32> {
    let nt_name = nt_path(dos_path).ok_or(STATUS_UNSUCCESSFUL)?;
    let file = PerfMapFile::create_quiet(&nt_name)?;
    if file.write(bytes) {
        Ok(())
    } else {
        Err(STATUS_UNSUCCESSFUL)
    }
}

pub(crate) fn write_failure_log(bytes: &[u8]) -> Option<Vec<u16>> {
    let thread = current_thread_info().ok();
    let mut path = windows_aarch64::config::environment_variable_ascii(b"TEMP")
        .or_else(|| windows_aarch64::config::environment_variable_ascii(b"TMP"))
        .or_else(|| windows_aarch64::config::environment_variable_ascii(b"LOCALAPPDATA"))?;
    if !path.ends_with(&[b'\\' as u16]) && !path.ends_with(&[b'/' as u16]) {
        path.push(b'\\' as u16);
    }
    path.extend("cross86-failure-".encode_utf16());
    if let Some(thread) = thread {
        push_hex_utf16(&mut path, thread.process_id);
        path.push(b'-' as u16);
        push_hex_utf16(&mut path, thread.id);
    } else {
        path.extend("unknown".encode_utf16());
    }
    path.extend(".json".encode_utf16());
    let nt_name = nt_path(&path)?;
    let file = PerfMapFile::create_quiet(&nt_name).ok()?;
    file.write(bytes).then_some(path)
}

fn push_hex_utf16(dst: &mut Vec<u16>, mut value: usize) {
    let start = dst.len();
    loop {
        let digit = (value & 0xf) as u8;
        dst.push(u16::from(if digit < 10 {
            b'0' + digit
        } else {
            b'a' + digit - 10
        }));
        value >>= 4;
        if value == 0 {
            break;
        }
    }
    dst[start..].reverse();
}

pub fn debug_print(message: &str) {
    if let Some(output) = crate::call_checker::native_ntdll_export(b"__wine_dbg_output") {
        let output: unsafe extern "C" fn(*const u8) -> i32 =
            unsafe { core::mem::transmute(output) };
        const PREFIX: &[u8] = b"cross86: ";
        const MAX_MESSAGE_BYTES: usize = 1007;
        let mut line = [0_u8; 1024];
        let mut write = |chunk: &[u8]| {
            line[..PREFIX.len()].copy_from_slice(PREFIX);
            let mut length = PREFIX.len();
            line[length..length + chunk.len()].copy_from_slice(chunk);
            length += chunk.len();
            if chunk.last() != Some(&b'\n') {
                line[length] = b'\n';
                length += 1;
            }
            line[length] = 0;
            unsafe {
                output(line.as_ptr());
            }
        };
        if message.is_empty() {
            write(&[]);
        } else {
            for chunk in message.as_bytes().chunks(MAX_MESSAGE_BYTES) {
                write(chunk);
            }
        }
        return;
    }
    let length = message.len().min(i32::MAX as usize) as i32;
    unsafe {
        DbgPrint(c"cross86: %.*s\n".as_ptr().cast(), length, message.as_ptr());
    }
}

pub fn set_unix_env_if_unset(name: &core::ffi::CStr, value: &core::ffi::CStr) {
    const STATUS_VARIABLE_NOT_FOUND: i32 = 0xc000_0100_u32 as i32;
    let Some(set_addr) = crate::call_checker::native_ntdll_export(b"__wine_set_unix_env")
        .or_else(|| export(b"__wine_set_unix_env"))
    else {
        return;
    };
    if let Some(get_addr) = crate::call_checker::native_ntdll_export(b"__wine_get_unix_env")
        .or_else(|| export(b"__wine_get_unix_env"))
    {
        let get_env: unsafe extern "C" fn(*const i8, *mut u8, u32) -> i32 =
            unsafe { core::mem::transmute(get_addr) };
        let mut buffer = [0_u8; 64];
        let status = unsafe {
            get_env(
                name.as_ptr().cast(),
                buffer.as_mut_ptr(),
                buffer.len() as u32,
            )
        };
        if status != STATUS_VARIABLE_NOT_FOUND {
            return;
        }
    }
    let set_env: unsafe extern "C" fn(*const i8, *const i8) -> i32 =
        unsafe { core::mem::transmute(set_addr) };
    unsafe {
        set_env(name.as_ptr().cast(), value.as_ptr().cast());
    }
}

pub fn main_module_path() -> Option<Vec<u16>> {
    let peb = current_peb().cast::<u8>();
    if peb.is_null() {
        return None;
    }
    let image_base = unsafe { peb.add(0x10).cast::<*const c_void>().read() };
    if image_base.is_null() {
        return None;
    }
    let mut entry: *const LdrDataTableEntry = ptr::null();
    if unsafe { LdrFindEntryForAddress(image_base, &mut entry) } < 0 || entry.is_null() {
        return None;
    }
    unicode_string(unsafe { &(*entry).full_dll_name })
}

pub(crate) fn module_path_for_address(address: *const c_void) -> Option<Vec<u16>> {
    let mut entry: *const LdrDataTableEntry = ptr::null();
    if unsafe { LdrFindEntryForAddress(address, &mut entry) } < 0 || entry.is_null() {
        return None;
    }
    unicode_string(unsafe { &(*entry).full_dll_name })
}

pub(crate) fn module_info_for_address(address: *const c_void) -> Option<(u64, u64, Vec<u16>)> {
    let mut entry: *const LdrDataTableEntry = ptr::null();
    if unsafe { LdrFindEntryForAddress(address, &mut entry) } < 0 || entry.is_null() {
        return None;
    }
    let (base, size, path) = unsafe {
        let e = &*entry;
        (
            e.dll_base as u64,
            u64::from(e.size_of_image),
            unicode_string(&e.full_dll_name)?,
        )
    };
    if base == 0 || size == 0 {
        return None;
    }
    Some((base, size, path))
}

fn unicode_string(value: &UnicodeString) -> Option<Vec<u16>> {
    if value.buffer.is_null() || value.length % size_of::<u16>() as u16 != 0 {
        return None;
    }
    let length = usize::from(value.length) / size_of::<u16>();
    Some(unsafe { core::slice::from_raw_parts(value.buffer, length) }.to_vec())
}

fn nt_path(path: &[u16]) -> Option<Vec<u16>> {
    const NT_PREFIX: &[u16] = &[b'\\' as u16, b'?' as u16, b'?' as u16, b'\\' as u16];
    const UNC_PREFIX: &[u16] = &[
        b'\\' as u16,
        b'?' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];
    if path.starts_with(NT_PREFIX) {
        return Some(path.to_vec());
    }
    let mut result = Vec::new();
    if path.len() >= 3 && path[1] == b':' as u16 && path[2] == b'\\' as u16 {
        result.extend_from_slice(NT_PREFIX);
        result.extend_from_slice(path);
        return Some(result);
    }
    if path.starts_with(&[b'\\' as u16, b'\\' as u16]) {
        result.extend_from_slice(UNC_PREFIX);
        result.extend_from_slice(&path[2..]);
        return Some(result);
    }
    None
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MemoryBasicInformation {
    pub base_address: *mut c_void,
    pub allocation_base: *mut c_void,
    pub allocation_protection: u32,
    pub partition_id: u16,
    _padding0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protection: u32,
    pub kind: u32,
    _padding1: u32,
}

#[repr(C)]
struct MemoryExtendedParameter {
    kind: u64,
    value: u64,
}

#[repr(C)]
struct ObjectBasicInformation {
    attributes: u32,
    granted_access: u32,
    handle_count: u32,
    pointer_count: u32,
    paged_pool_usage: u32,
    non_paged_pool_usage: u32,
    reserved: [u32; 3],
    name_information_length: u32,
    type_information_length: u32,
    security_descriptor_length: u32,
    create_time: i64,
}

#[repr(C)]
struct ClientId {
    process: *mut c_void,
    thread: *mut c_void,
}

#[repr(C)]
struct ProcessBasicInformation {
    _exit_status: i32,
    _padding0: u32,
    _peb: *mut c_void,
    _affinity_mask: usize,
    _base_priority: i32,
    _padding1: u32,
    process_id: usize,
    _parent_process_id: usize,
}

#[repr(C)]
struct ProcessTimes {
    created: i64,
    _exited: i64,
    _kernel: i64,
    _user: i64,
}

#[repr(C)]
struct ThreadBasicInformation {
    exit_status: i32,
    teb: *mut c_void,
    client_id: ClientId,
    affinity_mask: usize,
    priority: i32,
    base_priority: i32,
}

pub struct ThreadInfo {
    pub teb: *mut c_void,
    pub process_id: usize,
    pub id: usize,
}

#[derive(Debug)]
pub struct OwnedHandle(*mut c_void);

unsafe impl Send for OwnedHandle {}
unsafe impl Sync for OwnedHandle {}

impl OwnedHandle {
    pub fn raw(&self) -> *mut c_void {
        self.0
    }
}

pub(crate) fn close_handle(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe {
            NtClose(handle);
        }
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        unsafe {
            NtClose(self.0);
        }
    }
}

pub(crate) struct MappedSection {
    _section: OwnedHandle,
    address: *mut c_void,
    len: usize,
}

unsafe impl Send for MappedSection {}
unsafe impl Sync for MappedSection {}

impl core::fmt::Debug for MappedSection {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MappedSection")
            .field("address", &self.address)
            .field("len", &self.len)
            .finish()
    }
}

impl MappedSection {
    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.address.cast(), self.len) }
    }

    pub(crate) unsafe fn bytes_mut_unchecked(&self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.address.cast(), self.len) }
    }

    pub(crate) fn address(&self) -> usize {
        self.address as usize
    }
}

impl Drop for MappedSection {
    fn drop(&mut self) {
        let _notifications = memory_events::suppress();
        unsafe {
            NtUnmapViewOfSection(CURRENT_PROCESS, self.address);
        }
    }
}

pub(crate) fn map_named_ec_section(name: &[u16], len: usize) -> Option<MappedSection> {
    map_named_section(name, len, PAGE_EXECUTE_WRITECOPY, true)
}

pub(crate) fn map_named_shared_section(name: &[u16], len: usize) -> Option<MappedSection> {
    map_named_section(name, len, PAGE_READWRITE, false)
}

fn map_named_section(
    name: &[u16],
    len: usize,
    protection: u32,
    ec_code: bool,
) -> Option<MappedSection> {
    if name.is_empty() || len == 0 {
        return None;
    }
    let name = make_unicode_string(name)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let status = unsafe {
        NtOpenSection(
            &mut handle,
            SECTION_MAP_READ | SECTION_MAP_WRITE | SECTION_MAP_EXECUTE,
            &attributes,
        )
    };
    if status < 0 || handle.is_null() {
        return None;
    }
    let section = OwnedHandle(handle);
    let parameter = MemoryExtendedParameter {
        kind: MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS,
        value: MEM_EXTENDED_PARAMETER_EC_CODE,
    };
    let mut address = ptr::null_mut();
    let mut view_size = len;
    let _notifications = memory_events::suppress();
    let mut status = unsafe {
        NtMapViewOfSectionEx(
            section.raw(),
            CURRENT_PROCESS,
            &mut address,
            ptr::null_mut(),
            &mut view_size,
            MEM_TOP_DOWN,
            protection,
            if ec_code { &parameter } else { ptr::null() },
            u32::from(ec_code),
        )
    };
    if status < 0 || address.is_null() || view_size < len {
        if !address.is_null() {
            unsafe {
                NtUnmapViewOfSection(CURRENT_PROCESS, address);
            }
        }
        address = ptr::null_mut();
        view_size = len;
        status = unsafe {
            NtMapViewOfSectionEx(
                section.raw(),
                CURRENT_PROCESS,
                &mut address,
                ptr::null_mut(),
                &mut view_size,
                0,
                protection,
                if ec_code { &parameter } else { ptr::null() },
                u32::from(ec_code),
            )
        };
    }
    if status < 0 || address.is_null() || view_size < len {
        if !address.is_null() {
            unsafe {
                NtUnmapViewOfSection(CURRENT_PROCESS, address);
            }
        }
        return None;
    }
    Some(MappedSection {
        _section: section,
        address,
        len,
    })
}

pub fn initialize(module: *mut c_void) -> bool {
    let Some(exports) = export_directory(module) else {
        return false;
    };
    let dispatcher = export_address(module, exports, b"__wine_syscall_dispatcher")
        .map_or(ptr::null_mut(), |address| unsafe {
            address.cast::<*mut c_void>().read()
        });

    let Some(continue_id) = syscall_id(module, exports, b"NtContinue") else {
        return false;
    };
    let Some(allocate_id) = syscall_id(module, exports, b"NtAllocateVirtualMemory") else {
        return false;
    };
    let Some(allocate_ex_id) = syscall_id(module, exports, b"NtAllocateVirtualMemoryEx") else {
        return false;
    };
    let Some(free_id) = syscall_id(module, exports, b"NtFreeVirtualMemory") else {
        return false;
    };
    let Some(protect_id) = syscall_id(module, exports, b"NtProtectVirtualMemory") else {
        return false;
    };
    let Some(query_id) = syscall_id(module, exports, b"NtQueryVirtualMemory") else {
        return false;
    };
    let Some(flush) = export_address(module, exports, b"NtFlushInstructionCache") else {
        return false;
    };
    WineNtContinueSyscallId.store(continue_id as u64, Ordering::Relaxed);
    WineNtAllocateVirtualMemorySyscallId.store(allocate_id as u64, Ordering::Relaxed);
    WineNtAllocateVirtualMemoryExSyscallId.store(allocate_ex_id as u64, Ordering::Relaxed);
    WineNtFreeVirtualMemorySyscallId.store(free_id as u64, Ordering::Relaxed);
    WineNtProtectVirtualMemorySyscallId.store(protect_id as u64, Ordering::Relaxed);
    WineNtQueryVirtualMemorySyscallId.store(query_id as u64, Ordering::Relaxed);
    if !dispatcher.is_null() {
        if let Some(id) = syscall_id(module, exports, b"NtQueryPerformanceCounter") {
            WINE_NT_QUERY_PERFORMANCE_COUNTER_SYSCALL_ID.store(id as u64, Ordering::Relaxed);
        }
        if let Some(id) = syscall_id(module, exports, b"NtYieldExecution") {
            WINE_NT_YIELD_EXECUTION_SYSCALL_ID.store(id as u64, Ordering::Relaxed);
        }
    }
    NT_FLUSH_INSTRUCTION_CACHE.store(flush as usize, Ordering::Release);
    WineSyscallDispatcher.store(dispatcher, Ordering::Release);
    if !dispatcher.is_null() {
        load_wine_unix_lib(module, exports);
    }
    true
}

/// Wine on Darwin maps ARM64EC code with MAP_JIT. Those pages are writable
/// only while the writing thread has disabled JIT write protection, which the
/// module's unix library toggles. Windows and other Wine hosts have none.
fn load_wine_unix_lib(module: *mut c_void, exports: &ExportDirectory) {
    let Some(address) = export_address(module, exports, b"__wine_unix_call_dispatcher") else {
        return;
    };
    let unix_call = unsafe { address.cast::<*mut c_void>().read() };
    if unix_call.is_null() {
        return;
    }
    let mut handle = 0_u64;
    let status = unsafe {
        NtQueryVirtualMemory(
            CURRENT_PROCESS,
            ptr::addr_of!(__ImageBase).cast(),
            MEMORY_WINE_UNIX_FUNCS,
            ptr::addr_of_mut!(handle).cast(),
            size_of::<u64>(),
            ptr::null_mut(),
        )
    };
    if status < 0 || handle == 0 {
        debug_print("no Wine unix library; JIT code writes rely on RWX pages");
        return;
    }
    WineUnixCallDispatcher.store(unix_call, Ordering::Release);
    WINE_UNIX_LIB.store(handle, Ordering::Release);
}

/// Returns false when no unix library is loaded and the call did not run.
fn wine_unix_call(code: u32, args: *mut c_void) -> bool {
    let handle = WINE_UNIX_LIB.load(Ordering::Acquire);
    if handle == 0 {
        return false;
    }
    unsafe {
        cross86_wine_unix_call(handle, code, args);
    }
    true
}

pub fn handle_has_access(handle: *mut c_void, required: u32) -> bool {
    let mut info = core::mem::MaybeUninit::<ObjectBasicInformation>::uninit();
    let status = unsafe {
        NtQueryObject(
            handle,
            OBJECT_BASIC_INFORMATION_CLASS,
            info.as_mut_ptr().cast(),
            core::mem::size_of::<ObjectBasicInformation>(),
            ptr::null_mut(),
        )
    };
    status == 0 && unsafe { info.assume_init() }.granted_access & required == required
}

pub fn duplicate_handle(handle: *mut c_void, access: u32) -> Result<OwnedHandle, i32> {
    let mut duplicate = usize::MAX as *mut c_void;
    let status = unsafe {
        NtDuplicateObject(
            CURRENT_PROCESS,
            handle,
            CURRENT_PROCESS,
            &mut duplicate,
            access,
            0,
            0,
        )
    };
    if status < 0 {
        Err(status)
    } else if duplicate == usize::MAX as *mut c_void {
        Err(STATUS_UNSUCCESSFUL)
    } else {
        Ok(OwnedHandle(duplicate))
    }
}

pub fn thread_info(handle: *mut c_void) -> Result<ThreadInfo, i32> {
    let mut info = core::mem::MaybeUninit::<ThreadBasicInformation>::uninit();
    let status = unsafe {
        NtQueryInformationThread(
            handle,
            THREAD_BASIC_INFORMATION_CLASS,
            info.as_mut_ptr().cast(),
            core::mem::size_of::<ThreadBasicInformation>(),
            ptr::null_mut(),
        )
    };
    if status < 0 {
        return Err(status);
    }
    let info = unsafe { info.assume_init() };
    Ok(ThreadInfo {
        teb: info.teb,
        process_id: info.client_id.process as usize,
        id: info.client_id.thread as usize,
    })
}

pub fn current_thread_info() -> Result<ThreadInfo, i32> {
    thread_info(CURRENT_THREAD)
}

pub fn suspend_thread(handle: *mut c_void) -> i32 {
    unsafe { NtSuspendThread(handle, ptr::null_mut()) }
}

pub fn resume_thread(handle: *mut c_void) {
    unsafe { NtResumeThread(handle, ptr::null_mut()) };
}

pub fn wait_for_suspended_context(handle: *mut c_void) -> i32 {
    let mut context = core::mem::MaybeUninit::<Arm64EcContext>::zeroed();
    unsafe {
        (&mut *context.as_mut_ptr()).write_u32(CONTEXT_FLAGS, CONTEXT_AMD64_CONTROL);
        NtGetContextThread(handle, context.as_mut_ptr())
    }
}

pub fn module() -> *mut c_void {
    let peb = current_peb().cast::<u8>();
    if peb.is_null() {
        return ptr::null_mut();
    }
    let loader = unsafe { peb.add(PEB_LDR_OFFSET).cast::<*const u8>().read() };
    if loader.is_null() {
        return ptr::null_mut();
    }
    let head = unsafe { loader.add(LDR_LOAD_ORDER_LIST_OFFSET).cast::<ListEntry>() };
    let mut link = unsafe { (*head).next };
    for _ in 0..64 {
        if link.is_null() || core::ptr::eq(link, head) {
            break;
        }
        let entry = link.cast::<LdrDataTableEntry>();
        let name = unsafe { &(*entry).base_dll_name };
        if unicode_name_eq(name, b"ntdll.dll") {
            return unsafe { (*entry).dll_base };
        }
        link = unsafe { (*link).next };
    }
    ptr::null_mut()
}

fn module_entry(address: usize) -> Option<*const LdrDataTableEntry> {
    let mut entry: *const LdrDataTableEntry = ptr::null();
    let status = unsafe {
        LdrFindEntryForAddress(
            address as *const c_void,
            &mut entry as *mut *const LdrDataTableEntry,
        )
    };
    (status >= 0 && !entry.is_null()).then_some(entry)
}

pub fn module_registered(address: usize) -> bool {
    module_entry(address).is_some()
}

pub fn module_basename_eq(address: usize, expected: &[u8]) -> bool {
    module_entry(address)
        .is_some_and(|entry| unicode_name_eq(unsafe { &(*entry).base_dll_name }, expected))
}

pub fn export(name: &[u8]) -> Option<usize> {
    let module = module();
    let exports = export_directory(module)?;
    Some(export_address(module, exports, name)? as usize)
}

pub fn allocate(size: usize, protection: u32) -> Result<*mut c_void, i32> {
    let _notifications = memory_events::suppress();
    let mut address = ptr::null_mut();
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemoryNative(
            CURRENT_PROCESS,
            &mut address,
            0,
            &mut region_size,
            MEM_COMMIT | MEM_RESERVE,
            protection,
        )
    };
    if status < 0 { Err(status) } else { Ok(address) }
}

pub fn reserve(size: usize) -> Result<*mut c_void, i32> {
    let _notifications = memory_events::suppress();
    let mut address = ptr::null_mut();
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemoryNative(
            CURRENT_PROCESS,
            &mut address,
            0,
            &mut region_size,
            MEM_RESERVE,
            PAGE_NOACCESS,
        )
    };
    if status < 0 { Err(status) } else { Ok(address) }
}

pub fn commit(address: *mut c_void, size: usize, protection: u32) -> Result<(), i32> {
    let _notifications = memory_events::suppress();
    let mut committed = address;
    let mut region_size = size;
    let status = unsafe {
        NtAllocateVirtualMemoryNative(
            CURRENT_PROCESS,
            &mut committed,
            0,
            &mut region_size,
            MEM_COMMIT,
            protection,
        )
    };
    if status < 0 { Err(status) } else { Ok(()) }
}

pub fn allocate_ec_code(size: usize) -> Result<*mut c_void, i32> {
    let _notifications = memory_events::suppress();
    let mut address = ptr::null_mut();
    let mut region_size = size;
    let parameter = MemoryExtendedParameter {
        kind: MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS,
        value: MEM_EXTENDED_PARAMETER_EC_CODE,
    };
    let status = if WineSyscallDispatcher.load(Ordering::Acquire).is_null() {
        unsafe {
            NtAllocateVirtualMemoryEx(
                CURRENT_PROCESS,
                &mut address,
                &mut region_size,
                MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
                &parameter,
                1,
            )
        }
    } else {
        unsafe {
            NtAllocateVirtualMemoryExWine(
                CURRENT_PROCESS,
                &mut address,
                &mut region_size,
                MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
                &parameter,
                1,
            )
        }
    };
    if status < 0 { Err(status) } else { Ok(address) }
}

pub fn commit_ec_code(address: *mut c_void, size: usize) -> Result<(), i32> {
    let _notifications = memory_events::suppress();
    let mut address = address;
    let mut region_size = size;
    let parameter = MemoryExtendedParameter {
        kind: MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS,
        value: MEM_EXTENDED_PARAMETER_EC_CODE,
    };
    let status = if WineSyscallDispatcher.load(Ordering::Acquire).is_null() {
        unsafe {
            NtAllocateVirtualMemoryEx(
                CURRENT_PROCESS,
                &mut address,
                &mut region_size,
                MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
                &parameter,
                1,
            )
        }
    } else {
        unsafe {
            NtAllocateVirtualMemoryExWine(
                CURRENT_PROCESS,
                &mut address,
                &mut region_size,
                MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
                &parameter,
                1,
            )
        }
    };
    if status < 0 { Err(status) } else { Ok(()) }
}

pub fn protect(address: *mut c_void, size: usize, protection: u32) -> Result<u32, i32> {
    let _notifications = memory_events::suppress();
    let mut address = address;
    let mut region_size = size;
    let mut old = 0;
    let status = unsafe {
        NtProtectVirtualMemoryNative(
            CURRENT_PROCESS,
            &mut address,
            &mut region_size,
            protection,
            &mut old,
        )
    };
    if status < 0 {
        Err(status)
    } else {
        let start = address as u64;
        let range = start
            .checked_add(region_size as u64)
            .filter(|&end| end > start)
            .map(|end| (start, end));
        crate::syscall_fastpath::invalidate();
        crate::memory::invalidate_permission_cache(range);
        Ok(old)
    }
}

pub fn free(address: *mut c_void) -> bool {
    let _notifications = memory_events::suppress();
    let mut address = address;
    let mut size = 0;
    let status = if WineSyscallDispatcher.load(Ordering::Acquire).is_null() {
        unsafe { NtFreeVirtualMemory(CURRENT_PROCESS, &mut address, &mut size, MEM_RELEASE) }
    } else {
        unsafe { NtFreeVirtualMemoryWine(CURRENT_PROCESS, &mut address, &mut size, MEM_RELEASE) }
    };
    status >= 0
}

pub fn query(address: usize) -> Result<MemoryBasicInformation, i32> {
    crate::syscall_fastpath::query_current(address)
}

#[inline]
pub(crate) fn query_virtual_memory_syscall_id() -> u64 {
    if !uses_wine_synchronous_notifications() {
        return 0;
    }
    WineNtQueryVirtualMemorySyscallId.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn query_performance_counter_syscall_id() -> Option<u64> {
    if !uses_wine_synchronous_notifications() {
        return None;
    }
    let id = WINE_NT_QUERY_PERFORMANCE_COUNTER_SYSCALL_ID.load(Ordering::Acquire);
    (id != UNSET_SYSCALL_ID).then_some(id)
}

#[inline]
pub(crate) fn yield_execution_syscall_id() -> Option<u64> {
    if !uses_wine_synchronous_notifications() {
        return None;
    }
    let id = WINE_NT_YIELD_EXECUTION_SYSCALL_ID.load(Ordering::Acquire);
    (id != UNSET_SYSCALL_ID).then_some(id)
}

#[inline]
pub(crate) fn current_process_handle() -> u64 {
    CURRENT_PROCESS as usize as u64
}

#[inline]
pub(crate) fn memory_basic_information_class() -> u32 {
    MEMORY_BASIC_INFORMATION_CLASS
}

#[inline]
pub(crate) fn query_virtual_memory_raw(
    process: u64,
    address: u64,
    information_class: u32,
    information: u64,
    information_size: usize,
    return_size: u64,
) -> i32 {
    unsafe {
        NtQueryVirtualMemory(
            process as usize as *mut c_void,
            address as usize as *const c_void,
            information_class,
            information as usize as *mut c_void,
            information_size,
            return_size as usize as *mut usize,
        )
    }
}

#[inline]
pub(crate) fn query_performance_counter_raw(counter: *mut i64, frequency: *mut i64) -> i32 {
    unsafe { NtQueryPerformanceCounter(counter, frequency) }
}

#[inline]
pub(crate) fn yield_execution_raw() -> i32 {
    unsafe { NtYieldExecution() }
}

#[inline]
pub fn process_pending_cross_process_work() {
    unsafe {
        ProcessPendingCrossProcessEmulatorWork();
    }
}

pub fn read_memory(address: u64, destination: &mut [u8]) -> Result<(), i32> {
    let mut read = 0;
    let status = unsafe {
        NtReadVirtualMemory(
            CURRENT_PROCESS,
            address as *const c_void,
            destination.as_mut_ptr().cast(),
            destination.len(),
            &mut read,
        )
    };
    if status < 0 || read != destination.len() {
        Err(if status < 0 { status } else { -1 })
    } else {
        Ok(())
    }
}

pub fn write_memory(address: u64, source: &[u8]) -> Result<(), i32> {
    if memory_notification_model() == MemoryNotificationModel::WineSynchronous {
        require_writable_memory(address, source.len())?;
    }
    write_memory_raw(address, source)
}

pub(crate) fn write_memory_raw(address: u64, source: &[u8]) -> Result<(), i32> {
    let mut written = 0;
    let status = unsafe {
        NtWriteVirtualMemory(
            CURRENT_PROCESS,
            address as *mut c_void,
            source.as_ptr().cast(),
            source.len(),
            &mut written,
        )
    };
    if status < 0 || written != source.len() {
        Err(if status < 0 { status } else { -1 })
    } else {
        Ok(())
    }
}

pub(crate) fn is_writable_memory(address: u64) -> bool {
    require_writable_memory(address, 1).is_ok()
}

fn require_writable_memory(address: u64, length: usize) -> Result<(), i32> {
    let length = u64::try_from(length).map_err(|_| STATUS_ACCESS_VIOLATION)?;
    let end = address.checked_add(length).ok_or(STATUS_ACCESS_VIOLATION)?;
    let mut cursor = address;
    while cursor < end {
        let cursor_usize = usize::try_from(cursor).map_err(|_| STATUS_ACCESS_VIOLATION)?;
        let info = query(cursor_usize)?;
        if info.state != MEM_COMMIT || !protection_allows_write(info.protection) {
            return Err(STATUS_ACCESS_VIOLATION);
        }
        let region_end = (info.base_address as u64)
            .checked_add(info.region_size as u64)
            .ok_or(STATUS_ACCESS_VIOLATION)?;
        if region_end <= cursor {
            return Err(STATUS_ACCESS_VIOLATION);
        }
        cursor = region_end.min(end);
    }
    Ok(())
}

const fn protection_allows_write(protection: u32) -> bool {
    if protection & PAGE_GUARD != 0 {
        return false;
    }
    matches!(
        protection & 0xff,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

pub fn allocation_range(address: usize) -> Option<(u64, u64)> {
    let first = query(address).ok()?;
    let allocation = first.allocation_base as usize;
    if allocation == 0 {
        return None;
    }
    let mut cursor = allocation;
    for _ in 0..65_536 {
        let Ok(info) = query(cursor) else {
            break;
        };
        if info.allocation_base as usize != allocation || info.region_size == 0 {
            break;
        }
        let next = (info.base_address as usize).checked_add(info.region_size)?;
        if next <= cursor {
            return None;
        }
        cursor = next;
    }
    (cursor > allocation).then_some((allocation as u64, cursor as u64))
}

#[cfg(not(test))]
pub unsafe fn heap_alloc(size: usize) -> *mut c_void {
    let _callback = translator_memory_guard();
    let _suppress = memory_events::suppress();
    unsafe { RtlAllocateHeap(process_heap(), 0, size) }
}

#[cfg(not(test))]
pub unsafe fn heap_free(memory: *mut c_void) {
    let _callback = translator_memory_guard();
    let _suppress = memory_events::suppress();
    unsafe {
        RtlFreeHeap(process_heap(), 0, memory);
    }
}

pub(crate) fn translator_memory_guard() -> Option<CallbackGuard> {
    match memory_notification_model() {
        // Native ARM64 ntdll enters these services through SVC. Wine instead
        // emulates CHPE notifications synchronously in its Nt* wrappers, so
        // InSyscallCallback is the boundary between translator and guest VM work.
        MemoryNotificationModel::WindowsKernel => None,
        MemoryNotificationModel::WineSynchronous => Some(unsafe { CallbackGuard::enter() }),
    }
}

pub fn terminate_process(status: i32) -> ! {
    unsafe {
        NtTerminateProcess(CURRENT_PROCESS, status);
    }
    loop {
        core::hint::spin_loop();
    }
}

#[must_use]
pub fn code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || 4096,
        map_exec_region: |size| allocate_ec_code(size).ok().map(|address| address as usize),
        commit_exec_range: |address, size| commit_ec_code(address as *mut c_void, size).is_ok(),
        unmap_exec_region: |address, _| free(address as *mut c_void),
        protect_guard_page: |address, size| {
            let _ = protect(address as *mut c_void, size, PAGE_NOACCESS);
        },
        begin_write_window: || {
            wine_unix_call(UNIX_CALL_JIT_WRITE_BEGIN, ptr::null_mut());
        },
        end_write_window: || {
            wine_unix_call(UNIX_CALL_JIT_WRITE_END, ptr::null_mut());
        },
        sync_instruction_visibility: flush_instruction_cache,
    }
}

pub(crate) fn flush_instruction_cache(address: usize, size: usize) {
    let _notifications = memory_events::suppress();
    if memory_notification_model() == MemoryNotificationModel::WineSynchronous {
        let mut args = SyncInstructionCacheArgs {
            address: address as u64,
            size: size as u64,
        };
        let args = ptr::addr_of_mut!(args).cast();
        if !wine_unix_call(UNIX_CALL_SYNC_INSTRUCTION_CACHE, args) {
            unsafe {
                cross86_sync_instruction_visibility(address, size);
            }
        }
    } else {
        let target = NT_FLUSH_INSTRUCTION_CACHE.load(Ordering::Acquire);
        assert!(target != 0, "ntdll instruction-cache flush is unavailable");
        let flush: unsafe extern "system" fn(*mut c_void, *const c_void, usize) -> i32 =
            unsafe { core::mem::transmute(target) };
        unsafe {
            flush(CURRENT_PROCESS, address as *const c_void, size);
        }
    }
}

#[must_use]
pub fn smc_platform() -> SmcPlatform {
    SmcPlatform {
        page_size: || 4096,
        protect_page: |address, size, _| {
            let info = crate::syscall_fastpath::query_uncached(address).ok()?;
            let guarded = windows_aarch64::memory::write_guard(info.protection)?;
            let original = protect(address as *mut c_void, size, guarded).ok()?;
            Some(SmcPageProtection { original, guarded })
        },
        restore_page: |address, size, protection| {
            crate::syscall_fastpath::query_uncached(address)
                .is_ok_and(|info| info.state == MEM_COMMIT && info.protection == protection.guarded)
                && protect(address as *mut c_void, size, protection.original).is_ok()
        },
    }
}

#[cfg(not(test))]
fn process_heap() -> *mut c_void {
    const HEAP_GROWABLE: u32 = 0x0000_0002;

    let cached = PROCESS_HEAP.load(Ordering::Acquire);
    if !cached.is_null() {
        return cached;
    }
    // Use a private translator heap instead of PEB->ProcessHeap. Guest threads
    // may be suspended by NtSuspendThread while holding the guest process heap
    // critical section; sharing that heap with the translator causes a deadlock
    // when another thread holds an engine lock (e.g. publish_lock) and blocks
    // on PEB->ProcessHeap while the suspending thread waits for it to suspend.
    let created = unsafe {
        RtlCreateHeap(
            HEAP_GROWABLE,
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            ptr::null(),
        )
    };
    let heap = if !created.is_null() {
        created
    } else {
        unsafe {
            current_peb()
                .cast::<u8>()
                .add(0x30)
                .cast::<*mut c_void>()
                .read()
        }
    };
    match PROCESS_HEAP.compare_exchange(
        ptr::null_mut(),
        heap,
        Ordering::Release,
        Ordering::Acquire,
    ) {
        Ok(_) => heap,
        Err(existing) => {
            if !created.is_null() {
                unsafe {
                    RtlDestroyHeap(created);
                }
            }
            existing
        }
    }
}

fn export_directory(module: *mut c_void) -> Option<&'static ExportDirectory> {
    let mut size = 0_u32;
    let exports = unsafe { RtlImageDirectoryEntryToData(module, 1, 0, &mut size) };
    if exports.is_null() || (size as usize) < core::mem::size_of::<ExportDirectory>() {
        return None;
    }
    unsafe { exports.cast::<ExportDirectory>().as_ref() }
}

fn syscall_id(module: *mut c_void, exports: &ExportDirectory, target: &[u8]) -> Option<u32> {
    let base = module as usize;
    let names = (base + exports.address_of_names as usize) as *const u32;
    let functions = (base + exports.address_of_functions as usize) as *const u32;
    let ordinals = (base + exports.address_of_name_ordinals as usize) as *const u16;
    let mut target_rva = None;

    for index in 0..exports.number_of_names as usize {
        let name = unsafe { (base + names.add(index).read() as usize) as *const u8 };
        if c_name_eq(name, target) {
            let ordinal = unsafe { ordinals.add(index).read() as usize };
            target_rva = Some(unsafe { functions.add(ordinal).read() });
            break;
        }
    }

    let target_rva = target_rva?;
    let mut id = 0_u32;
    for index in 0..exports.number_of_names as usize {
        let name = unsafe { (base + names.add(index).read() as usize) as *const u8 };
        if !is_syscall_name(name) {
            continue;
        }
        let ordinal = unsafe { ordinals.add(index).read() as usize };
        if unsafe { functions.add(ordinal).read() } < target_rva {
            id = id.checked_add(1)?;
        }
    }
    Some(id)
}

fn export_address(
    module: *mut c_void,
    exports: &ExportDirectory,
    target: &[u8],
) -> Option<*mut c_void> {
    let base = module as usize;
    let names = (base + exports.address_of_names as usize) as *const u32;
    let functions = (base + exports.address_of_functions as usize) as *const u32;
    let ordinals = (base + exports.address_of_name_ordinals as usize) as *const u16;
    for index in 0..exports.number_of_names as usize {
        let name = unsafe { (base + names.add(index).read() as usize) as *const u8 };
        if c_name_eq(name, target) {
            let ordinal = unsafe { ordinals.add(index).read() as usize };
            let rva = unsafe { functions.add(ordinal).read() };
            return Some((base + rva as usize) as *mut c_void);
        }
    }
    None
}

fn unicode_name_eq(name: &UnicodeString, expected: &[u8]) -> bool {
    if name.buffer.is_null() || name.length as usize != expected.len() * size_of::<u16>() {
        return false;
    }
    for (index, expected) in expected.iter().copied().enumerate() {
        let actual = unsafe { name.buffer.add(index).read() };
        let actual = if (b'A' as u16..=b'Z' as u16).contains(&actual) {
            actual + u16::from(b'a' - b'A')
        } else {
            actual
        };
        if actual != u16::from(expected.to_ascii_lowercase()) {
            return false;
        }
    }
    true
}

fn is_syscall_name(name: *const u8) -> bool {
    unsafe {
        name.read() == b'N' && name.add(1).read() == b't' && !c_name_eq(name, b"NtGetTickCount")
    }
}

fn c_name_eq(name: *const u8, expected: &[u8]) -> bool {
    for (index, expected) in expected.iter().copied().enumerate() {
        if unsafe { name.add(index).read() } != expected {
            return false;
        }
    }
    unsafe { name.add(expected.len()).read() == 0 }
}

unsafe extern "system" {
    fn NtCreateEvent(
        event: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        event_type: u32,
        initial_state: u8,
    ) -> i32;
    fn NtSetEvent(event: *mut c_void, previous_state: *mut i32) -> i32;
    fn NtResetEvent(event: *mut c_void, previous_state: *mut i32) -> i32;
    fn NtCreateMutant(
        mutant: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        initial_owner: u8,
    ) -> i32;
    fn NtReleaseMutant(mutant: *mut c_void, previous_count: *mut i32) -> i32;
    fn NtWaitForSingleObject(handle: *mut c_void, alertable: u8, timeout: *const i64) -> i32;
    fn NtDelayExecution(alertable: u8, delay_interval: *const i64) -> i32;
    fn NtYieldExecution() -> i32;
    fn NtQueryPerformanceCounter(counter: *mut i64, frequency: *mut i64) -> i32;
    fn NtWaitForMultipleObjects(
        count: u32,
        handles: *const *mut c_void,
        wait_type: u32,
        alertable: u8,
        timeout: *const i64,
    ) -> i32;
    fn LdrFindEntryForAddress(address: *const c_void, entry: *mut *const LdrDataTableEntry) -> i32;
    fn ProcessPendingCrossProcessEmulatorWork();
    fn RtlImageDirectoryEntryToData(
        module: *mut c_void,
        mapped_as_image: u8,
        directory: u16,
        size: *mut u32,
    ) -> *mut c_void;
    #[cfg(not(test))]
    fn RtlAllocateHeap(heap: *mut c_void, flags: u32, size: usize) -> *mut c_void;
    #[cfg(not(test))]
    fn RtlFreeHeap(heap: *mut c_void, flags: u32, memory: *mut c_void) -> u8;
    #[cfg(not(test))]
    fn RtlWaitOnAddress(
        address: *const c_void,
        compare: *const c_void,
        size: usize,
        timeout: *const i64,
    ) -> i32;
    #[cfg(not(test))]
    fn RtlWakeAddressAll(address: *const c_void);
    fn RtlCreateProcessParametersEx(
        parameters: *mut *mut c_void,
        image_path: *const UnicodeString,
        dll_path: *const UnicodeString,
        current_directory: *const UnicodeString,
        command_line: *const UnicodeString,
        environment: *mut u16,
        window_title: *const UnicodeString,
        desktop: *const UnicodeString,
        shell: *const UnicodeString,
        runtime: *const UnicodeString,
        flags: u32,
    ) -> i32;
    fn RtlDestroyProcessParameters(parameters: *mut c_void);
    fn RtlCreateUserProcess(
        path: *const UnicodeString,
        attributes: u32,
        parameters: *mut c_void,
        process_security: *mut c_void,
        thread_security: *mut c_void,
        parent: *mut c_void,
        inherit_handles: u8,
        debug_port: *mut c_void,
        token: *mut c_void,
        information: *mut RtlUserProcessInformation,
    ) -> i32;
    fn NtCreateThreadEx(
        thread: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        process: *mut c_void,
        start_address: *const c_void,
        start_parameter: *mut c_void,
        create_flags: u32,
        zero_bits: usize,
        stack_size: usize,
        maximum_stack_size: usize,
        attribute_list: *mut c_void,
    ) -> i32;
    fn NtResumeThread(thread: *mut c_void, previous_count: *mut u32) -> i32;
    fn NtFreeVirtualMemory(
        process: *mut c_void,
        address: *mut *mut c_void,
        size: *mut usize,
        free_type: u32,
    ) -> i32;
    fn NtAllocateVirtualMemoryEx(
        process: *mut c_void,
        address: *mut *mut c_void,
        size: *mut usize,
        allocation_type: u32,
        protection: u32,
        parameters: *const MemoryExtendedParameter,
        parameter_count: u32,
    ) -> i32;
    fn NtOpenSection(
        section: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
    ) -> i32;
    fn NtMapViewOfSectionEx(
        section: *mut c_void,
        process: *mut c_void,
        address: *mut *mut c_void,
        section_offset: *mut i64,
        view_size: *mut usize,
        allocation_type: u32,
        protection: u32,
        parameters: *const MemoryExtendedParameter,
        parameter_count: u32,
    ) -> i32;
    fn NtUnmapViewOfSection(process: *mut c_void, address: *mut c_void) -> i32;
    fn RtlIsEcCode(address: usize) -> u8;
    fn NtQueryVirtualMemory(
        process: *mut c_void,
        address: *const c_void,
        information_class: u32,
        information: *mut c_void,
        information_size: usize,
        return_size: *mut usize,
    ) -> i32;
    fn NtCreateFile(
        file: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        io_status: *mut IoStatusBlock,
        allocation_size: *const i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *const c_void,
        ea_length: u32,
    ) -> i32;
    fn NtWriteFile(
        file: *mut c_void,
        event: *mut c_void,
        apc_routine: *mut c_void,
        apc_context: *mut c_void,
        io_status: *mut IoStatusBlock,
        buffer: *const c_void,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> i32;
    fn NtFsControlFile(
        file: *mut c_void,
        event: *mut c_void,
        apc_routine: *mut c_void,
        apc_context: *mut c_void,
        io_status: *mut IoStatusBlock,
        control_code: u32,
        input_buffer: *mut c_void,
        input_length: u32,
        output_buffer: *mut c_void,
        output_length: u32,
    ) -> i32;
    fn NtReadFile(
        file: *mut c_void,
        event: *mut c_void,
        apc_routine: *mut c_void,
        apc_context: *mut c_void,
        io_status: *mut IoStatusBlock,
        buffer: *mut c_void,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> i32;
    fn NtReadVirtualMemory(
        process: *mut c_void,
        address: *const c_void,
        destination: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
    fn NtWriteVirtualMemory(
        process: *mut c_void,
        address: *mut c_void,
        source: *const c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
    fn NtOpenProcess(
        process: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        client_id: *const ClientId,
    ) -> i32;
    fn NtQueryInformationProcess(
        process: *mut c_void,
        information_class: u32,
        information: *mut c_void,
        information_size: u32,
        return_size: *mut u32,
    ) -> i32;
    fn NtSetInformationProcess(
        process: *mut c_void,
        information_class: u32,
        information: *mut c_void,
        information_size: u32,
    ) -> i32;
    fn NtTerminateProcess(process: *mut c_void, status: i32) -> i32;
    fn NtClose(handle: *mut c_void) -> i32;
    fn NtQueryObject(
        handle: *mut c_void,
        information_class: u32,
        information: *mut c_void,
        information_size: usize,
        return_size: *mut usize,
    ) -> i32;
    fn NtDuplicateObject(
        source_process: *mut c_void,
        source_handle: *mut c_void,
        target_process: *mut c_void,
        target_handle: *mut *mut c_void,
        desired_access: u32,
        attributes: u32,
        options: u32,
    ) -> i32;
    fn NtQueryInformationThread(
        thread: *mut c_void,
        information_class: u32,
        information: *mut c_void,
        information_size: usize,
        return_size: *mut usize,
    ) -> i32;
    fn NtSuspendThread(thread: *mut c_void, previous_count: *mut u32) -> i32;
    fn NtGetContextThread(thread: *mut c_void, context: *mut Arm64EcContext) -> i32;
}

#[cfg(not(test))]
unsafe extern "system" {
    fn RtlCreateHeap(
        flags: u32,
        heap_base: *mut c_void,
        reserve_size: usize,
        commit_size: usize,
        lock: *mut c_void,
        parameters: *const c_void,
    ) -> *mut c_void;
    fn RtlDestroyHeap(heap: *mut c_void) -> *mut c_void;
}

unsafe extern "C" {
    fn DbgPrint(format: *const u8, ...) -> i32;
    fn NtAllocateVirtualMemoryNative(
        process: *mut c_void,
        address: *mut *mut c_void,
        zero_bits: usize,
        size: *mut usize,
        allocation_type: u32,
        protection: u32,
    ) -> i32;
    fn NtProtectVirtualMemoryNative(
        process: *mut c_void,
        address: *mut *mut c_void,
        size: *mut usize,
        new_protection: u32,
        old_protection: *mut u32,
    ) -> i32;
    fn cross86_sync_instruction_visibility(address: usize, size: usize);
    fn cross86_wine_unix_call(handle: u64, code: u32, args: *mut c_void) -> i32;
    static __ImageBase: u8;
    fn NtAllocateVirtualMemoryExWine(
        process: *mut c_void,
        address: *mut *mut c_void,
        size: *mut usize,
        allocation_type: u32,
        protection: u32,
        parameters: *const MemoryExtendedParameter,
        parameter_count: u32,
    ) -> i32;
    fn NtFreeVirtualMemoryWine(
        process: *mut c_void,
        address: *mut *mut c_void,
        size: *mut usize,
        free_type: u32,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::ffi::c_void;

    use super::{
        MemoryNotificationModel, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        RtlUserProcessInformation, memory_notification_model_for, nt_path, protection_allows_write,
    };

    #[test]
    fn process_information_matches_the_windows_abi() {
        assert_eq!(core::mem::size_of::<RtlUserProcessInformation>(), 104);
    }

    #[test]
    fn notification_model_distinguishes_windows_from_wine() {
        assert_eq!(
            memory_notification_model_for(core::ptr::null()),
            MemoryNotificationModel::WindowsKernel
        );
        assert_eq!(
            memory_notification_model_for(1_usize as *const c_void),
            MemoryNotificationModel::WineSynchronous
        );
    }

    #[test]
    fn guest_writes_require_a_writable_page_protection() {
        for protection in [
            PAGE_NOACCESS,
            PAGE_READONLY,
            PAGE_EXECUTE_READ,
            PAGE_READWRITE | PAGE_GUARD,
        ] {
            assert!(!protection_allows_write(protection));
        }
        for protection in [
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ] {
            assert!(protection_allows_write(protection));
        }
    }

    #[test]
    fn dos_and_unc_paths_convert_to_nt_object_paths() {
        fn wide(value: &str) -> Vec<u16> {
            value.encode_utf16().collect()
        }

        assert_eq!(
            nt_path(&wide(r"C:\games\config.json")),
            Some(wide(r"\??\C:\games\config.json"))
        );
        assert_eq!(
            nt_path(&wide(r"\\server\share\config.json")),
            Some(wide(r"\??\UNC\server\share\config.json"))
        );
        assert_eq!(nt_path(&wide(r"relative\config.json")), None);
    }
}
