use core::sync::atomic::{AtomicU32, Ordering};

use runtime::code::{CodeHeapPlatform, HostAddr, PublishedCodeLayout, patch_code_word};
use runtime::helpers::atomic::{AtomicSize, AtomicUpdate, emulate_atomic};

use crate::compile::atomic::{AtomicFallback, AtomicSlowPath};
use crate::recovery::MachineState;

use super::{FaultAction, HostFaultKind};

const ACTIVE: u32 = 0;
const PATCHING: u32 = 1;
const PATCHED: u32 = 2;
const STATE_MASK: u32 = 0x3;
const PATCH_AFTER: u32 = 32;

#[derive(Copy, Clone, Debug)]
pub(crate) struct AtomicSiteSpec {
    fault_word_and_mode: u32,
    payload: u32,
}

impl AtomicSiteSpec {
    pub(crate) fn new(layout: PublishedCodeLayout, slow_path: AtomicSlowPath) -> Option<Self> {
        if slow_path.fault_offset & 3 != 0 {
            return None;
        }
        let fault_word = slow_path.fault_offset / 4;
        if fault_word > (u32::MAX >> 1) {
            return None;
        }
        let fault_pc = layout.logical_to_pc(slow_path.fault_offset)?;
        let (is_emulate, payload) = match slow_path.fallback {
            AtomicFallback::Emulate { instruction } => {
                let _ = AtomicInstruction::decode(instruction)?;
                (true, instruction)
            }
            AtomicFallback::Redirect { entry_offset, .. } => {
                if entry_offset & 3 != 0 {
                    return None;
                }
                let entry_pc = layout.logical_to_pc(entry_offset)?;
                let _ = atomic_branch_to(fault_pc, entry_pc)?;
                (false, entry_offset / 4)
            }
        };
        Some(Self {
            fault_word_and_mode: (fault_word << 1) | u32::from(is_emulate),
            payload,
        })
    }

    #[inline]
    pub(crate) const fn fault_pc(self, layout: PublishedCodeLayout) -> Option<u64> {
        layout.logical_to_pc((self.fault_word_and_mode >> 1) << 2)
    }
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct AtomicSite {
    fault_word_and_mode: u32,
    payload: u32,
    state_and_faults: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<AtomicSite>() == 12);
const _: () = assert!(core::mem::align_of::<AtomicSite>() == 4);

impl AtomicSite {
    #[inline]
    pub(crate) const fn from_spec(spec: AtomicSiteSpec) -> Self {
        Self {
            fault_word_and_mode: spec.fault_word_and_mode,
            payload: spec.payload,
            state_and_faults: AtomicU32::new(ACTIVE),
        }
    }

    #[cfg(test)]
    pub(super) fn new(layout: PublishedCodeLayout, slow_path: AtomicSlowPath) -> Option<Self> {
        AtomicSiteSpec::new(layout, slow_path).map(Self::from_spec)
    }

    #[inline]
    pub(crate) const fn fault_pc(&self, layout: PublishedCodeLayout) -> u64 {
        match layout.logical_to_pc((self.fault_word_and_mode >> 1) << 2) {
            Some(pc) => pc,
            None => 0,
        }
    }

    #[inline]
    const fn is_emulate(&self) -> bool {
        self.fault_word_and_mode & 1 != 0
    }

    pub(crate) fn resolve(
        &self,
        layout: PublishedCodeLayout,
        kind: HostFaultKind,
        platform: &CodeHeapPlatform,
        machine: &dyn MachineState,
    ) -> FaultAction {
        let fault_pc = self.fault_pc(layout);
        if kind != HostFaultKind::Alignment {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        if self.is_emulate() {
            let Some(instruction) = AtomicInstruction::decode(self.payload) else {
                return FaultAction::Unhandled;
            };
            let Some((register, value)) = instruction.emulate(machine) else {
                return FaultAction::Unhandled;
            };
            return FaultAction::Emulated {
                host_pc: fault_pc.wrapping_add(4),
                register,
                value,
            };
        }
        let Some(entry_pc) = layout.logical_to_pc(self.payload << 2) else {
            return FaultAction::Unhandled;
        };
        loop {
            let raw = self.state_and_faults.load(Ordering::Acquire);
            let state = raw & STATE_MASK;
            let faults = raw >> 2;
            match state {
                PATCHED => return FaultAction::Redirect { host_pc: entry_pc },
                PATCHING => return FaultAction::Busy,
                ACTIVE => {}
                _ => return FaultAction::Unhandled,
            }
            if faults + 1 < PATCH_AFTER {
                if self
                    .state_and_faults
                    .compare_exchange_weak(
                        raw,
                        ((faults + 1) << 2) | ACTIVE,
                        Ordering::Relaxed,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return FaultAction::Redirect { host_pc: entry_pc };
                }
                continue;
            }
            if self
                .state_and_faults
                .compare_exchange(
                    raw,
                    (faults << 2) | PATCHING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                return FaultAction::Busy;
            }
            if let Some(branch_word) = atomic_branch_to(fault_pc, entry_pc) {
                patch_code_word(platform, HostAddr::new(fault_pc), branch_word);
            }
            self.state_and_faults
                .store((faults << 2) | PATCHED, Ordering::Release);
            return FaultAction::Redirect { host_pc: entry_pc };
        }
    }
}

fn atomic_branch_to(fault_pc: u64, entry_pc: u64) -> Option<u32> {
    let delta_bytes = i128::from(entry_pc) - i128::from(fault_pc);
    if delta_bytes & 3 != 0 {
        return None;
    }
    let delta_words = delta_bytes / 4;
    if !(-(1_i128 << 25)..(1_i128 << 25)).contains(&delta_words) {
        return None;
    }
    Some(aarch64_asm::enc::b(delta_words as i32))
}

#[derive(Copy, Clone, Debug)]
enum AtomicInstruction {
    Rmw {
        size: AtomicSize,
        operation: AtomicOperation,
        source: u8,
        result: u8,
        address: u8,
    },
    CompareExchange {
        size: AtomicSize,
        expected: u8,
        replacement: u8,
        address: u8,
    },
}

impl AtomicInstruction {
    const CAS_MASK: u32 = 0x3fe0_fc00;
    const CAS: u32 = 0x08e0_fc00;
    const RMW_MASK: u32 = 0x3b20_0c00;
    const RMW: u32 = 0x3820_0000;

    fn decode(instruction: u32) -> Option<Self> {
        let size = AtomicSize::decode(u64::from(instruction >> 30))?;
        let address = ((instruction >> 5) & 0x1f) as u8;
        if instruction & Self::CAS_MASK == Self::CAS {
            return Some(Self::CompareExchange {
                size,
                expected: ((instruction >> 16) & 0x1f) as u8,
                replacement: (instruction & 0x1f) as u8,
                address,
            });
        }
        if instruction & Self::RMW_MASK != Self::RMW {
            return None;
        }
        let operation = match (instruction >> 12) & 0xf {
            0 => AtomicOperation::Add,
            1 => AtomicOperation::Clear,
            2 => AtomicOperation::Xor,
            3 => AtomicOperation::Set,
            8 => AtomicOperation::Swap,
            _ => return None,
        };
        Some(Self::Rmw {
            size,
            operation,
            source: ((instruction >> 16) & 0x1f) as u8,
            result: (instruction & 0x1f) as u8,
            address,
        })
    }

    fn emulate(self, machine: &dyn MachineState) -> Option<(u8, u64)> {
        let (size, address, result, update) = match self {
            Self::Rmw {
                size,
                operation,
                source,
                result,
                address,
            } => (size, machine_gpr(machine, address)?, result, {
                let value = machine_gpr(machine, source)?;
                match operation {
                    AtomicOperation::Add => AtomicUpdate::Add(value),
                    AtomicOperation::Clear => AtomicUpdate::And(!value),
                    AtomicOperation::Xor => AtomicUpdate::Xor(value),
                    AtomicOperation::Set => AtomicUpdate::Or(value),
                    AtomicOperation::Swap => AtomicUpdate::Swap(value),
                }
            }),
            Self::CompareExchange {
                size,
                expected,
                replacement,
                address,
            } => (
                size,
                machine_gpr(machine, address)?,
                expected,
                AtomicUpdate::CompareExchange {
                    expected: machine_gpr(machine, expected)? & size.mask(),
                    replacement: machine_gpr(machine, replacement)? & size.mask(),
                },
            ),
        };
        let value = unsafe {
            runtime::helpers::atomic::emulate_atomic_with(address, size, update, |commit| {
                machine.with_split_lock(commit)
            })?
        };
        Some((result, value))
    }
}

fn machine_gpr(machine: &dyn MachineState, index: u8) -> Option<u64> {
    if index == 31 {
        Some(0)
    } else {
        machine.gpr(index)
    }
}

fn machine_address(machine: &dyn MachineState, index: u8) -> Option<u64> {
    if index == 31 {
        machine.stack_pointer()
    } else {
        machine.gpr(index)
    }
}

#[derive(Copy, Clone, Debug)]
enum AtomicOperation {
    Add,
    Clear,
    Xor,
    Set,
    Swap,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NativeExclusiveState {
    address: u64,
    value: u64,
    size: Option<AtomicSize>,
}

/// Emulate an unaligned atomic instruction executed by native AArch64 code.
///
/// ARM64X system DLLs can operate on x64 structures whose fields are not
/// naturally aligned. The host raises an alignment exception for their atomic
/// instructions, so the ARM64EC frontend resumes them through this helper.
#[must_use]
pub fn resolve_native_alignment(
    instruction: u32,
    host_pc: u64,
    machine: &dyn MachineState,
    exclusive: &mut NativeExclusiveState,
) -> FaultAction {
    if let Some(instruction) = AtomicInstruction::decode(instruction) {
        return instruction
            .emulate(machine)
            .map_or(FaultAction::Unhandled, |(register, value)| {
                FaultAction::Emulated {
                    host_pc: host_pc.wrapping_add(4),
                    register,
                    value,
                }
            });
    }

    const EXCLUSIVE_LOAD_MASK: u32 = 0x3fff_fc00;
    const EXCLUSIVE_LOAD: u32 = 0x085f_fc00;
    const ACQUIRE_LOAD: u32 = 0x08df_fc00;
    const RCPC_LOAD: u32 = 0x38bf_c000;
    const RCPC2_MASK: u32 = 0x3f20_0c00;
    const RCPC2_BASE: u32 = 0x1900_0000;
    const EXCLUSIVE_STORE_MASK: u32 = 0x3fe0_fc00;
    const EXCLUSIVE_STORE: u32 = 0x0800_fc00;
    const RELEASE_STORE: u32 = 0x089f_fc00;

    let Some(size) = AtomicSize::decode(u64::from(instruction >> 30)) else {
        return FaultAction::Unhandled;
    };
    let address_register = ((instruction >> 5) & 0x1f) as u8;
    let Some(address) = machine_address(machine, address_register) else {
        return FaultAction::Unhandled;
    };

    // ARMv8.4-RCPC2: STLUR / LDAPUR / LDAPURS{B,H,W} with signed 9-bit immediate offset.
    // On ARMv8.4+ (and QEMU), 16B-boundary-crossing unaligned STLUR/LDAPUR raises
    // EXCEPTION_DATATYPE_MISALIGNMENT (SIGBUS); emulate it here identically to LDAR/STLR.
    if instruction & RCPC2_MASK == RCPC2_BASE {
        let imm9 = ((((instruction >> 12) & 0x1ff) as i32) << 23) >> 23;
        let ea = address.wrapping_add(i64::from(imm9) as u64);
        let opc = (instruction >> 22) & 0x3;
        let rt = (instruction & 0x1f) as u8;
        if opc == 0 {
            // STLUR{B,H, , }
            let Some(value) = machine_gpr(machine, rt) else {
                return FaultAction::Unhandled;
            };
            if emulate_memory(ea, size, AtomicUpdate::Swap(value)).is_none() {
                return FaultAction::Unhandled;
            }
            return FaultAction::Emulated {
                host_pc: host_pc.wrapping_add(4),
                register: 31,
                value: 0,
            };
        }
        // LDAPUR (opc=1), LDAPURS{B,H,W} 64-bit (opc=2), LDAPURS{B,H} 32-bit (opc=3)
        let Some(raw) = emulate_memory(
            ea,
            size,
            AtomicUpdate::CompareExchange {
                expected: 0,
                replacement: 0,
            },
        ) else {
            return FaultAction::Unhandled;
        };
        let value = match opc {
            1 => raw,
            2 => match size {
                AtomicSize::Byte => (raw as i8) as i64 as u64,
                AtomicSize::Word => (raw as i16) as i64 as u64,
                AtomicSize::Dword => (raw as i32) as i64 as u64,
                AtomicSize::Qword => return FaultAction::Unhandled,
            },
            3 => match size {
                AtomicSize::Byte => u64::from(((raw as i8) as i32) as u32),
                AtomicSize::Word => u64::from(((raw as i16) as i32) as u32),
                AtomicSize::Dword | AtomicSize::Qword => return FaultAction::Unhandled,
            },
            _ => unreachable!(),
        };
        return FaultAction::Emulated {
            host_pc: host_pc.wrapping_add(4),
            register: rt,
            value,
        };
    }

    if instruction & EXCLUSIVE_LOAD_MASK == EXCLUSIVE_LOAD
        || instruction & EXCLUSIVE_LOAD_MASK == ACQUIRE_LOAD
        || instruction & EXCLUSIVE_LOAD_MASK == RCPC_LOAD
    {
        let Some(value) = emulate_memory(
            address,
            size,
            AtomicUpdate::CompareExchange {
                expected: 0,
                replacement: 0,
            },
        ) else {
            return FaultAction::Unhandled;
        };
        if instruction & EXCLUSIVE_LOAD_MASK == EXCLUSIVE_LOAD {
            *exclusive = NativeExclusiveState {
                address,
                value,
                size: Some(size),
            };
        }
        return FaultAction::Emulated {
            host_pc: host_pc.wrapping_add(4),
            register: (instruction & 0x1f) as u8,
            value,
        };
    }

    if instruction & EXCLUSIVE_LOAD_MASK == RELEASE_STORE {
        let source = (instruction & 0x1f) as u8;
        let Some(value) = machine_gpr(machine, source) else {
            return FaultAction::Unhandled;
        };
        if emulate_memory(address, size, AtomicUpdate::Swap(value)).is_none() {
            return FaultAction::Unhandled;
        }
        return FaultAction::Emulated {
            host_pc: host_pc.wrapping_add(4),
            register: 31,
            value: 0,
        };
    }

    if instruction & EXCLUSIVE_STORE_MASK != EXCLUSIVE_STORE {
        return FaultAction::Unhandled;
    }
    let status_register = ((instruction >> 16) & 0x1f) as u8;
    let source = (instruction & 0x1f) as u8;
    let Some(replacement) = machine_gpr(machine, source) else {
        return FaultAction::Unhandled;
    };
    let status = if exclusive.address == address && exclusive.size == Some(size) {
        let expected = exclusive.value;
        emulate_memory(
            address,
            size,
            AtomicUpdate::CompareExchange {
                expected,
                replacement: replacement & size.mask(),
            },
        )
        .map_or(1, |actual| u64::from(actual != expected))
    } else {
        1
    };
    exclusive.size = None;
    FaultAction::Emulated {
        host_pc: host_pc.wrapping_add(4),
        register: status_register,
        value: status,
    }
}

fn emulate_memory(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    unsafe { emulate_atomic(address, size, update) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    struct Registers([u64; 31]);

    impl MachineState for Registers {
        fn gpr(&self, index: u8) -> Option<u64> {
            self.0.get(index as usize).copied()
        }
    }

    fn platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        }
    }

    #[test]
    fn occasional_faults_redirect_without_rewriting_hot_code() {
        let original = aarch64_asm::enc::nop();
        let branch = aarch64_asm::enc::b(1);
        let mut words = [original, aarch64_asm::enc::ret(30)];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            8,
        );
        let site = AtomicSite::new(
            layout,
            AtomicSlowPath {
                fault_offset: 0,
                fallback: AtomicFallback::Redirect {
                    entry_offset: 4,
                    branch_word: branch,
                },
            },
        )
        .expect("site");
        let machine = Registers([0; 31]);

        for _ in 1..PATCH_AFTER {
            assert_eq!(
                site.resolve(layout, HostFaultKind::Alignment, &platform(), &machine),
                FaultAction::Redirect { host_pc: entry + 4 }
            );
            assert_eq!(words[0], original);
        }
        assert_eq!(
            site.resolve(layout, HostFaultKind::Alignment, &platform(), &machine),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
    }

    #[repr(align(16))]
    struct AlignedBytes([u8; 32]);

    #[test]
    fn handler_emulates_unaligned_lse_exchange() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(3) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u64, 0x1122_3344_5566_7788) };
        let mut registers = [0; 31];
        registers[1] = 0xaabb_ccdd_eeff_0011;
        registers[3] = address;
        let instruction = AtomicInstruction::decode(aarch64_asm::enc::swpal(3, 1, 2, 3))
            .expect("canonical SWPAL");

        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((2, 0x1122_3344_5566_7788)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u64) },
            0xaabb_ccdd_eeff_0011,
        );
    }

    #[test]
    fn handler_emulates_unaligned_lse_compare_exchange() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, 0x1234_5678) };
        let instruction = AtomicInstruction::decode(aarch64_asm::enc::casal(2, 4, 5, 6))
            .expect("canonical CASAL");
        let mut registers = [0; 31];
        registers[4] = 0x1234_5678;
        registers[5] = 0xfeed_beef;
        registers[6] = address;

        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((4, 0x1234_5678)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u32) },
            0xfeed_beef,
        );

        registers[4] = 0;
        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((4, 0xfeed_beef)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u32) },
            0xfeed_beef,
        );
    }

    #[test]
    fn native_exclusive_pair_updates_an_unaligned_word() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, u32::MAX) };
        let mut registers = [0; 31];
        registers[8] = address;
        let machine = Registers(registers);
        let mut exclusive = NativeExclusiveState::default();

        assert_eq!(
            resolve_native_alignment(0x885f_fd09, 0x1000, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1004,
                register: 9,
                value: u32::MAX.into(),
            },
        );
        assert_eq!(
            resolve_native_alignment(0x8809_fd1f, 0x1010, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1014,
                register: 9,
                value: 0,
            },
        );
        assert_eq!(unsafe { ptr::read_unaligned(address as *const u32) }, 0);
    }

    #[test]
    fn native_exclusive_store_reports_intervening_write() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, u32::MAX) };
        let mut registers = [0; 31];
        registers[8] = address;
        let machine = Registers(registers);
        let mut exclusive = NativeExclusiveState::default();

        let _ = resolve_native_alignment(0x885f_fd09, 0x1000, &machine, &mut exclusive);
        unsafe { ptr::write_unaligned(address as *mut u32, 7) };
        assert_eq!(
            resolve_native_alignment(0x8809_fd1f, 0x1010, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1014,
                register: 9,
                value: 1,
            },
        );
        assert_eq!(unsafe { ptr::read_unaligned(address as *const u32) }, 7);
    }

    #[test]
    fn resolve_native_alignment_emulates_unaligned_rcpc2_stlur_and_ldapur() {
        // Reproduces Unknown #48: 4-byte STLUR at +0x3f crossing a 16-byte boundary (0x3f..0x42).
        #[repr(align(16))]
        struct Buf([u8; 128]);
        let mut buf = Buf([0xaa; 128]);
        let base = buf.0.as_mut_ptr() as u64;
        let mut regs = Registers([0; 31]);
        regs.0[8] = base;
        regs.0[25] = 0x0030_3030;
        let mut excl = NativeExclusiveState::default();

        // stlur w25, [x8, #0x3f] == 0x9903_f119
        let act = resolve_native_alignment(0x9903_f119, 0x1000, &regs, &mut excl);
        assert_eq!(
            act,
            FaultAction::Emulated {
                host_pc: 0x1004,
                register: 31,
                value: 0,
            }
        );
        assert_eq!(&buf.0[0x3f..0x43], &[0x30, 0x30, 0x30, 0x00]);

        // ldapur w0, [x8, #0x3f] == 0x9943_f100
        let act2 = resolve_native_alignment(0x9943_f100, 0x1004, &regs, &mut excl);
        assert_eq!(
            act2,
            FaultAction::Emulated {
                host_pc: 0x1008,
                register: 0,
                value: 0x0030_3030,
            }
        );

        // ldapr w2, [x8] with unaligned base+0x3f == 0xb8bf_c102
        regs.0[8] = base + 0x3f;
        let act3 = resolve_native_alignment(0xb8bf_c102, 0x1008, &regs, &mut excl);
        assert_eq!(
            act3,
            FaultAction::Emulated {
                host_pc: 0x100c,
                register: 2,
                value: 0x0030_3030,
            }
        );
    }
}
