.text
.p2align 4

.equ DISPATCH_FRAME_SIZE, 0x460
.equ ENTRY_FRAME_SIZE, 0x190
.equ GUEST_GPRS, 0x180
.equ GUEST_RIP, 0x200
.equ GUEST_FLAGS, 0x208
.equ GUEST_XMM, 0x2f0
.equ RET_CACHE_PTR, 0x00
.equ RET_CACHE_MASK, 0x08
.equ RET_CACHE_INDEX_SHIFT, 1
.equ RET_CACHE_ENTRY_SIZE, 16
.equ EXIT_ARG1, 0x28
.equ CALLRET_STACK_PTR, 0xf0
.equ JIT_NATIVE_EXIT_ENTRY, 0x148
.equ HOST_SAVE_FRAME, 0x110
.equ HOST_FP_SAVE, 224
.equ TAIL_FP_STATE, 248
.equ TAIL_FLAGS, 256
.equ NATIVE_RETURN_COOKIE, 0x570

// Compiled-entry live-in; must match backend_aarch64::shared::abi::CALLRET_SP.
// Once loaded, keep this value live until control transfers back to JIT code.
JIT_CALLRET_SP .req x17

#ifdef __arm64ec__
.macro native_func name
.global "#\name"
"#\name":
.endm

.macro native_branch name
  b "#\name"
.endm

.macro native_call name
  bl "#\name"
.endm

.macro ec_entry name
.global \name
.global "#\name"
.global \name\().1
\name:
"#\name":
\name\().1:
.endm
#else
.macro native_func name
.global \name
\name:
.endm

.macro native_branch name
  b \name
.endm

.macro native_call name
  bl \name
.endm

.macro ec_entry name
.global \name
\name:
.endm
#endif

native_func cross86_run_host_block
  stp x19, x20, [sp, #-224]!
  stp x21, x22, [sp, #16]
  stp x23, x24, [sp, #32]
  stp x25, x26, [sp, #48]
  stp x27, x28, [sp, #64]
  stp x29, x30, [sp, #80]
  stp q8, q9, [sp, #96]
  stp q10, q11, [sp, #128]
  stp q12, q13, [sp, #160]
  stp q14, q15, [sp, #192]
  mov x16, x0
  mov x0, x1
  blr x16
  ldp q14, q15, [sp, #192]
  ldp q12, q13, [sp, #160]
  ldp q10, q11, [sp, #128]
  ldp q8, q9, [sp, #96]
  ldp x29, x30, [sp, #80]
  ldp x27, x28, [sp, #64]
  ldp x25, x26, [sp, #48]
  ldp x23, x24, [sp, #32]
  ldp x21, x22, [sp, #16]
  ldp x19, x20, [sp], #224
  ret

.global DispatchJump
DispatchJump:
  str lr, [sp, #-8]!
  b cross86_check_target

.global RetToEntryThunk
RetToEntryThunk:
  mov x9, lr

cross86_check_target:
  ldr x16, [x18, #0x60]
  ldr x16, [x16, #0x368]
  lsr x17, x9, #15
  and x17, x17, #0x1fffffffffff8
.global cross86_dispatch_bitmap_load
cross86_dispatch_bitmap_load:
  ldr x16, [x16, x17]
  lsr x17, x9, #12
  lsr x16, x16, x17
  tbnz x16, #0, cross86_exit_to_ec
  b cross86_arm64ec_enter

.global cross86_arm64ec_dynamic_transfer
cross86_arm64ec_dynamic_transfer:
  ldr x12, [x18, #0x60]
  ldr x12, [x12, #0x368]
  lsr x16, x13, #15
  and x16, x16, #0x1fffffffffff8
.global cross86_dynamic_bitmap_load
cross86_dynamic_bitmap_load:
  ldr x12, [x12, x16]
  lsr x16, x13, #12
  lsr x12, x12, x16
  tbz x12, #0, 1f
  cbz w11, 2f
  // RET can also dispatch to an EC entry thunk. Only a native return
  // continuation takes guest RAX in x0; entry thunks take guest RCX.
  ldur w16, [x13, #-4]
  mov w12, #0x0200
  movk w12, #0xd63f, lsl #16
  eor w16, w16, w12
  cbnz w16, 2f
  mov x0, x8
2:
  br x14
1:
  br x10

.global cross86_arm64ec_cached_native_resume
cross86_arm64ec_cached_native_resume:
  ldr x13, [x28, #EXIT_ARG1]
  and x30, x13, #1
  orr x30, x30, #2
  and x13, x13, #-4
  ldr x14, [x28, #JIT_NATIVE_EXIT_ENTRY]
  br x14

native_func cross86_ec_bitmap_word
.global cross86_bitmap_word_load
cross86_bitmap_word_load:
  ldr x0, [x0, x1, lsl #3]
  mov x1, #1
  ret
.global cross86_bitmap_word_missing
cross86_bitmap_word_missing:
  mov x0, xzr
  mov x1, xzr
  ret

.global ExitToX64
ExitToX64:
  str lr, [sp, #-8]!

ec_entry cross86_arm64ec_enter
  mrs x6, nzcv
  ldr x15, [x18, #0x1788]
cross86_enter_cookie:
  ldr x28, [x15, #0x30]
  cbz x28, cross86_regular_entry
  ldr x12, [x28, #NATIVE_RETURN_COOKIE]
  cbz x12, cross86_regular_entry
  adrp x16, Cross86PendingInvalidationState
  add x16, x16, :lo12:Cross86PendingInvalidationState
  ldar w16, [x16]
  cbnz w16, cross86_abandon_native_return
  tbz x12, #0, cross86_shadow_candidate
  and x12, x12, #-2
  b cross86_cached_candidate
cross86_shadow_candidate:
  ldr x16, [x15, #0x10]
  cmp x12, x16
  b.lo cross86_shadow_range_miss
  ldr x16, [x15, #0x8]
  cmp x12, x16
  b.hs cross86_shadow_range_miss
  ldr x16, [x12, #248]
  mov x10, sp
  cmp x16, x10
  b.ne cross86_shadow_rsp_miss
  ldr JIT_CALLRET_SP, [x28, #CALLRET_STACK_PTR]
  ldp x11, x13, [JIT_CALLRET_SP]
  cmp x11, x9
  b.ne cross86_shadow_rip_miss
  add JIT_CALLRET_SP, JIT_CALLRET_SP, #16
  str JIT_CALLRET_SP, [x28, #CALLRET_STACK_PTR]
  // The entry thunk has already restored guest RAX in x8.
  str xzr, [x28, #NATIVE_RETURN_COOKIE]
  mov w16, #1
  strh w16, [x15]
  mov x23, sp
  mov sp, x12
  ldr x12, [sp, #240]
  msr nzcv, x6
  br x12

cross86_cached_candidate:
  ldp x10, x11, [x28, #RET_CACHE_PTR]
  and x11, x11, x9, lsl #RET_CACHE_INDEX_SHIFT
  add x10, x10, x11
  ldr x11, [x10]
  ldr x13, [x10, #RET_CACHE_ENTRY_SIZE]
  eor x16, x11, x9
  eor x17, x13, x9
  cmp x16, #0
  add x10, x10, #8
  add x11, x10, #RET_CACHE_ENTRY_SIZE
  csel x10, x10, x11, eq
  csel x16, x16, x17, eq
  cbnz x16, cross86_cached_miss
  ldr x13, [x10, x16]
  cbz x13, cross86_cached_miss
  tbnz x13, #0, cross86_cached_miss
  ldr x16, [x15, #0x20]
  ldr w16, [x16]
  cbnz w16, cross86_cached_miss
  ldr JIT_CALLRET_SP, [x28, #CALLRET_STACK_PTR]
  str xzr, [x28, #NATIVE_RETURN_COOKIE]
  mov w16, #1
  strh w16, [x15]
  mov x23, sp
  mov sp, x12
  ldp x9, x24, [sp, #TAIL_FLAGS]
  ldr x10, [sp, #TAIL_FP_STATE]
  msr fpsr, xzr
  mrs x16, fpcr
  msr nzcv, x6
  eor x16, x16, x10
  cbz x16, 2f
  msr fpcr, x10
2:
  br x13

cross86_cached_miss:
  str xzr, [x28, #NATIVE_RETURN_COOKIE]
  b cross86_regular_entry

cross86_shadow_range_miss:
  b cross86_abandon_native_return

cross86_shadow_rsp_miss:
  b cross86_abandon_native_return

cross86_shadow_rip_miss:

cross86_abandon_native_return:
  str xzr, [x28, #NATIVE_RETURN_COOKIE]
  b cross86_regular_entry

cross86_regular_entry:
  mov x12, sp
  mov x17, x15
  mov w16, #1
  strb w16, [x17]
  ldr x16, [x17, #0x8]
  mov sp, x16
  sub sp, sp, #DISPATCH_FRAME_SIZE
  sub sp, sp, #ENTRY_FRAME_SIZE

  ldr x15, [x17, #0x30]
  stp x8, x0, [x15, #GUEST_GPRS + 0x00]
  stp x1, x27, [x15, #GUEST_GPRS + 0x10]
  stp x12, x29, [x15, #GUEST_GPRS + 0x20]
  stp x25, x26, [x15, #GUEST_GPRS + 0x30]
  stp x2, x3, [x15, #GUEST_GPRS + 0x40]
  stp x4, x5, [x15, #GUEST_GPRS + 0x50]
  stp x19, x20, [x15, #GUEST_GPRS + 0x60]
  stp x21, x22, [x15, #GUEST_GPRS + 0x70]
  str x9, [x15, #GUEST_RIP]
  ldr w16, [x15, #GUEST_FLAGS]
  mov w10, #0x14
  and w16, w16, w10
  ubfx x10, x6, #29, #1
  bfi x16, x10, #0, #1
  ubfx x10, x6, #30, #1
  bfi x16, x10, #6, #1
  ubfx x10, x6, #31, #1
  bfi x16, x10, #7, #1
  ubfx x10, x6, #28, #1
  bfi x16, x10, #11, #1
  str w16, [x15, #GUEST_FLAGS]
  stp q0, q1, [x15, #GUEST_XMM + 0x00]
  stp q2, q3, [x15, #GUEST_XMM + 0x20]
  stp q4, q5, [x15, #GUEST_XMM + 0x40]
  stp q6, q7, [x15, #GUEST_XMM + 0x60]
  stp q8, q9, [x15, #GUEST_XMM + 0x80]
  stp q10, q11, [x15, #GUEST_XMM + 0xa0]
  stp q12, q13, [x15, #GUEST_XMM + 0xc0]
  stp q14, q15, [x15, #GUEST_XMM + 0xe0]

  mov x0, x9
  mov x1, sp
  mov x2, x17
  bl cross86_arm64ec_dispatch_begin
  b cross86_dispatch_result

.global BeginSimulation
BeginSimulation:
  ldr x17, [x18, #0x1788]
  mov w16, #1
  strb w16, [x17]
  ldr x16, [x17, #0x8]
  mov sp, x16
  sub sp, sp, #DISPATCH_FRAME_SIZE
  sub sp, sp, #ENTRY_FRAME_SIZE
  ldr x0, [x17, #0x18]
  mov x1, sp
  mov x2, x17
  bl cross86_arm64ec_dispatch_context_begin
  b cross86_dispatch_result

ec_entry cross86_arm64ec_resume
  b BeginSimulation

cross86_dispatch_result:
  cmp x1, #2
  b.ne cross86_dispatch_finished
  mov x19, sp
  ldr x20, [x18, #0x1788]
  mov x1, x0
  ldr x2, [x20, #0x30]
  mov x0, x1
  mov x1, x2
  native_call cross86_run_host_block
  mov x1, x19
  mov x2, x20
  bl cross86_arm64ec_dispatch_complete
  b cross86_dispatch_result

cross86_dispatch_finished:
  mov x9, x0
  mov x6, x1
  b cross86_restore_frame

.global cross86_arm64ec_native_exit
cross86_arm64ec_native_exit:
  ldr x17, [x18, #0x1788]
  ldr x16, [sp, #240]
  cbnz x16, 1f
  mov x16, sp
  orr x16, x16, #1
  str x16, [x28, #NATIVE_RETURN_COOKIE]
  b 2f
1:
  mov x16, sp
  str x16, [x28, #NATIVE_RETURN_COOKIE]
2:
  strh wzr, [x17]
  ldr x17, [x17, #0x20]
  ldr w17, [x17]
  mov x16, x23
  mov x9, x13
  // A suspension resumes at cross86_no_suspend, which takes a nonzero x6 as
  // a native dispatch target. This exit enters ARM64EC code, so x6 must not
  // carry what the translated code left in it (the guest flags).
  mov x6, xzr
  cbnz w17, ExitFunctionSuspendPoint
  mov sp, x16
  b cross86_exit_to_ec

cross86_restore_context:
  ldr x17, [x18, #0x1788]
  ldr x15, [x17, #0x30]
  ldr x16, [x15, #GUEST_GPRS + 0x20]
  ldp x8, x0, [x15, #GUEST_GPRS + 0x00]
  ldp x1, x27, [x15, #GUEST_GPRS + 0x10]
  ldr x29, [x15, #GUEST_GPRS + 0x28]
  ldp x25, x26, [x15, #GUEST_GPRS + 0x30]
  ldp x2, x3, [x15, #GUEST_GPRS + 0x40]
  ldp x4, x5, [x15, #GUEST_GPRS + 0x50]
  ldp x19, x20, [x15, #GUEST_GPRS + 0x60]
  ldp x21, x22, [x15, #GUEST_GPRS + 0x70]
  ldr w17, [x15, #GUEST_FLAGS]
  ldp q0, q1, [x15, #GUEST_XMM + 0x00]
  ldp q2, q3, [x15, #GUEST_XMM + 0x20]
  ldp q4, q5, [x15, #GUEST_XMM + 0x40]
  ldp q6, q7, [x15, #GUEST_XMM + 0x60]
  ldp q8, q9, [x15, #GUEST_XMM + 0x80]
  ldp q10, q11, [x15, #GUEST_XMM + 0xa0]
  ldp q12, q13, [x15, #GUEST_XMM + 0xc0]
  ldp q14, q15, [x15, #GUEST_XMM + 0xe0]
  ubfx x12, x17, #7, #1
  lsl x12, x12, #31
  ubfx x15, x17, #6, #1
  bfi x12, x15, #30, #1
  ubfx x15, x17, #0, #1
  bfi x12, x15, #29, #1
  ubfx x15, x17, #11, #1
  bfi x12, x15, #28, #1
  msr nzcv, x12
  b cross86_finish_restore

cross86_restore_frame:
  mov x15, sp
  ldr x16, [x15, #0x20]
  ldp x8, x0, [x15, #0x00]
  ldp x1, x27, [x15, #0x10]
  ldr x29, [x15, #0x28]
  ldp x25, x26, [x15, #0x30]
  ldp x2, x3, [x15, #0x40]
  ldp x4, x5, [x15, #0x50]
  ldp x19, x20, [x15, #0x60]
  ldp x21, x22, [x15, #0x70]
  ldr x17, [x15, #0x80]
  msr nzcv, x17
  ldp q0, q1, [x15, #0x90]
  ldp q2, q3, [x15, #0xb0]
  ldp q4, q5, [x15, #0xd0]
  ldp q6, q7, [x15, #0xf0]
  ldp q8, q9, [x15, #0x110]
  ldp q10, q11, [x15, #0x130]
  ldp q12, q13, [x15, #0x150]
  ldp q14, q15, [x15, #0x170]

cross86_finish_restore:
  ldr x17, [x18, #0x1788]
  strb wzr, [x17]
  ldr x17, [x17, #0x20]
  ldr w17, [x17]
  cbz w17, cross86_no_suspend
.global ExitFunctionSuspendPoint
ExitFunctionSuspendPoint:
  brk #0xcafe
cross86_no_suspend:
  mov sp, x16
  cbnz x6, cross86_native_target

cross86_exit_to_ec:
  mov x17, x9
  mov w16, #0x200
  movk w16, #0xd63f, lsl #16
  ldursw x10, [x17, #-4]
  cmp w10, w16
  b.eq cross86_native_return
  and x10, x10, #-4
  add x17, x17, x10
  mov x4, sp
  tbz x4, #3, cross86_misaligned_return
  ldr lr, [x4], #8
  mov sp, x4

cross86_native_return:
  br x17

cross86_misaligned_return:
  // The return address stays on the stack to keep SP aligned; the entry thunk
  // still reads x64 stack arguments from x4, just past it.
  add x4, x4, #8
  adrp lr, X64ReturnInstr
  add lr, lr, :lo12:X64ReturnInstr
  ldar lr, [lr]
  br x17

cross86_native_target:
  br x9

// Wine's NtFlushInstructionCache path may wait for a system APC. Keep JIT
// publication independent of Wine locks by synchronizing the local caches
// directly, matching compiler-rt's AArch64 __clear_cache implementation.
native_func cross86_sync_instruction_visibility
  cbz x1, 3f
  add x1, x0, x1
  mrs x2, ctr_el0
  tbnz x2, #28, 4f

  ubfx x3, x2, #16, #4
  mov x4, #4
  lsl x3, x4, x3
  sub x4, x3, #1
  bic x5, x0, x4
1:
  dc cvau, x5
  add x5, x5, x3
  cmp x5, x1
  b.lo 1b
4:
  dsb ish
  tbnz x2, #29, 5f

  and x2, x2, #0xf
  mov x3, #4
  lsl x3, x3, x2
  sub x4, x3, #1
  bic x5, x0, x4
2:
  ic ivau, x5
  add x5, x5, x3
  cmp x5, x1
  b.lo 2b
  dsb ish
5:
  isb
3:
  ret

.global DllMainCRTStartup
DllMainCRTStartup:
  mov w0, #1
  ret

native_func __CxxFrameHandler3
  mov w0, wzr
  ret

native_func memcpy
  mov x3, x0
  cmp x2, #64
  b.lo 2f
1:
  ldp q0, q1, [x1], #32
  ldp q2, q3, [x1], #32
  stp q0, q1, [x3], #32
  stp q2, q3, [x3], #32
  sub x2, x2, #64
  cmp x2, #64
  b.hs 1b
2:
  cmp x2, #16
  b.lo 3f
6:
  ldr q0, [x1], #16
  str q0, [x3], #16
  sub x2, x2, #16
  cmp x2, #16
  b.hs 6b
3:
  tbz x2, #3, 7f
  ldr x4, [x1], #8
  str x4, [x3], #8
  sub x2, x2, #8
7:
  tbz x2, #2, 8f
  ldr w4, [x1], #4
  str w4, [x3], #4
  sub x2, x2, #4
8:
  cbz x2, 4f
5:
  ldrb w4, [x1], #1
  strb w4, [x3], #1
  subs x2, x2, #1
  b.ne 5b
4:
  ret

native_func memmove
  cmp x0, x1
  b.ls 5f
  add x3, x1, x2
  cmp x0, x3
  b.hs 5f
  add x3, x0, x2
  add x1, x1, x2
  cmp x2, #16
  b.lo 2f
1:
  sub x1, x1, #16
  sub x3, x3, #16
  ldr q0, [x1]
  str q0, [x3]
  sub x2, x2, #16
  cmp x2, #16
  b.hs 1b
2:
  cbz x2, 4f
3:
  ldrb w4, [x1, #-1]!
  strb w4, [x3, #-1]!
  subs x2, x2, #1
  b.ne 3b
4:
  ret
5:
  native_branch memcpy

native_func memset
  mov x3, x0
  cmp x2, #16
  b.lo 3f
  dup v0.16b, w1
  cmp x2, #64
  b.lo 2f
1:
  stp q0, q0, [x3], #32
  stp q0, q0, [x3], #32
  sub x2, x2, #64
  cmp x2, #64
  b.hs 1b
2:
  cmp x2, #16
  b.lo 3f
6:
  str q0, [x3], #16
  sub x2, x2, #16
  cmp x2, #16
  b.hs 6b
3:
  cbz x2, 4f
  and w4, w1, #0xff
  orr w4, w4, w4, lsl #8
  orr w4, w4, w4, lsl #16
  orr x4, x4, x4, lsl #32
  tbz x2, #3, 7f
  str x4, [x3], #8
  sub x2, x2, #8
7:
  tbz x2, #2, 8f
  str w4, [x3], #4
  sub x2, x2, #4
8:
  cbz x2, 4f
5:
  strb w1, [x3], #1
  subs x2, x2, #1
  b.ne 5b
4:
  ret

native_func memcmp
  cbz x2, 3f
1:
  ldrb w3, [x0], #1
  ldrb w4, [x1], #1
  cmp w3, w4
  b.ne 2f
  subs x2, x2, #1
  b.ne 1b
3:
  mov w0, wzr
  ret
2:
  sub w0, w3, w4
  ret

native_func strlen
  mov x1, x0
1:
  ldrb w2, [x1], #1
  cbnz w2, 1b
  sub x0, x1, x0
  sub x0, x0, #1
  ret

native_func strncmp
  cbz x2, 3f
1:
  ldrb w3, [x0], #1
  ldrb w4, [x1], #1
  cmp w3, w4
  b.ne 2f
  cbz w3, 3f
  subs x2, x2, #1
  b.ne 1b
3:
  mov w0, wzr
  ret
2:
  sub w0, w3, w4
  ret

.macro direct_syscall name, wine_id, windows_id
native_func \name
  adrp x16, WineSyscallDispatcher
  add x16, x16, :lo12:WineSyscallDispatcher
  ldar x16, [x16]
  cbz x16, 1f
  mov x9, x30
  adrp x8, \wine_id
  ldr x8, [x8, :lo12:\wine_id]
  blr x16
  ret
1:
  svc #\windows_id
  ret
.endm

direct_syscall NtContinueNative, WineNtContinueSyscallId, 0x43
direct_syscall NtAllocateVirtualMemoryNative, WineNtAllocateVirtualMemorySyscallId, 0x18
direct_syscall NtProtectVirtualMemoryNative, WineNtProtectVirtualMemorySyscallId, 0x50

.macro wine_syscall name, wine_id
native_func \name
  adrp x16, WineSyscallDispatcher
  add x16, x16, :lo12:WineSyscallDispatcher
  ldar x16, [x16]
  mov x9, x30
  adrp x8, \wine_id
  ldr x8, [x8, :lo12:\wine_id]
  blr x16
  ret
.endm

wine_syscall NtAllocateVirtualMemoryExWine, WineNtAllocateVirtualMemoryExSyscallId
wine_syscall NtFreeVirtualMemoryWine, WineNtFreeVirtualMemorySyscallId

// Tail-call Wine's unix-call dispatcher with the arguments unchanged. An
// indirect call from ARM64EC code would enter cross86's own call checker.
native_func cross86_wine_unix_call
  adrp x16, WineUnixCallDispatcher
  add x16, x16, :lo12:WineUnixCallDispatcher
  ldar x16, [x16]
  br x16

.global CheckCall
CheckCall:
  adrp x17, NtDllRedirectionLUTSize
  add x17, x17, :lo12:NtDllRedirectionLUTSize
  ldar w17, [x17]
  cbz w17, cross86_check_call_end
  adrp x9, NtDllBase
  ldr x9, [x9, :lo12:NtDllBase]
  subs x16, x11, x9
  b.lo cross86_check_call_end
  cmp x16, x17
  b.hs cross86_check_call_end
  adrp x17, NtDllRedirectionLUT
  ldr x17, [x17, :lo12:NtDllRedirectionLUT]
  ldr w16, [x17, x16, lsl #2]
  cbz w16, cross86_check_call_end
  add x11, x16, x9
cross86_check_call_end:
  ret

// M3.2 / Phase 3.4 JIT -> AOT bridge thunk.
// ARM64EC-strict: uses ZERO disallowed registers (no x13, x14, x23, x24, x28).
// Signature: void __cross86_jit_to_aot_thunk(
//     uint64_t aot_fn /*x0*/, void* state /*x1*/, uint64_t* thunk_sp_out /*x2*/)
.p2align 4
native_func __cross86_jit_to_aot_thunk
  stp x19, x20, [sp, #-208]!
  stp x21, x22, [sp, #16]
  stp x25, x26, [sp, #32]
  stp x27, x29, [sp, #48]
  str x30,      [sp, #64]
  stp q8,  q9,  [sp, #80]
  stp q10, q11, [sp, #112]
  stp q12, q13, [sp, #144]
  stp q14, q15, [sp, #176]
  mov x17, sp
  str x17, [x2]
  mov x16, x0
  mov x0,  x1
  blr x16
.global __cross86_jit_to_aot_thunk_epilogue
__cross86_jit_to_aot_thunk_epilogue:
  ldp q14, q15, [sp, #176]
  ldp q12, q13, [sp, #144]
  ldp q10, q11, [sp, #112]
  ldp q8,  q9,  [sp, #80]
  ldr x30,      [sp, #64]
  ldp x27, x29, [sp, #48]
  ldp x25, x26, [sp, #32]
  ldp x21, x22, [sp, #16]
  ldp x19, x20, [sp], #208
  ret

// Phase 3.3 / 3.4 Shared Signature-Shape JIT -> AOT bridge thunk.
// ARM64EC-strict: uses ZERO disallowed registers (no x13, x14, x23, x24, x28).
// Signature: void __cross86_jit_to_aot_shape_thunk(
//     uint64_t shape_trampoline /*x0*/, void* state /*x1*/,
//     uint64_t body_fn /*x2*/, uint64_t* thunk_sp_out /*x3*/)
.p2align 4
native_func __cross86_jit_to_aot_shape_thunk
  stp x19, x20, [sp, #-208]!
  stp x21, x22, [sp, #16]
  stp x25, x26, [sp, #32]
  stp x27, x29, [sp, #48]
  str x30,      [sp, #64]
  stp q8,  q9,  [sp, #80]
  stp q10, q11, [sp, #112]
  stp q12, q13, [sp, #144]
  stp q14, q15, [sp, #176]
  mov x17, sp
  str x17, [x3]
  mov x16, x0
  mov x0,  x1
  mov x1,  x2
  blr x16
  b __cross86_jit_to_aot_thunk_epilogue

// Phase 3.4 Cold Deoptimization Trampoline.
// Entered via tail-call `br x16` from `.aot.dll`'s `__c86_deopt_exit(x0 = target_rip)`.
// Preserves `x30` (return PC in faulting AOT frame), original `sp`, and all ARM64EC-safe
// GPRs (`x0..x12, x15..x22, x25..x27, x29, x30`) and `q0..q15` into `DeoptHostRegs` on stack,
// invokes `#cross86_deopt_unwind_and_reconstruct(target_rip, &regs) -> thunk_sp`,
// restores `sp = thunk_sp`, and branches directly to `__cross86_jit_to_aot_thunk_epilogue`.
.p2align 4
native_func __cross86_deopt_trampoline
  mov x16, sp
  sub sp, sp, #528
  stp x0,  x1,  [sp, #0]
  stp x2,  x3,  [sp, #16]
  stp x4,  x5,  [sp, #32]
  stp x6,  x7,  [sp, #48]
  stp x8,  x9,  [sp, #64]
  stp x10, x11, [sp, #80]
  stp x12, xzr, [sp, #96]
  stp xzr, x15, [sp, #112]
  stp x16, x17, [sp, #128]
  stp x18, x19, [sp, #144]
  stp x20, x21, [sp, #160]
  stp x22, xzr, [sp, #176]
  stp xzr, x25, [sp, #192]
  stp x26, x27, [sp, #208]
  stp xzr, x29, [sp, #224]
  stp x30, x16, [sp, #240]
  stp q0,  q1,  [sp, #256]
  stp q2,  q3,  [sp, #288]
  stp q4,  q5,  [sp, #320]
  stp q6,  q7,  [sp, #352]
  stp q8,  q9,  [sp, #384]
  stp q10, q11, [sp, #416]
  stp q12, q13, [sp, #448]
  stp q14, q15, [sp, #480]
  mov x1, sp
  bl "#cross86_deopt_unwind_and_reconstruct"
  mov sp, x0
  b __cross86_jit_to_aot_thunk_epilogue

// Phase 3.6 External Call / JIT Bridge Trampoline.
// Entered via tail-call `br x16` from `.aot.dll`'s `@__c86_ext_call(x0 = target_rip, x1 = st)`.
// Preserves all ARM64EC-safe callee-saved GPRs and q8..q15 across `#cross86_aot_ext_call_bridge`.
// Returns 0 in x0 for normal completion (resuming caller), or nonzero `thunk_sp` to unwind
// back to `__cross86_jit_to_aot_thunk_epilogue` on bailout/exception.
.p2align 4
native_func __cross86_aot_to_jit_bridge
  stp x19, x20, [sp, #-208]!
  stp x21, x22, [sp, #16]
  stp x25, x26, [sp, #32]
  stp x27, x29, [sp, #48]
  str x30,      [sp, #64]
  stp q8,  q9,  [sp, #80]
  stp q10, q11, [sp, #112]
  stp q12, q13, [sp, #144]
  stp q14, q15, [sp, #176]
  bl "#cross86_aot_ext_call_bridge"
  cbz x0, 1f
  mov sp, x0
  b __cross86_jit_to_aot_thunk_epilogue
1:
  ldp q14, q15, [sp, #176]
  ldp q12, q13, [sp, #144]
  ldp q10, q11, [sp, #112]
  ldp q8,  q9,  [sp, #80]
  ldr x30,      [sp, #64]
  ldp x27, x29, [sp, #48]
  ldp x25, x26, [sp, #32]
  ldp x21, x22, [sp, #16]
  ldp x19, x20, [sp], #208
  ret

native_func __cross86_aot_to_jit_resume_bridge
  stp x19, x20, [sp, #-208]!
  stp x21, x22, [sp, #16]
  stp x25, x26, [sp, #32]
  stp x27, x29, [sp, #48]
  str x30,      [sp, #64]
  stp q8,  q9,  [sp, #80]
  stp q10, q11, [sp, #112]
  stp q12, q13, [sp, #144]
  stp q14, q15, [sp, #176]
  bl "#cross86_aot_ext_call_resume_bridge"
  cbz x0, 1f
  mov sp, x0
  b __cross86_jit_to_aot_thunk_epilogue
1:
  ldp q14, q15, [sp, #176]
  ldp q12, q13, [sp, #144]
  ldp q10, q11, [sp, #112]
  ldp q8,  q9,  [sp, #80]
  ldr x30,      [sp, #64]
  ldp x27, x29, [sp, #48]
  ldp x25, x26, [sp, #32]
  ldp x21, x22, [sp, #16]
  ldp x19, x20, [sp], #208
  ret

// Phase 3.6 Direct ARM64EC Win32 DLL Invocation Bridge via `$ientry_thunk`.
// ARM64EC-strict: uses ZERO forbidden registers (no x13, x14, x23, x24, x28, q16..q31).
// Signature: void __cross86_aot_call_arm64ec(uint64_t ec_target /*x0*/, MiniGuestState* st /*x1*/)
// Re-entrancy safe: saves/lowers CpuArea.emulator_stack_base below this frame before setting
// in_simulation = 0 and switching sp to the 16-byte aligned guest stack for `blr x16`.
// Note: `blr x16` (0xd63f0200) MUST immediately precede `.Laot_ec_ret:` so `RetToEntryThunk` ->
// `cross86_exit_to_ec` branches straight back here with x8=RAX and q0=XMM0 intact.
.p2align 4
native_func __cross86_aot_call_arm64ec
  sub sp, sp, #240
  stp x19, x20, [sp, #0]
  stp x21, x22, [sp, #16]
  stp x25, x26, [sp, #32]
  stp x27, x29, [sp, #48]
  stp x30, x1,  [sp, #64]
  stp q8,  q9,  [sp, #96]
  stp q10, q11, [sp, #128]
  stp q12, q13, [sp, #160]
  stp q14, q15, [sp, #192]
  ldr x15, [x18, #0x1788]
  ldr x16, [x15, #0x08]
  ldr x17, [x1,  #0x20]
  stp x16, x17, [sp, #80]
  mov x16, sp
  str x16, [x15, #0x08]
  ldrb w16, [x15, #0x01]
  strb w16, [sp, #224]
  strh wzr, [x15, #0x00]
  mov x9, x0
  ldursw x10, [x9, #-4]
  and x10, x10, #-4
  add x11, x9, x10
  add x4, x17, #8
  and x12, x4, #-16
  mov sp, x12
  add x12, x1, #0xc0
  ldp q0,  q1,  [x12, #0x00]
  ldp q2,  q3,  [x12, #0x20]
  ldp q4,  q5,  [x12, #0x40]
  ldp q6,  q7,  [x12, #0x60]
  ldp q8,  q9,  [x12, #0x80]
  ldp q10, q11, [x12, #0xa0]
  ldp q12, q13, [x12, #0xc0]
  ldp q14, q15, [x12, #0xe0]
  ldr x8,       [x1, #0x00]
  ldr x27,      [x1, #0x18]
  ldr x29,      [x1, #0x28]
  ldp x25, x26, [x1, #0x30]
  ldp x2,  x3,  [x1, #0x40]
  ldp x19, x20, [x1, #0x60]
  ldp x21, x22, [x1, #0x70]
  mov x16, x11
  ldp x0,  x1,  [x1, #0x08]
  blr x16
.Laot_ec_ret:
  ldr x15, [x18, #0x1788]
  ldr x16, [x15, #0x08]
  mov sp, x16
  ldrb w16, [sp, #224]
  strb w16, [x15, #0x01]
  mov w16, #1
  strb w16, [x15, #0x00]
  ldr x12, [sp, #72]
  ldp x16, x17, [sp, #80]
  str x16, [x15, #0x08]
  str x8,  [x12, #0x00]
  str x27, [x12, #0x18]
  add x17, x17, #8
  str x17, [x12, #0x20]
  str x29, [x12, #0x28]
  stp x25, x26, [x12, #0x30]
  stp x19, x20, [x12, #0x60]
  stp x21, x22, [x12, #0x70]
  add x11, x12, #0xc0
  stp q0,  q1,  [x11, #0x00]
  stp q2,  q3,  [x11, #0x20]
  stp q4,  q5,  [x11, #0x40]
  stp q6,  q7,  [x11, #0x60]
  stp q8,  q9,  [x11, #0x80]
  stp q10, q11, [x11, #0xa0]
  stp q12, q13, [x11, #0xc0]
  stp q14, q15, [x11, #0xe0]
  ldp q14, q15, [sp, #192]
  ldp q12, q13, [sp, #160]
  ldp q10, q11, [sp, #128]
  ldp q8,  q9,  [sp, #96]
  ldp x27, x29, [sp, #48]
  ldr x30,      [sp, #64]
  ldp x25, x26, [sp, #32]
  ldp x21, x22, [sp, #16]
  ldp x19, x20, [sp, #0]
  add sp, sp, #240
  ret
