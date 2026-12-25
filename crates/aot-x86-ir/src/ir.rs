//! Core x86-SSA IR data structures (Pillar 4.4.3).

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlagTokenId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FuncId(pub u32);

/// Architectural x86-64 64-bit GPRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    pub const ALL: [Gpr; 16] = [
        Gpr::Rax,
        Gpr::Rcx,
        Gpr::Rdx,
        Gpr::Rbx,
        Gpr::Rsp,
        Gpr::Rbp,
        Gpr::Rsi,
        Gpr::Rdi,
        Gpr::R8,
        Gpr::R9,
        Gpr::R10,
        Gpr::R11,
        Gpr::R12,
        Gpr::R13,
        Gpr::R14,
        Gpr::R15,
    ];
}

/// Architectural x86-64 128-bit XMM vector registers (`xmm0..xmm15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Xmm(pub u8);

impl Xmm {
    pub const ALL: [Xmm; 16] = [
        Xmm(0), Xmm(1), Xmm(2), Xmm(3),
        Xmm(4), Xmm(5), Xmm(6), Xmm(7),
        Xmm(8), Xmm(9), Xmm(10), Xmm(11),
        Xmm(12), Xmm(13), Xmm(14), Xmm(15),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    W8,
    W16,
    W32,
    W64,
    W128,
}

impl Width {
    pub const fn bits(self) -> u8 {
        match self {
            Width::W8 => 8,
            Width::W16 => 16,
            Width::W32 => 32,
            Width::W64 => 64,
            Width::W128 => 128,
        }
    }

    pub const fn mask(self) -> u64 {
        match self {
            Width::W8 => 0xff,
            Width::W16 => 0xffff,
            Width::W32 => 0xffff_ffff,
            Width::W64 | Width::W128 => u64::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemType {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    V128,
}

impl MemType {
    pub const fn width(self) -> Option<Width> {
        match self {
            MemType::I8 => Some(Width::W8),
            MemType::I16 => Some(Width::W16),
            MemType::I32 => Some(Width::W32),
            MemType::I64 => Some(Width::W64),
            MemType::F32 | MemType::F64 | MemType::V128 => None,
        }
    }

    pub const fn byte_size(self) -> u8 {
        match self {
            MemType::I8 => 1,
            MemType::I16 => 2,
            MemType::I32 | MemType::F32 => 4,
            MemType::I64 | MemType::F64 => 8,
            MemType::V128 => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AluKind {
    Add,
    Sub,
    Adc,
    Sbb,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
    Neg,
    Not,
    Inc,
    Dec,
    Mul,
    Imul,
    UMulHi,
    SMulHi,
}

impl AluKind {
    pub const fn is_unary(self) -> bool {
        matches!(self, AluKind::Neg | AluKind::Not | AluKind::Inc | AluKind::Dec)
    }

    pub const fn is_shift_or_rotate(self) -> bool {
        matches!(
            self,
            AluKind::Shl | AluKind::Shr | AluKind::Sar | AluKind::Rol | AluKind::Ror
        )
    }
}

/// x86-64 condition codes (`Jcc`, `CMOVcc`, `SETcc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitOpKind {
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
    Popcnt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FenceKind {
    Mfence,
    Lfence,
    Sfence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpWidth {
    F32,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Rcp,
    Rsqrt,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecIntBinOp {
    Add,
    Sub,
    CmpGt,
    CmpEq,
    MulUdq,
    SubUsat,
    /// SSE2 `PAVGB`/`PAVGW`: unsigned rounding halving add `(a + b + 1) >> 1`.
    AvgU,
    /// SSE2 `PSADBW`: sum of absolute unsigned byte differences per 8-byte half into two i64 lanes.
    SadU8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecShiftOp {
    Shl,
    Lshr,
    Ashr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum X87UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Rint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecBitOp {
    Xor,
    And,
    Or,
    /// `(~lhs) & rhs` (`PANDN`, `ANDNPS`, `ANDNPD`).
    AndNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondCode {
    O,
    No,
    B,
    Ae,
    E,
    Ne,
    Be,
    A,
    S,
    Ns,
    P,
    Np,
    L,
    Ge,
    Le,
    G,
}

/// Individual architectural EFLAGS bits (materialized only when explicitly read).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlagBit {
    Cf,
    Pf,
    Af,
    Zf,
    Sf,
    Of,
}

/// First-class CISC memory addressing `[base + index * scale + disp]` (plus optional `gs:` segment).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AddrExpr {
    pub base: Option<ValueId>,
    pub index: Option<(ValueId, u8)>,
    pub disp: i64,
    pub seg_gs: bool,
    pub rip_rel: bool,
}

impl AddrExpr {
    pub fn base_disp(base: ValueId, disp: i64) -> Self {
        Self {
            base: Some(base),
            index: None,
            disp,
            seg_gs: false,
            rip_rel: false,
        }
    }

    pub fn abs(addr: i64) -> Self {
        Self {
            base: None,
            index: None,
            disp: addr,
            seg_gs: false,
            rip_rel: false,
        }
    }

    pub fn used_values(&self) -> impl Iterator<Item = ValueId> {
        self.base
            .into_iter()
            .chain(self.index.map(|(v, _)| v))
    }

    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        if let Some(b) = &mut self.base {
            f(b);
        }
        if let Some((i, _)) = &mut self.index {
            f(i);
        }
    }
}

/// Memory provenance tag carried through x86-SSA for sound 5-layer TSO relaxation & LLVM AA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemProvenance {
    /// Proven local guest stack frame (`[rsp + off]`); `escapes == false` permits `Relaxed`.
    GuestStackFrame { offset: Option<i32>, escapes: bool },
    /// Proven fresh heap allocation (`malloc`/`calloc`/`HeapAlloc` etc.) before escape;
    /// `escapes == false` permits `Relaxed` for pre-publication initialization accesses (Phase 2A).
    FreshAlloc { escapes: bool },
    /// Immutable read-only PE section (`.rdata`, jump tables, constant pools).
    ImmutableRdata { section_rva: u32 },
    /// Thread-local Win64 TEB access (`gs:[off]`).
    ThreadLocalGs,
    /// Phase C2 (Tier 3A): Entry GPR parameter proven thread-private at every
    /// direct call site of an internal-only, non-address-taken function, and
    /// proven non-escaping inside the callee via `no_escape_gprs`.
    ThreadPrivateParam,
    /// General heap or global memory (requires TSO ordering unless PE volatile metadata relaxes it).
    HeapOrGlobal,
}

/// Memory ordering lowered to LLVM atomic/non-atomic loads & stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemOrder {
    Relaxed,
    TsoAcquire,
    TsoRelease,
    SeqCst,
}

/// Live architectural guest state at a cold deopt / external call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeoptState {
    pub guest_rip: u64,
    pub live_gprs: Vec<(Gpr, ValueId)>,
    pub live_flags: Option<FlagTokenId>,
}

impl DeoptState {
    pub fn empty(guest_rip: u64) -> Self {
        Self {
            guest_rip,
            live_gprs: Vec::new(),
            live_flags: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhiNode {
    pub dst: ValueId,
    pub width: Width,
    pub incoming: Vec<(BlockId, ValueId)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlagPhiNode {
    pub dst: FlagTokenId,
    pub incoming: Vec<(BlockId, FlagTokenId)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum X86Op {
    Const(Width, u64),
    EntryGpr(Gpr),
    EntryFlags,
    Copy(Width, ValueId),
    Zext(Width, ValueId),
    Sext(Width, ValueId),
    Trunc(Width, ValueId),
    /// Partial 8-bit (`al`/`ah`) or 16-bit (`ax`) register write preserving upper bits of `dst_full`.
    InsertSubReg {
        dst_full: ValueId,
        src: ValueId,
        width: Width,
        high8: bool,
    },
    /// Pure SSA ALU op with optional lazy flag production (`flag_needed` cleared by `dead_flags`).
    Alu {
        kind: AluKind,
        width: Width,
        lhs: ValueId,
        rhs: Option<ValueId>,
        carry_in: Option<FlagTokenId>,
        flag_needed: bool,
    },
    /// x86 shift/rotate with explicit `prev_flags` to model shift-by-0 flag preservation soundly.
    Shift {
        kind: AluKind,
        width: Width,
        val: ValueId,
        count: ValueId,
        prev_flags: Option<FlagTokenId>,
        flag_needed: bool,
    },
    /// Symbolic comparison producing a `FlagTokenId` (zero bit-packing!).
    Cmp {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Symbolic bitwise test (`lhs & rhs`) producing a `FlagTokenId`.
    Test {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Evaluates a condition code directly from a `FlagTokenId` -> `W8` boolean (`0` or `1`).
    EvalCond {
        cc: CondCode,
        flags: FlagTokenId,
    },
    /// Materializes a single EFLAGS bit (`W8`) only if actually read.
    EvalFlag {
        bit: FlagBit,
        flags: FlagTokenId,
    },
    /// Conditional select (`CMOVcc`).
    Select {
        width: Width,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    },
    /// Address computation without memory access (`LEA`).
    Lea(AddrExpr),
    /// First-class CISC memory load with provenance & ordering.
    Load {
        ty: MemType,
        addr: AddrExpr,
        prov: MemProvenance,
        order: MemOrder,
    },
    /// First-class CISC memory store with provenance & ordering.
    Store {
        ty: MemType,
        addr: AddrExpr,
        val: ValueId,
        prov: MemProvenance,
        order: MemOrder,
    },
    /// Bit manipulation (`BSF`/`BSR`/`TZCNT`/`LZCNT`/`POPCNT`).
    BitOp {
        kind: BitOpKind,
        width: Width,
        src: ValueId,
    },
    /// Signed/unsigned integer division (`DIV`/`IDIV`) quotient with cold `#DE` deopt guard.
    Div {
        signed: bool,
        width: Width,
        hi: ValueId,
        lo: ValueId,
        divisor: ValueId,
        deopt: DeoptState,
    },
    /// Signed/unsigned integer division (`DIV`/`IDIV`) remainder paired with `Div`.
    Rem {
        signed: bool,
        width: Width,
        hi: ValueId,
        lo: ValueId,
        divisor: ValueId,
    },
    /// Memory fence (`MFENCE`/`LFENCE`/`SFENCE`).
    Fence(FenceKind),
    /// `LOCK CMPXCHG` atomic compare-and-swap (returns old value; sets ZF via flag_def).
    AtomicCmpxchg {
        width: Width,
        addr: AddrExpr,
        expected: ValueId,
        desired: ValueId,
    },
    /// `LOCK XADD` atomic fetch-add (returns old value).
    AtomicXadd {
        width: Width,
        addr: AddrExpr,
        delta: ValueId,
    },
    /// `XCHG [mem], reg` atomic exchange (implicit `LOCK`, returns old value, no flags).
    AtomicXchg {
        width: Width,
        addr: AddrExpr,
        val: ValueId,
    },
    /// BMI2 `BZHI` zero high bits starting at bit position `index & 0xff`.
    Bzhi {
        width: Width,
        src: ValueId,
        index: ValueId,
        flag_needed: bool,
    },
    /// Architectural XMM entry value (`W128`).
    EntryXmm(Xmm),
    /// Canonical zero vector (`xorps xmm, xmm` / `xorpd` / `pxor`).
    ZeroXmm,
    /// SSE2 scalar FP op on lane 0, preserving upper lanes of `dst_vec`.
    ScalarFp {
        op: FpBinOp,
        fp_w: FpWidth,
        dst_vec: ValueId,
        src_vec: ValueId,
    },
    /// SSE2 packed FP op on `<4 x float>` or `<2 x double>`.
    PackedFp {
        op: FpBinOp,
        fp_w: FpWidth,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE/SSE2 scalar FP predicate compare (`CMPSS`/`CMPSD`) writing all-1s/0s mask to lane 0, preserving upper lanes.
    ScalarFpCmpMask {
        pred: u8,
        fp_w: FpWidth,
        dst_vec: ValueId,
        src_vec: ValueId,
    },
    /// SSE/SSE2 packed FP predicate compare (`CMPPS`/`CMPPD`) writing all-1s/0s mask per lane.
    PackedFpCmpMask {
        pred: u8,
        fp_w: FpWidth,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 128-bit bitwise op (`XORPS`/`ANDPS`/`ORPS`/`PXOR`/`PAND`/`POR`).
    VecBitwise {
        op: VecBitOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 scalar FP unordered compare (`UCOMISS`/`UCOMISD`) producing `FlagTokenId`.
    FpCmp {
        fp_w: FpWidth,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 scalar FP load (`MOVSS`/`MOVSD xmm, [mem]`) zero-extending upper lanes to 128-bit.
    LoadScalarFp {
        fp_w: FpWidth,
        addr: AddrExpr,
        prov: MemProvenance,
        order: MemOrder,
    },
    /// SSE2 scalar FP store (`MOVSS`/`MOVSD [mem], xmm`) writing lane 0.
    StoreScalarFp {
        fp_w: FpWidth,
        addr: AddrExpr,
        val: ValueId,
        prov: MemProvenance,
        order: MemOrder,
    },
    /// SSE2 scalar reg-to-reg move (`MOVSS`/`MOVSD xmm1, xmm2`) preserving upper lanes of `dst_vec`.
    MergeScalarFp {
        fp_w: FpWidth,
        dst_vec: ValueId,
        src_vec: ValueId,
    },
    /// SSE2 lane shuffle/unpack (`SHUFPS`/`SHUFPD`/`UNPCKLPS`/`UNPCKHPS`/`UNPCKLPD`/`UNPCKHPD`/`MOVLHPS`/`MOVHLPS`).
    VecShuffle {
        fp_w: FpWidth,
        lhs: ValueId,
        rhs: ValueId,
        mask: [u32; 4],
        lanes: u8,
    },
    /// SSE2 `CVTPS2PD`: convert 2 low f32 lanes to 2 f64 lanes.
    CvtPs2Pd {
        src: ValueId,
    },
    /// Extract sign-bit mask from XMM lanes (`Pmovmskb`=8, `Movmskps`=32, `Movmskpd`=64).
    VecMoveMask {
        elem_bits: u8,
        src: ValueId,
    },
    /// Byte-swap 32-bit or 64-bit GPR (`Bswap`).
    Bswap {
        width: Width,
        src: ValueId,
    },
    /// SSE2 `CVTTSD2SI`: convert low f64 lane (truncating toward zero) to signed i32/i64.
    CvtTsd2Si {
        width: Width,
        src: ValueId,
    },
    /// SSE `CVTTSS2SI`: convert low f32 lane (truncating toward zero) to signed i32/i64.
    CvtTss2Si {
        width: Width,
        src: ValueId,
    },
    /// SSE2 `CVTDQ2PS`: convert 4 signed i32 lanes to 4 f32 lanes.
    CvtDq2Ps {
        src: ValueId,
    },
    /// SSE2 `CVTPD2PS`: convert 2 f64 lanes to 2 low f32 lanes (upper 2 f32 lanes zeroed).
    CvtPd2Ps {
        src: ValueId,
    },
    /// SSE2 `CVTDQ2PD`: convert 2 low signed i32 lanes to 2 f64 lanes.
    CvtDq2Pd {
        src: ValueId,
    },
    /// SSE2 `CVTTPS2DQ`: convert 4 f32 lanes (truncating toward zero) to 4 signed i32 lanes.
    CvtTps2Dq {
        src: ValueId,
    },
    /// SSE2 packed integer add/sub (`PADDB/W/D/Q`, `PSUBB/W/D/Q`).
    VecIntBin {
        op: VecIntBinOp,
        elem_bits: u8,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 packed integer immediate shift (`PSLL/PSRL/PSRA` W/D/Q with imm8 count).
    VecIntShiftImm {
        op: VecShiftOp,
        elem_bits: u8,
        src: ValueId,
        count: u8,
    },
    /// SSE2 packed integer variable-count shift (`PSLL/PSRL/PSRA` W/D/Q with XMM/m128 low-64 count).
    VecIntShiftVar {
        op: VecShiftOp,
        elem_bits: u8,
        src: ValueId,
        count_vec: ValueId,
    },
    /// SSE2 `PINSRW`: insert low 16 bits of `val` into lane `lane` (0..8) of `src`.
    VecInsertWord {
        src: ValueId,
        val: ValueId,
        lane: u8,
    },
    /// SSE2 `PACKUSWB`: pack 8 signed i16 lanes from `lhs` and 8 from `rhs` into 16 unsigned-saturated u8 lanes.
    VecPackUsWb {
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 `PSLLDQ` / `PSRLDQ`: shift 128-bit vector left (`left=true`) or right (`left=false`) by `bytes` bytes.
    VecByteShift {
        left: bool,
        src: ValueId,
        bytes: u8,
    },
    /// SSE2 `PUNPCKLBW/WD` (`high=false`) / `PUNPCKHBW/WD` (`high=true`): interleave `elem_bits` (8 or 16) lanes.
    VecUnpack {
        elem_bits: u8,
        high: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// SSE2 `PSHUFLW` (`high=false`) / `PSHUFHW` (`high=true`): shuffle 4 x i16 lanes in low/high 64-bit half.
    VecShuffle16 {
        high: bool,
        src: ValueId,
        imm8: u8,
    },
    /// BMI2 `RORX`: non-flag-modifying rotate right by `imm` (32-bit or 64-bit).
    Rorx {
        width: Width,
        src: ValueId,
        imm: u8,
    },
    /// SSE2 `CVTSS2SD`: widen low f32 lane of `src` to f64, merging into lane 0 of `dst_vec`.
    CvtSs2Sd {
        dst_vec: ValueId,
        src: ValueId,
    },
    /// SSE2 `CVTSD2SS`: narrow low f64 lane of `src` to f32, merging into lane 0 of `dst_vec`.
    CvtSd2Ss {
        dst_vec: ValueId,
        src: ValueId,
    },
    /// SSE/SSE2 `CVTSI2SS`/`CVTSI2SD`: convert signed i32/i64 `src` to f32/f64, merging into lane 0 of `dst_vec`.
    CvtSi2Fp {
        fp_w: FpWidth,
        int_w: Width,
        dst_vec: ValueId,
        src: ValueId,
    },
    /// SSE2 `MOVD`/`MOVQ` GPR->XMM: zero-extend i32/i64 into lane 0 of `<2 x i64>`.
    MovGprToXmm {
        width: Width,
        src: ValueId,
    },
    /// SSE2 `MOVD`/`MOVQ` XMM->GPR: extract low i32/i64 lane from `<2 x i64>`.
    MovXmmToGpr {
        width: Width,
        src: ValueId,
    },
    /// Stage C: `REP STOSB/W/D/Q` memory fill (`dst` = RDI, `val` = AL/AX/EAX/RAX, `count` = RCX).
    RepStos {
        elem_w: Width,
        dst: ValueId,
        val: ValueId,
        count: ValueId,
        df_zero: bool,
    },
    /// Stage C: `REP MOVSB/W/D/Q` memory copy (`dst` = RDI, `src` = RSI, `count` = RCX).
    RepMovs {
        elem_w: Width,
        dst: ValueId,
        src: ValueId,
        count: ValueId,
        df_zero: bool,
    },
    /// Stage C: `REPE`/`REPNE SCASB` scan (`dst` = RDI, `val` = AL, `count` = RCX) -> returns remaining RCX.
    RepScas {
        elem_w: Width,
        rep_ne: bool,
        dst: ValueId,
        val: ValueId,
        count: ValueId,
        df_zero: bool,
    },
    /// Stage B: Direct intra-module SSA call (`CALL rel32`, clobbers volatile EFLAGS).
    /// Produces a call-token `ValueId` consumed by `CallResultGpr`/`CallResultXmm`.
    CallDirect {
        target_va: u64,
        next_rip: u64,
        in_gprs: Vec<(Gpr, ValueId)>,
        in_xmms: Vec<(Xmm, ValueId)>,
    },
    /// Stage B: External Win32 / indirect JIT-bridge call (`@__c86_ext_call`).
    /// Produces a call-token `ValueId` consumed by `CallResultGpr`/`CallResultXmm`.
    CallExternal {
        target: ValueId,
        next_rip: u64,
        deopt: DeoptState,
        in_xmms: Vec<(Xmm, ValueId)>,
    },
    /// Stage B: Extract post-call GPR from a `CallDirect` or `CallExternal` call token.
    CallResultGpr {
        call_id: ValueId,
        gpr: Gpr,
    },
    /// Stage B: Extract post-call XMM from a `CallDirect` or `CallExternal` call token.
    CallResultXmm {
        call_id: ValueId,
        xmm: Xmm,
    },
    /// Checkpoint v39 (Unknown #144/#148): x86-64 `CPUID` instruction.
    /// Produces a 128-bit (`<4 x i32>`) packed `{eax, ebx, ecx, edx}` vector and acts as a full
    /// serializing TSO barrier.
    Cpuid {
        leaf: ValueId,
        subleaf: ValueId,
    },
    /// Extract lane `0..=3` (`eax`, `ebx`, `ecx`, `edx`) from a `Cpuid` result, zero-extended to `i64`.
    CpuidExtract {
        vec: ValueId,
        lane: u8,
    },
    /// Explicit carry flag constant (`STC` = true, `CLC` = false), preserving other flags from `prev`.
    ConstFlag {
        cf: bool,
        prev: Option<FlagTokenId>,
    },
    /// Materializes x86-64 `RFLAGS` (`0x202 | CF | PF<<2 | ZF<<6 | SF<<7 | OF<<11`) from `flags` (`PUSHFQ`).
    MaterializeRflags {
        flags: FlagTokenId,
    },
    /// Bit test (`BT`/`BTS`/`BTR`/`BTC`): sets `CF = (val >> (bit_idx & (W-1))) & 1`.
    BitTest {
        width: Width,
        val: ValueId,
        bit_idx: ValueId,
    },
    /// Double-precision shift (`SHLD` when `left == true`, `SHRD` when `left == false`).
    DoubleShift {
        left: bool,
        width: Width,
        dst_in: ValueId,
        src: ValueId,
        count: ValueId,
        prev_flags: Option<FlagTokenId>,
    },
    /// Phase 5.3: Static-depth SSA `double` x87 unary op (operating on IEEE-754 `f64` bit patterns in `W64`).
    X87UnaryF64 {
        op: X87UnaryOp,
        src: ValueId,
    },
    /// Phase 5.3: Static-depth SSA `double` x87 binary op (`FADD`/`FSUB`/`FMUL`/`FDIV`).
    X87BinF64 {
        op: FpBinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Phase 5.3: `FLD m32fp` (`float` bits in `W32` -> `double` bits in `W64`).
    X87F32ToF64(ValueId),
    /// Phase 5.3: `FST`/`FSTP m32fp` (`double` bits in `W64` -> `float` bits in `W32`).
    X87F64ToF32(ValueId),
    /// Phase A2: `FSTP m80fp` (`double` bits in `W64` -> 64-bit x87 ext80 significand).
    X87F64ToExt80Sig(ValueId),
    /// Phase A2: `FSTP m80fp` (`double` bits in `W64` -> 16-bit x87 ext80 sign+exponent).
    X87F64ToExt80Exp(ValueId),
    /// Phase 5.3: `FILD m16/m32/m64` (signed integer -> `double` bits in `W64`).
    X87SiToF64 {
        src_w: Width,
        src: ValueId,
    },
    /// Phase 5.3: `FIST`/`FISTP`/`FISTTP` (`double` bits in `W64` -> signed integer).
    X87F64ToSi {
        dst_w: Width,
        src: ValueId,
        truncate: bool,
    },
    /// Phase 5.3: `FCOMI`/`FUCOMI` (`double` bits in `W64` vs `W64`, setting EFLAGS identically to `UCOMISD`).
    X87CmpF64 {
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Non-terminating cold deopt guard (e.g. `#DE` divide-by-zero check).
    DeoptExit {
        target_rip: ValueId,
        deopt: DeoptState,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X86Inst {
    pub dst: Option<ValueId>,
    pub dst_width: Option<Width>,
    pub flag_def: Option<FlagTokenId>,
    pub op: X86Op,
    pub guest_rip: u64,
}

impl X86Inst {
    /// Collects all `ValueId`s read by this instruction.
    pub fn used_values(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        match &self.op {
            X86Op::Const(_, _)
            | X86Op::EntryGpr(_)
            | X86Op::EntryFlags
            | X86Op::EntryXmm(_)
            | X86Op::ZeroXmm
            | X86Op::ConstFlag { .. }
            | X86Op::MaterializeRflags { .. } => {}
            X86Op::BitTest { val, bit_idx, .. } => {
                out.push(*val);
                out.push(*bit_idx);
            }
            X86Op::DoubleShift { dst_in, src, count, .. } => {
                out.push(*dst_in);
                out.push(*src);
                out.push(*count);
            }
            X86Op::ScalarFp { dst_vec, src_vec, .. }
            | X86Op::ScalarFpCmpMask { dst_vec, src_vec, .. }
            | X86Op::MergeScalarFp { dst_vec, src_vec, .. } => {
                out.push(*dst_vec);
                out.push(*src_vec);
            }
            X86Op::PackedFp { lhs, rhs, .. }
            | X86Op::PackedFpCmpMask { lhs, rhs, .. }
            | X86Op::VecBitwise { lhs, rhs, .. }
            | X86Op::VecIntBin { lhs, rhs, .. }
            | X86Op::FpCmp { lhs, rhs, .. }
            | X86Op::VecShuffle { lhs, rhs, .. }
            | X86Op::VecPackUsWb { lhs, rhs }
            | X86Op::VecUnpack { lhs, rhs, .. } => {
                out.push(*lhs);
                out.push(*rhs);
            }
            X86Op::CvtPs2Pd { src }
            | X86Op::VecMoveMask { src, .. }
            | X86Op::Bswap { src, .. }
            | X86Op::CvtTsd2Si { src, .. }
            | X86Op::CvtTss2Si { src, .. }
            | X86Op::CvtDq2Ps { src }
            | X86Op::CvtPd2Ps { src }
            | X86Op::CvtDq2Pd { src }
            | X86Op::CvtTps2Dq { src }
            | X86Op::VecIntShiftImm { src, .. }
            | X86Op::VecByteShift { src, .. }
            | X86Op::VecShuffle16 { src, .. }
            | X86Op::Rorx { src, .. }
            | X86Op::MovGprToXmm { src, .. }
            | X86Op::MovXmmToGpr { src, .. }
            | X86Op::X87UnaryF64 { src, .. }
            | X86Op::X87F32ToF64(src)
            | X86Op::X87F64ToF32(src)
            | X86Op::X87F64ToExt80Sig(src)
            | X86Op::X87F64ToExt80Exp(src)
            | X86Op::X87SiToF64 { src, .. }
            | X86Op::X87F64ToSi { src, .. } => {
                out.push(*src);
            }
            X86Op::X87BinF64 { lhs, rhs, .. } | X86Op::X87CmpF64 { lhs, rhs } => {
                out.push(*lhs);
                out.push(*rhs);
            }
            X86Op::VecIntShiftVar { src, count_vec, .. } => {
                out.push(*src);
                out.push(*count_vec);
            }
            X86Op::VecInsertWord { src, val, .. } => {
                out.push(*src);
                out.push(*val);
            }
            X86Op::CvtSs2Sd { dst_vec, src }
            | X86Op::CvtSd2Ss { dst_vec, src }
            | X86Op::CvtSi2Fp { dst_vec, src, .. } => {
                out.push(*dst_vec);
                out.push(*src);
            }
            X86Op::LoadScalarFp { addr, .. } => {
                out.extend(addr.used_values());
            }
            X86Op::StoreScalarFp { addr, val, .. } => {
                out.extend(addr.used_values());
                out.push(*val);
            }
            X86Op::Copy(_, v)
            | X86Op::Zext(_, v)
            | X86Op::Sext(_, v)
            | X86Op::Trunc(_, v) => out.push(*v),
            X86Op::InsertSubReg { dst_full, src, .. } => {
                out.push(*dst_full);
                out.push(*src);
            }
            X86Op::Alu { lhs, rhs, .. } => {
                out.push(*lhs);
                if let Some(r) = rhs {
                    out.push(*r);
                }
            }
            X86Op::Shift { val, count, .. } => {
                out.push(*val);
                out.push(*count);
            }
            X86Op::Cmp { lhs, rhs, .. } | X86Op::Test { lhs, rhs, .. } => {
                out.push(*lhs);
                out.push(*rhs);
            }
            X86Op::EvalCond { .. } | X86Op::EvalFlag { .. } => {}
            X86Op::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                out.push(*cond);
                out.push(*true_val);
                out.push(*false_val);
            }
            X86Op::Lea(addr) | X86Op::Load { addr, .. } => {
                out.extend(addr.used_values());
            }
            X86Op::Store { addr, val, .. } => {
                out.extend(addr.used_values());
                out.push(*val);
            }
            X86Op::BitOp { src, .. } => out.push(*src),
            X86Op::Div {
                hi,
                lo,
                divisor,
                deopt,
                ..
            } => {
                out.push(*hi);
                out.push(*lo);
                out.push(*divisor);
                out.extend(deopt.live_gprs.iter().map(|(_, v)| *v));
            }
            X86Op::Rem {
                hi,
                lo,
                divisor,
                ..
            } => {
                out.push(*hi);
                out.push(*lo);
                out.push(*divisor);
            }
            X86Op::Fence(_) => {}
            X86Op::AtomicCmpxchg {
                addr,
                expected,
                desired,
                ..
            } => {
                out.extend(addr.used_values());
                out.push(*expected);
                out.push(*desired);
            }
            X86Op::AtomicXadd { addr, delta, .. } => {
                out.extend(addr.used_values());
                out.push(*delta);
            }
            X86Op::AtomicXchg { addr, val, .. } => {
                out.extend(addr.used_values());
                out.push(*val);
            }
            X86Op::Bzhi { src, index, .. } => {
                out.push(*src);
                out.push(*index);
            }
            X86Op::RepStos { dst, val, count, .. } => {
                out.push(*dst);
                out.push(*val);
                out.push(*count);
            }
            X86Op::RepMovs { dst, src, count, .. } => {
                out.push(*dst);
                out.push(*src);
                out.push(*count);
            }
            X86Op::RepScas { dst, val, count, .. } => {
                out.push(*dst);
                out.push(*val);
                out.push(*count);
            }
            X86Op::CallDirect { in_gprs, in_xmms, .. } => {
                out.extend(in_gprs.iter().map(|(_, v)| *v));
                out.extend(in_xmms.iter().map(|(_, v)| *v));
            }
            X86Op::CallExternal { target, deopt, in_xmms, .. } => {
                out.push(*target);
                out.extend(deopt.live_gprs.iter().map(|(_, v)| *v));
                out.extend(in_xmms.iter().map(|(_, v)| *v));
            }
            X86Op::CallResultGpr { call_id, .. } | X86Op::CallResultXmm { call_id, .. } => {
                out.push(*call_id);
            }
            X86Op::Cpuid { leaf, subleaf } => {
                out.push(*leaf);
                out.push(*subleaf);
            }
            X86Op::CpuidExtract { vec, .. } => {
                out.push(*vec);
            }
            X86Op::DeoptExit { target_rip, deopt } => {
                out.push(*target_rip);
                out.extend(deopt.live_gprs.iter().map(|(_, v)| *v));
            }
        }
        out
    }

    /// Visits every `ValueId` read by this instruction in-place (for SSA rewriting passes).
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match &mut self.op {
            X86Op::Const(_, _)
            | X86Op::EntryGpr(_)
            | X86Op::EntryFlags
            | X86Op::EntryXmm(_)
            | X86Op::ZeroXmm
            | X86Op::ConstFlag { .. }
            | X86Op::MaterializeRflags { .. }
            | X86Op::EvalCond { .. }
            | X86Op::EvalFlag { .. }
            | X86Op::Fence(_) => {}
            X86Op::BitTest { val, bit_idx, .. } => {
                f(val);
                f(bit_idx);
            }
            X86Op::DoubleShift { dst_in, src, count, .. } => {
                f(dst_in);
                f(src);
                f(count);
            }
            X86Op::ScalarFp { dst_vec, src_vec, .. }
            | X86Op::ScalarFpCmpMask { dst_vec, src_vec, .. }
            | X86Op::MergeScalarFp { dst_vec, src_vec, .. } => {
                f(dst_vec);
                f(src_vec);
            }
            X86Op::PackedFp { lhs, rhs, .. }
            | X86Op::PackedFpCmpMask { lhs, rhs, .. }
            | X86Op::VecBitwise { lhs, rhs, .. }
            | X86Op::VecIntBin { lhs, rhs, .. }
            | X86Op::FpCmp { lhs, rhs, .. }
            | X86Op::VecShuffle { lhs, rhs, .. }
            | X86Op::VecPackUsWb { lhs, rhs }
            | X86Op::VecUnpack { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            X86Op::CvtPs2Pd { src }
            | X86Op::VecMoveMask { src, .. }
            | X86Op::Bswap { src, .. }
            | X86Op::CvtTsd2Si { src, .. }
            | X86Op::CvtTss2Si { src, .. }
            | X86Op::CvtDq2Ps { src }
            | X86Op::CvtPd2Ps { src }
            | X86Op::CvtDq2Pd { src }
            | X86Op::CvtTps2Dq { src }
            | X86Op::VecIntShiftImm { src, .. }
            | X86Op::VecByteShift { src, .. }
            | X86Op::VecShuffle16 { src, .. }
            | X86Op::Rorx { src, .. }
            | X86Op::MovGprToXmm { src, .. }
            | X86Op::MovXmmToGpr { src, .. }
            | X86Op::X87UnaryF64 { src, .. }
            | X86Op::X87F32ToF64(src)
            | X86Op::X87F64ToF32(src)
            | X86Op::X87F64ToExt80Sig(src)
            | X86Op::X87F64ToExt80Exp(src)
            | X86Op::X87SiToF64 { src, .. }
            | X86Op::X87F64ToSi { src, .. } => {
                f(src);
            }
            X86Op::X87BinF64 { lhs, rhs, .. } | X86Op::X87CmpF64 { lhs, rhs } => {
                f(lhs);
                f(rhs);
            }
            X86Op::VecIntShiftVar { src, count_vec, .. } => {
                f(src);
                f(count_vec);
            }
            X86Op::VecInsertWord { src, val, .. } => {
                f(src);
                f(val);
            }
            X86Op::CvtSs2Sd { dst_vec, src }
            | X86Op::CvtSd2Ss { dst_vec, src }
            | X86Op::CvtSi2Fp { dst_vec, src, .. } => {
                f(dst_vec);
                f(src);
            }
            X86Op::LoadScalarFp { addr, .. } => {
                addr.visit_values_mut(&mut f);
            }
            X86Op::StoreScalarFp { addr, val, .. } => {
                addr.visit_values_mut(&mut f);
                f(val);
            }
            X86Op::Copy(_, v)
            | X86Op::Zext(_, v)
            | X86Op::Sext(_, v)
            | X86Op::Trunc(_, v) => f(v),
            X86Op::InsertSubReg { dst_full, src, .. } => {
                f(dst_full);
                f(src);
            }
            X86Op::Alu { lhs, rhs, .. } => {
                f(lhs);
                if let Some(r) = rhs {
                    f(r);
                }
            }
            X86Op::Shift { val, count, .. } => {
                f(val);
                f(count);
            }
            X86Op::Cmp { lhs, rhs, .. } | X86Op::Test { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            X86Op::Select { cond, true_val, false_val, .. } => {
                f(cond);
                f(true_val);
                f(false_val);
            }
            X86Op::Lea(addr) | X86Op::Load { addr, .. } => {
                addr.visit_values_mut(&mut f);
            }
            X86Op::Store { addr, val, .. } => {
                addr.visit_values_mut(&mut f);
                f(val);
            }
            X86Op::BitOp { src, .. } => f(src),
            X86Op::Div { hi, lo, divisor, deopt, .. } => {
                f(hi);
                f(lo);
                f(divisor);
                for (_, v) in &mut deopt.live_gprs {
                    f(v);
                }
            }
            X86Op::Rem { hi, lo, divisor, .. } => {
                f(hi);
                f(lo);
                f(divisor);
            }
            X86Op::AtomicCmpxchg { addr, expected, desired, .. } => {
                addr.visit_values_mut(&mut f);
                f(expected);
                f(desired);
            }
            X86Op::AtomicXadd { addr, delta, .. } => {
                addr.visit_values_mut(&mut f);
                f(delta);
            }
            X86Op::AtomicXchg { addr, val, .. } => {
                addr.visit_values_mut(&mut f);
                f(val);
            }
            X86Op::Bzhi { src, index, .. } => {
                f(src);
                f(index);
            }
            X86Op::RepStos { dst, val, count, .. } => {
                f(dst);
                f(val);
                f(count);
            }
            X86Op::RepMovs { dst, src, count, .. } => {
                f(dst);
                f(src);
                f(count);
            }
            X86Op::RepScas { dst, val, count, .. } => {
                f(dst);
                f(val);
                f(count);
            }
            X86Op::CallDirect { in_gprs, in_xmms, .. } => {
                for (_, v) in in_gprs {
                    f(v);
                }
                for (_, v) in in_xmms {
                    f(v);
                }
            }
            X86Op::CallExternal { target, deopt, in_xmms, .. } => {
                f(target);
                for (_, v) in &mut deopt.live_gprs {
                    f(v);
                }
                for (_, v) in in_xmms {
                    f(v);
                }
            }
            X86Op::CallResultGpr { call_id, .. } | X86Op::CallResultXmm { call_id, .. } => {
                f(call_id);
            }
            X86Op::Cpuid { leaf, subleaf } => {
                f(leaf);
                f(subleaf);
            }
            X86Op::CpuidExtract { vec, .. } => {
                f(vec);
            }
            X86Op::DeoptExit { target_rip, deopt } => {
                f(target_rip);
                for (_, v) in &mut deopt.live_gprs {
                    f(v);
                }
            }
        }
    }

    /// Collects all `FlagTokenId`s read by this instruction.
    pub fn used_flags(&self) -> Vec<FlagTokenId> {
        let mut out = Vec::new();
        match &self.op {
            X86Op::Alu {
                carry_in: Some(f), ..
            } => out.push(*f),
            X86Op::Shift {
                prev_flags: Some(f),
                ..
            } => out.push(*f),
            X86Op::EvalCond { flags, .. } | X86Op::EvalFlag { flags, .. } | X86Op::MaterializeRflags { flags } => out.push(*flags),
            X86Op::ConstFlag { prev: Some(ft), .. } | X86Op::DoubleShift { prev_flags: Some(ft), .. } => out.push(*ft),
            X86Op::CallExternal { deopt, .. } | X86Op::DeoptExit { deopt, .. } | X86Op::Div { deopt, .. } => {
                if let Some(f) = deopt.live_flags {
                    out.push(f);
                }
            }
            _ => {}
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Jump(BlockId),
    CondBranch {
        cond: ValueId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Switch {
        idx: ValueId,
        targets: Vec<BlockId>,
        default: BlockId,
    },
    Ret {
        ret_val: Option<ValueId>,
        rsp_out: ValueId,
        out_gprs: Vec<(Gpr, ValueId)>,
        out_xmms: Vec<(Xmm, ValueId)>,
    },
    Deopt {
        target_rip: ValueId,
        deopt: DeoptState,
    },
    /// Unknown #148: Fast AOT tail-jump exit (`jmp *%rax`, `jmp [rip+iat]`, `jmp [rcx+off]`).
    /// Flushes live guest GPRs/XMMs to `%state`, writes `target_rip` to `%state->rip`,
    /// and returns cleanly (`ret void`) without invoking `RtlVirtualUnwind`.
    TailJump {
        target_rip: ValueId,
        out_gprs: Vec<(Gpr, ValueId)>,
        out_xmms: Vec<(Xmm, ValueId)>,
    },
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Terminator::Jump(t) => vec![*t],
            Terminator::CondBranch {
                then_bb, else_bb, ..
            } => vec![*then_bb, *else_bb],
            Terminator::Switch {
                targets, default, ..
            } => {
                let mut v = targets.clone();
                v.push(*default);
                v
            }
            Terminator::Ret { .. } | Terminator::Deopt { .. } | Terminator::TailJump { .. } => Vec::new(),
        }
    }

    pub fn used_values(&self) -> Vec<ValueId> {
        match self {
            Terminator::Jump(_) => Vec::new(),
            Terminator::CondBranch { cond, .. } => vec![*cond],
            Terminator::Switch { idx, .. } => vec![*idx],
            Terminator::Ret {
                ret_val,
                rsp_out,
                out_gprs,
                out_xmms,
            } => {
                let mut v = vec![*rsp_out];
                if let Some(rv) = ret_val {
                    v.push(*rv);
                }
                v.extend(out_gprs.iter().map(|(_, val)| *val));
                v.extend(out_xmms.iter().map(|(_, val)| *val));
                v
            }
            Terminator::Deopt { target_rip, deopt } => {
                let mut v = vec![*target_rip];
                v.extend(deopt.live_gprs.iter().map(|(_, val)| *val));
                v
            }
            Terminator::TailJump { target_rip, out_gprs, out_xmms } => {
                let mut v = vec![*target_rip];
                v.extend(out_gprs.iter().map(|(_, val)| *val));
                v.extend(out_xmms.iter().map(|(_, val)| *val));
                v
            }
        }
    }

    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Terminator::Jump(_) => {}
            Terminator::CondBranch { cond, .. } => f(cond),
            Terminator::Switch { idx, .. } => f(idx),
            Terminator::Ret { ret_val, rsp_out, out_gprs, out_xmms } => {
                f(rsp_out);
                if let Some(rv) = ret_val {
                    f(rv);
                }
                for (_, val) in out_gprs {
                    f(val);
                }
                for (_, val) in out_xmms {
                    f(val);
                }
            }
            Terminator::Deopt { target_rip, deopt } => {
                f(target_rip);
                for (_, val) in &mut deopt.live_gprs {
                    f(val);
                }
            }
            Terminator::TailJump { target_rip, out_gprs, out_xmms } => {
                f(target_rip);
                for (_, val) in out_gprs {
                    f(val);
                }
                for (_, val) in out_xmms {
                    f(val);
                }
            }
        }
    }

    pub fn used_flags(&self) -> Vec<FlagTokenId> {
        match self {
            Terminator::Deopt { deopt, .. } => deopt.live_flags.into_iter().collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub guest_rip: u64,
    pub phis: Vec<PhiNode>,
    pub flag_phis: Vec<FlagPhiNode>,
    pub insts: Vec<X86Inst>,
    pub term: Terminator,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X86Function {
    pub name: String,
    pub entry_rip: u64,
    pub blocks: Vec<BasicBlock>,
    pub next_value_id: u32,
    pub next_flag_id: u32,
}

impl X86Function {
    pub fn new(name: impl Into<String>, entry_rip: u64) -> Self {
        Self {
            name: name.into(),
            entry_rip,
            blocks: Vec::new(),
            next_value_id: 0,
            next_flag_id: 0,
        }
    }

    pub fn alloc_value(&mut self) -> ValueId {
        let id = ValueId(self.next_value_id);
        self.next_value_id += 1;
        id
    }

    pub fn alloc_flag(&mut self) -> FlagTokenId {
        let id = FlagTokenId(self.next_flag_id);
        self.next_flag_id += 1;
        id
    }

    pub fn block(&self, id: BlockId) -> Option<&BasicBlock> {
        self.blocks.iter().find(|b| b.id == id)
    }

    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut BasicBlock> {
        self.blocks.iter_mut().find(|b| b.id == id)
    }

    /// Computes predecessor sets for every block in the function.
    pub fn predecessors(&self) -> BTreeMap<BlockId, Vec<BlockId>> {
        let mut preds: BTreeMap<BlockId, Vec<BlockId>> =
            self.blocks.iter().map(|b| (b.id, Vec::new())).collect();
        for b in &self.blocks {
            let mut seen = BTreeSet::new();
            for succ in b.term.successors() {
                if seen.insert(succ) {
                    if let Some(p) = preds.get_mut(&succ) {
                        p.push(b.id);
                    }
                }
            }
        }
        preds
    }
}
