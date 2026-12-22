//! Self-contained, CRT-free (`"no-builtins"`) LLVM IR helper definitions for
//! x86 `REP STOSB`, `REP MOVSB`, and `REPNE/REPE SCASB` (Unknown #86).
//!
//! Each helper carries `nounwind uwtable "no-builtins"` so LLVM `-O2` can
//! unroll and NEON-vectorize the word loops without synthesizing external CRT
//! `memset`/`memcpy`/`memchr` libcalls that fail `/nodefaultlib` linking.

pub(crate) const REP_STOSB_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_stosb(i64 %dst, i8 %val, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  br i1 %z, label %done, label %prep
prep:
  %v64 = zext i8 %val to i64
  %splat = mul i64 %v64, 72340172838076673
  %v0 = insertelement <2 x i64> poison, i64 %splat, i32 0
  %v16 = insertelement <2 x i64> %v0, i64 %splat, i32 1
  %has_q = icmp uge i64 %cnt, 16
  br i1 %has_q, label %qloop, label %tail_chk
qloop:
  %qp = phi i64 [ %dst, %prep ], [ %qp_next, %qloop ]
  %qrem = phi i64 [ %cnt, %prep ], [ %qrem_next, %qloop ]
  %qptr = inttoptr i64 %qp to ptr
  store <2 x i64> %v16, ptr %qptr, align 1
  %qp_next = add i64 %qp, 16
  %qrem_next = sub nuw i64 %qrem, 16
  %qcont = icmp uge i64 %qrem_next, 16
  br i1 %qcont, label %qloop, label %tail_chk
tail_chk:
  %tp0 = phi i64 [ %dst, %prep ], [ %qp_next, %qloop ]
  %trem0 = phi i64 [ %cnt, %prep ], [ %qrem_next, %qloop ]
  %tz = icmp eq i64 %trem0, 0
  br i1 %tz, label %done, label %bloop
bloop:
  %bp = phi i64 [ %tp0, %tail_chk ], [ %bp_next, %bloop ]
  %brem = phi i64 [ %trem0, %tail_chk ], [ %brem_next, %bloop ]
  %bptr = inttoptr i64 %bp to ptr
  store i8 %val, ptr %bptr, align 1
  %bp_next = add i64 %bp, 1
  %brem_next = sub nuw i64 %brem, 1
  %bcont = icmp ne i64 %brem_next, 0
  br i1 %bcont, label %bloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_MOVSB_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_movsb(i64 %dst, i64 %src, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  %same = icmp eq i64 %dst, %src
  %skip = or i1 %z, %same
  br i1 %skip, label %done, label %chk
chk:
  %le = icmp ule i64 %dst, %src
  %diff = sub i64 %dst, %src
  %ge16 = icmp uge i64 %diff, 16
  %fast_ok = or i1 %le, %ge16
  %has_q = icmp uge i64 %cnt, 16
  %do_q = and i1 %fast_ok, %has_q
  br i1 %do_q, label %qloop, label %tail_chk
qloop:
  %qd = phi i64 [ %dst, %chk ], [ %qd_next, %qloop ]
  %qs = phi i64 [ %src, %chk ], [ %qs_next, %qloop ]
  %qrem = phi i64 [ %cnt, %chk ], [ %qrem_next, %qloop ]
  %qsp = inttoptr i64 %qs to ptr
  %qdp = inttoptr i64 %qd to ptr
  %qv = load <2 x i64>, ptr %qsp, align 1
  store <2 x i64> %qv, ptr %qdp, align 1
  %qd_next = add i64 %qd, 16
  %qs_next = add i64 %qs, 16
  %qrem_next = sub nuw i64 %qrem, 16
  %qcont = icmp uge i64 %qrem_next, 16
  br i1 %qcont, label %qloop, label %tail_chk
tail_chk:
  %td0 = phi i64 [ %dst, %chk ], [ %qd_next, %qloop ]
  %ts0 = phi i64 [ %src, %chk ], [ %qs_next, %qloop ]
  %trem0 = phi i64 [ %cnt, %chk ], [ %qrem_next, %qloop ]
  %tz = icmp eq i64 %trem0, 0
  br i1 %tz, label %done, label %bloop
bloop:
  %bd = phi i64 [ %td0, %tail_chk ], [ %bd_next, %bloop ]
  %bs = phi i64 [ %ts0, %tail_chk ], [ %bs_next, %bloop ]
  %brem = phi i64 [ %trem0, %tail_chk ], [ %brem_next, %bloop ]
  %bsp = inttoptr i64 %bs to ptr
  %bdp = inttoptr i64 %bd to ptr
  %bv = load i8, ptr %bsp, align 1
  store i8 %bv, ptr %bdp, align 1
  %bd_next = add i64 %bd, 1
  %bs_next = add i64 %bs, 1
  %brem_next = sub nuw i64 %brem, 1
  %bcont = icmp ne i64 %brem_next, 0
  br i1 %bcont, label %bloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_SCASB_HELPER_IR: &str = r#"define internal fastcc i64 @__c86_v2_rep_scasb(i64 %dst, i8 %val, i64 %cnt, i1 %rep_ne) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  br i1 %z, label %done0, label %swar_chk
done0:
  ret i64 0
swar_chk:
  %ge8 = icmp uge i64 %cnt, 8
  %use_swar = and i1 %rep_ne, %ge8
  br i1 %use_swar, label %swar_prep, label %loop
swar_prep:
  %v64 = zext i8 %val to i64
  %splat = mul i64 %v64, 72340172838076673
  br label %swar_loop
swar_loop:
  %srem = phi i64 [ %cnt, %swar_prep ], [ %srem1, %swar_more ]
  %sptr = phi i64 [ %dst, %swar_prep ], [ %sptr1, %swar_more ]
  %sp = inttoptr i64 %sptr to ptr
  %w = load i64, ptr %sp, align 1
  %x = xor i64 %w, %splat
  %xm = sub i64 %x, 72340172838076673
  %nx = xor i64 %x, -1
  %t1 = and i64 %xm, %nx
  %hit = and i64 %t1, -9187201950435737472
  %has_match = icmp ne i64 %hit, 0
  br i1 %has_match, label %loop, label %swar_adv
swar_adv:
  %srem1 = sub nuw i64 %srem, 8
  %sptr1 = add i64 %sptr, 8
  %srem_z = icmp eq i64 %srem1, 0
  br i1 %srem_z, label %done0, label %swar_more
swar_more:
  %sge8 = icmp uge i64 %srem1, 8
  br i1 %sge8, label %swar_loop, label %loop
loop:
  %rem = phi i64 [ %cnt, %swar_chk ], [ %srem, %swar_loop ], [ %srem1, %swar_more ], [ %rem1, %next ]
  %ptr = phi i64 [ %dst, %swar_chk ], [ %sptr, %swar_loop ], [ %sptr1, %swar_more ], [ %ptr1, %next ]
  %p = inttoptr i64 %ptr to ptr
  %b = load i8, ptr %p, align 1
  %eq = icmp eq i8 %b, %val
  %stop = select i1 %rep_ne, i1 %eq, i1 false
  %neq = xor i1 %eq, true
  %stop2 = select i1 %rep_ne, i1 %stop, i1 %neq
  %rem1 = sub i64 %rem, 1
  %ptr1 = add i64 %ptr, 1
  %done_cnt = icmp eq i64 %rem1, 0
  %exit = or i1 %stop2, %done_cnt
  br i1 %exit, label %retblk, label %next
next:
  br label %loop
retblk:
  ret i64 %rem1
}"#;

/// CRT-free 128-by-64 unsigned division `{ quot, rem }` for x86-64 `DIV r/m64`.
/// Fast-paths `hi == 0` to native ARM64 `udiv`; falls back to 64-step restoring
/// binary long division when `hi != 0` (zero `__udivti3` CRT dependency).
pub(crate) const UDIV128_HELPER_IR: &str = r##"define internal { i64, i64 } @"#__c86_v2_udiv128"(i64 %hi, i64 %lo, i64 %den) nounwind uwtable "no-builtins" {
entry:
  %hi_zero = icmp eq i64 %hi, 0
  br i1 %hi_zero, label %fast, label %slow_init
fast:
  %qf = udiv i64 %lo, %den
  %rf = urem i64 %lo, %den
  %f0 = insertvalue { i64, i64 } poison, i64 %qf, 0
  %f1 = insertvalue { i64, i64 } %f0, i64 %rf, 1
  ret { i64, i64 } %f1
slow_init:
  br label %loop
loop:
  %i = phi i32 [ 0, %slow_init ], [ %i_next, %loop ]
  %rem = phi i64 [ %hi, %slow_init ], [ %rem_next, %loop ]
  %ql = phi i64 [ %lo, %slow_init ], [ %ql_next, %loop ]
  %q = phi i64 [ 0, %slow_init ], [ %q_next, %loop ]
  %top_bit = lshr i64 %ql, 63
  %ql_next = shl i64 %ql, 1
  %carry = lshr i64 %rem, 63
  %rem_sh = shl i64 %rem, 1
  %rem_in = or i64 %rem_sh, %top_bit
  %has_carry = icmp ne i64 %carry, 0
  %ge_den = icmp uge i64 %rem_in, %den
  %take = or i1 %has_carry, %ge_den
  %rem_sub = sub i64 %rem_in, %den
  %rem_next = select i1 %take, i64 %rem_sub, i64 %rem_in
  %q_sh = shl i64 %q, 1
  %q_bit = zext i1 %take to i64
  %q_next = or i64 %q_sh, %q_bit
  %i_next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i_next, 64
  br i1 %done, label %exit, label %loop
exit:
  %e0 = insertvalue { i64, i64 } poison, i64 %q_next, 0
  %e1 = insertvalue { i64, i64 } %e0, i64 %rem_next, 1
  ret { i64, i64 } %e1
}"##;

/// CRT-free 128-by-64 signed division `{ quot, rem }` for x86-64 `IDIV r/m64`.
/// Fast-paths sign-extended `hi == ashr(lo, 63)` to native ARM64 `sdiv`.
pub(crate) const SDIV128_HELPER_IR: &str = r##"define internal { i64, i64 } @"#__c86_v2_sdiv128"(i64 %hi, i64 %lo, i64 %den) nounwind uwtable "no-builtins" {
entry:
  %sext_hi = ashr i64 %lo, 63
  %is_fast = icmp eq i64 %hi, %sext_hi
  br i1 %is_fast, label %fast, label %slow
fast:
  %qf = sdiv i64 %lo, %den
  %rf = srem i64 %lo, %den
  %f0 = insertvalue { i64, i64 } poison, i64 %qf, 0
  %f1 = insertvalue { i64, i64 } %f0, i64 %rf, 1
  ret { i64, i64 } %f1
slow:
  %num_neg = icmp slt i64 %hi, 0
  %den_neg = icmp slt i64 %den, 0
  %neg_lo = sub i64 0, %lo
  %borrow = icmp ne i64 %lo, 0
  %borrow_i = zext i1 %borrow to i64
  %neg_hi_0 = sub i64 0, %hi
  %neg_hi = sub i64 %neg_hi_0, %borrow_i
  %abs_hi = select i1 %num_neg, i64 %neg_hi, i64 %hi
  %abs_lo = select i1 %num_neg, i64 %neg_lo, i64 %lo
  %neg_den = sub i64 0, %den
  %abs_den = select i1 %den_neg, i64 %neg_den, i64 %den
  %ures = call { i64, i64 } @"#__c86_v2_udiv128"(i64 %abs_hi, i64 %abs_lo, i64 %abs_den)
  %uq = extractvalue { i64, i64 } %ures, 0
  %ur = extractvalue { i64, i64 } %ures, 1
  %q_neg = xor i1 %num_neg, %den_neg
  %sq_n = sub i64 0, %uq
  %sq = select i1 %q_neg, i64 %sq_n, i64 %uq
  %sr_n = sub i64 0, %ur
  %sr = select i1 %num_neg, i64 %sr_n, i64 %ur
  %e0 = insertvalue { i64, i64 } poison, i64 %sq, 0
  %e1 = insertvalue { i64, i64 } %e0, i64 %sr, 1
  ret { i64, i64 } %e1
}"##;

/// CRT-free 128-by-64 signed division `{ quot, rem, overflow }` with exact x86-64 `#DE` overflow detection.
pub(crate) const SDIV128_CHK_HELPER_IR: &str = r##"define internal { i64, i64, i1 } @"#__c86_v2_sdiv128_chk"(i64 %hi, i64 %lo, i64 %den) nounwind uwtable "no-builtins" {
entry:
  %sext_hi = ashr i64 %lo, 63
  %is_fast = icmp eq i64 %hi, %sext_hi
  br i1 %is_fast, label %fast_chk, label %slow
fast_chk:
  %lo_min = icmp eq i64 %lo, -9223372036854775808
  %den_m1 = icmp eq i64 %den, -1
  %fast_ovf = and i1 %lo_min, %den_m1
  br i1 %fast_ovf, label %ovf_ret, label %fast_ok
fast_ok:
  %qf = sdiv i64 %lo, %den
  %rf = srem i64 %lo, %den
  %f0 = insertvalue { i64, i64, i1 } poison, i64 %qf, 0
  %f1 = insertvalue { i64, i64, i1 } %f0, i64 %rf, 1
  %f2 = insertvalue { i64, i64, i1 } %f1, i1 false, 2
  ret { i64, i64, i1 } %f2
slow:
  %num_neg = icmp slt i64 %hi, 0
  %den_neg = icmp slt i64 %den, 0
  %neg_lo = sub i64 0, %lo
  %borrow = icmp ne i64 %lo, 0
  %borrow_i = zext i1 %borrow to i64
  %neg_hi_0 = sub i64 0, %hi
  %neg_hi = sub i64 %neg_hi_0, %borrow_i
  %abs_hi = select i1 %num_neg, i64 %neg_hi, i64 %hi
  %abs_lo = select i1 %num_neg, i64 %neg_lo, i64 %lo
  %neg_den = sub i64 0, %den
  %abs_den = select i1 %den_neg, i64 %neg_den, i64 %den
  %hi_ge = icmp uge i64 %abs_hi, %abs_den
  br i1 %hi_ge, label %ovf_ret, label %slow_div
slow_div:
  %ures = call { i64, i64 } @"#__c86_v2_udiv128"(i64 %abs_hi, i64 %abs_lo, i64 %abs_den)
  %uq = extractvalue { i64, i64 } %ures, 0
  %ur = extractvalue { i64, i64 } %ures, 1
  %q_neg = xor i1 %num_neg, %den_neg
  %max_mag = select i1 %q_neg, i64 -9223372036854775808, i64 9223372036854775807
  %q_ovf = icmp ugt i64 %uq, %max_mag
  %sq_n = sub i64 0, %uq
  %sq = select i1 %q_neg, i64 %sq_n, i64 %uq
  %sr_n = sub i64 0, %ur
  %sr = select i1 %num_neg, i64 %sr_n, i64 %ur
  %e0 = insertvalue { i64, i64, i1 } poison, i64 %sq, 0
  %e1 = insertvalue { i64, i64, i1 } %e0, i64 %sr, 1
  %e2 = insertvalue { i64, i64, i1 } %e1, i1 %q_ovf, 2
  ret { i64, i64, i1 } %e2
ovf_ret:
  %o0 = insertvalue { i64, i64, i1 } poison, i64 0, 0
  %o1 = insertvalue { i64, i64, i1 } %o0, i64 0, 1
  %o2 = insertvalue { i64, i64, i1 } %o1, i1 true, 2
  ret { i64, i64, i1 } %o2
}"##;

pub(crate) const REP_STOSQ_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_stosq(i64 %dst, i64 %val, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  br i1 %z, label %done, label %qloop
qloop:
  %qp = phi i64 [ %dst, %entry ], [ %qp_next, %qloop ]
  %qrem = phi i64 [ %cnt, %entry ], [ %qrem_next, %qloop ]
  %qptr = inttoptr i64 %qp to ptr
  store i64 %val, ptr %qptr, align 1
  %qp_next = add i64 %qp, 8
  %qrem_next = sub nuw i64 %qrem, 1
  %qcont = icmp ne i64 %qrem_next, 0
  br i1 %qcont, label %qloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_MOVSW_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_movsw(i64 %dst, i64 %src, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  %same = icmp eq i64 %dst, %src
  %skip = or i1 %z, %same
  br i1 %skip, label %done, label %wloop
wloop:
  %wd = phi i64 [ %dst, %entry ], [ %wd_next, %wloop ]
  %ws = phi i64 [ %src, %entry ], [ %ws_next, %wloop ]
  %wrem = phi i64 [ %cnt, %entry ], [ %wrem_next, %wloop ]
  %wsp = inttoptr i64 %ws to ptr
  %wdp = inttoptr i64 %wd to ptr
  %wv = load i16, ptr %wsp, align 1
  store i16 %wv, ptr %wdp, align 1
  %wd_next = add i64 %wd, 2
  %ws_next = add i64 %ws, 2
  %wrem_next = sub nuw i64 %wrem, 1
  %wcont = icmp ne i64 %wrem_next, 0
  br i1 %wcont, label %wloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_MOVSD_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_movsd(i64 %dst, i64 %src, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  %same = icmp eq i64 %dst, %src
  %skip = or i1 %z, %same
  br i1 %skip, label %done, label %chk
chk:
  %le = icmp ule i64 %dst, %src
  %diff = sub i64 %dst, %src
  %ge16 = icmp uge i64 %diff, 16
  %fast_ok = or i1 %le, %ge16
  %has_q = icmp uge i64 %cnt, 4
  %do_q = and i1 %fast_ok, %has_q
  br i1 %do_q, label %qloop, label %tail_chk
qloop:
  %qd = phi i64 [ %dst, %chk ], [ %qd_next, %qloop ]
  %qs = phi i64 [ %src, %chk ], [ %qs_next, %qloop ]
  %qrem = phi i64 [ %cnt, %chk ], [ %qrem_next, %qloop ]
  %qsp = inttoptr i64 %qs to ptr
  %qdp = inttoptr i64 %qd to ptr
  %qv = load <2 x i64>, ptr %qsp, align 1
  store <2 x i64> %qv, ptr %qdp, align 1
  %qd_next = add i64 %qd, 16
  %qs_next = add i64 %qs, 16
  %qrem_next = sub nuw i64 %qrem, 4
  %qcont = icmp uge i64 %qrem_next, 4
  br i1 %qcont, label %qloop, label %tail_chk
tail_chk:
  %td0 = phi i64 [ %dst, %chk ], [ %qd_next, %qloop ]
  %ts0 = phi i64 [ %src, %chk ], [ %qs_next, %qloop ]
  %trem0 = phi i64 [ %cnt, %chk ], [ %qrem_next, %qloop ]
  %tz = icmp eq i64 %trem0, 0
  br i1 %tz, label %done, label %dloop
dloop:
  %dd = phi i64 [ %td0, %tail_chk ], [ %dd_next, %dloop ]
  %ds = phi i64 [ %ts0, %tail_chk ], [ %ds_next, %dloop ]
  %drem = phi i64 [ %trem0, %tail_chk ], [ %drem_next, %dloop ]
  %dsp = inttoptr i64 %ds to ptr
  %ddp = inttoptr i64 %dd to ptr
  %dv = load i32, ptr %dsp, align 1
  store i32 %dv, ptr %ddp, align 1
  %dd_next = add i64 %dd, 4
  %ds_next = add i64 %ds, 4
  %drem_next = sub nuw i64 %drem, 1
  %dcont = icmp ne i64 %drem_next, 0
  br i1 %dcont, label %dloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_MOVSQ_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_movsq(i64 %dst, i64 %src, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  %same = icmp eq i64 %dst, %src
  %skip = or i1 %z, %same
  br i1 %skip, label %done, label %chk
chk:
  %le = icmp ule i64 %dst, %src
  %diff = sub i64 %dst, %src
  %ge16 = icmp uge i64 %diff, 16
  %fast_ok = or i1 %le, %ge16
  %has_q = icmp uge i64 %cnt, 2
  %do_q = and i1 %fast_ok, %has_q
  br i1 %do_q, label %vloop, label %tail_chk
vloop:
  %vd = phi i64 [ %dst, %chk ], [ %vd_next, %vloop ]
  %vs = phi i64 [ %src, %chk ], [ %vs_next, %vloop ]
  %vrem = phi i64 [ %cnt, %chk ], [ %vrem_next, %vloop ]
  %vsp = inttoptr i64 %vs to ptr
  %vdp = inttoptr i64 %vd to ptr
  %vv = load <2 x i64>, ptr %vsp, align 1
  store <2 x i64> %vv, ptr %vdp, align 1
  %vd_next = add i64 %vd, 16
  %vs_next = add i64 %vs, 16
  %vrem_next = sub nuw i64 %vrem, 2
  %vcont = icmp uge i64 %vrem_next, 2
  br i1 %vcont, label %vloop, label %tail_chk
tail_chk:
  %td0 = phi i64 [ %dst, %chk ], [ %vd_next, %vloop ]
  %ts0 = phi i64 [ %src, %chk ], [ %vs_next, %vloop ]
  %trem0 = phi i64 [ %cnt, %chk ], [ %vrem_next, %vloop ]
  %tz = icmp eq i64 %trem0, 0
  br i1 %tz, label %done, label %qloop
qloop:
  %qd = phi i64 [ %td0, %tail_chk ], [ %qd_next, %qloop ]
  %qs = phi i64 [ %ts0, %tail_chk ], [ %qs_next, %qloop ]
  %qrem = phi i64 [ %trem0, %tail_chk ], [ %qrem_next, %qloop ]
  %qsp = inttoptr i64 %qs to ptr
  %qdp = inttoptr i64 %qd to ptr
  %qv = load i64, ptr %qsp, align 1
  store i64 %qv, ptr %qdp, align 1
  %qd_next = add i64 %qd, 8
  %qs_next = add i64 %qs, 8
  %qrem_next = sub nuw i64 %qrem, 1
  %qcont = icmp ne i64 %qrem_next, 0
  br i1 %qcont, label %qloop, label %done
done:
  ret void
}"#;

pub(crate) const REP_STOSD_HELPER_IR: &str = r#"define internal fastcc void @__c86_v2_rep_stosd(i64 %dst, i32 %val, i64 %cnt) nounwind uwtable "no-builtins" {
entry:
  %z = icmp eq i64 %cnt, 0
  br i1 %z, label %done, label %prep
prep:
  %v0 = insertelement <4 x i32> poison, i32 %val, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %val, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %val, i32 2
  %v4 = insertelement <4 x i32> %v2, i32 %val, i32 3
  %has_q = icmp uge i64 %cnt, 4
  br i1 %has_q, label %qloop, label %tail_chk
qloop:
  %qp = phi i64 [ %dst, %prep ], [ %qp_next, %qloop ]
  %qrem = phi i64 [ %cnt, %prep ], [ %qrem_next, %qloop ]
  %qptr = inttoptr i64 %qp to ptr
  store <4 x i32> %v4, ptr %qptr, align 1
  %qp_next = add i64 %qp, 16
  %qrem_next = sub nuw i64 %qrem, 4
  %qcont = icmp uge i64 %qrem_next, 4
  br i1 %qcont, label %qloop, label %tail_chk
tail_chk:
  %tp0 = phi i64 [ %dst, %prep ], [ %qp_next, %qloop ]
  %trem0 = phi i64 [ %cnt, %prep ], [ %qrem_next, %qloop ]
  %tz = icmp eq i64 %trem0, 0
  br i1 %tz, label %done, label %dloop
dloop:
  %dp = phi i64 [ %tp0, %tail_chk ], [ %dp_next, %dloop ]
  %drem = phi i64 [ %trem0, %tail_chk ], [ %drem_next, %dloop ]
  %dptr = inttoptr i64 %dp to ptr
  store i32 %val, ptr %dptr, align 1
  %dp_next = add i64 %dp, 4
  %drem_next = sub nuw i64 %drem, 1
  %dcont = icmp ne i64 %drem_next, 0
  br i1 %dcont, label %dloop, label %done
done:
  ret void
}"#;
