#!/usr/bin/env python3
"""
Phase 3 / Tier 5 Offline Z3 5.4.1.0 Cross-Validation Harness.

Cross-validates the zero-dependency Rust bounded-SMT TSO superoptimizer
(`crates/aot-x86-ir/src/passes/tso_smt.rs`) against an independent Z3 Optimize()
SMT-LIB2 encoding (Appendix A axiomatic ARMv8-A `ppo U bob` reachability) on
real basic blocks dumped from `zstd.exe` via `CROSS86_SMT_DUMP_JSONL`.

Checks TWO hard acceptance criteria:
  1. Soundness: 0 soundness diffs (every Rust schedule satisfies Z3's axiomatic
     ARMv8-A reachability check for every required x86-TSO edge).
  2. Optimality: < 2.0% mean optimality gap between Rust's branch-and-bound cost
     and Z3's exact global optimum.
"""

import argparse
import json
import random
import sys
import time
import z3

COSTS = {
    "v8": {"ldar_1b": 25, "stlr_1b": 35, "ldapur": 9999, "stlur": 9999, "ST": 70, "LD": 120, "ISH": 260},
    "rcpc2": {"ldar_1b": 20, "stlr_1b": 25, "ldapur": 12, "stlur": 18, "ST": 60, "LD": 110, "ISH": 240},
    "rcpc3_lse2": {"ldar_1b": 15, "stlr_1b": 18, "ldapur": 7, "stlur": 10, "ST": 45, "LD": 90, "ISH": 180},
}


def required_edges(rec):
    ops = rec["ops"]
    n = len(ops)
    edges = []
    entry = rec["entry"]
    exit_b = rec["exit"]
    for i, op in enumerate(ops):
        if op["k"] == "S":
            if entry == "store_only":
                edges.append((0, i + 1, "SS"))
            elif entry == "dirty":
                edges.append((0, i + 1, "LS_SS"))
    for i in range(n):
        for j in range(i + 1, n):
            ki, kj = ops[i]["k"], ops[j]["k"]
            if ki == "L" and kj == "L":
                edges.append((i + 1, j + 1, "LL"))
            elif ki == "L" and kj == "S":
                edges.append((i + 1, j + 1, "LS"))
            elif ki == "S" and kj == "S":
                edges.append((i + 1, j + 1, "SS"))
    if exit_b == "unknown":
        for i, op in enumerate(ops):
            if op["k"] == "L":
                edges.append((i + 1, n + 1, "LL_LS"))
    return edges


def z3_check_and_optimize(rec):
    """
    Encodes Appendix A axiomatic ARMv8-A `ppo U bob` reachability in Z3.
    Returns (rust_is_sound: bool, z3_opt_cost: int).
    """
    ops = rec["ops"]
    n = len(ops)
    m = n + 2  # 0 = ENTRY, 1..n = ops, n+1 = EXIT
    prof = rec["prof"]
    cm = COSTS[prof]
    entry = rec["entry"]
    exit_b = rec["exit"]
    req = required_edges(rec)

    def build_constraints(solver, acq, rel, b_st, b_ld, b_ish):
        # Direct edge variables d[u][v] for u < v, and transitive reachability r[u][v]
        # To keep Z3 fast, compute exact reachability via DAG DP: since all edges go strictly
        # forward (u < v), r[u][v] = d[u][v] OR exists k in (u+1..v-1): r[u][k] AND d[k][v]!
        d = {}
        for u in range(m):
            for v in range(u + 1, m):
                clauses = []
                # 1. Natural addr/data dep (L_i -> op_j)
                if 1 <= u <= n and 1 <= v <= n:
                    if ops[u - 1]["k"] == "L" and ((ops[v - 1]["d"] >> (u - 1)) & 1):
                        clauses.append(z3.BoolVal(True))
                # 2. Acquire on op u-1 orders u -> v for all v > u
                if 1 <= u <= n and ops[u - 1]["k"] == "L":
                    clauses.append(acq[u - 1])
                # 3. Release on op v-1 orders u -> v for all u < v
                if 1 <= v <= n and ops[v - 1]["k"] == "S":
                    clauses.append(rel[v - 1])
                # 4. Gap barriers g in [u, v-1]
                for g in range(u, v):
                    clauses.append(b_ish[g])
                    if 1 <= u <= n and ops[u - 1]["k"] == "L":
                        clauses.append(b_ld[g])
                    u_is_st = (u == 0 and entry == "store_only") or (1 <= u <= n and ops[u - 1]["k"] == "S")
                    v_is_st = (v == m - 1 and exit_b == "unknown") or (1 <= v <= n and ops[v - 1]["k"] == "S")
                    if u_is_st and v_is_st:
                        clauses.append(b_st[g])
                d[(u, v)] = z3.simplify(z3.Or(*clauses)) if clauses else z3.BoolVal(False)

        r = {}
        for dist in range(1, m):
            for u in range(m - dist):
                v = u + dist
                terms = [d[(u, v)]]
                for k in range(u + 1, v):
                    terms.append(z3.And(r[(u, k)], d[(k, v)]))
                r[(u, v)] = z3.Bool(f"r_{u}_{v}")
                solver.add(r[(u, v)] == z3.Or(*terms))

        for (u, v, _lbl) in req:
            solver.add(r[(u, v)])

    # 1. Soundness check of Rust schedule in Z3
    s_chk = z3.Solver()
    acq_c = [z3.BoolVal(rec["low"][i] == "A") for i in range(n)]
    rel_c = [z3.BoolVal(rec["low"][i] == "R") for i in range(n)]
    b_st_c = [z3.BoolVal(rec["gaps"][g] == "ST") for g in range(n + 1)]
    b_ld_c = [z3.BoolVal(rec["gaps"][g] == "LD") for g in range(n + 1)]
    b_ish_c = [z3.BoolVal(rec["gaps"][g] == "ISH") for g in range(n + 1)]
    build_constraints(s_chk, acq_c, rel_c, b_st_c, b_ld_c, b_ish_c)
    rust_sound = (s_chk.check() == z3.sat)

    # 2. Exact Z3 Optimize() global minimum cost
    opt = z3.Optimize()
    acq = [z3.Bool(f"acq_{i}") for i in range(n)]
    rel = [z3.Bool(f"rel_{i}") for i in range(n)]
    b_st = [z3.Bool(f"bst_{g}") for g in range(n + 1)]
    b_ld = [z3.Bool(f"bld_{g}") for g in range(n + 1)]
    b_ish = [z3.Bool(f"bish_{g}") for g in range(n + 1)]

    cost_terms = []
    for i, op in enumerate(ops):
        if op["k"] == "L":
            opt.add(z3.Not(rel[i]))
            c = cm["ldar_1b"] if op["b"] else cm["ldapur"]
            if not op["a"] or c >= 9000:
                opt.add(z3.Not(acq[i]))
            else:
                cost_terms.append(z3.If(acq[i], c, 0))
        else:
            opt.add(z3.Not(acq[i]))
            c = cm["stlr_1b"] if op["b"] else cm["stlur"]
            if not op["a"] or c >= 9000:
                opt.add(z3.Not(rel[i]))
            else:
                cost_terms.append(z3.If(rel[i], c, 0))

    for g in range(n + 1):
        # At most one barrier per gap
        opt.add(z3.PbLe([(b_st[g], 1), (b_ld[g], 1), (b_ish[g], 1)], 1))
        cost_terms.append(z3.If(b_st[g], cm["ST"], 0))
        cost_terms.append(z3.If(b_ld[g], cm["LD"], 0))
        cost_terms.append(z3.If(b_ish[g], cm["ISH"], 0))

    build_constraints(opt, acq, rel, b_st, b_ld, b_ish)
    total_cost = z3.Sum(*cost_terms) if cost_terms else z3.IntVal(0)
    opt.minimize(total_cost)
    res = opt.check()
    assert res == z3.sat, f"Z3 UNSAT on valid problem: {rec}"
    z3_opt = opt.model().eval(total_cost, model_completion=True).as_long()
    return rust_sound, z3_opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl_files", nargs="+")
    ap.add_argument("--sample", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    all_recs = []
    for path in args.jsonl_files:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    rng = random.Random(args.seed)
    if len(all_recs) > args.sample:
        sampled = rng.sample(all_recs, args.sample)
    else:
        sampled = all_recs

    t0 = time.perf_counter()
    # Deduplicate by structural shape for Z3 speed while tracking weighted sample stats
    shape_cache = {}
    sound_diffs = 0
    total_rust_cost = 0
    total_z3_cost = 0
    suboptimal_count = 0
    max_gap_pct = 0.0

    for rec in sampled:
        key = (
            rec["prof"],
            rec["entry"],
            rec["exit"],
            tuple((o["k"], o["a"], o["b"], o["d"]) for o in rec["ops"]),
            tuple(rec["low"]),
            tuple(rec["gaps"]),
        )
        if key not in shape_cache:
            shape_cache[key] = z3_check_and_optimize(rec)
        rust_sound, z3_opt = shape_cache[key]
        if not rust_sound:
            sound_diffs += 1
            print(f"SOUNDNESS DIFF: {rec}", file=sys.stderr)
        rust_cost = rec["cost"]
        total_rust_cost += rust_cost
        total_z3_cost += z3_opt
        if rust_cost > z3_opt:
            suboptimal_count += 1
            gap = 100.0 * (rust_cost - z3_opt) / max(1, z3_opt)
            if gap > max_gap_pct:
                max_gap_pct = gap

    dt = time.perf_counter() - t0
    mean_gap_pct = 100.0 * (total_rust_cost - total_z3_cost) / max(1, total_z3_cost)
    print(f"Z3 version: {z3.get_version_string()}")
    print(f"Total dumped zstd.exe segments: {len(all_recs):,}")
    print(f"Sampled segments cross-validated: {len(sampled):,} ({len(shape_cache):,} unique shapes) in {dt:.2f}s")
    print(f"Soundness diffs: {sound_diffs} (gate: 0)")
    print(f"Exact-optimal matches: {len(sampled) - suboptimal_count:,}/{len(sampled):,} ({100.0*(len(sampled)-suboptimal_count)/len(sampled):.2f}%)")
    print(f"Total Rust cost: {total_rust_cost:,} | Total Z3 optimal cost: {total_z3_cost:,}")
    print(f"Mean optimality gap: {mean_gap_pct:.4f}% (gate: < 2.00%) | Max single-block gap: {max_gap_pct:.2f}%")

    if sound_diffs != 0 or mean_gap_pct >= 2.0:
        sys.exit(1)
    print("PASS: Offline Z3 5.4.1.0 cross-validation PASSED all gates!")


if __name__ == "__main__":
    main()
