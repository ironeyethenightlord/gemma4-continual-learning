# -*- coding: utf-8 -*-
"""Season 5 Exp05: post-hoc paired tests from the per-query dump.  ZERO GPU.

Why this exists
---------------
S5b's most quotable claim was "at similar key displacement, `idf` beats `idfrand`
by +2.8pp overall / +4.6pp exact, so frequency carries positive information".
That comparison was made as (idf - base) - (idfrand - base), i.e. from two
separate comparisons against a third arm.  The correct statistic is a PAIRED
test between `idf` and `idfrand` directly: the two arms' errors are correlated,
so the two-vs-base arithmetic underestimates or overestimates the evidence
depending on the correlation.

This script recomputes every arm-pair comparison directly from the dumped
per-query ranks, and separately decomposes the "updated-fact gap shrank" claim
into (treatment improved) vs (control degraded) -- because in S5b the gap
narrowed only because the matched control collapsed by 5.5pp.

USAGE
  python s5_exp05_posthoc.py --per-query results_s5/compare_idf_per_query.jsonl \
      --pairs idf:idfrand,vmidf:idf,vmidf:idfrand,vm:rm --out results_s5/posthoc_idf.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np

AGE_BUCKETS = [(0, 49), (50, 99), (100, 299), (300, 599), (600, 10 ** 9)]


def _load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def boot_ci(a, b, iters=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(iters, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def paired(rows, arm_a, arm_b, k=1, subset=None):
    xs = [r for r in rows if (subset is None or subset(r))]
    ca = np.array([r["rank"][arm_a] <= k for r in xs], bool)
    cb = np.array([r["rank"][arm_b] <= k for r in xs], bool)
    fixed = int(np.sum(~ca & cb))
    broke = int(np.sum(ca & ~cb))
    d = (cb.mean() - ca.mean()) * 100.0 if len(xs) else float("nan")
    lo, hi = boot_ci(ca, cb) if len(xs) else (0.0, 0.0)
    return {"n": len(xs), "r_a": float(ca.mean()) if len(xs) else None,
            "r_b": float(cb.mean()) if len(xs) else None, "delta_pp": float(d),
            "fixed": fixed, "broke": broke, "p": mcnemar_exact(fixed, broke),
            "ci95_pp": [lo * 100, hi * 100]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", required=True)
    ap.add_argument("--pairs", default="idf:idfrand,vmidf:idf,vm:rm",
                    help="comma-separated arm pairs 'A:B' (delta is B - A)")
    ap.add_argument("--match", default="type,age,attr")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = _load(args.per_query)
    arms = sorted(rows[0]["rank"].keys())
    print("per-query rows: %d   arms: %s" % (len(rows), arms))

    out = {"n_rows": len(rows), "arms": arms, "pairs": {}, "subsets": {}}
    pairs = []
    for spec in args.pairs.split(","):
        if not spec.strip():
            continue
        a, b = [x.strip() for x in spec.split(":")]
        if a not in arms or b not in arms:
            print("[skip] %r: arm missing (have %s)" % (spec, arms))
            continue
        pairs.append((a, b))

    # ---- 1. head-to-head, paired, no third arm involved ------------------
    print("\n=== head-to-head paired R@1 (b - a) ===")
    print("pair              n      R@1(a)  R@1(b)  delta      fixed/broke   McNemar p   95%CI")
    for a, b in pairs:
        for label, sub in (("all", None),
                           ("hard-suffix", lambda r: r.get("gold_suffix") in ("新站", "扩建")),
                           ("updated", lambda r: r["updated"])):
            st = paired(rows, a, b, 1, sub)
            if st["n"] == 0:
                continue
            key = "%s>%s|%s" % (a, b, label)
            out["pairs"][key] = st
            print("%-17s %-5d %.4f  %.4f  %+6.1fpp   %3d/%-3d      %.3g      [%+.1f,%+.1f]"
                  % ("%s>%s" % (a, b), st["n"], st["r_a"], st["r_b"], st["delta_pp"],
                     st["fixed"], st["broke"], st["p"], st["ci95_pp"][0], st["ci95_pp"][1]))

    # ---- 2. gap decomposition -------------------------------------------
    # The S5b trap: gap(base) = matched - updated.  If an arm's gap is smaller,
    # it may be because matched collapsed, not because updated improved.
    ALIAS = {"type": "query_type", "age": "age_bucket",
             "attr": "gold_attr", "suffix": "gold_suffix"}
    print("\n=== updated-gap decomposition (matched cell = %s) ===" % args.match)
    print("arm        updated   matched   gap(pp)   | 谁在动")
    for arm in arms:
        upd = [r for r in rows if r["updated"]]
        non = [r for r in rows if not r["updated"]]
        if not upd:
            continue

        fields = [ALIAS[f] for f in (x.strip() for x in args.match.split(",")) if f]

        def cell(r):
            return tuple(r.get(k) for k in fields)

        cells = {}
        for r in upd:
            cells[cell(r)] = cells.get(cell(r), 0) + 1
        wsum = {}
        for r in non:
            wsum[cell(r)] = wsum.get(cell(r), 0) + 1
        num = den = 0.0
        for c, cu in cells.items():
            if not wsum.get(c):
                continue
            w = cu / wsum[c]
            num += w * sum(1 for r in non if cell(r) == c and r["rank"][arm] <= 1)
            den += w * wsum[c]
        r_upd = float(np.mean([r["rank"][arm] <= 1 for r in upd]))
        r_mt = (num / den) if den else float("nan")
        gap = (r_mt - r_upd) * 100
        note = ""
        if arm != "base" and "base" in arms:
            d_upd = r_upd - float(np.mean([r["rank"]["base"] <= 1 for r in upd]))
            out["subsets"].setdefault("updated_delta_vs_base", {})[arm] = d_upd * 100
            note = "updated %+.1fpp vs base" % (d_upd * 100)
        print("%-10s %.4f    %.4f    %+6.1f     %s" % (arm, r_upd, r_mt, gap, note))
        out["subsets"].setdefault("gap", {})[arm] = {
            "updated": r_upd, "matched": r_mt, "gap_pp": gap}

    print("\n判读要点：若某臂的 gap 比 base 小，但它的 matched 也一起掉，")
    print("          那 gap 缩小是「对照塌了」，不是「treatment 赢了」。")
    print("          上面最后一列给出 updated 相对 base 的真实变化。")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, default=str)
        print("\n[saved] %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
