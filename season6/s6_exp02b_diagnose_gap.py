# -*- coding: utf-8 -*-
"""S6 / S2b -- why is mean_head 9.27% here when D1b said 35.38%?

READ THIS BEFORE THE NUMBERS (the reading rules are fixed, not fitted afterwards)

    H1 POOL.   D1b and this run may not rank the same number of candidates.
               2290 facts here. If D1b ranked a smaller pool, a rank-1 hit is
               easier there, and my 9.27% is not "worse" than 35.38% -- it is a
               different measurement. Test: take the gold's RANK in the full
               pool and compute the exact expected R@1 for a random pool of size
               K. One curve, no retraining needed.

    H2 OVERFIT. 120 epochs at lr 1e-3 with no weight decay on 960 train
               positives is a lot. If test R@1 at epoch 0 (untrained head) is at
               or above the trained number, training is destroying the signal,
               and the gap is about the recipe, not about MaxSim.

    H3 RECIPE. Neither of the above explains it, which would mean the S4
               trainer differs in a way not yet reproduced (loss, temperature,
               projection, features). Then the honest statement is that S2's
               ABSOLUTE numbers are not comparable to D1b's, while its RELATIVE
               comparison (all three arms, same protocol, same pool) still is.

    The verdict block prints all three and which one the data supports. It does
    NOT change the S2 verdict: maxsim lost by 3.06pp at p=2.8e-11 on an identical
    pool and an identical protocol, and that stands whatever the absolute level.

USAGE
    python s6_exp02b_diagnose_gap.py --seeds 3
"""

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s6_paths import resolve, results_dir  # noqa: E402
import s6_exp02_train_maxsim as S2  # noqa: E402

D1B_EPOCH120_R1 = 35.38      # S6_NOISE_PLAN / d1b_audit, 320 positives, 10 seeds
S2_MEAN_HEAD_R1 = 9.27       # this repo's S2 report
S2_MEAN_HEAD_R10 = 33.19


def log_comb(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def kstar(ranks, n_facts, target):
    """Largest K whose expected R@1 still meets `target`.

    E[R@1] is a step function of K, so a target usually sits BETWEEN two K values.
    Report the K, and the bracket (K, K+1) so the resolution is visible: at small K
    one step can be worth 17 pp, and pretending otherwise would fake precision.
    """
    ks = range(2, n_facts + 1)
    best = 1
    prev = 100.0
    for k in ks:
        e = expected_r1_at_k(ranks, n_facts, k) * 100
        if e >= target:
            best = k
            prev = e
        else:
            return best, prev, e
    return best, prev, None


def expected_r1_at_k(ranks, n_facts, k):
    """Exact E[R@1] when the gold is ranked against k-1 uniformly random others.

    gold has rank r (1-indexed). A random subset of k containing gold misses all
    r-1 better facts with probability C(n-r, k-1)/C(n-1, k-1).
    """
    if k <= 1:
        return 1.0
    if k > n_facts:
        k = n_facts
    tot = 0.0
    for r in ranks:
        tot += math.exp(log_comb(n_facts - r, k - 1) - log_comb(n_facts - 1, k - 1))
    return tot / len(ranks)


def main():
    ap = argparse.ArgumentParser(description="S2b: diagnose the 26pp gap")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=20261228)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--snapshots", default="0,1,5,10,30,60,120")
    ap.add_argument("--arms", default="mean_head")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--doc-chunk", type=int, default=128)
    ap.add_argument("--idf-buckets", type=int, default=4096)
    ap.add_argument("--keep-dtype", default="float16", choices=("float16", "float32"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fact-id-field", default="")
    ap.add_argument("--fact-split-field", default="")
    ap.add_argument("--query-id-field", default="")
    ap.add_argument("--query-split-field", default="")
    ap.add_argument("--gold-field", default="")
    ap.add_argument("--qtype-field", default="")
    ap.add_argument("--max-split-disagree", type=float, default=0.0)
    ap.add_argument("--pools", default="5,10,20,50,120,240,480,980")
    ap.add_argument("--self-test", action="store_true",
                    help="check the pool-curve math and the bisection, no data, no training")
    args = ap.parse_args()
    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    # PooledHead carries no maxsim branch: passing "maxsim" here would run mean_head
    # under a maxsim label and produce a number that looks real. Refuse instead.
    allowed = ("mean_head", "idf_head")
    bad = [a for a in args.arms if a not in allowed]
    if bad or not args.arms:
        raise SystemExit(
            "unsupported --arms %s\n"
            "  this diagnostic only re-trains the POOLED heads (%s).\n"
            "  maxsim is late-interaction and lives in s6_exp02_train_maxsim.py;\n"
            "  its epoch curve is not reproducible here without running that script.\n"
            "  Use --arms mean_head (the arm that produced the 35.38%% red flag)."
            % (bad or "(empty)", ", ".join(allowed)))
    if args.self_test:
        return self_test()

    import numpy as np
    inputs = S2.Inputs(args)
    snaps = sorted(set(int(x) for x in args.snapshots.split(",") if x.strip()) | {args.epochs})
    pools = [int(x) for x in args.pools.split(",") if x.strip()]
    nf = len(inputs.facts_ids)
    print("=" * 100)
    print("S2b DIAGNOSE   facts=%d  test positives=%d  arms=%s  seeds=%d"
          % (nf, inputs.gold_report["test"]["positives"], args.arms, args.seeds))
    print("=" * 100)

    # ---------------------------------------------------------------- [1]
    print("\n[1] WHAT D1b MEASURED  (S4's own reference, if it is on this disk)")
    ref = find_ref()
    if ref:
        with open(ref, encoding="utf-8") as f:
            obj = json.load(f)
        print("  file: %s" % ref)
        flat = flatten(obj)
        hits = [k for k in flat if any(w in k.lower() for w in
                                       ("n_cand", "num_cand", "pool", "n_facts", "topk",
                                        "n_eval", "n_query", "n_positive", "recall", "r1"))]
        for k in hits[:40]:
            print("  %-46s %s" % (k, flat[k]))
        if not hits:
            print("  (no pool/candidate field found; keys: %s)" % list(flat)[:20])
        print("  numbers that would identify D1b:")
        for want in (0.2934, 0.4758, 0.3966, 0.6863, 0.354):
            near = [k for k, v in flat.items()
                    if isinstance(v, (int, float)) and abs(float(v) - want) < 5e-3]
            if near:
                print("    %.4f appears at %s" % (want, near[:4]))
    else:
        print("  exp02_metrics_aug_dense.json not found -- the pool question must be")
        print("  answered by the [3] curve alone.")
    print("\n  S4 trainer eval code (grepped, so the pool is read not assumed):")
    tp = resolve("s4_exp02_train_addresser.py", required=False)
    if tp:
        pats = ("argsort", "topk", "top_k", "rank", "recall", "r@", "n_cand",
                "candidates", "hard", "def evaluate", "def eval", "gold")
        n = 0
        for i, line in enumerate(open(tp, encoding="utf-8", errors="replace"), 1):
            low = line.lower()
            if any(p in low for p in pats):
                print("   %5d | %s" % (i, line.rstrip()[:140]))
                n += 1
                if n >= 40:
                    print("   ... truncated")
                    break
    else:
        print("   trainer not found on this disk -- pool size must come from [3]")

    # ---------------------------------------------------------------- [2]
    print("\n[2] EPOCH SWEEP  (mean_head, full %d-fact pool) -- is 120 epochs overfit?" % nf)
    import torch
    seeds = [args.seed_base + i for i in range(args.seeds)]
    curves = {}
    ranks_by_epoch = {}
    for arm in args.arms:
        per_epoch = {}
        rank_sets = {}
        for sd in seeds:
            head, hist = train_with_snapshots(arm, sd, inputs, args, snaps, torch)
            for ep, (val_r1, test_r1, ranks) in hist.items():
                per_epoch.setdefault(ep, []).append((val_r1, test_r1))
                rank_sets.setdefault(ep, []).extend(ranks)
        curves[arm] = per_epoch
        ranks_by_epoch[arm] = rank_sets

    print("  %-10s %-9s %-10s %-10s %s" % ("arm", "epoch", "val R@1", "test R@1", "n seeds"))
    for arm, per_epoch in curves.items():
        for ep in sorted(per_epoch):
            vs = [v for v, _ in per_epoch[ep]]
            ts = [t for _, t in per_epoch[ep]]
            print("  %-10s %-9d %-10.2f %-10.2f %d"
                  % (arm, ep, statistics.fmean(vs) * 100, statistics.fmean(ts) * 100, len(vs)))
        e0 = per_epoch.get(0)
        el = per_epoch.get(args.epochs)
        if e0 and el:
            d = (statistics.fmean([t for _, t in el])
                 - statistics.fmean([t for _, t in e0])) * 100
            ceil = statistics.fmean([v for v, _ in e0] + [t for _, t in e0]) >= 0.995
            if ceil:
                note = ("both epochs are at the ceiling: H2 is untestable on this "
                        "data, not supported by it")
            elif d < -0.5:
                note = "TRAINING HURTS: H2 supported"
            elif d > 0.5:
                note = "training helps but the level is low"
            else:
                note = "training is flat: check loss/gradients, do not read this as H2"
            print("  -> epoch %d minus epoch 0: %+.2f pp  (%s)" % (args.epochs, d, note))

    # ---------------------------------------------------------------- [3]
    print("\n[3] POOL CURVE  (gold rank in the full pool -> exact E[R@1] at pool size K)")
    for arm in args.arms:
        ranks = ranks_by_epoch[arm].get(args.epochs) or []
        if not ranks:
            continue
        ranks = [r for r in ranks if r >= 1]
        print("\n  %s: %d ranked queries, median rank %d, frac at rank 1 %.2f%%"
              % (arm, len(ranks), int(statistics.median(ranks)),
                 100.0 * sum(1 for r in ranks if r == 1) / len(ranks)))
        print("  %-8s %-12s %s" % ("K", "E[R@1]", "note"))
        rows = []
        for k in pools + [nf]:
            e = expected_r1_at_k(ranks, nf, k) * 100
            rows.append((k, e))
            note = ""
            if abs(e - D1B_EPOCH120_R1) < 1.0:
                note = "<-- matches D1b's 35.38%"
            print("  %-8d %-12.2f %s" % (k, e, note))
        ks, e_at, e_next = kstar(ranks, nf, D1B_EPOCH120_R1)
        print("  K reproducing D1b's %.2f%%: %d candidates (E=%.2f%%)"
              % (D1B_EPOCH120_R1, ks, e_at))
        if e_next is not None:
            print("  the next step K=%d drops to %.2f%%, so the answer is bracketed"
                  % (ks + 1, e_next))

    # ---------------------------------------------------------------- [4]
    print("\n" + "=" * 100)
    print("[4] VERDICT  (rules fixed before the numbers were seen)")
    print("=" * 100)
    arm = args.arms[0]
    ranks = ranks_by_epoch[arm].get(args.epochs) or []
    e0 = curves[arm].get(0)
    el = curves[arm].get(args.epochs)
    h2 = False
    if e0 and el:
        d = (statistics.fmean([t for _, t in el]) - statistics.fmean([t for _, t in e0])) * 100
        h2 = d < -0.5
    ks_val = None
    if ranks:
        ks_val, _, _ = kstar(ranks, nf, D1B_EPOCH120_R1)
    # a "pool" smaller than 10 candidates is not a pool: it means the model is
    # near chance and no candidate-set change can explain the gap
    h1 = ks_val is not None and 10 <= ks_val <= 200
    if h1:
        h1_note = "SUPPORTED (a realistic pool size explains it)"
    elif ks_val is not None and ks_val < 10:
        h1_note = ("not supported: K* < 10 means the model is near chance, so no "
                   "pool size explains the gap")
    else:
        h1_note = "not supported"
    print("  H1 pool       : K* = %s candidates would reproduce 35.38%%  -> %s"
          % (ks_val, h1_note))
    print("  H2 overfit    : epoch %d vs epoch 0 delta = %s  -> %s"
          % (args.epochs,
             ("%+.2f pp" % ((statistics.fmean([t for _, t in el])
                             - statistics.fmean([t for _, t in e0])) * 100)) if (e0 and el) else "n/a",
             "SUPPORTED" if h2 else "not supported"))
    print("  H3 recipe     : %s"
          % ("SUPPORTED (neither H1 nor H2 explains it)" if not (h1 or h2) else "not needed"))
    print("\n  WHAT THIS DOES AND DOES NOT CHANGE")
    print("  * S2's verdict does not move. maxsim - mean_head = -3.06 pp, p = 2.8e-11,")
    print("    identical pool, identical protocol, 18 seeds. Threshold is +3.00 pp.")
    print("  * If H1: the ABSOLUTE numbers here and in D1b are different measurements,")
    print("    and no conclusion may mix them. The relative comparison is untouched.")
    print("  * If H2: the 120-epoch fixed protocol is not S4's recipe; S2 measures the")
    print("    arms under THIS protocol, which is what 6.4 decided, but the level is")
    print("    not comparable to S4 and must not be quoted as a regression.")
    return 0


def self_test():
    """The curve and the bisection, checked against cases with known answers."""
    print("=" * 100)
    print("SELF-TEST  (no data, no training)")
    print("=" * 100)
    ok = True
    N = 1000
    cases = {
        "all at rank 1": [1] * N,
        "all at rank 2": [2] * N,
        "uniform 1..N": list(range(1, N + 1)),
        "half top-1, half last": [1] * (N // 2) + [N] * (N // 2),
    }
    for name, ranks in cases.items():
        e_full = expected_r1_at_k(ranks, N, N) * 100
        e10 = expected_r1_at_k(ranks, N, 10) * 100
        e1 = expected_r1_at_k(ranks, N, 1) * 100
        mono = all(expected_r1_at_k(ranks, N, k) >= expected_r1_at_k(ranks, N, k + 1) - 1e-12
                   for k in range(1, 60))
        r1_direct = 100.0 * sum(1 for r in ranks if r == 1) / len(ranks)
        good = abs(e_full - r1_direct) < 1e-6 and abs(e1 - 100.0) < 1e-9 and mono
        ok = ok and good
        print("  %-22s R@1(N)=%6.2f (direct %6.2f)  E@K=10 %6.2f  E@K=1 %6.2f  monotone=%s  %s"
              % (name, e_full, r1_direct, e10, e1, mono, "OK" if good else "FAIL"))
    uni = list(range(1, N + 1))
    print("  uniform ranks: E@K should equal 100/K")
    for k in (2, 5, 10, 25):
        got = expected_r1_at_k(uni, N, k) * 100
        want = 100.0 / k
        good = abs(got - want) < 0.01
        ok = ok and good
        print("    K=%-3d got %6.2f  want %6.2f  %s" % (k, got, want, "OK" if good else "FAIL"))
    # bisection consistency
    print("  K* is a STEP function: the target must sit between E[K*] and E[K*+1]")
    for target in (35.38, 20.0, 50.0):
        k, e_at, e_next = kstar(uni, N, target)
        good = (e_at >= target) and (e_next is None or e_next < target)
        ok = ok and good
        print("    target %5.2f%% -> K*=%-3d  E[K*]=%6.2f%%  E[K*+1]=%s  %s"
              % (target, k, e_at,
                 "n/a" if e_next is None else "%.2f%%" % e_next,
                 "OK" if good else "FAIL"))
    k, e_at, _ = kstar([1] * N, N, 35.38)
    good = k == N
    ok = ok and good
    print("    all rank 1 -> K*=%d (should be N=%d)  %s" % (k, N, "OK" if good else "FAIL"))
    print("\nSELF-TEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def find_ref():
    for n in ("exp02_metrics_aug_dense.json", "exp02_metrics_aug.json"):
        p = resolve(n, required=False) or os.path.join(results_dir(), n)
        if os.path.isfile(p):
            return p
    return ""


def flatten(o, pre=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flatten(v, (pre + "." + k) if pre else k))
    elif isinstance(o, list):
        for i, v in enumerate(o[:6]):
            out.update(flatten(v, "%s[%d]" % (pre, i)))
    else:
        out[pre] = o
    return out


def train_with_snapshots(arm, seed, inputs, args, snaps, torch):
    """(mean_head | idf_head) with full-pool gold RANKS at each snapshot."""
    import numpy as np
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    dev = args.device

    def f32(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype="float32")).to(dev)

    def bl(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

    fX, fM = f32(inputs.facts_X), bl(inputs.facts_M)
    tr = inputs.q["train"]
    qX, qM = f32(tr["X"]), bl(tr["M"])
    te = inputs.q["test"]
    tX, tM = f32(te["X"]), bl(te["M"])
    va = inputs.q["val"]
    vX, vM = f32(va["X"]), bl(va["M"])

    Wf = Wq = Wv = Wt = None
    if arm == "idf_head":
        tb, df, idf = S2.build_idf(inputs.facts_X, inputs.facts_M, args.idf_buckets)
        Wf = f32(S2.weights_for(tb, idf, inputs.facts_lens, inputs.facts_M.shape[1]))
        Wq = f32(S2.weights_for(bucketize(inputs.q["train"]["X"], inputs.q["train"]["lens"],
                                          args.idf_buckets), idf, tr["lens"], tr["M"].shape[1]))
        Wv = f32(S2.weights_for(bucketize(inputs.q["val"]["X"], inputs.q["val"]["lens"],
                                          args.idf_buckets), idf, va["lens"], va["M"].shape[1]))
        Wt = f32(S2.weights_for(bucketize(inputs.q["test"]["X"], inputs.q["test"]["lens"],
                                          args.idf_buckets), idf, te["lens"], te["M"].shape[1]))

    head = S2.PooledHead(inputs.dim, args.proj_dim, torch, torch.nn, arm)
    head.proj.to(dev)
    head.log_scale = torch.nn.Parameter(head.log_scale.to(dev))
    opt = torch.optim.Adam(head.params(), lr=args.lr)

    gold = torch.from_numpy(inputs.gold["train"]).to(dev)
    idx = torch.from_numpy(np.where(inputs.gold["train"] >= 0)[0]).to(dev)
    test_gold = inputs.gold["test"]
    pos = np.where(test_gold >= 0)[0]
    hist = {}

    def snapshot(ep):
        with torch.inference_mode():
            dz, _ = head.encode(fX, fM, Wf)
            qz, _ = head.encode(tX, tM, Wt)
            s = head.score(qz, None, dz, None)[pos].float().cpu().numpy()
            g = test_gold[pos]
            ranks = (1 + (s > s[np.arange(len(g)), g][:, None]).sum(1)).tolist()
            r1 = float(np.mean([r == 1 for r in ranks]))
            vz, _ = head.encode(vX, vM, Wv)
            vs = head.score(vz, None, dz, None)[np.where(inputs.gold["val"] >= 0)[0]]
            vg = inputs.gold["val"][np.where(inputs.gold["val"] >= 0)[0]]
            vr1 = float(np.mean(vs.argmax(1).cpu().numpy() == vg))
        hist[ep] = (vr1, r1, ranks)

    if 0 in snaps:
        snapshot(0)
    n_tr = int(idx.numel())
    for ep in range(1, args.epochs + 1):
        perm = idx[torch.randperm(n_tr)]
        for s0 in range(0, n_tr, args.batch_size):
            bi = perm[s0:s0 + args.batch_size]
            qz, _ = head.encode(qX[bi], qM[bi], None if Wq is None else Wq[bi])
            dz, _ = head.encode(fX, fM, Wf)
            loss = F.cross_entropy(head.score(qz, None, dz, None), gold[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in snaps:
            snapshot(ep)
    return head, hist


def bucketize(X, lens, n_buckets):
    import hashlib
    import numpy as np
    out = []
    for i in range(len(lens)):
        L = int(lens[i])
        b = []
        for j in range(L):
            v = np.ascontiguousarray(X[i, j].astype("float16"))
            b.append(int.from_bytes(hashlib.blake2b(v.tobytes(), digest_size=8).digest(),
                                    "little") % n_buckets)
        out.append(b)
    return out


if __name__ == "__main__":
    sys.exit(main())
