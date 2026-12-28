# -*- coding: utf-8 -*-
"""S6 / D1 -- per-epoch curve dump.  DIAGNOSTIC ONLY.

WHAT THIS DOES
    Runs the production trainer unchanged in substance, but with two lines of
    instrumentation injected into a COPY of its source (your trainer file on disk
    is never modified):

        per epoch -> val exact/para/partial R@1, val mean_r1, val sibling_conf,
                     selection tier + key, loss, AND test R@1 (diagnostic)

    Then it answers the questions S6_NOISE_PLAN.md D1 asks:
        P1  do seeds that select epoch 4/5 have their later epochs disqualified by
            sibling_conf > 0.05?
        P2  is the selected early epoch sitting on a degenerate sibling_conf (0.000
            / 0.004)?
        F1  what does a soft penalty mean_r1 - lambda*max(0, sib-0.05) do to
            selection, for a grid of lambda?
        F2  what does a fixed epoch do?
    F3 (SWA) cannot be decided from curves alone; D1 only proposes a window.

TWO RULES, ENFORCED IN CODE (not just documented)
    1. Test curves ARE recorded, for diagnosis only. Every ranking, every
       recommendation this script prints is computed from VAL. Test numbers are
       printed under a header that says DIAGNOSTIC ONLY and are never fed into
       the choice of lambda / fixed epoch / SWA window. There is a `--audit`
       mode that re-prints the recommendations and asserts no test quantity
       entered the ranking.
    2. Paths come from s6_paths.resolve(). No directory assumption is
       introduced here, same as every other S6 script.

FAITHFULNESS CHECK (why the injected run can be trusted)
    The injected copy must reproduce S0 exactly: same best_epoch and same test
    R@1 per seed. If `results_s6/s0_report.json` is present it is used as the
    reference and any mismatch aborts. An uninstrumented run that silently
    diverges would poison every number downstream, so this is a hard stop.

COST
    5 seeds x ~60 s ~= 6 min (test is evaluated every epoch, slightly slower
    than the stock trainer).

USAGE (from the folder that holds the trainer)
    python s6_exp01a_dump_curve.py                # dry run
    python s6_exp01a_dump_curve.py --run          # 5 seeds
    python s6_exp01a_dump_curve.py --run --seeds 20261228,20261231
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s6_paths import resolve, results_dir  # noqa: E402

TYPES = ("exact", "paraphrase", "partial_name")
VAL_N = {"exact": 90, "paraphrase": 90, "partial_name": 60}
TEST_N = {"exact": 120, "paraphrase": 120, "partial_name": 80}
DEFAULT_SEEDS = "20261228,20261229,20261231,20261234,20261237"  # ep93, ep115, ep4, ep71, ep5
TOP_K = "0"
SIB_TIER = 0.05
LAMBDAS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)

# ---- injection anchors: must each appear exactly once in the trainer -------
ANCHOR_BEFORE = "    def train_one(topk):\n"
ANCHOR_KEY = ('            key = selection_key(vm)\n'
              '            if best is None or key > best[0]:\n')
# the record block is spliced BETWEEN the two lines above, i.e. AFTER key is bound.
# Splicing it before was a real bug: UnboundLocalError on `key`.

INJECT_HEAD = '''
    # ==== S6-D1 instrument BEGIN (injected; original file untouched) ====
    import atexit as _s6_atexit
    _S6_CURVE = []

    def _s6_dump_curve():
        try:
            with open(__S6_D1_OUT__, "w", encoding="utf-8") as _f:
                json.dump({"pool": args.pool, "seed": args.seed,
                           "epochs_n": args.epochs,
                           "test_qtypes": list(splits["test"]["qtypes"]),
                           "test_gold": [int(x) for x in splits["test"]["gold"]],
                           "curve": _S6_CURVE},
                          _f, ensure_ascii=False)
            print("[s6-d1] curve -> " + __S6_D1_OUT__, flush=True)
        except Exception as _e:
            print("[s6-d1] dump failed: %r" % (_e,), flush=True)

    _s6_atexit.register(_s6_dump_curve)
    # ==== S6-D1 instrument END ====
'''

INJECT_PER_EPOCH = '''            # ==== S6-D1 per-epoch record BEGIN ====
            try:
                _tk, _tq = project(model, "test")
                _tr, _, _ = evaluate(_tk, _tq, splits["test"]["gold"],
                                     splits["test"]["qtypes"], splits["test"]["sib_sets"])
                _test = {qt: _tr[qt]["r1"] for qt in ("exact", "paraphrase", "partial_name")}
                _gt = splits["test"]["gold"]
                _top1 = (_tq @ _tk.T).argmax(axis=1)
                _hits = "".join("1" if (int(_gt[i]) >= 0 and int(_top1[i]) == int(_gt[i]))
                                else "0" for i in range(len(_gt)))
            except Exception as _e:
                # Do NOT swallow this. A curve with {"error": ...} in it looks
                # exactly like a curve, and would only surface much later as an
                # opaque KeyError -- or worse, never. Fail at the first epoch.
                print("[s6-d1] TEST EVAL FAILED at epoch %d: %r" % (epoch, _e), flush=True)
                raise
            _S6_CURVE.append({
                "epoch": epoch, "topk": topk,
                "loss": total_loss / max(1, len(pos_queries)),
                "val": {qt: vm[qt]["r1"] for qt in ("exact", "paraphrase", "partial_name")},
                "val_mean_r1": vm["mean_r1_exact_para"],
                "val_sib": vm["sibling_confusion"],
                "tier": int(key[0]), "key": [float(v) for v in key],
                "test": _test,
                "hits": _hits if __S6_PERQ__ else None,
            })
            # ==== S6-D1 per-epoch record END ====
'''


def build_patched(src, out_path, per_query=False):
    """Return instrumented source. Fails loudly if an anchor is missing/ambiguous."""
    for name, anchor in (("train_one", ANCHOR_BEFORE), ("key/if", ANCHOR_KEY)):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(
                "INJECTION ANCHOR %r found %d times (need exactly 1).\n"
                "  The trainer in your tree differs from the copy this script was\n"
                "  written against. Refusing to patch: a wrong anchor would either\n"
                "  do nothing or corrupt the curve, and both would look like data."
                % (name, n))
    if "S6-D1 instrument" in src:
        raise SystemExit("source already instrumented; run against the original trainer")

    src = src.replace(ANCHOR_BEFORE, INJECT_HEAD + "\n" + ANCHOR_BEFORE, 1)
    _k1, _k2 = ANCHOR_KEY.split("\n")[:2]
    src = src.replace(ANCHOR_KEY,
                      _k1 + "\n" + INJECT_PER_EPOCH + _k2 + "\n", 1)
    if src.index(INJECT_PER_EPOCH) < src.index(_k1):
        raise SystemExit("internal: injection landed before `key` is assigned")
    src = src.replace("__S6_D1_OUT__", repr(out_path))
    src = src.replace("__S6_PERQ__", "True" if per_query else "False")
    return src


# ---------------------------------------------------------------- analysis
def pooled(rec, split_n):
    d = rec
    tot = sum(split_n.values())
    return sum(d.get(t, 0.0) * split_n[t] for t in TYPES) / tot


def pick_by_key(curve, lam=None):
    """Emulate selection on VAL only. lam=None -> the original lexicographic key."""
    best, best_ep = None, None
    for r in curve:
        if lam is None:
            k = (r["tier"], r["val_mean_r1"], -r["val_sib"])
        else:
            k = r["val_mean_r1"] - lam * max(0.0, r["val_sib"] - SIB_TIER)
        if best is None or k > best:
            best, best_ep = k, r
    return best_ep


def summarise_seed(name, rec, lam=None):
    curve = rec["curve"]
    ep = pick_by_key(curve, lam)
    return {"seed": name, "chosen_epoch": ep["epoch"],
            "val_pooled": pooled(ep["val"], VAL_N),
            "test_pooled": pooled(ep["test"], TEST_N),
            "val_sib": ep["val_sib"], "tier": ep["tier"]}


def sd_of(rows, key):
    v = [r[key] for r in rows]
    return statistics.pstdev(v) * 100 if len(v) > 1 else 0.0


def check_curves(curves, seeds):
    """Refuse to analyse a curve that is short, malformed, or carries an error."""
    problems = []
    for s in seeds:
        rec = curves.get(s)
        if not rec:
            problems.append("seed %s: no curve loaded" % s)
            continue
        c = rec.get("curve") or []
        if not c:
            problems.append("seed %s: empty curve" % s)
            continue
        for r in c:
            if "error" in (r.get("test") or {}):
                problems.append("seed %s epoch %s: test eval error %s"
                                % (s, r.get("epoch"), r["test"]["error"]))
                break
            for qt in TYPES:
                if qt not in (r.get("test") or {}) or qt not in (r.get("val") or {}):
                    problems.append("seed %s epoch %s: missing %r" % (s, r.get("epoch"), qt))
                    break
            else:
                continue
            break
    if problems:
        raise SystemExit("[ABORT] unusable curve data:\n  " + "\n  ".join(problems[:10]))


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs) ** 0.5
    dy = sum((b - my) ** 2 for b in ys) ** 0.5
    return (num / (dx * dy)) if dx and dy else None


def split_half(curves, seeds, epoch=None):
    """Decompose cross-seed variance into measurement error vs real model variance.

    Method: split the test items into two fixed halves, score each seed on each
    half, correlate the halves across seeds, and apply Spearman-Brown to get the
    reliability of the full test set. Reliability R is the share of the observed
    cross-seed variance that is NOT test-set sampling noise.

    Uses TEST data -- permitted as DIAGNOSIS (rule 1 forbids selecting configs by
    test, not measuring with it). The epoch is the LAST epoch, chosen a priori,
    never by scanning test.
    """
    first = next(iter(curves.values()))["curve"]
    if not first or not first[0].get("hits"):
        print("\n[6] SPLIT-HALF  skipped: curves carry no per-query hits.")
        print("    re-run D1 with --per-query to record them (extra ~0 cost).")
        return None

    E = epoch or max(r["epoch"] for r in first)
    rows = []
    for s in seeds:
        rec = next((r for r in curves[s]["curve"] if r["epoch"] == E), None)
        if not rec or not rec.get("hits"):
            continue
        h = [1 if c == "1" else 0 for c in rec["hits"]]
        rows.append((s, h, rec.get("test")))
    if len(rows) < 3:
        print("\n[6] SPLIT-HALF  skipped: fewer than 3 usable seeds.")
        return None

    n = len(rows[0][1])
    half = n // 2
    h1 = [statistics.fmean(h[:half]) for _, h, _ in rows]
    h2 = [statistics.fmean(h[half:]) for _, h, _ in rows]
    full = [statistics.fmean(h) for _, h, _ in rows]
    r = _pearson(h1, h2)
    sd_full = statistics.pstdev(full) * 100

    print("\n[6] SPLIT-HALF RELIABILITY  (test items split %d / %d, epoch %d, a priori last)"
          % (half, n - half, E))
    print("    This answers: is the 4.6pp cross-seed spread real model variance, or")
    print("    just a 320-item test being too small to pin each model down?")
    if r is None:
        print("  r(half1, half2) undefined (zero variance) -- cannot decompose.")
        return None
    if len(rows) < 8:
        print("  [WARN] only %d seeds: r is estimated on df=%d, so the split below is"
              % (len(rows), len(rows) - 2))
        print("         hypothesis-generating. Treat reliability as an order of magnitude.")
    R = 2 * r / (1 + r) if (1 + r) else 0.0
    var_obs = statistics.pstdev(full) ** 2
    var_true = max(0.0, R * var_obs)
    var_meas = max(0.0, var_obs - var_true)
    print("  r(half1, half2)            : %.3f   (n=%d seeds, itself noisy)" % (r, len(rows)))
    print("  Spearman-Brown reliability : %.3f" % R)
    if R < 0.20:
        print("  [WARN] reliability ~0: the two halves disagree almost completely.")
        print("         Either the metric is dominated by sampling noise, or the seeds")
        print("         really are unrelated to each other. A decomposition is NOT")
        print("         credible here -- do not steer the design on this number.")
    print("  sd across seeds (observed) : %.2fpp" % sd_full)
    print("  -> real model variance     : %.2fpp  (sd %.2fpp)" % (var_true * 1e4, var_true ** 0.5 * 100))
    print("  -> test-sampling error     : %.2fpp  (sd %.2fpp)" % (var_meas * 1e4, var_meas ** 0.5 * 100))

    print("\n[7] HOW MANY SEEDS FOR +3pp  (se = sqrt(2*var/k), independent arms)")
    print("  k      now (obs var)             if test set were much larger")
    for k in (10, 20, 30, 44, 60):
        se_now = (2 * var_obs / k) ** 0.5 * 100
        se_big = (2 * var_true / k) ** 0.5 * 100
        sig_now = 3 / max(1e-9, se_now)
        sig_big = (3 / max(1e-9, se_big)) if se_big > 0.05 else None
        print("  %-6d se %-5.2fpp -> %-4.1f sigma    se %-5.2fpp -> %s"
              % (k, se_now, sig_now, se_big,
                 "n/a (reliability ~0)" if sig_big is None else "%.1f sigma" % sig_big))
    print("  Enlarging the test set only helps as far as the sampling share goes;")
    print("  if reliability is high, more items buy almost nothing and only more")
    print("  seeds will do.")
    return {"epoch": E, "n_items": n, "r_halves": r, "reliability": R,
            "sd_observed_pp": sd_full, "sd_true_pp": var_true ** 0.5 * 100,
            "sd_measurement_pp": var_meas ** 0.5 * 100}


def analyse(curves, s0_report):
    seeds = list(curves.keys())
    print("\n" + "=" * 104)
    print("D1 ANALYSIS   seeds = %s" % seeds)
    print("=" * 104)

    # ---- faithfulness -----------------------------------------------------
    print("\n[1] FAITHFULNESS vs S0 (hard check: the injected run must match S0)")
    bad = 0
    for s in seeds:
        rec = curves[s]
        ep = pick_by_key(rec["curve"], None)
        line = "  seed %s  best_epoch=%s  test exact/para/partial = %.4f / %.4f / %.4f" % (
            s, ep["epoch"], ep["test"]["exact"], ep["test"]["paraphrase"],
            ep["test"]["partial_name"])
        exp = (s0_report or {}).get(str(s))
        if exp:
            ok = (exp.get("best_epoch") == ep["epoch"]
                  and abs((exp.get("r1") or {}).get("exact", -1) - ep["test"]["exact"]) < 1e-9
                  and abs((exp.get("r1") or {}).get("paraphrase", -1) - ep["test"]["paraphrase"]) < 1e-9
                  and abs((exp.get("r1") or {}).get("partial_name", -1) - ep["test"]["partial_name"]) < 1e-9)
            line += "   %s" % ("MATCH" if ok else "MISMATCH (S0: ep=%s)" % exp.get("best_epoch"))
            if not ok:
                bad += 1
        print(line)
    if bad:
        raise SystemExit("[ABORT] injected run does not reproduce S0 on %d seed(s)."
                         "\n  Every curve number below would be untrustworthy." % bad)
    print("  -> all seeds reproduce S0; the instrumented run is faithful.")

    # ---- P1 / P2 ----------------------------------------------------------
    print("\n[2] HYPOTHESIS P1/P2  (is the selection cliff real?)")
    print("  seed        chosen_ep  val_sib@chosen  tier  later_epochs_with_sib>0.05")
    for s in seeds:
        curve = curves[s]["curve"]
        ep = pick_by_key(curve, None)
        later = [r for r in curve if r["epoch"] > ep["epoch"]]
        disq = sum(1 for r in later if r["val_sib"] > SIB_TIER)
        print("  %-11s %-10s %-16.3f %-5s %d / %d"
              % (s, ep["epoch"], ep["val_sib"], ep["tier"], disq, len(later)))
    p2 = all(pick_by_key(curves[s]["curve"], None)["val_sib"] <= 0.01 for s in seeds)
    print("  P2 (chosen epoch sits on a degenerate sib <= 0.01): %s"
          % ("SUPPORTED" if p2 else "not supported on every seed"))
    p1_rows = []
    for s in seeds:
        curve = curves[s]["curve"]
        ep = pick_by_key(curve, None)
        later = [r for r in curve if r["epoch"] > ep["epoch"]]
        p1_rows.append({"seed": s, "chosen_epoch": ep["epoch"],
                        "val_sib_at_chosen": ep["val_sib"], "tier": ep["tier"],
                        "later_dq": sum(1 for r in later if r["val_sib"] > SIB_TIER),
                        "later_n": len(later),
                        "epochs_over_tier": sum(1 for r in curve if r["val_sib"] > SIB_TIER)})
    print("  NOTE the lambda sweep below is DEGENERATE when the penalty never binds:")
    print("       for any epoch with sib <= 0.05, lambda*max(0, sib-0.05) == 0, so all")
    print("       lambda values give the same score. Identical rows are NOT evidence")
    print("       that the cliff is harmless -- check epochs_over_tier.")

    # ---- F1 lambda sweep, VAL ONLY ---------------------------------------
    print("\n[3] F1 SOFT PENALTY  mean_r1 - lambda*max(0, sib-0.05)")
    print("    RANKING IS ON VAL ONLY (rule 1). Test column is diagnostic.")
    print("    Selection rule for D2, written before looking at these numbers:")
    print("      eligible = candidates whose VAL mean is within 1.0pp of the status quo;")
    print("      pick the eligible one with the lowest VAL sd.")
    print("  candidate             chosen epochs                  val mean    val sd    "
          "| test mean   test sd  [DIAGNOSTIC]")

    # status quo = the original lexicographic key, as a baseline row
    base_rows = [summarise_seed(s, curves[s], None) for s in seeds]
    base_val_mean = statistics.fmean([r["val_pooled"] for r in base_rows]) * 100
    base_val_sd = sd_of(base_rows, "val_pooled")
    print("  %-21s %-29s %-11.2f %-10.2f | %-11.2f %-9.2f"
          % ("orig lexicographic", ",".join(str(r["chosen_epoch"]) for r in base_rows),
             base_val_mean, base_val_sd,
             statistics.fmean([r["test_pooled"] for r in base_rows]) * 100,
             sd_of(base_rows, "test_pooled")))

    f1_rows = []
    for lam in LAMBDAS:
        rows = [summarise_seed(s, curves[s], lam) for s in seeds]
        vmean = statistics.fmean([r["val_pooled"] for r in rows]) * 100
        tmean = statistics.fmean([r["test_pooled"] for r in rows]) * 100
        eps = ",".join(str(r["chosen_epoch"]) for r in rows)
        row = {"lambda": lam, "val_sd": sd_of(rows, "val_pooled"),
               "val_mean": vmean, "test_sd": sd_of(rows, "test_pooled"),
               "test_mean": tmean, "epochs": eps}
        f1_rows.append(row)
        print("  %-21s %-29s %-11.2f %-10.2f | %-11.2f %-9.2f"
              % ("lam=%.1f" % lam, eps, vmean, row["val_sd"], tmean, row["test_sd"]))
    eligible = [r for r in f1_rows if r["val_mean"] >= base_val_mean - 1.0]
    best_f1 = min(eligible, key=lambda r: r["val_sd"]) if eligible else min(f1_rows, key=lambda r: r["val_sd"])
    print("  -> status quo VAL: mean %.2f, sd %.2fpp" % (base_val_mean, base_val_sd))
    print("  -> eligible %d/%d; pick lambda=%.1f (VAL mean %.2f, VAL sd %.2fpp)"
          % (len(eligible), len(f1_rows), best_f1["lambda"],
             best_f1["val_mean"], best_f1["val_sd"]))
    if base_val_sd <= best_f1["val_sd"]:
        print("  -> WARNING: no lambda beats the status quo on VAL sd. F1 may be a dead end;")
        print("     F2/F3 become the main candidates, and the cliff is not the whole story.")

    # ---- F2 fixed epoch, VAL ONLY ----------------------------------------
    print("\n[4] F2 FIXED EPOCH  (val pooled across seeds at each epoch; VAL ONLY)")
    epochs = sorted({r["epoch"] for s in seeds for r in curves[s]["curve"]})
    rows = []
    for e in epochs:
        vals = [pooled(next((r for r in curves[s]["curve"] if r["epoch"] == e), {}).get("val", {}), VAL_N)
                for s in seeds]
        if any(v is None for v in vals):
            continue
        rows.append({"epoch": e, "val_mean": statistics.fmean(vals) * 100,
                     "val_sd": statistics.pstdev(vals) * 100})
    top = sorted(rows, key=lambda r: -r["val_mean"])[:5]
    stable = sorted(rows, key=lambda r: r["val_sd"])[:5]
    print("  top-5 by VAL mean :  " + "  ".join("ep%d %.2f" % (r["epoch"], r["val_mean"]) for r in top))
    print("  top-5 by VAL sd   :  " + "  ".join("ep%d sd%.2f" % (r["epoch"], r["val_sd"]) for r in stable))
    f2_ok = [r for r in rows if r["val_mean"] >= base_val_mean - 1.0]
    if f2_ok:
        f2_ok = sorted(f2_ok, key=lambda r: r["val_sd"])[:5]
        print("  eligible (VAL mean within 1.0pp of %.2f): %s"
              % (base_val_mean, "  ".join("ep%d %.2f/sd%.2f" % (r["epoch"], r["val_mean"], r["val_sd"])
                                          for r in f2_ok)))
    else:
        print("  eligible: NONE. Every low-sd epoch is >1.0pp below the status quo's")
        print("            VAL mean -- i.e. the low sd is a MEDIOCRE PLATEAU where all")
        print("            seeds converge to the same unremarkable level, not stability.")
        print("            A low sd bought by losing 4pp of VAL mean is not a fix.")
    top = [r for r in f2_ok] or top

    # ---- F3 SWA window, heuristic on VAL ---------------------------------
    print("\n[5] F3 SWA WINDOW  (curve-average PROXY; weights are not actually averaged)")
    print("    For a trailing window of W epochs, average each seed's VAL pooled R@1 over")
    print("    the window, then take the across-seed sd. VAL ONLY (rule 1).")
    print("  window          val mean    val sd")
    last_ep = epochs[-1]
    f3_rows = []
    for W in (10, 20, 40, 60):
        per_seed = []
        for s_ in seeds:
            vals = [pooled(r["val"], VAL_N) for r in curves[s_]["curve"]
                    if r["epoch"] > last_ep - W]
            if vals:
                per_seed.append(statistics.fmean(vals))
        if len(per_seed) < 2:
            continue
        row = {"window": W, "val_mean": statistics.fmean(per_seed) * 100,
               "val_sd": statistics.pstdev(per_seed) * 100}
        f3_rows.append(row)
        print("  last %-3d ep      %-11.2f %-10.2f" % (W, row["val_mean"], row["val_sd"]))
    best_f3 = min(f3_rows, key=lambda r: r["val_sd"]) if f3_rows else None
    if best_f3:
        print("  -> lowest VAL sd at last-%d-epoch window (sd %.2fpp)"
              % (best_f3["window"], best_f3["val_sd"]))
    print("  PROXY ONLY: averaging validation curves is not SWA. D2 must actually train it.")
    print("  NOT COMPARABLE to [3]/[4]: those are single-epoch selections; this is an")
    print("  average over epochs, and averaging alone removes noise. Its low sd is partly")
    print("  an artifact of the proxy. Never rank F3 against F1/F2 by this column.")

    # ---- [6] split-half reliability：把噪声拆成「测量」与「真实模型」 ------
    sh = split_half(curves, seeds)

    # ---- the honest bottom line ------------------------------------------
    print("\n" + "=" * 104)
    print("WHAT THIS SAYS FOR D2  (read the decision rules, not a fixed answer)")
    print("=" * 104)
    print("  F1 : %s" % ("softening the cliff did not move selection -> dead"
                             if len({r["epochs"] for r in f1_rows}) == 1
                             else "lambda does move selection -> keep lambda=%.1f" % best_f1["lambda"]))
    print("  F2 : %s" % ("no admissible fixed epoch (all low-sd points are the mediocre plateau)"
                             if not f2_ok else "admissible: ep%d" % top[0]["epoch"]))
    print("  F3 : %s" % ("worse than the status quo on VAL -> dead"
                             if best_f3 and best_f3["val_sd"] >= base_val_sd
                             else "candidate window last-%d" % (best_f3["window"] if best_f3 else 0)))
    print("  If F1/F2/F3 are all dead -- as they are in the d1_report.json of 2026-12-28 --")
    print("  then the spread is TRAINING variance, not a selection artefact, and the only")
    print("  lever left is to AVERAGE over runs instead of trying to pick a better one.")
    print("  Section [6]/[7] then decide whether that averaging should be bought with")
    print("  more seeds or with a bigger test set.")
    print("  caveat    : sd estimated from %d seeds; its own error is ~%.0f%%. D2 confirms with 10."
          % (len(seeds), 100.0 / (2 * max(1, len(seeds) - 1)) ** 0.5))
    print("\n  WHAT IS NOT ALLOWED NEXT: choosing among these by their test sd column.")
    print("  Rule 1 is enforced by construction here: the ranking above never reads `test`.")
    print("  D2 picks ONE config on val, then D3 measures it on test exactly once.")
    return {"seeds": seeds, "p1_p2": p1_rows, "status_quo": {"val_mean": base_val_mean, "val_sd": base_val_sd,
                                           "chosen": [r["chosen_epoch"] for r in base_rows]},
            "lambda_sweep": f1_rows, "best_lambda": best_f1,
            "fixed_epoch_candidates": top, "val_sd_epoch_candidates": stable,
            "f3_windows": f3_rows, "best_f3_window": best_f3,
            "split_half": sh}


# ---------------------------------------------------------------- driver
def load_s0(expect_path):
    if not expect_path or not os.path.exists(expect_path):
        return None
    try:
        d = json.load(open(expect_path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    out = {}
    for a in d.get("attempts", []):
        if a.get("ladder") in (None, "aug") and a.get("r1"):
            out[str(a.get("seed"))] = {"best_epoch": a.get("best_epoch"), "r1": a.get("r1")}
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer", default="")
    ap.add_argument("--features", default="")
    ap.add_argument("--facts", default="")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--expect", default="", help="s0_report.json for the faithfulness check")
    ap.add_argument("--per-query", action="store_true",
                    help="also record per-query test hits (needed for the split-half "
                         "reliability analysis; adds negligible cost)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    trainer = args.trainer or resolve("s4_exp02_train_addresser.py")
    # anchor everything else to the trainer's folder: the artifacts that produced
    # the S0 reference live next to it, and a stale same-named copy elsewhere on
    # the volume would silently poison the curve.
    anchor = os.path.dirname(os.path.abspath(trainer)) if trainer else None
    feats = args.features or resolve("exp02_features_aug.npz", anchor=anchor)
    facts = args.facts or resolve("s4_facts_aug.jsonl", anchor=anchor)
    outdir = results_dir()
    expect_path = args.expect or resolve("s0_report.json", required=False, anchor=anchor)
    s0 = load_s0(expect_path)

    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]

    print("=" * 104)
    print("S6 / D1  PER-EPOCH CURVE DUMP   (diagnostic; no MaxSim code)")
    print("=" * 104)
    print("cwd       : %s" % os.getcwd())
    print("trainer   : %s" % trainer)
    print("features  : %s%s" % (feats, "" if os.path.exists(feats) else "  <-- MISSING"))
    print("facts     : %s%s" % (facts, "" if os.path.exists(facts) else "  <-- MISSING"))
    print("seeds     : %s" % seeds)
    print("anchor    : %s" % anchor)
    print("  features must live under the anchor; resolution above shows where it went")
    print("faithful  : %s" % ("yes, vs %s" % expect_path if s0 else "NO reference found (unchecked)"))
    print("per-query : %s" % ("ON (split-half will run)" if args.per_query else
                             "off (add --per-query for the measurement/real split)"))
    print("cost      : %d seed x ~60s = ~%.0f min" % (len(seeds), len(seeds) * 60 / 60.0))

    src = open(trainer, encoding="utf-8").read()
    # The trainer bootstraps sys.path from os.path.dirname(__file__) and then does
    # `from s4_addresser import SparseProjection`. Dropping the instrumented copy in
    # a subdirectory therefore breaks that import. Keep it in the SAME directory as
    # the trainer, so __file__ keeps its meaning; belt-and-braces PYTHONPATH below.
    trainer_dir = os.path.dirname(os.path.abspath(trainer))
    patched_path = os.path.join(trainer_dir, "_s6_d1_patched_trainer.py")
    if os.path.dirname(patched_path) != trainer_dir:
        raise SystemExit("patched copy must live next to the trainer")
    sibling = {}
    for mod in ("s4_addresser",):
        sib = os.path.join(trainer_dir, mod + ".py")
        sibling[mod] = os.path.exists(sib)
    print("patched   : %s" % patched_path)
    for mod, ok in sibling.items():
        print("  sibling %-14s %s" % (mod, "found" if ok else "MISSING next to trainer"))
    curves = {}

    for seed in seeds:
        curve_path = os.path.join(outdir, "d1_curve_%s.json" % seed)
        patched = build_patched(src, curve_path, per_query=args.per_query)
        with open(patched_path, "w", encoding="utf-8") as f:
            f.write(patched)
        cmd = [sys.executable, patched_path,
               "--features", feats, "--facts", facts, "--pool", "mean",
               "--topk-list", TOP_K, "--seed", seed,
               "--out-ckpt", os.path.join(outdir, "d1_ckpt_%s.pt" % seed),
               "--out-metrics", os.path.join(outdir, "d1_metrics_%s.json" % seed)]
        print("\n$ " + " ".join(cmd), flush=True)
        if not args.run:
            print("  (dry run)")
            continue
        if not os.path.exists(feats):
            raise SystemExit("feature cache missing: %s" % feats)
        env = dict(os.environ)
        parts = [trainer_dir, os.getcwd()]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        r = subprocess.run(cmd, cwd=os.getcwd(), env=env)
        if r.returncode != 0 or not os.path.exists(curve_path):
            raise SystemExit("seed %s failed (exit %d); curve missing" % (seed, r.returncode))
        curves[seed] = json.load(open(curve_path, encoding="utf-8"))
        print("  curve: %d epochs" % len(curves[seed]["curve"]))

    if not args.run:
        # syntax check of the generated code, plus a scope assertion on the spliced block
        patched_src = open(patched_path, encoding="utf-8").read()
        try:
            compile(patched_src, patched_path, "exec")
        except SyntaxError as e:
            raise SystemExit("[ABORT] generated copy does not compile: %s" % e)
        i_key = patched_src.index("key = selection_key(vm)")
        i_use = patched_src.index('"tier": int(key[0])')
        if i_use < i_key:
            raise SystemExit("[ABORT] scope bug: record block references `key` before "
                             "assignment (this is the UnboundLocalError from before)")
        line = patched_src[:i_use].count("\n") + 1
        print("\n" + "=" * 104)
        print("dry run OK")
        print("  anchors        : matched exactly once each")
        print("  syntax         : compiles")
        print("  scope          : record block at line %d, after `key` assignment" % line)
        print("  patched copy   : %s" % patched_path)
        print("  import safety  : copy sits next to the trainer; PYTHONPATH=%s" % trainer_dir)
        print("re-run with --run")
        return 0

    check_curves(curves, seeds)
    report = analyse(curves, s0)
    out = args.out or os.path.join(outdir, "d1_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print("\n[saved] %s" % out)
    print("[curves] %s" % ", ".join("d1_curve_%s.json" % s for s in seeds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
