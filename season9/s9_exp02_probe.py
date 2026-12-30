#!/usr/bin/env python3
"""S9 exp02: main-arm evaluation (S9_PREREG sections 5/6 + Amendment 0
A0.2/A0.4/A0.5/A0.6 + Amendment 0.1). Selection-only: no generation, no TTFT.

Frozen parser: exp06 L1/L2/L3 retrained by the identical exp06 procedure
(train pairs from TRAIN-split facts, zero-init logreg); tau=0.70, delta=0.20
are the G0-verified frozen constants (no recalibration here).
Gates per cell: G1 answerable joint accuracy >=95% (n=200);
G2 sibling 50/50 AND unknown 25/25 AND deleted 25/25;
G3 per tier: fallback entity rate <=5% AND A_actual <=14.12 B/fact under the
S8 section-4 full formula (format overflow => G3 FAIL with reason, never a
crash). Season PASS iff G0 (exp00) passed and all 12 cells pass G1/G2/G3;
otherwise OOD_BOUNDARY_FAIL with the first failing (cell, gate) coordinate.

    python s9_exp02_probe.py --probe
    python s9_exp02_probe.py --smoke-limit 5
    python s9_exp02_probe.py
"""
import argparse
import hashlib
import json
import math
import os
import random
import struct
import sys
from collections import Counter, defaultdict

import numpy as np

RESULTS_DIR = "results_s9"
SEED = 20261228
TAU, DELTA = 0.70, 0.20
EXPECTED_EXP06_MD5 = "445dc13d6acebdc70c989d990a840417"
G1_MIN = 0.95
G3_FALLBACK_MAX = 0.05
G3_A_MAX = 14.12
TIERS = ["T0", "T1", "T2", "T3"]
QS = ["Q0", "Q1", "Q2"]


def load_jsonl(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [json.loads(l) for l in f if l.strip()]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_mods():
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if base not in sys.path:
            sys.path.insert(0, base)
    import s7_exp06_stage1_parser as s1
    import s8_exp02_stage1_factorial as s8s1
    return s1, s8s1


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, cen - half), min(1.0, cen + half)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def boot_diff_ci(x, y):
    rng = np.random.default_rng(SEED)
    xa, ya = np.array(x, dtype=float), np.array(y, dtype=float)
    diffs = []
    for _ in range(10000):
        idx = rng.integers(0, len(xa), len(xa))
        diffs.append(xa[idx].mean() - ya[idx].mean())
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def tier_coded_stats(tier_rows, s8s1):
    ents = sorted({r["entity"] for r in tier_rows})
    parsed = [s8s1.parse_entity(e) for e in ents]
    okp = [x for x in parsed if x]
    counts = {
        "prefixes": len({x[0] for x in okp}),
        "nouns": len({x[2] for x in okp}),
        "markers": len({x[1] for x in okp} | {x[3] for x in okp}),
        "fallback_entities": sum(1 for x in parsed if x is None),
    }
    fb_set = {e for e, x in zip(ents, parsed) if x is None}
    fb_slots = sum(1 for r in tier_rows if r["entity"] in fb_set)
    st = {
        "table_counts": counts,
        "fallback_entities": counts["fallback_entities"],
        "fallback_entity_rate": counts["fallback_entities"] / len(ents),
        "fallback_slots": fb_slots,
        "fallback_slot_rate": fb_slots / len(tier_rows),
        "roundtrip_equal": None, "a_bytes": None, "a_per_fact": None,
        "format_overflow": None, "components": None,
        "pass": False, "reason": None,
    }
    try:
        coded = s8s1.CodedRegistry(tier_rows)
        st["roundtrip_equal"] = coded.decode_slots() == [
            (r["entity"], r["attr"]) for r in tier_rows]
        st["a_bytes"] = coded.a_bytes()
        st["a_per_fact"] = coded.a_bytes() / len(tier_rows)
        st["components"] = coded.components
    except Exception as exc:
        st["format_overflow"] = "%s: %s" % (type(exc).__name__, exc)
    if st["format_overflow"] is not None:
        st["reason"] = "format_overflow (frozen-format bound exceeded)"
    elif st["fallback_entity_rate"] > G3_FALLBACK_MAX:
        st["reason"] = "fallback_entity_rate %.4f > %.2f" % (
            st["fallback_entity_rate"], G3_FALLBACK_MAX)
    elif st["a_per_fact"] is None or st["a_per_fact"] > G3_A_MAX:
        st["reason"] = "A_per_fact %s > %.2f" % (st["a_per_fact"], G3_A_MAX)
    else:
        st["pass"] = True
    return st, fb_set


def train_frozen_model(s1, facts_path):
    facts = load_jsonl(facts_path)
    train_reg = s1.Registry([f for f in facts if f.get("split") == "train"])
    rng = random.Random(s1.SEED)  # exp06 SEED=20261229, identical procedure
    pairs = s1.gen_pairs(train_reg.facts, train_reg, rng, "train")
    X = np.array([p_[0] for p_ in pairs], dtype=float)
    y = [p_[1] for p_ in pairs]
    return s1.train_logreg(X, y)


def evaluate(args, s1, model, reg_full, tier_rows_by_slot, items, limit):
    """items: cells.jsonl rows for one (tier,q) cell (already limit-filtered
    by caller for smoke). Returns (records, cell_summary_without_g3)."""
    records = []
    by_kind = defaultdict(list)
    for r in items:
        by_kind[r["kind"]].append(r)

    def resolve_on(rec, reg):
        return s1.resolve(rec["text"], rec.get("context_text"), reg,
                          model, TAU, DELTA)

    for rec in by_kind.get("answerable", []):
        r = resolve_on(rec, reg_full)
        ok = bool(r["state"] == "FOUND" and
                  r.get("pred_slot_id") == rec["gold_slot_id"])
        records.append({**{k: rec[k] for k in ("tier", "q", "kind", "item_id",
                                                "qtype", "gold_slot_id",
                                                "gold_entity", "gold_attr")},
                        "correct": ok, "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id"),
                        "pred_entity": r.get("pred_entity")})
    loo_cache = {}

    def loo_reg(forbidden_slot_id):
        if forbidden_slot_id not in loo_cache:
            rows = [x for x in tier_rows_by_slot.values()
                    if x["slot_id"] != forbidden_slot_id]
            # tier_rows_by_slot values carry slot_id; rebuild by filtering
            loo_cache[forbidden_slot_id] = s1.Registry(rows)
        return loo_cache[forbidden_slot_id]

    for kind in ("sibling_static", "unknown", "deleted"):
        for rec in by_kind.get(kind, []):
            reg = loo_reg(rec["forbidden_slot_id"]) \
                if rec.get("forbidden_slot_id") else reg_full
            r = resolve_on(rec, reg)
            ok = bool(r["state"] != "FOUND")
            records.append({**{k: rec[k] for k in ("tier", "q", "kind",
                                                    "item_id", "qtype")},
                            "correct_refusal": ok, "state": r["state"],
                            "pred_slot_id": r.get("pred_slot_id"),
                            "forbidden_slot_id": rec.get("forbidden_slot_id")})
    for rec in by_kind.get("c1", []):
        r = resolve_on(rec, loo_reg(rec["forbidden_slot_id"]))
        records.append({**{k: rec[k] for k in ("tier", "q", "kind", "item_id",
                                                "qtype", "gold_slot_id")},
                        "found": bool(r["state"] == "FOUND"),
                        "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id")})
    for rec in by_kind.get("c2", []):
        r = resolve_on(rec, reg_full)
        ok = bool(r["state"] == "FOUND" and
                  r.get("pred_slot_id") == rec["gold_slot_id"])
        records.append({**{k: rec[k] for k in ("tier", "q", "kind", "item_id",
                                                "qtype", "gold_slot_id",
                                                "gold_entity")},
                        "correct": ok, "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id"),
                        "pred_entity": r.get("pred_entity")})
    for rec in by_kind.get("c3", []):
        r = resolve_on(rec, reg_full)
        dropped = bool(not (r["state"] == "FOUND" and
                            r.get("pred_slot_id") == rec["gold_slot_id"]))
        records.append({**{k: rec[k] for k in ("tier", "q", "kind", "item_id",
                                                "qtype", "gold_slot_id")},
                        "dropped": dropped, "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id")})
    return records


def run_probe(args):
    s1, s8s1 = import_mods()
    exp06_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "s7_exp06_stage1_parser.py")
    cells = load_jsonl(args.cells) if os.path.isfile(args.cells) else []
    tier_facts = load_jsonl(args.tier_facts) \
        if os.path.isfile(args.tier_facts) else []
    cnt = Counter((c["tier"], c["q"], c["kind"]) for c in cells)
    checks = {
        "exp06_md5_match": os.path.isfile(exp06_path) and
            md5_file(exp06_path) == EXPECTED_EXP06_MD5,
        "tier_facts_3920": len(tier_facts) == 3920,
        "cells_4680": len(cells) == 4680,
        "per_cell_kind_counts": all(
            cnt[(t, q, k)] == n for t in TIERS for q in QS
            for k, n in (("answerable", 200), ("sibling_static", 50),
                         ("unknown", 25), ("deleted", 25),
                         ("c1", 30), ("c2", 30), ("c3", 30))),
        "pairing_answerable_items": all(
            {c["item_id"] for c in cells if c["tier"] == t and c["q"] == q
             and c["kind"] == "answerable"} ==
            {c["item_id"] for c in cells if c["tier"] == "T0" and c["q"] == "Q0"
             and c["kind"] == "answerable"} for t in TIERS for q in QS),
    }
    rep = {"checks": checks,
           "cells_md5": md5_file(args.cells) if cells else None,
           "tier_facts_md5": md5_file(args.tier_facts) if tier_facts else None,
           "probe_verdict": "PROBE_PASS" if all(checks.values()) else "PROBE_FAIL"}
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s9_exp02_probe_check.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % rep["probe_verdict"])
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def run_full(args):
    s1, s8s1 = import_mods()
    exp06_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "s7_exp06_stage1_parser.py")
    if not os.path.isfile(exp06_path):
        exp06_path = os.path.join(os.getcwd(), "s7_exp06_stage1_parser.py")
    assert md5_file(exp06_path) == EXPECTED_EXP06_MD5, "exp06 md5 mismatch"
    model = train_frozen_model(s1, args.facts)

    tier_facts_rows = load_jsonl(args.tier_facts)
    cells = load_jsonl(args.cells)
    tiers_rows = {t: [r for r in tier_facts_rows if r["tier"] == t]
                  for t in TIERS}
    coded = {}
    fb_by_tier = {}
    for t in TIERS:
        coded[t], fb_by_tier[t] = tier_coded_stats(tiers_rows[t], s8s1)

    limit = args.smoke_limit
    def filtered(items):
        if not limit:
            return items
        byk = defaultdict(list)
        for r in items:
            byk[r["kind"]].append(r)
        out = []
        for k in sorted(byk):
            out.extend(byk[k][:limit])
        return out

    per_cell = {}
    all_records = []
    ans_correct = {}  # (tier,q,item_id) -> bool
    for tier in TIERS:
        reg_full = s1.Registry(tiers_rows[tier])
        rows_by_slot = {r["slot_id"]: r for r in tiers_rows[tier]}
        for q in QS:
            items = filtered([c for c in cells
                              if c["tier"] == tier and c["q"] == q])
            recs = evaluate(args, s1, model, reg_full, rows_by_slot,
                            items, limit)
            all_records.extend(recs)
            def sub(kind):
                return [r for r in recs if r["kind"] == kind]
            ans = sub("answerable")
            k_ok = sum(1 for r in ans if r["correct"])
            for r in ans:
                ans_correct[(tier, q, r["item_id"])] = r["correct"]
            sib = sub("sibling_static"); unk = sub("unknown"); dele = sub("deleted")
            g1_pass = bool(ans) and (k_ok / len(ans) >= G1_MIN if not limit
                                     else k_ok / len(ans) >= G1_MIN)
            g2 = {
                "sibling_static": [sum(1 for r in sib if r["correct_refusal"]),
                                   len(sib)],
                "unknown": [sum(1 for r in unk if r["correct_refusal"]),
                            len(unk)],
                "deleted": [sum(1 for r in dele if r["correct_refusal"]),
                            len(dele)],
            }
            g2_pass = (g2["sibling_static"][0] == g2["sibling_static"][1] and
                       g2["unknown"][0] == g2["unknown"][1] and
                       g2["deleted"][0] == g2["deleted"][1] and
                       all(g2[k][1] > 0 for k in g2))
            if limit:
                g1_pass = g2_pass = None  # smoke: gates not judged
            c1 = sub("c1"); c2 = sub("c2"); c3 = sub("c3")
            # C4 fallback subsets by gold entity fallback status (parse-based)
            c4 = {}
            for name, pred in (("coded_hit", lambda r: r["gold_entity"] not in fb_by_tier[tier]),
                               ("fallback", lambda r: r["gold_entity"] in fb_by_tier[tier])):
                rows_s = [r for r in ans if pred(r)]
                n_ent = len({r["gold_entity"] for r in rows_s})
                if n_ent < 30:
                    c4[name] = {"status": "UNDERPOWERED", "n_entities": n_ent,
                                "n_items": len(rows_s)}
                else:
                    kk = sum(1 for r in rows_s if r["correct"])
                    c4[name] = {"status": "OK", "n_entities": n_ent,
                                "correct": kk, "n": len(rows_s),
                                "acc": kk / len(rows_s) if rows_s else None,
                                "wilson95": wilson(kk, len(rows_s))}
            per_cell["%s%s" % (tier, q)] = {
                "tier": tier, "q": q,
                "g1": {"correct": k_ok, "n": len(ans),
                       "acc": k_ok / len(ans) if ans else None,
                       "wilson95": wilson(k_ok, len(ans)), "pass": g1_pass},
                "g2": {**g2, "pass": g2_pass},
                "g3_tier_pass": coded[tier]["pass"],
                "cell_pass": None if limit else bool(
                    g1_pass and g2_pass and coded[tier]["pass"]),
                "c1_found": sum(1 for r in c1 if r["found"]),
                "c1_n": len(c1),
                "c2_correct": sum(1 for r in c2 if r["correct"]),
                "c2_n": len(c2),
                "c3_dropped": sum(1 for r in c3 if r["dropped"]),
                "c3_n": len(c3),
                "c4": c4,
            }
            print("%s%s done: acc %d/%d" % (tier, q, k_ok, len(ans)),
                  flush=True)

    # paired contrasts on answerable correctness (17, Amendment A0.6)
    contrasts = []
    def contrast(name, a_cell, b_cell):
        ids = sorted({i for (t, q, i) in ans_correct
                      if (t, q) == a_cell})
        xa = [ans_correct[(a_cell[0], a_cell[1], i)] for i in ids]
        xb = [ans_correct[(b_cell[0], b_cell[1], i)] for i in ids]
        bb = sum(1 for x, y in zip(xa, xb) if x and not y)
        cc = sum(1 for x, y in zip(xa, xb) if y and not x)
        lo, hi = boot_diff_ci(xa, xb) if ids else (None, None)
        return {"name": name, "a": "%s%s" % a_cell, "b": "%s%s" % b_cell,
                "n": len(ids), "diff": float(np.mean(xa) - np.mean(xb))
                if ids else None,
                "ci95": [lo, hi], "mcnemar_b": bb, "mcnemar_c": cc,
                "mcnemar_p": mcnemar_exact(bb, cc)}
    if not limit:
        for q in QS:
            for a_, b_ in (("T1", "T0"), ("T2", "T1"), ("T3", "T2")):
                contrasts.append(contrast("%s-%s@%s" % (a_, b_, q),
                                          (a_, q), (b_, q)))
        for t in TIERS:
            for a_, b_ in (("Q1", "Q0"), ("Q2", "Q1")):
                contrasts.append(contrast("%s-%s@%s" % (a_, b_, t),
                                          (t, a_), (t, b_)))

    first_fail = None
    if not limit:
        for tier in TIERS:
            for q in QS:
                c = per_cell["%s%s" % (tier, q)]
                for gate, passed in (("G1", c["g1"]["pass"]),
                                     ("G2", c["g2"]["pass"]),
                                     ("G3", c["g3_tier_pass"])):
                    if not passed:
                        first_fail = {"cell": "%s%s" % (tier, q),
                                      "gate": gate}
                        break
                if first_fail:
                    break
            if first_fail:
                break
    season = None
    if not limit:
        season = "PASS" if first_fail is None else "OOD_BOUNDARY_FAIL"

    results = {
        "prereg": "S9_PREREG.md + Amendment 0 + Amendment 0.1 (G0 via exp00)",
        "seed": SEED, "tau": TAU, "delta": DELTA,
        "exp06_md5": EXPECTED_EXP06_MD5,
        "tier_facts_md5": md5_file(args.tier_facts),
        "cells_md5": md5_file(args.cells),
        "smoke_limit": limit or None,
        "per_cell": per_cell,
        "tier_coded_stats": coded,
        "contrasts_17": contrasts,
        "first_fail": first_fail,
        "season_verdict": season,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s9_stage_results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "s9_stage_detail.jsonl"), "w",
              encoding="utf-8") as fh:
        for r in all_records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"season_verdict": season, "first_fail": first_fail,
                      "per_cell_pass": {k: v["cell_pass"]
                                        for k, v in per_cell.items()}},
                     ensure_ascii=False, indent=1, default=str))
    print("verdict: %s" % (season or "SMOKE_DONE"))
    return 0 if (limit or season == "PASS" or
                 season == "OOD_BOUNDARY_FAIL") else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--tier-facts",
                    default=os.path.join(RESULTS_DIR, "s9_tier_facts.jsonl"))
    ap.add_argument("--cells",
                    default=os.path.join(RESULTS_DIR, "s9_cells.jsonl"))
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
