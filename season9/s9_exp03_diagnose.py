#!/usr/bin/env python3
"""S9 exp03: diagnostics after main-arm FAIL (S9_PREREG section 7 + A0.6).
Attribution only -- cannot change the season verdict (OOD_BOUNDARY_FAIL
from exp02). Arms:
  D1  Frozen T0 codebook tables applied to T1/T2/T3 registries (reverse
      diagnosis per Amendment 0 A0.1): tables fixed from T0, unencodable
      entities fall back to an append-only literal pool. Reports fallback
      rate + A bytes per tier vs the main arm's rebuilt tables.
  D2  L3 retrained per tier on tier-renamed TRAIN facts (renaming rules of
      exp01 applied to the disjoint train split with fresh seeds), k=5
      sampling seeds, tau/delta frozen. T3 uses the T2-trained model
      (T3 registry == T2 names). Evaluated on exp02 answerable items.
  D3  Decode round-trip sanity per tier (main-arm rebuilt tables; T1
      format overflow recorded, as in exp02).
  Q1D Q1 template decomposition of exp02 answerable results (which of the
      three frozen Q1 templates carries the loss), from exp02 detail.

    python s9_exp03_diagnose.py --probe
    python s9_exp03_diagnose.py --smoke-limit 5
    python s9_exp03_diagnose.py
"""
import argparse
import hashlib
import json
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


def bts(s):
    return s.encode("utf-8")


def import_mods():
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if base not in sys.path:
            sys.path.insert(0, base)
    import s7_exp06_stage1_parser as s1
    import s8_exp02_stage1_factorial as s8s1
    import s9_exp01_build_ood as b1
    return s1, s8s1, b1


# --------------------------------------------------------------------------
# D1: frozen T0 tables applied to a tier registry
# --------------------------------------------------------------------------
def d1_stats(tier_rows, t0_coded, s8s1):
    prefixes, nouns = list(t0_coded.prefixes), list(t0_coded.nouns)
    markers, attrs = list(t0_coded.markers), list(t0_coded.attrs)
    pidx = {x: i for i, x in enumerate(prefixes)}
    nidx = {x: i for i, x in enumerate(nouns)}
    midx = {x: i for i, x in enumerate(markers)}
    aidx = {x: i for i, x in enumerate(attrs)}
    entities = sorted({r["entity"] for r in tier_rows})
    literals = []
    ent_row = {}
    fallback = []
    for e in entities:
        p = s8s1.parse_entity(e)
        if p is not None and p[0] in pidx and p[2] in nidx \
                and p[1] in midx and p[3] in midx:
            ent_row[e] = (pidx[p[0]], nidx[p[2]], midx[p[1]], midx[p[3]], 0)
        else:
            ent_row[e] = (len(literals), 0, 0, 0, 1)
            literals.append(e)
            fallback.append(e)
    fb_set = set(fallback)
    fb_slots = sum(1 for r in tier_rows if r["entity"] in fb_set)

    def table_bytes(items):
        out = bytearray()
        for x in items:
            raw = bts(x)
            assert len(raw) <= 255
            out += struct.pack("<B", len(raw)) + raw
        return bytes(out)

    blob = struct.pack("<6I", len(prefixes), len(nouns), len(markers),
                       len(attrs), len(entities), len(tier_rows))
    blob += table_bytes(prefixes) + table_bytes(nouns) + \
        table_bytes(markers) + table_bytes(attrs)
    blob += struct.pack("<I", len(literals)) + table_bytes(literals)
    for e in entities:
        blob += struct.pack("<HBBBB", *ent_row[e])
    for r in tier_rows:
        blob += struct.pack("<IB", entities.index(r["entity"]),
                            aidx[r["attr"]])
    # decode check from rows alone
    decoded = {}
    for e in entities:
        pid, nid, pre, post, flags = ent_row[e]
        decoded[e] = literals[pid] if flags & 1 else \
            prefixes[pid] + markers[pre] + nouns[nid] + markers[post]
    return {
        "fallback_entities": len(fallback),
        "fallback_entity_rate": len(fallback) / len(entities),
        "fallback_slots": fb_slots,
        "a_bytes": len(blob),
        "a_per_fact": len(blob) / len(tier_rows),
        "roundtrip_equal": all(decoded[e] == e for e in entities),
        "pass_g3_like": bool(len(fallback) / len(entities) <= 0.05 and
                             len(blob) / len(tier_rows) <= 14.12),
    }


def main_coded_stats(tier_rows, s8s1):
    """D3: rebuilt-table round-trip / overflow (same method as exp02)."""
    ents = sorted({r["entity"] for r in tier_rows})
    parsed = [s8s1.parse_entity(e) for e in ents]
    fb = sum(1 for x in parsed if x is None)
    st = {"fallback_entities": fb, "roundtrip_equal": None,
          "a_bytes": None, "format_overflow": None}
    try:
        coded = s8s1.CodedRegistry(tier_rows)
        st["roundtrip_equal"] = coded.decode_slots() == \
            [(r["entity"], r["attr"]) for r in tier_rows]
        st["a_bytes"] = coded.a_bytes()
    except Exception as exc:
        st["format_overflow"] = "%s: %s" % (type(exc).__name__, exc)
    return st


# --------------------------------------------------------------------------
# D2: per-tier retrained L3
# --------------------------------------------------------------------------
def renamed_train_facts(s1, s8s1, b1, facts):
    train = [f for f in facts if f.get("split") == "train"]
    entities = sorted({f["entity"] for f in train})
    fam_of = {}
    for f in train:
        fam_of[f["entity"]] = f["family_id"]
    out = {"T0": train}
    # T1 renaming (fresh seed; train entities are disjoint from stream)
    t1 = b1.build_t1_names(entities, s8s1, random.Random(SEED + 101))
    out["T1"] = [dict(f, entity=t1[f["entity"]]) for f in train]
    # T2 renaming (fresh seed); T3 registry = T2 names
    t2, _meta = b1.build_t2_names(entities, fam_of, random.Random(SEED + 102))
    out["T2"] = [dict(f, entity=t2[f["entity"]]) for f in train]
    out["T3"] = out["T2"]
    return out


def train_model(s1, rows, seed):
    reg = s1.Registry(rows)
    rng = random.Random(seed)
    pairs = s1.gen_pairs(rows, reg, rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    y = [p[1] for p in pairs]
    return s1.train_logreg(X, y)


def q1_template_of(text, qtype):
    if text.startswith("麻烦查一下"):
        return "Q1-b_m麻烦查一下"
    if "记录的" in text and "数值是多少" in text:
        return "Q1-c记录数值"
    if text.startswith("请问") and "是多少" in text:
        return "Q1-a请问是多少"
    if text.startswith("那它的") or text.startswith("再看它的") or \
            text.startswith("它的"):
        return "Q1-ana_turn"
    return "other"


def run_probe(args):
    s1, s8s1, b1 = import_mods()
    exp06_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "s7_exp06_stage1_parser.py")
    checks = {
        "exp06_md5_match": os.path.isfile(exp06_path) and
            md5_file(exp06_path) == EXPECTED_EXP06_MD5,
        "tier_facts_present": os.path.isfile(args.tier_facts),
        "cells_present": os.path.isfile(args.cells),
        "stage_detail_present": os.path.isfile(args.stage_detail),
        "facts_present": os.path.isfile(args.facts),
    }
    rep = {"checks": checks,
           "probe_verdict": "PROBE_PASS" if all(checks.values())
           else "PROBE_FAIL"}
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s9_diag_probe_check.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % rep["probe_verdict"])
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def run_full(args):
    s1, s8s1, b1 = import_mods()
    exp06_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "s7_exp06_stage1_parser.py")
    if not os.path.isfile(exp06_path):
        exp06_path = os.path.join(os.getcwd(), "s7_exp06_stage1_parser.py")
    assert md5_file(exp06_path) == EXPECTED_EXP06_MD5, "exp06 md5 mismatch"

    tier_rows_all = load_jsonl(args.tier_facts)
    tiers_rows = {t: [r for r in tier_rows_all if r["tier"] == t]
                  for t in TIERS}
    cells = load_jsonl(args.cells)

    # ---- D1 + D3
    t0_coded = s8s1.CodedRegistry(tiers_rows["T0"])
    d1, d3 = {}, {}
    for t in TIERS:
        d3[t] = main_coded_stats(tiers_rows[t], s8s1)
        if t != "T0":
            d1[t] = d1_stats(tiers_rows[t], t0_coded, s8s1)
    d1["T0"] = {"note": "reference (frozen tables are T0's own)",
                "fallback_entities": d3["T0"]["fallback_entities"],
                "a_bytes": d3["T0"]["a_bytes"]}

    # ---- D2
    facts_all = load_jsonl(args.facts)
    renamed = renamed_train_facts(s1, s8s1, b1, facts_all)
    models = {}  # (tier_for_training, seed_k) -> model
    for tdef in ("T0", "T1", "T2"):
        for k in range(5):
            models[(tdef, k)] = train_model(s1, renamed[tdef],
                                            SEED + 7919 * k)
            print("D2 trained %s seed%d" % (tdef, k), flush=True)

    d2_detail = []
    d2_acc = defaultdict(list)  # (eval_tier, q, k) -> [correct...]
    limit = args.smoke_limit
    for tier in TIERS:
        tdef = "T2" if tier == "T3" else tier
        reg = s1.Registry(tiers_rows[tier])
        for q in QS:
            items = [c for c in cells if c["tier"] == tier and c["q"] == q
                     and c["kind"] == "answerable"]
            if limit:
                items = items[:limit]
            for k in range(5):
                model = models[(tdef, k)]
                ok = 0
                for rec in items:
                    r = s1.resolve(rec["text"], rec.get("context_text"), reg,
                                   model, TAU, DELTA)
                    good = bool(r["state"] == "FOUND" and
                                r.get("pred_slot_id") == rec["gold_slot_id"])
                    ok += good
                    d2_detail.append({
                        "tier": tier, "q": q, "seed_k": k,
                        "trained_on": tdef, "item_id": rec["item_id"],
                        "qtype": rec["qtype"], "correct": good,
                        "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id")})
                d2_acc[(tier, q, k)] = (ok, len(items))
            print("D2 %s%s done" % (tier, q), flush=True)

    d2_summary = {}
    for tier in TIERS:
        for q in QS:
            per_seed = [d2_acc[(tier, q, k)][0] / d2_acc[(tier, q, k)][1]
                        if d2_acc[(tier, q, k)][1] else None
                        for k in range(5)]
            vals = [v for v in per_seed if v is not None]
            d2_summary["%s%s" % (tier, q)] = {
                "trained_on": "T2" if tier == "T3" else tier,
                "per_seed_acc": per_seed,
                "mean_acc": float(np.mean(vals)) if vals else None,
                "sd_acc": float(np.std(vals, ddof=1)) if len(vals) > 1
                else None,
            }

    # ---- Q1 template decomposition from exp02 detail
    stage_detail = load_jsonl(args.stage_detail)
    cell_text = {(c["tier"], c["q"], c["kind"], c["item_id"]): c["text"]
                 for c in cells}
    q1d = defaultdict(lambda: [0, 0])
    for r in stage_detail:
        if r["kind"] != "answerable" or r["q"] != "Q1":
            continue
        txt = cell_text.get((r["tier"], "Q1", "answerable",
                             r["item_id"]), "")
        tmpl = ("ana_turn" if r["qtype"] == "anaphora"
                else q1_template_of(txt, r["qtype"]))
        key = (r["tier"], tmpl)
        q1d[key][1] += 1
        q1d[key][0] += bool(r["correct"])
    q1_decomp = {"%s/%s" % k: {"correct": v[0], "n": v[1],
                               "acc": v[0] / v[1] if v[1] else None}
                 for k, v in sorted(q1d.items())}

    results = {
        "prereg": "S9_PREREG.md section 7 + Amendment 0 A0.1/A0.6",
        "note": "diagnostics only; season verdict unchanged "
                "(OOD_BOUNDARY_FAIL from exp02)",
        "seed": SEED, "tau": TAU, "delta": DELTA,
        "exp06_md5": EXPECTED_EXP06_MD5,
        "tier_facts_md5": md5_file(args.tier_facts),
        "cells_md5": md5_file(args.cells),
        "stage_detail_md5": md5_file(args.stage_detail),
        "smoke_limit": limit or None,
        "D1_frozen_t0_tables": d1,
        "D3_decode_roundtrip_main_tables": d3,
        "D2_retrained_L3": d2_summary,
        "Q1_template_decomposition": q1_decomp,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s9_diag_results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "s9_diag_detail.jsonl"), "w",
              encoding="utf-8") as fh:
        for r in d2_detail:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"D1": {t: {"fb_rate": d1[t].get("fallback_entity_rate"),
                                 "a_per_fact": d1[t].get("a_per_fact")}
                             for t in TIERS},
                      "D2_mean_acc": {k: v["mean_acc"]
                                      for k, v in d2_summary.items()},
                      "Q1_decomp": q1_decomp},
                     ensure_ascii=False, indent=1, default=str))
    print("verdict: DIAG_DONE")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--tier-facts",
                    default=os.path.join(RESULTS_DIR, "s9_tier_facts.jsonl"))
    ap.add_argument("--cells",
                    default=os.path.join(RESULTS_DIR, "s9_cells.jsonl"))
    ap.add_argument("--stage-detail",
                    default=os.path.join(RESULTS_DIR, "s9_stage_detail.jsonl"))
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
