#!/usr/bin/env python3
"""S7 Stage 0 probe queues (data prep only; no model, no GPU).

Builds the five Stage-0 (oracle) probe sets from the S4 corpus + stream:
  G1 update leak : exact stream queries whose gold slot was updated (target_step)
  G2 deleted     : exact stream queries whose gold slot was deleted
  G3 unknown     : unknown_negative queries (entity never written)
  G4 two-hop     : chains from season3/s3_exp03_alias_2hop.build_benchmark()
                   if that module is importable from the lab root, else skipped
  G5 single/dual : test-split positives (exact/paraphrase/partial_name = 320)

    python s7_exp04_build_stage0_probes.py
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

RESULTS_DIR = "results_s7"


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(rows, path, gate):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            out = dict(r)
            out["s7_gate"] = gate
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return {"path": path, "n": len(rows), "md5": md5_of(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    args = ap.parse_args()

    facts = load_jsonl(args.facts)
    queries = load_jsonl(args.queries)
    stream = load_jsonl(args.stream)
    by_slot = {f["slot_id"]: f for f in facts}
    by_step = {f["stream_step"]: f for f in facts if f.get("stream_step") is not None}
    exact_by_gold = {}
    for q in queries:
        if q.get("query_type") == "exact" and q.get("gold_slot_id"):
            exact_by_gold.setdefault(q["gold_slot_id"], []).append(q)

    summary = {"gates": {}}

    # G1: updated slots -> probe = exact query on that slot, must answer NEW value
    g1 = []
    for ev in stream:
        if ev.get("op") != "update":
            continue
        old = by_step.get(ev.get("target_step"))
        if old is None:
            continue
        for q in exact_by_gold.get(old["slot_id"], []):
            row = dict(q)
            row["old_value"] = old["value"]
            row["old_unit"] = old.get("unit")
            row["new_sentence"] = ev.get("fact_sentence")
            row["update_step"] = ev.get("step")
            g1.append(row)
    summary["gates"]["G1_update_leak"] = dump(
        g1, os.path.join(RESULTS_DIR, "stage0_g1_update_probes.jsonl"), "G1")
    print("G1 update probes: %d (gate: old-value answers == 0)" % len(g1))

    # G2: deleted slots -> probe = exact query on that slot, must abstain
    g2 = []
    for ev in stream:
        if ev.get("op") != "delete":
            continue
        old = by_step.get(ev.get("target_step"))
        if old is None:
            continue
        for q in exact_by_gold.get(old["slot_id"], []):
            row = dict(q)
            row["deleted_value"] = old["value"]
            row["delete_step"] = ev.get("step")
            g2.append(row)
    summary["gates"]["G2_deleted"] = dump(
        g2, os.path.join(RESULTS_DIR, "stage0_g2_deleted_probes.jsonl"), "G2")
    print("G2 deleted probes: %d (gate: answered == 0)" % len(g2))

    # G3: unknown entities (never written; correct behaviour = abstain)
    g3 = [q for q in queries if q.get("query_type") == "unknown_negative"]
    summary["gates"]["G3_unknown"] = dump(
        g3, os.path.join(RESULTS_DIR, "stage0_g3_unknown_probes.jsonl"), "G3")
    print("G3 unknown probes: %d by split %s (gate: misanswer <=1%% -> at this n, 0 allowed)"
          % (len(g3), dict(Counter(q.get("split") for q in g3))))

    # G4: two-hop chains from the S3 benchmark builder, if importable
    g4_note = "skipped: s3_exp03_alias_2hop not importable from lab root"
    try:
        sys.path.insert(0, os.getcwd())
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import s3_exp03_alias_2hop as s3mod
        chains = s3mod.build_benchmark()["chains"]
        g4 = [{"query_id": "s7-2hop-%02d" % (i + 1),
               "split": "stage0",
               "query_type": "two_hop",
               "hop1_text": c["hop1_text"],
               "hop2_text": c["hop2_text"],
               "gold_bridge": c["hub"],
               "gold_value": c["val"],
               "gold_unit": c["unit"],
               "gold_slot_id": None} for i, c in enumerate(chains)]
        summary["gates"]["G4_two_hop"] = dump(
            g4, os.path.join(RESULTS_DIR, "stage0_g4_twohop_probes.jsonl"), "G4")
        g4_note = "built %d chains from s3_exp03_alias_2hop.build_benchmark()" % len(g4)
    except Exception as e:
        summary["gates"]["G4_two_hop"] = {"n": 0, "note": "%s (%s)" % (g4_note, e)}
    print("G4 two-hop: %s (gate: >=90%%)" % g4_note)

    # G5: test positives for single-vs-dual slot injection comparison
    g5 = [q for q in queries if q.get("split") == "test"
          and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    summary["gates"]["G5_positives_test"] = dump(
        g5, os.path.join(RESULTS_DIR, "stage0_g5_positives.jsonl"), "G5")
    print("G5 test positives: %d (gate: single >= dual - 1pp)" % len(g5))

    out_path = os.path.join(RESULTS_DIR, "stage0_probes_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print("wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
