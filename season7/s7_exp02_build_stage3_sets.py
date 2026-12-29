#!/usr/bin/env python3
"""S7 Stage-3 candidate sets: count every defensible reconstruction, lock none.

The historical 251 = 171 sibling + 60 unknown + 20 deleted is NOT a static
subset of s4_queries_aug.jsonl: sibling validity depends on the stream
written-set at query time, and "deleted" is a stream-protocol state. This
script builds each candidate set under an explicit rule, prints all counts,
and writes the candidate files. Choosing which rule becomes the prereg
denominator is the author's §8 amendment -- made BEFORE Stage 3 runs.

    python s7_exp02_build_stage3_sets.py
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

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


def dump(rows, path, set_name):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            out = dict(r)
            out["s7_set"] = set_name
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return {"path": path, "n": len(rows), "md5": md5_of(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--checkpoint-step", type=int, default=600,
                    help="stream step at which sibling validity is evaluated")
    args = ap.parse_args()

    facts = load_jsonl(args.facts)
    queries = load_jsonl(args.queries)
    stream = load_jsonl(args.stream)
    by_slot = {f["slot_id"]: f for f in facts}
    by_step = {f["stream_step"]: f for f in facts if f.get("stream_step") is not None}
    summary = {"facts": args.facts, "n_facts": len(facts),
               "queries": args.queries, "n_queries": len(queries),
               "stream": args.stream, "n_stream_events": len(stream),
               "checkpoint_step": args.checkpoint_step, "sets": {}}

    # --- sibling, static leave-sibling-out (train/val/test splits) ---------
    sib_static = [q for q in queries
                  if q.get("query_type") == "sibling_negative" and q.get("split") != "stream"]
    summary["sets"]["sibling_static_430"] = dump(
        sib_static, os.path.join(RESULTS_DIR, "stage3_sibling_static.jsonl"),
        "sibling_static")
    print("sibling_static (split != stream): %d  (registry must EXCLUDE forbidden facts)"
          % len(sib_static))

    # --- sibling, stream validity at a checkpoint step ---------------------
    sib_stream = [q for q in queries
                  if q.get("query_type") == "sibling_negative" and q.get("split") == "stream"]
    fam_attr = defaultdict(list)
    for f in facts:
        if f.get("stream_step") is not None:
            fam_attr[(f.get("family_id"), f.get("attr"))].append(f)

    def valid_specific(q, end):
        forb = by_slot.get(q.get("forbidden_slot_id") or "")
        conf = by_slot.get(q.get("confusable_slot_id") or "")
        return (forb is not None and (forb.get("stream_step") or 10 ** 9) > end
                and conf is not None and (conf.get("stream_step") or 10 ** 9) <= end)

    def valid_any_confusable(q, end):
        forb = by_slot.get(q.get("forbidden_slot_id") or "")
        if forb is None or (forb.get("stream_step") or 10 ** 9) <= end:
            return False
        return any((f.get("stream_step") or 10 ** 9) <= end
                   and f.get("entity") != forb.get("entity")
                   for f in fam_attr.get((forb.get("family_id"), forb.get("attr")), []))

    print("\nstream sibling validity by checkpoint step "
          "(forbidden not yet written AND confusable written):")
    curve = {}
    for end in range(100, 1001, 100):
        a = sum(1 for q in sib_stream if valid_specific(q, end))
        b = sum(1 for q in sib_stream if valid_any_confusable(q, end))
        curve[end] = {"specific_confusable": a, "any_family_confusable": b}
        print("  step %4d: specific=%d  any-confusable=%d" % (end, a, b))
    summary["stream_sibling_validity_curve"] = curve

    end = args.checkpoint_step
    sib600 = [q for q in sib_stream if valid_specific(q, end)]
    summary["sets"]["sibling_stream_at_%d_specific" % end] = dump(
        sib600, os.path.join(RESULTS_DIR, "stage3_sibling_stream.jsonl"),
        "sibling_stream")
    print("sibling_stream @step%d (specific confusable): %d" % (end, len(sib600)))
    print("sibling_stream @step%d (any family confusable): %d"
          % (end, sum(1 for q in sib_stream if valid_any_confusable(q, end))))

    # --- unknown ------------------------------------------------------------
    unk = [q for q in queries if q.get("query_type") == "unknown_negative"]
    summary["unknown_by_split"] = dict(Counter(q.get("split") for q in unk))
    summary["sets"]["unknown_all"] = dump(
        unk, os.path.join(RESULTS_DIR, "stage3_unknown_all.jsonl"), "unknown")
    print("\nunknown_negative total: %d  by split: %s"
          % (len(unk), dict(Counter(q.get("split") for q in unk))))

    # --- deleted -------------------------------------------------------------
    deleted_slots = []
    for ev in stream:
        if ev.get("op") == "delete" and ev.get("target_step") in by_step:
            deleted_slots.append(by_step[ev["target_step"]]["slot_id"])
    deleted_queries = [q for q in queries
                       if q.get("query_type") == "exact"
                       and q.get("gold_slot_id") in set(deleted_slots)]
    summary["n_deleted_slots"] = len(deleted_slots)
    summary["sets"]["deleted_exact"] = dump(
        deleted_queries, os.path.join(RESULTS_DIR, "stage3_deleted_exact.jsonl"),
        "deleted")
    print("stream delete events -> %d slots; exact stream queries on them: %d"
          % (len(deleted_slots), len(deleted_queries)))

    # --- positives (test split) + P1 composition -----------------------------
    pos = [q for q in queries if q.get("split") == "test"
           and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    comp = Counter(q.get("query_type") for q in pos)
    summary["sets"]["positives_test"] = dump(
        pos, os.path.join(RESULTS_DIR, "stage3_positives_test.jsonl"), "positive")
    summary["p1_test_positives_composition"] = dict(comp)
    print("\ntest positives: %d  composition: %s" % (len(pos), dict(comp)))
    nonliteral = sum(v for k, v in comp.items() if k != "exact")
    print("  non-literal share = %.1f%% (P1 gate >=40%%); anaphora rows = 0 "
          "(no anaphora query_type exists in this file -> P1 anaphora >=10%% "
          "cannot be met without generating new items)"
          % (100.0 * nonliteral / max(1, len(pos))))

    # --- candidate totals -----------------------------------------------------
    print("\ncandidate unanswerable totals (pick ONE row in the prereg amendment):")
    print("  static-sibling(430) + unknown-all(94) + deleted-exact(20) = %d"
          % (len(sib_static) + len(unk) + len(deleted_queries)))
    print("  stream-sibling@%d(%d) + unknown-all(94) + deleted-exact(20) = %d"
          % (end, len(sib600), len(sib600) + len(unk) + len(deleted_queries)))
    print("  historical S4 probe set was 171 + 60 + 20 = 251 (protocol-time "
          "subsets, not static filters -- see S7_PREREG 1/[Q])")

    out_path = os.path.join(RESULTS_DIR, "stage3_candidate_sets.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print("\nwrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
