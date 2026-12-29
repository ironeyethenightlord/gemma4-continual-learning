#!/usr/bin/env python3
"""S7 probe: find which query rows are the 171 sibling / 60 unknown / 20 deleted.

Discovery only. Prints value distributions for the categorical fields of the
queries file, sentinel gold values (gold_slot_id not present in facts), and
candidate subset counts. Assumes nothing about category names: every count is
printed so a human can name the subsets before anything is locked.

    python s7_exp01_queries_probe.py
    python s7_exp01_queries_probe.py --queries season4/data/s4_queries_aug.jsonl
"""
import argparse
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


def counter(rows, field):
    return Counter(str(r.get(field)) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "s7_queries_probe.json"))
    args = ap.parse_args()

    if not os.path.isfile(args.queries):
        print("queries file absent: %s" % args.queries)
        return 3
    rows = load_jsonl(args.queries)
    print("queries: %s (%d rows)" % (args.queries, len(rows)))

    out = {"n_queries": len(rows)}

    for field in ("query_type", "split", "template_group", "label_note", "gold_attr"):
        c = counter(rows, field)
        out[field] = dict(c.most_common())
        print("\n%s:" % field)
        for k, v in c.most_common():
            print("  %-24s %d" % (repr(k), v))

    # crosstab query_type x split
    print("\nquery_type x split:")
    ct = defaultdict(Counter)
    for r in rows:
        ct[str(r.get("query_type"))][str(r.get("split"))] += 1
    out["query_type_x_split"] = {k: dict(v) for k, v in ct.items()}
    for qt in sorted(ct):
        print("  %-12s %s" % (qt, dict(ct[qt])))

    # per-type structure: sentinel golds, forbidden/confusable presence
    fact_slots = set()
    if os.path.isfile(args.facts):
        fact_slots = {str(r.get("slot_id")) for r in load_jsonl(args.facts)}
        print("\nfacts slots loaded: %s (%d)" % (args.facts, len(fact_slots)))
    else:
        print("\nfacts file absent (sentinel check skipped): %s" % args.facts)

    print("\nper query_type:")
    out["per_type"] = {}
    for qt in sorted({str(r.get("query_type")) for r in rows}):
        sub = [r for r in rows if str(r.get("query_type")) == qt]
        gold_missing = sum(1 for r in sub if fact_slots and str(r.get("gold_slot_id")) not in fact_slots)
        info = {
            "n": len(sub),
            "gold_slot_not_in_facts": gold_missing,
            "gold_slot_values_top": Counter(str(r.get("gold_slot_id")) for r in sub).most_common(3),
            "forbidden_nonnull": sum(1 for r in sub if r.get("forbidden_slot_id") not in (None, "", "null")),
            "confusable_nonnull": sum(1 for r in sub if r.get("confusable_slot_id") not in (None, "", "null")),
            "splits": dict(Counter(str(r.get("split")) for r in sub)),
        }
        out["per_type"][qt] = info
        print("  %-12s n=%-6d gold_not_in_facts=%-6d forbidden=%-6d confusable=%-6d splits=%s"
              % (qt, info["n"], gold_missing, info["forbidden_nonnull"],
                 info["confusable_nonnull"], info["splits"]))

    # rows whose gold_slot_id is not a real fact slot, grouped by type+split
    if fact_slots:
        orphan = [r for r in rows if str(r.get("gold_slot_id")) not in fact_slots]
        oc = Counter((str(r.get("query_type")), str(r.get("split")),
                      str(r.get("gold_slot_id"))) for r in orphan)
        out["orphan_gold_groups"] = {"%s|%s|%s" % k: v for k, v in oc.most_common()}
        print("\ngold_slot_id NOT in facts (orphans): %d rows" % len(orphan))
        for (qt, sp, g), n in oc.most_common(20):
            print("  type=%s split=%s gold_slot_id=%r n=%d" % (qt, sp, g, n))
        if orphan:
            print("\nfirst orphan row verbatim:")
            print("  %s" % json.dumps(orphan[0], ensure_ascii=False)[:400])

    # stream ops, if present: deletion events and what they reference
    if os.path.isfile(args.stream):
        srows = load_jsonl(args.stream)
        ops = counter(srows, "op")
        out["stream_ops"] = dict(ops.most_common())
        print("\nstream: %s (%d rows), ops: %s" % (args.stream, len(srows), dict(ops.most_common())))
        dels = [r for r in srows if str(r.get("op")) == "delete"]
        for r in dels[:2]:
            print("  delete sample: %s" % json.dumps(r, ensure_ascii=False)[:400])
    else:
        print("\nstream file absent: %s" % args.stream)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
