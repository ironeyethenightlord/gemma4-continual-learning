#!/usr/bin/env python3
"""S7 P1 fix: generate anaphora exam items (the queries file has none).

One item per distinct gold entity in the test-split positives (320 rows):
  context: "请问{entity}的{other_attr}是多少？"   (asks the OTHER attribute,
                                                     so no gold value leaks)
  query:   "它的{attr}是多少？"                    (pronoun; gold = first fact)
The parser may only resolve "它" from the context entity. Sibling entities
( same stem, different suffix ) are separate test entities with their own
items, so resolving to a sibling counts as a wrong binding.

    python s7_exp03_make_anaphora.py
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    args = ap.parse_args()

    facts = load_jsonl(args.facts)
    queries = load_jsonl(args.queries)
    by_ent = defaultdict(list)
    for f in facts:
        by_ent[f["entity"]].append(f)

    pos = [q for q in queries if q.get("split") == "test"
           and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    entities = sorted({q["gold_entity"] for q in pos})

    items = []
    skipped = []
    for ent in entities:
        ent_facts = sorted(by_ent[ent], key=lambda f: f["slot_id"])
        if len(ent_facts) < 2:
            skipped.append(ent)
            continue
        gold, other = ent_facts[0], ent_facts[1]
        assert other["attr"] != gold["attr"], (ent, other["attr"], gold["attr"])
        items.append({
            "query_id": "s7-anaphora-%04d" % (len(items) + 1),
            "split": "test",
            "query_type": "anaphora",
            "text": "它的%s是多少？" % gold["attr"],
            "context_text": "请问%s的%s是多少？" % (ent, other["attr"]),
            "gold_slot_id": gold["slot_id"],
            "gold_entity": ent,
            "gold_attr": gold["attr"],
            "gold_value": gold["value"],
            "gold_unit": gold.get("unit"),
            "forbidden_slot_id": None,
            "forbidden_value": None,
            "confusable_slot_id": None,
            "confusable_value": None,
            "template_group": "s7_anaphora_v1",
            "label_note": "generated: context asks other attr (no value leak); "
                          "pronoun must resolve to context entity",
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ana_path = os.path.join(RESULTS_DIR, "s7_anaphora_test.jsonl")
    with open(ana_path, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    combined = pos + items
    comb_path = os.path.join(RESULTS_DIR, "s7_test_positives_plus_anaphora.jsonl")
    with open(comb_path, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    comp = Counter(q["query_type"] for q in combined)
    total = len(combined)
    print("test positives (existing): %d  composition: %s" % (len(pos), dict(Counter(q["query_type"] for q in pos))))
    print("anaphora generated: %d (entities skipped (<2 facts): %d)" % (len(items), len(skipped)))
    print("combined test positives: %d" % total)
    for k in ("exact", "paraphrase", "partial_name", "anaphora"):
        print("  %-14s %4d  %5.1f%%  (P1 gate >=10%%)" % (k, comp.get(k, 0), 100.0 * comp.get(k, 0) / total))
    nonliteral = total - comp.get("exact", 0)
    print("  non-literal share: %.1f%% (P1 gate >=40%%)" % (100.0 * nonliteral / total))
    print("wrote %s  md5=%s" % (ana_path, md5_of(ana_path)))
    print("wrote %s  md5=%s" % (comb_path, md5_of(comb_path)))
    print("sample: %s" % json.dumps(items[0], ensure_ascii=False)[:300] if items else "sample: (none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
