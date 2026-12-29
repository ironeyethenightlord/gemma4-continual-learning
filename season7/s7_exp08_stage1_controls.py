#!/usr/bin/env python3
"""S7 Stage 1 leakage controls C1-C3 (Amendment 2 A9, AMENDED_AFTER_DATA).

Stage 1b scored 380/380. A perfect score can hide feature leakage, so three
controls corrupt the signal the parser is supposed to read. Each control is
scored against the ORIGINAL gold slot; a parser that truly reads the mention
must collapse to ~chance:

  C1  entity labels permuted within the test registry (derangement of the
      60 test entities, applied to test facts). The mention string still
      exists in the registry but now points at another entity's slots.
  C2  mention surface replaced by a different same-type entity (same noun
      suffix, donor has a fact with the queried attr). A mention-reading
      parser resolves to the donor -> wrong vs original gold.
  C3  discriminating suffix stripped (suffixed siblings only): mention ->
      stem/mothership surface. If the verifier never read the suffix it
      keeps answering correctly; it must drop.

Gate: any control retaining >= 50% accuracy -> LEAK_SUSPECT (Stage 1 result
may not support Stage 2). Otherwise CONTROLS_PASS. Controls run on the 320
test positives (mention-bearing; anaphora excluded by design).

    python s7_exp08_stage1_controls.py
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

RESULTS_DIR = "results_s7"
SEED = 20261228


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--delta", type=float, default=0.2)
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s7_exp06_stage1_parser as s1
    import numpy as np

    s1res_path = os.path.join(RESULTS_DIR, "stage1_results.json")
    if os.path.isfile(s1res_path):
        s1res = json.load(open(s1res_path, encoding="utf-8"))
        args.tau = float(s1res.get("tau", args.tau))
        args.delta = float(s1res.get("delta", args.delta))
    print("thresholds: tau=%.2f delta=%.2f" % (args.tau, args.delta))

    facts = load_jsonl(args.facts)
    reg_test = s1.Registry([f for f in facts if f.get("split") == "test"])
    reg_train = s1.Registry([f for f in facts if f.get("split") == "train"])

    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(reg_train.facts, reg_train, rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    model = s1.train_logreg(X, [p[1] for p in pairs])
    print("verifier retrained on %d train pairs" % len(pairs))

    pos_path = os.path.join(RESULTS_DIR, "stage3_positives_test.jsonl")
    if os.path.isfile(pos_path):
        positives = load_jsonl(pos_path)
    else:
        qs = load_jsonl(args.queries)
        positives = [q for q in qs if q.get("split") == "test"
                     and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    print("positives: %d" % len(positives))

    def run(rows, reg, transform):
        """transform(q) -> (text, context) or None to skip. Returns (n, correct, detail)."""
        det = []
        for q in rows:
            t = transform(q)
            if t is None:
                continue
            text, ctx = t
            r = s1.resolve(text, ctx, reg, model, args.tau, args.delta)
            ok = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == q.get("gold_slot_id"))
            det.append({"query_id": q.get("query_id"), "state": r["state"],
                        "pred_slot_id": r.get("pred_slot_id"),
                        "gold_slot_id": q.get("gold_slot_id"), "correct": ok})
        return det

    def report(name, det, note=""):
        n = len(det)
        acc = (sum(d["correct"] for d in det) / n) if n else 0.0
        states = Counter(d["state"] for d in det)
        print("  %-28s n=%-4d retained_acc=%.4f states=%s %s"
              % (name, n, acc, dict(states), note))
        return {"n": n, "retained_acc": acc, "states": dict(states)}

    out = {"tau": args.tau, "delta": args.delta, "controls": {}}
    detail_all = {}

    # baseline sanity (must reproduce Stage 1 parser-level result on these 320)
    base = run(positives, reg_test, lambda q: (q["text"], q.get("context_text")))
    out["baseline"] = report("baseline_original", base)
    detail_all["baseline"] = base

    # C1: derange entity labels within test registry
    entities = sorted(reg_test.entities)
    crng = random.Random(SEED)
    for _ in range(1000):
        perm = entities[:]
        crng.shuffle(perm)
        if all(a != b for a, b in zip(entities, perm)):
            break
    label_map = dict(zip(entities, perm))
    perm_facts = []
    for f in reg_test.facts:
        g = dict(f)
        g["entity"] = label_map[f["entity"]]
        perm_facts.append(g)
    reg_perm = s1.Registry(perm_facts)
    c1 = run(positives, reg_perm, lambda q: (q["text"], q.get("context_text")))
    out["controls"]["C1_entity_label_permuted"] = report("C1_entity_label_permuted", c1)
    detail_all["C1"] = c1

    # C2: replace mention with same-type donor entity (donor has same attr)
    ent_attrs = defaultdict(set)
    for f in reg_test.facts:
        ent_attrs[f["entity"]].add(f["attr"])
    noun_of = {e: e[-3:] for e in entities}
    drng = random.Random(SEED + 1)

    def c2_transform(q):
        mention, attr, mode, _ = s1.extract(q["text"], q.get("context_text"), reg_test)
        if not mention or mention not in q["text"]:
            return None
        gold_ent = q.get("gold_entity")
        cands = [e for e in entities
                 if e != gold_ent and noun_of[e] == noun_of.get(gold_ent, "")
                 and (attr is None or attr in ent_attrs[e])]
        if not cands:
            cands = [e for e in entities if e != gold_ent
                     and (attr is None or attr in ent_attrs[e])]
        if not cands:
            return None
        donor = drng.choice(sorted(cands))
        return (q["text"].replace(mention, donor, 1), q.get("context_text"))

    c2 = run(positives, reg_test, c2_transform)
    out["controls"]["C2_mention_swapped_same_type"] = report("C2_mention_swapped", c2)
    detail_all["C2"] = c2

    # C3: strip discriminating suffix (suffixed siblings only)
    stem_counts = Counter(s1.stem_of(e) for e in entities)

    def c3_transform(q):
        gold_ent = q.get("gold_entity")
        if not gold_ent:
            return None
        stem = s1.stem_of(gold_ent)
        if gold_ent == stem or stem_counts[stem] < 2:
            return None
        mention, attr, mode, _ = s1.extract(q["text"], q.get("context_text"), reg_test)
        if not mention or mention not in q["text"]:
            return None
        return (q["text"].replace(mention, stem, 1), q.get("context_text"))

    c3 = run(positives, reg_test, c3_transform)
    out["controls"]["C3_suffix_stripped"] = report("C3_suffix_stripped", c3,
                                                   note="(suffixed-sibling subset)")
    detail_all["C3"] = c3

    suspect = any(v["retained_acc"] >= 0.50 and v["n"] > 0
                  for v in out["controls"].values())
    verdict = "LEAK_SUSPECT" if suspect else "CONTROLS_PASS"
    out["verdict"] = verdict
    print("\nverdict: %s (gate: any control retained_acc >= 0.50 -> LEAK_SUSPECT)" % verdict)

    with open(os.path.join(RESULTS_DIR, "stage1_controls.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "stage1_controls_detail.jsonl"), "w", encoding="utf-8") as fh:
        for name, det in detail_all.items():
            for d in det:
                fh.write(json.dumps(dict(d, control=name), ensure_ascii=False) + "\n")
    print("wrote results_s7\\stage1_controls.json and stage1_controls_detail.jsonl")
    return 0 if verdict == "CONTROLS_PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
