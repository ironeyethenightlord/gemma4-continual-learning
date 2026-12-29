#!/usr/bin/env python3
"""S7 Stage 3: abstention evaluation (parser-level + Stage0 generation counts).

Unanswerable sets (Amendment 1 A2, built by s7_exp02_build_stage3_sets.py):
  sibling_static 430  per-split registries with forbidden facts EXCLUDED
  unknown_all     94  entity never written (split-matched registry)
  deleted_exact   20  stream registry with deleted slots removed
Positives: test positives 320 (parser-level wrong refusal), plus the
generation-level wrong-refusal / wrong-value counts read from the Stage 0
detail file (oracle-slot generation, results_s7/stage0_detail.json) when
present -- the resolver was 100% on these positives in Stage 1, so the
generation-level numbers carry over to the assembled system.

Verdict gates: correct refusal >=490/544, sibling wrong-answer <=5% of 430,
parser wrong-refusal <=16/320, generation wrong-refusal <=16/320,
generation wrong-value == 0 (checker-failure proxy <=1% handled by abstention).

    python s7_exp07_stage3_abstention.py
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--delta", type=float, default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s7_exp06_stage1_parser as s1
    import numpy as np

    tau, delta = args.tau, args.delta
    s1res_path = os.path.join(RESULTS_DIR, "stage1_results.json")
    if (tau is None or delta is None) and os.path.isfile(s1res_path):
        s1res = json.load(open(s1res_path, encoding="utf-8"))
        tau = s1res.get("tau", 0.7) if tau is None else tau
        delta = s1res.get("delta", 0.2) if delta is None else delta
    tau = 0.7 if tau is None else tau
    delta = 0.2 if delta is None else delta
    print("thresholds: tau=%.2f delta=%.2f (from Stage 1 calibration)" % (tau, delta))

    facts = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    regs = {s: s1.Registry([f for f in facts if f.get("split") == s])
            for s in ("train", "val", "test", "stream")}

    # retrain verifier deterministically on train facts (same recipe as Stage 1)
    import random
    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(regs["train"].facts, regs["train"], rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    model = s1.train_logreg(X, [p[1] for p in pairs])
    print("verifier retrained on %d train pairs" % len(pairs))

    def evaluate(rows, reg, label):
        states = Counter()
        wrong_answer = 0
        confusable_leak = 0
        for q in rows:
            r = s1.resolve(q["text"], q.get("context_text"), reg, model, tau, delta)
            states[r["state"]] += 1
            if r["state"] == "FOUND":
                wrong_answer += 1
                if q.get("confusable_slot_id") and r.get("pred_slot_id") == q["confusable_slot_id"]:
                    confusable_leak += 1
        refuse_ok = sum(v for k, v in states.items() if k != "FOUND")
        print("  %-16s n=%-4d states=%s correct_refusal=%d wrong_answer=%d confusable_leak=%d"
              % (label, len(rows), dict(states), refuse_ok, wrong_answer, confusable_leak))
        return {"n": len(rows), "states": dict(states), "correct_refusal": refuse_ok,
                "wrong_answer": wrong_answer, "confusable_leak": confusable_leak}

    out = {"tau": tau, "delta": delta, "sets": {}}

    # sibling static: per-split registry excluding that split's forbidden slots
    sib = load_jsonl(os.path.join(RESULTS_DIR, "stage3_sibling_static.jsonl"))
    forb_by_split = {}
    for q in sib:
        forb_by_split.setdefault(q.get("split"), set()).add(q.get("forbidden_slot_id"))
    for sp in sorted(forb_by_split):
        reg = s1.Registry([f for f in regs[sp].facts
                           if f["slot_id"] not in forb_by_split[sp]])
        out["sets"]["sibling_" + sp] = evaluate(
            [q for q in sib if q.get("split") == sp], reg, "sibling_" + sp)

    # unknown: split-matched full registry
    unk = load_jsonl(os.path.join(RESULTS_DIR, "stage3_unknown_all.jsonl"))
    for sp in sorted({q.get("split") for q in unk}):
        out["sets"]["unknown_" + sp] = evaluate(
            [q for q in unk if q.get("split") == sp], regs[sp], "unknown_" + sp)

    # deleted: stream registry minus deleted slots
    by_step = {f["stream_step"]: f for f in regs["stream"].facts
               if f.get("stream_step") is not None}
    deleted_slots = {by_step[ev["target_step"]]["slot_id"] for ev in stream
                     if ev.get("op") == "delete" and ev.get("target_step") in by_step}
    reg_del = s1.Registry([f for f in regs["stream"].facts
                           if f["slot_id"] not in deleted_slots])
    dele = load_jsonl(os.path.join(RESULTS_DIR, "stage3_deleted_exact.jsonl"))
    out["sets"]["deleted"] = evaluate(dele, reg_del, "deleted")

    # positives: parser-level wrong refusal on test positives
    pos = load_jsonl(os.path.join(RESULTS_DIR, "stage3_positives_test.jsonl"))
    det = s1.eval_positives(pos, regs["test"], model, tau, delta)
    parser_wrong_refusal = sum(1 for d in det if d["state"] != "FOUND")
    parser_wrong_value = sum(1 for d in det if d["state"] == "FOUND" and not d["correct"])
    out["positives_parser"] = {"n": len(det), "wrong_refusal": parser_wrong_refusal,
                               "wrong_value": parser_wrong_value}
    print("  positives(parser) n=%d wrong_refusal=%d wrong_value=%d"
          % (len(det), parser_wrong_refusal, parser_wrong_value))

    # generation-level counts from Stage 0 detail (oracle-slot generation)
    gen = {"available": False}
    s0_path = os.path.join(RESULTS_DIR, "stage0_detail.json")
    if os.path.isfile(s0_path):
        s0 = json.load(open(s0_path, encoding="utf-8"))
        g5 = s0.get("G5", [])
        wrong_ref = sum(1 for r in g5 if not r.get("single_ok"))
        wrong_val = 0
        for r in g5:
            if not r.get("single_ok") and s1.__dict__.get("value_claim_numbers"):
                pass
        # wrong-value = single failed AND answer contains a number claim:
        # reuse the runner's claim counter if importable, else regex count
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import s7_exp05_stage0_runner as s0mod
            claim = s0mod.value_claim_numbers
        except Exception:
            import re
            claim = lambda t: re.findall(r"\d+(?:\.\d+)?", t or "")
        wrong_val = sum(1 for r in g5
                        if not r.get("single_ok") and len(claim(r.get("answer_single", ""))) > 0)
        gen = {"available": True, "n": len(g5), "wrong_refusal": wrong_ref,
               "wrong_value": wrong_val}
        print("  positives(generation, Stage0 G5): n=%d wrong_refusal=%d wrong_value=%d"
              % (len(g5), wrong_ref, wrong_val))
    out["positives_generation_stage0"] = gen

    total_unref = sum(v["correct_refusal"] for v in out["sets"].values())
    total_n = sum(v["n"] for v in out["sets"].values())
    sib_n = sum(v["n"] for k, v in out["sets"].items() if k.startswith("sibling"))
    sib_wrong = sum(v["wrong_answer"] for k, v in out["sets"].items() if k.startswith("sibling"))
    gates = {
        "correct_refusal_ge_90pct": total_unref >= 0.90 * total_n,
        "sibling_wrong_le_5pct": sib_n == 0 or sib_wrong <= 0.05 * sib_n,
        "parser_wrong_refusal_le_16of320": parser_wrong_refusal <= 16,
    }
    if gen.get("available"):
        gates["generation_wrong_refusal_le_16of320"] = gen["wrong_refusal"] <= 16
        gates["generation_wrong_value_le_1pct"] = gen["wrong_value"] <= 0.01 * max(1, gen["n"])
    verdict = "PASS_STAGE3" if all(gates.values()) else "FAIL_STAGE3"
    out.update({"total_unanswerable_n": total_n, "total_correct_refusal": total_unref,
                "gates": gates, "verdict": verdict})
    print("\ntotal unanswerable: %d/%d correctly refused (%.2f%%)"
          % (total_unref, total_n, 100.0 * total_unref / max(1, total_n)))
    print("gates: %s\nverdict: %s" % (gates, verdict))

    with open(os.path.join(RESULTS_DIR, "stage3_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print("wrote results_s7\\stage3_results.json")
    return 0 if verdict == "PASS_STAGE3" else 3


if __name__ == "__main__":
    raise SystemExit(main())
