#!/usr/bin/env python3
"""S8 Stage 0: generation-compliance probe (S8_PREREG section 1).

320 S7 test positives, oracle gold slots. Four pinned generation-interface
variants over single-slot KV injection:
  V0 raw query text (S7 baseline)
  V1 chat-template wrapped query (no <bos>; KV carries bos, prefix position)
  V2 raw query + pinned answer-prefix suffix "\\n答："
  V3 V0, retry once with V1 iff no numeric claim in first answer
Plus a read-only diagnostic oracle arm (symbolic readout of the gold slot's
canonical value) used only for ceiling decomposition.

Per variant per query, three-way classification:
  correct        score_r(answers) accepts
  wrong_value    numeric claim present but score_r rejects
  abstain_style  no numeric claim (value_claim_numbers empty)
Selection: best correct rate among variants with wrong_value <= 2%;
hard stop (STOP_INTERFACE) if no eligible variant, or best eligible
variant abstain_style rate > 10%. Soft scope flag if > 1%.

    python s8_exp01_stage0_compliance.py --probe
    python s8_exp01_stage0_compliance.py --smoke-limit 10
    python s8_exp01_stage0_compliance.py
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

RESULTS_DIR = "results_s8"
SEED = 20261228
VARIANTS = ("V0", "V1", "V2", "V3")


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# --- copied verbatim from s7_exp05_stage0_runner.py (enumeration-strip fix)
def numbers_in(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text or "")]


def value_claim_numbers(text):
    cleaned = re.sub(r"(?m)^\s*\d{1,3}\s*[\.、\)）]\s*", "", text or "")
    return numbers_in(cleaned)


def has_value(text, val):
    try:
        v = float(val)
    except Exception:
        return False
    return any(abs(n - v) < 1e-9 for n in numbers_in(text))


def local_correct(ans, fact):
    """Fallback checker (exact numeric equality); full mode prefers s3.score_r."""
    return has_value(ans, fact["value"])


def classify(ans, fact, correct_fn):
    """Return 'correct' | 'wrong_value' | 'abstain_style'."""
    if correct_fn(ans, fact):
        return "correct"
    if value_claim_numbers(ans):
        return "wrong_value"
    return "abstain_style"


def prompt_for(variant, query_text):
    if variant == "V0":
        return query_text
    if variant == "V1":
        return "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n" % query_text
    if variant == "V2":
        return query_text + "\n答："
    raise ValueError(variant)


def load_positives(args):
    path = os.path.join("results_s7", "stage3_positives_test.jsonl")
    if os.path.isfile(path):
        rows = load_jsonl(path)
    else:
        qs = load_jsonl(args.queries)
        rows = [q for q in qs if q.get("split") == "test"
                and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    return rows


def run_probe(args):
    facts = load_jsonl(args.facts)
    by_slot = {f["slot_id"]: f for f in facts}
    pos = load_positives(args)
    checks = {}
    checks["n_is_320"] = len(pos) == 320
    checks["by_type_120_120_80"] = Counter(q.get("query_type") for q in pos) == {
        "exact": 120, "paraphrase": 120, "partial_name": 80}
    checks["all_gold_slots_in_facts"] = all(q.get("gold_slot_id") in by_slot for q in pos)
    checks["all_gold_facts_have_sentence_value_unit"] = all(
        by_slot[q["gold_slot_id"]].get("sentence")
        and by_slot[q["gold_slot_id"]].get("value") is not None
        and by_slot[q["gold_slot_id"]].get("unit") for q in pos)

    sample_q = pos[0]["text"]
    gold = by_slot[pos[0]["gold_slot_id"]]
    checks["v0_prompt_is_raw"] = prompt_for("V0", sample_q) == sample_q
    checks["v1_prompt_template_exact"] = prompt_for("V1", sample_q) == \
        "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n" % sample_q
    checks["v2_prompt_suffix_exact"] = prompt_for("V2", sample_q) == sample_q + "\n答："

    # classification synthetic cases (using first gold fact)
    good = "答案是%s%s。" % (gold["value"], gold["unit"])
    wrong = "答案是%s%s。" % (float(gold["value"]) + 999, gold["unit"])
    abst = "抱歉，我没有这条记录。"
    checks["classify_correct"] = classify(good, gold, local_correct) == "correct"
    checks["classify_wrong"] = classify(wrong, gold, local_correct) == "wrong_value"
    checks["classify_abstain"] = classify(abst, gold, local_correct) == "abstain_style"
    # enumeration in a refusal must not count as a numeric claim (retry trigger)
    enum_refusal = "原因如下：\n1. 信息缺失，无法回答。"
    checks["retry_trigger_on_enum_refusal"] = len(value_claim_numbers(enum_refusal)) == 0
    checks["retry_trigger_on_real_guess"] = len(value_claim_numbers("大概100兆瓦")) > 0
    checks["no_retry_when_claim_present"] = len(value_claim_numbers(good)) > 0
    # readout diagnostic construction
    readout = "%s%s" % (gold["value"], gold["unit"])
    checks["readout_construction"] = classify(readout, gold, local_correct) == "correct"

    rep = {
        "checks": checks,
        "n": len(pos),
        "by_type": dict(Counter(q.get("query_type") for q in pos)),
        "distinct_gold_slots": len({q["gold_slot_id"] for q in pos}),
        "variants": list(VARIANTS),
        "probe_verdict": "PROBE_PASS" if all(checks.values()) else "PROBE_FAIL",
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage0_probe_check.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % rep["probe_verdict"])
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def run_full(args):
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import s3_exp03_alias_2hop as s3

    quantize_fn, dequantize_fn, extract_fn, build_cache_fn, _ = s3._make_torch_helpers()
    tok, model = s3.load_e2b_ple_cpu(args.model_dir)
    stops = s3.get_stop_ids(tok)
    dev = "cuda:0"
    score_r = getattr(s3, "score_r", None)

    def encode_fact(text):
        t = text.strip()
        if not t.startswith("<bos>"):
            t = "<bos>" + t
        if not t.endswith("\n"):
            t += "\n"
        ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            out = model.model(input_ids=ids, use_cache=True)
            stored, kv_map = extract_fn(out.past_key_values)
            return {li: {"k": quantize_fn(kv_map[li][0].detach(), 32),
                         "v": quantize_fn(kv_map[li][1].detach(), 32)} for li in stored}

    def deq(q_layers):
        return {li: (dequantize_fn(p["k"]), dequantize_fn(p["v"])) for li, p in q_layers.items()}

    def ask(text, kv_map, max_new=36):
        return s3.greedy_ask(model, tok, text, kv_map, build_cache_fn, stops, max_new)

    def correct_fn(ans, fact):
        if score_r is not None:
            return bool(score_r(ans, fact["value"], fact["unit"]))
        return local_correct(ans, fact)

    facts = load_jsonl(args.facts)
    by_slot = {f["slot_id"]: f for f in facts}
    pos = load_positives(args)
    if args.smoke_limit:
        pos = pos[:args.smoke_limit]
    n = len(pos)
    print("positives n=%d, encoding gold slots..." % n)

    kv_cache = {}

    def kv_of(slot_id):
        if slot_id not in kv_cache:
            kv_cache[slot_id] = deq(encode_fact(by_slot[slot_id]["sentence"]))
        return kv_cache[slot_id]

    detail = []
    stats = {v: Counter() for v in VARIANTS}
    stats["READOUT"] = Counter()
    retry_triggers = 0
    lat = {v: [] for v in VARIANTS}

    for qi, q in enumerate(pos):
        gold = by_slot[q["gold_slot_id"]]
        kv = kv_of(q["gold_slot_id"])
        answers = {}
        t0 = time.perf_counter()
        answers["V0"] = ask(prompt_for("V0", q["text"]), kv)
        lat["V0"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        answers["V1"] = ask(prompt_for("V1", q["text"]), kv)
        lat["V1"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        answers["V2"] = ask(prompt_for("V2", q["text"]), kv)
        lat["V2"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        a0 = answers["V0"]
        if not value_claim_numbers(a0):
            retry_triggers += 1
            answers["V3"] = ask(prompt_for("V1", q["text"]), kv)
            v3_retried = True
        else:
            answers["V3"] = a0
            v3_retried = False
        # V3 policy latency = V0 generation time + retry time if triggered
        lat["V3"].append(lat["V0"][-1] + (time.perf_counter() - t0))
        answers["READOUT"] = "%s%s" % (gold["value"], gold["unit"])

        row = {"query_id": q.get("query_id"), "query_type": q.get("query_type"),
               "gold_slot_id": q["gold_slot_id"], "v3_retried": v3_retried}
        for v in list(VARIANTS) + ["READOUT"]:
            cls = classify(answers[v], gold, correct_fn)
            stats[v][cls] += 1
            row[v] = {"class": cls, "answer": answers[v][:200]}
        detail.append(row)
        if (qi + 1) % 40 == 0:
            print("  %d/%d done" % (qi + 1, n))

    # selection per S8_PREREG section 1
    eligible = []
    for v in VARIANTS:
        wrong_rate = stats[v]["wrong_value"] / n if n else 0.0
        if wrong_rate <= 0.02:
            eligible.append(v)
    best = None
    if eligible:
        best = max(eligible, key=lambda v: (stats[v]["correct"], -VARIANTS.index(v)))
    readout_correct = stats["READOUT"]["correct"] / n if n else 0.0
    best_correct = (stats[best]["correct"] / n) if best else 0.0
    best_abstain = (stats[best]["abstain_style"] / n) if best else None

    if not eligible:
        verdict = "STOP_INTERFACE"
    elif best_abstain > 0.10:
        verdict = "STOP_INTERFACE"
    else:
        verdict = "PROCEED"

    # McNemar best vs V0 (paired correct outcomes)
    b = c = 0
    if best and best != "V0":
        for row in detail:
            x = row[best]["class"] == "correct"
            y = row["V0"]["class"] == "correct"
            if x and not y:
                b += 1
            elif y and not x:
                c += 1

    results = {
        "n": n,
        "variants": {v: {"correct": stats[v]["correct"],
                         "correct_rate": stats[v]["correct"] / n if n else 0.0,
                         "wrong_value": stats[v]["wrong_value"],
                         "abstain_style": stats[v]["abstain_style"],
                         "abstain_rate": stats[v]["abstain_style"] / n if n else 0.0,
                         "median_gen_latency_s": (sorted(lat[v])[len(lat[v]) // 2] if lat[v] else None),
                         "eligible": v in eligible} for v in VARIANTS},
        "readout_diagnostic": {"correct": stats["READOUT"]["correct"],
                               "correct_rate": readout_correct,
                               "note": "diagnostic oracle only, not a competitor"},
        "v3_retry_triggers": retry_triggers,
        "eligible_variants": eligible,
        "best_variant": best,
        "best_correct_rate": best_correct,
        "best_abstain_rate": best_abstain,
        "ceiling_decomposition_readout_minus_best": readout_correct - best_correct,
        "scope_sentence_required": bool(best_abstain is not None and best_abstain > 0.01),
        "mcnemar_best_vs_V0": {"b_best_only": b, "c_v0_only": c, "p_two_sided": mcnemar_exact(b, c)},
        "verdict": verdict,
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else None,
    }
    print(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage0_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "s8_stage0_detail.jsonl"), "w", encoding="utf-8") as fh:
        for r in detail:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("verdict: %s (best=%s)" % (verdict, best))
    return 0 if verdict == "PROCEED" else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="construction/classifier checks only, no model")
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
