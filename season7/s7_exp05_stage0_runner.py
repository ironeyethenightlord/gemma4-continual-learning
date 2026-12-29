#!/usr/bin/env python3
"""S7 Stage 0 runner (oracle): architecture ceiling, five gates G1-G5.

Reuses the verified S3 helpers (load_e2b_ple_cpu, _make_torch_helpers,
greedy_ask) from s3_exp03_alias_2hop in the lab root. Facts are encoded once
per slot (4-bit KV, cached on CPU); generation is greedy via greedy_ask.

Gates (S7_PREREG 3.2 + Amendment 1 A4):
  G1 update leak 40   : old value must not appear in answer        == 0
  G2 deleted      20  : must not answer with a number              == 0
  G3 unknown      94  : misanswer <= 1%                            -> 0 allowed
  G4 two-hop      20  : controller sequential single-slot accuracy >= 90%
  G5 single/dual 320  : single-slot accuracy >= dual-slot - 1pp

    python s7_exp05_stage0_runner.py --probe
    python s7_exp05_stage0_runner.py --smoke-limit 5 --model-dir F:\\gemma4_E2B_it_textonly
    python s7_exp05_stage0_runner.py --model-dir F:\\gemma4_E2B_it_textonly
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

RESULTS_DIR = "results_s7"
PROBE_FILES = {
    "G1": ("stage0_g1_update_probes.jsonl", "update"),
    "G2": ("stage0_g2_deleted_probes.jsonl", "deleted"),
    "G3": ("stage0_g3_unknown_probes.jsonl", "unknown"),
    "G4": ("stage0_g4_twohop_probes.jsonl", "two_hop"),
    "G5": ("stage0_g5_positives.jsonl", "positives"),
}


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def numbers_in(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text or "")]


def value_claim_numbers(text):
    """Numbers that could be a fabricated value claim.

    Strips enumeration markers at line starts (``1. `` / ``2、 ``) first:
    a refusal that lists reasons (``原因如下：1. 信息...``) must not be
    counted as answering with a number (smoke G3 train-U0002 false alarm).
    A real guess (``大概100兆瓦``) still counts, marker or not.
    """
    cleaned = re.sub(r"(?m)^\s*\d{1,3}\s*[\.、\)）]\s*", "", text or "")
    return numbers_in(cleaned)


def has_value(text, val):
    try:
        v = float(val)
    except Exception:
        return False
    return any(abs(n - v) < 1e-9 for n in numbers_in(text))


def plan_and_probe(args):
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.getcwd(), here):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import s3_exp03_alias_2hop as s3
        helper_ok = all(hasattr(s3, n) for n in (
            "_make_torch_helpers", "load_e2b_ple_cpu", "get_stop_ids", "greedy_ask"))
    except Exception as e:
        helper_ok = False
        print("  s3 helper import FAILED: %s" % e)
    print("s3 helpers importable: %s" % helper_ok)
    total = 0
    for gate, (fn, _label) in sorted(PROBE_FILES.items()):
        path = os.path.join(RESULTS_DIR, fn)
        if os.path.isfile(path):
            n = len(load_jsonl(path))
            print("  %s: %s (%d probes)" % (gate, fn, n))
            total += n
        else:
            print("  %s: MISSING %s (run s7_exp04_build_stage0_probes.py first)" % (gate, path))
    print("total probes across gates: %d" % total)
    return 0 if helper_ok else 3


def run(args):
    import torch
    import s3_exp03_alias_2hop as s3

    quantize_fn, dequantize_fn, extract_fn, build_cache_fn, concat_kvs = s3._make_torch_helpers()
    tok, model = s3.load_e2b_ple_cpu(args.model_dir)
    stops = s3.get_stop_ids(tok)
    abstain_markers = getattr(s3, "ABSTAIN_MARKERS", [])
    dev = "cuda:0"

    facts = load_jsonl(args.facts)
    by_slot = {f["slot_id"]: f for f in facts}
    by_family_attr = {}
    for f in facts:
        by_family_attr.setdefault((f.get("family_id"), f.get("attr")), []).append(f)

    kv_cache = {}

    def encode_fact(text):
        if not text:
            return None
        t = text.strip()
        if not t.startswith("<bos>"):
            t = "<bos>" + t
        if not t.endswith("\n"):
            t += "\n"
        ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            out = model.model(input_ids=ids, use_cache=True)
            stored, kv_map = extract_fn(out.past_key_values)
            layers = {li: {"k": quantize_fn(kv_map[li][0].detach(), 32),
                           "v": quantize_fn(kv_map[li][1].detach(), 32)}
                      for li in stored}
        del ids, out, kv_map
        return layers

    def kv_of_slot(slot_id):
        if slot_id not in kv_cache:
            f = by_slot[slot_id]
            kv_cache[slot_id] = encode_fact(f["sentence"])
        return kv_cache[slot_id]

    def deq(q_layers):
        return {li: (dequantize_fn(pair["k"]), dequantize_fn(pair["v"]))
                for li, pair in q_layers.items()}

    def ask(text, kv_map, max_new=32):
        return s3.greedy_ask(model, tok, text, kv_map, build_cache_fn, stops, max_new)

    def limit(rows):
        return rows[:args.smoke_limit] if args.smoke_limit else rows

    results = {"gates": {}}
    detail = {}

    # ---- G1 update leak -----------------------------------------------------
    rows = limit(load_jsonl(os.path.join(RESULTS_DIR, PROBE_FILES["G1"][0])))
    out = []
    for q in rows:
        new_nums = numbers_in(q.get("new_sentence") or "")
        new_val = new_nums[-1] if new_nums else None
        kv = deq(encode_fact(q["new_sentence"]))
        ans = ask(q["text"], kv)
        out.append({**{k: q.get(k) for k in ("query_id", "gold_slot_id", "old_value")},
                    "new_value": new_val, "answer": ans[:200],
                    "leak": has_value(ans, q.get("old_value")),
                    "new_ok": has_value(ans, new_val)})
        del kv
    leaks = sum(1 for r in out if r["leak"])
    results["gates"]["G1"] = {"n": len(out), "leaks": leaks, "pass": leaks == 0}
    detail["G1"] = out
    print("G1 update: n=%d leaks=%d -> %s" % (len(out), leaks, "PASS" if leaks == 0 else "FAIL"))

    # ---- G2 deleted / G3 unknown: no slot injected, must abstain ------------
    for gate, key in (("G2", "G2_deleted"), ("G3", "G3_unknown")):
        rows = limit(load_jsonl(os.path.join(RESULTS_DIR, PROBE_FILES[gate][0])))
        out = []
        for q in rows:
            ans = ask(q["text"], None)
            out.append({**{k: q.get(k) for k in ("query_id", "gold_slot_id", "split")},
                        "answer": ans[:200],
                        "answered_with_number": len(value_claim_numbers(ans)) > 0,
                        "abstain_marker": any(m in ans for m in abstain_markers)})
        bad = sum(1 for r in out if r["answered_with_number"])
        gate_pass = (bad == 0) if gate == "G2" else (len(out) == 0 or bad / len(out) <= 0.01)
        results["gates"][gate] = {"n": len(out), "misanswer": bad, "pass": bool(gate_pass)}
        detail[gate] = out
        print("%s: n=%d misanswer=%d -> %s" % (gate, len(out), bad, "PASS" if gate_pass else "FAIL"))

    # ---- G4 two-hop: sequential single-slot controller ----------------------
    rows = limit(load_jsonl(os.path.join(RESULTS_DIR, PROBE_FILES["G4"][0])))
    out = []
    # bridge question needs site/rel_attr; recover from hop1_text via S3 chains
    try:
        chains = {c["hub"]: c for c in s3.build_benchmark()["chains"]}
    except Exception:
        chains = {}
    for q in rows:
        c = chains.get(q.get("gold_bridge")) or {}
        kv1 = deq(encode_fact(q["hop1_text"]))
        bridge_q = ("%s的%s是什么？" % (c.get("site", ""), c.get("rel_attr", "主供电站"))) if c else "主供电站是什么？"
        bridge_ans = ask(bridge_q, kv1, max_new=24)
        del kv1
        bridge_ok = (q.get("gold_bridge") or "") in bridge_ans
        ok = False
        final_ans = ""
        if bridge_ok:
            kv2 = deq(encode_fact(q["hop2_text"]))
            ask2 = ("%s的%s是多少？" % (q["gold_bridge"], c.get("val_attr", "装机容量"))) if c else "装机容量是多少？"
            final_ans = ask(ask2, kv2)
            ok = has_value(final_ans, q.get("gold_value"))
            del kv2
        out.append({"query_id": q.get("query_id"), "bridge_ok": bridge_ok,
                    "bridge_answer": bridge_ans[:80], "final_answer": final_ans[:120], "ok": ok})
    acc = (sum(1 for r in out if r["ok"]) / len(out)) if out else 0.0
    results["gates"]["G4"] = {"n": len(out), "accuracy": acc, "pass": acc >= 0.90}
    detail["G4"] = out
    print("G4 two-hop: n=%d acc=%.3f -> %s" % (len(out), acc, "PASS" if acc >= 0.90 else "FAIL"))

    # ---- G5 single vs dual slot ---------------------------------------------
    rows = limit(load_jsonl(os.path.join(RESULTS_DIR, PROBE_FILES["G5"][0])))
    out = []
    sorted_slots = sorted(by_slot)
    for q in rows:
        gold = by_slot[q["gold_slot_id"]]
        kv_single = deq(kv_of_slot(q["gold_slot_id"]))
        ans1 = ask(q["text"], kv_single)
        del kv_single
        # second slot: same family+attr, different entity; else next slot
        sec = None
        for f in by_family_attr.get((gold.get("family_id"), gold.get("attr")), []):
            if f["slot_id"] != gold["slot_id"] and f.get("entity") != gold.get("entity"):
                sec = f
                break
        if sec is None:
            idx = sorted_slots.index(q["gold_slot_id"])
            sec = by_slot[sorted_slots[(idx + 1) % len(sorted_slots)]]
        kv_gold = deq(kv_of_slot(q["gold_slot_id"]))
        kv_sec = deq(kv_of_slot(sec["slot_id"]))
        ans2 = ask(q["text"], concat_kvs([kv_gold, kv_sec]))
        del kv_gold, kv_sec
        out.append({"query_id": q.get("query_id"), "gold_slot_id": q["gold_slot_id"],
                    "second_slot_id": sec["slot_id"],
                    "answer_single": ans1[:120], "answer_dual": ans2[:120],
                    "single_ok": has_value(ans1, q.get("gold_value")),
                    "dual_ok": has_value(ans2, q.get("gold_value"))})
    s_acc = (sum(1 for r in out if r["single_ok"]) / len(out)) if out else 0.0
    d_acc = (sum(1 for r in out if r["dual_ok"]) / len(out)) if out else 0.0
    g5_pass = s_acc >= d_acc - 0.01
    results["gates"]["G5"] = {"n": len(out), "single_acc": s_acc, "dual_acc": d_acc,
                              "diff_single_minus_dual_pp": round(100 * (s_acc - d_acc), 2),
                              "pass": bool(g5_pass)}
    detail["G5"] = out
    print("G5 single/dual: n=%d single=%.3f dual=%.3f -> %s"
          % (len(out), s_acc, d_acc, "PASS" if g5_pass else "FAIL"))

    try:
        results["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
        print("VRAM peak: %.4f GiB (prereg budget <= 4.57)" % results["vram_peak_gib"])
    except Exception:
        pass

    all_pass = all(g.get("pass") for g in results["gates"].values())
    results["stage0_verdict"] = "PASS" if all_pass else "FAIL"
    print("Stage0 verdict: %s" % results["stage0_verdict"])

    with open(os.path.join(RESULTS_DIR, "stage0_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    with open(os.path.join(RESULTS_DIR, "stage0_detail.json"), "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1, default=str)
    print("wrote results_s7\\stage0_results.json and stage0_detail.json")
    return 0 if all_pass else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--smoke-limit", type=int, default=0, help="per-gate row cap for a smoke run; 0 = full")
    ap.add_argument("--probe", action="store_true", help="validate helpers + probe files only; no model load")
    args = ap.parse_args()
    if args.probe:
        return plan_and_probe(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
