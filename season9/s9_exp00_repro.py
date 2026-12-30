#!/usr/bin/env python3
"""S9 exp00: G0 reproduction gate (S9_PREREG section 5 + Amendment 0 A0.2).

Independently reruns the FROZEN S7 Stage 1 pipeline
(season7/s7_exp06_stage1_parser.py, MD5-pinned below) on the original S7
test set (320 positives + 60 anaphora = 380) and checks the reproduction
against the S7 recorded values: tau=0.70, delta=0.20, test accuracy 380/380
per type (exact 120 / paraphrase 120 / partial_name 80 / anaphora 60),
N1-N4 verifier negative rates all 0.0.

The S7 pipeline is imported and executed with its RESULTS_DIR redirected to
results_s9/, so the canonical S7 evidence files in results_s7/ are never
overwritten. Produced raw outputs are renamed to s9_g0_* names.

    python s9_exp00_repro.py --probe
    python s9_exp00_repro.py
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter

RESULTS_DIR = "results_s9"
EXPECTED_EXP06_MD5 = "445dc13d6acebdc70c989d990a840417"
EXPECTED = {
    "tau": 0.7,
    "delta": 0.2,
    "calibration": {"n": 240, "acc": 1.0, "false_merge": 0.0},
    "test_accuracy": 1.0,
    "test_n": 380,
    "negatives": {"N1_sibling": [0.0, 240], "N2_same_suffix": [0.0, 200],
                  "N3_wrong_attr": [0.0, 120], "N4_nonexistent": [0.0, 200]},
    "verdict": "PASS_STAGE1",
}
EXPECTED_PER_TYPE = {"exact": 120, "paraphrase": 120, "partial_name": 80,
                     "anaphora": 60}


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_exp06():
    for base in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        cand = os.path.join(base, "s7_exp06_stage1_parser.py")
        if os.path.isfile(cand):
            return cand
    return None


def import_s1():
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if base not in sys.path:
            sys.path.insert(0, base)
    import s7_exp06_stage1_parser as s1
    return s1


def run_probe(args):
    exp06_path = find_exp06()
    checks = {
        "exp06_found": exp06_path is not None,
        "exp06_md5_match": bool(exp06_path) and
            md5_file(exp06_path) == EXPECTED_EXP06_MD5,
        "facts_found": os.path.isfile(args.facts),
        "queries_found": os.path.isfile(args.queries),
        "anaphora_file_present": os.path.isfile(args.anaphora_file),
    }
    s1 = import_s1() if checks["exp06_found"] else None
    rep = {
        "checks": checks,
        "exp06_path": exp06_path,
        "exp06_md5": md5_file(exp06_path) if exp06_path else None,
        "facts_md5": md5_file(args.facts) if checks["facts_found"] else None,
        "queries_md5": md5_file(args.queries) if checks["queries_found"] else None,
        "anaphora_md5": md5_file(args.anaphora_file)
            if checks["anaphora_file_present"] else None,
        "s1_seed": getattr(s1, "SEED", None) if s1 else None,
        "s1_suffixes": getattr(s1, "SUFFIXES", None) if s1 else None,
        "note": "anaphora file absent is harmless: exp06 regenerates the "
                "same 60 items in-memory via gen_anaphora",
        "probe_verdict": "PROBE_PASS" if all(
            checks[k] for k in ("exp06_found", "exp06_md5_match",
                                "facts_found", "queries_found"))
            else "PROBE_FAIL",
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s9_g0_probe_check.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % rep["probe_verdict"])
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def run_g0(args):
    exp06_path = find_exp06()
    assert exp06_path, "s7_exp06_stage1_parser.py not found in cwd/script dir"
    assert md5_file(exp06_path) == EXPECTED_EXP06_MD5, \
        "exp06 MD5 mismatch (upstream file modified?): %s" % exp06_path
    s1 = import_s1()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    # Redirect the frozen pipeline's output away from results_s7/.
    s1.RESULTS_DIR = RESULTS_DIR
    argvbak = sys.argv
    sys.argv = ["s7_exp06_stage1_parser.py", "--facts", args.facts,
                "--queries", args.queries,
                "--anaphora-file", args.anaphora_file]
    try:
        rc = s1.main()
    finally:
        sys.argv = argvbak

    raw_results = os.path.join(RESULTS_DIR, "stage1_results.json")
    raw_detail = os.path.join(RESULTS_DIR, "stage1_detail.jsonl")
    got = json.load(open(raw_results, encoding="utf-8"))
    detail = [json.loads(l) for l in open(raw_detail, encoding="utf-8") if l.strip()]

    per_type = {}
    for qt in ("exact", "paraphrase", "partial_name", "anaphora"):
        sub = [d for d in detail if d.get("query_type") == qt]
        per_type[qt] = {"n": len(sub),
                        "correct": sum(1 for d in sub if d.get("correct"))}

    checks = {
        "pipeline_rc0": rc == 0,
        "tau_delta": got.get("tau") == EXPECTED["tau"] and
            got.get("delta") == EXPECTED["delta"],
        "calibration": got.get("calibration") == EXPECTED["calibration"],
        "test_accuracy_380": got.get("test_n") == 380 and
            got.get("test_accuracy") == 1.0 and len(detail) == 380,
        "per_type_counts": all(per_type[qt]["n"] == n and
                               per_type[qt]["correct"] == n
                               for qt, n in EXPECTED_PER_TYPE.items()),
        "negatives_all_zero": all(
            list(got.get("negatives", {}).get(k, [])) == v
            for k, v in EXPECTED["negatives"].items()),
        "gates_all_true": bool(got.get("gates")) and
            all(got["gates"].values()),
        "verdict_pass_stage1": got.get("verdict") == EXPECTED["verdict"],
    }
    verdict = "G0_PASS" if all(checks.values()) else "G0_FAIL"

    # Rename pipeline outputs to s9 names (avoid S7-name collision in results_s9/)
    final_raw = os.path.join(RESULTS_DIR, "s9_g0_raw_results.json")
    final_detail = os.path.join(RESULTS_DIR, "s9_g0_detail.jsonl")
    os.replace(raw_results, final_raw)
    os.replace(raw_detail, final_detail)

    rep = {
        "prereg": "S9_PREREG.md (Amendment 0, A0.2)",
        "exp06_path": exp06_path,
        "exp06_md5": EXPECTED_EXP06_MD5,
        "facts_md5": md5_file(args.facts),
        "queries_md5": md5_file(args.queries),
        "anaphora_file_md5": md5_file(args.anaphora_file)
            if os.path.isfile(args.anaphora_file) else None,
        "raw_results_md5": md5_file(final_raw),
        "expected": EXPECTED,
        "got_subset": {k: got.get(k) for k in
                       ("tau", "delta", "calibration", "test_accuracy",
                        "test_n", "negatives", "gates", "verdict")},
        "per_type": per_type,
        "checks": checks,
        "python": platform.python_version(),
        "g0_verdict": verdict,
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    with open(os.path.join(RESULTS_DIR, "s9_g0_repro.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % verdict)
    return 0 if verdict == "G0_PASS" else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--anaphora-file",
                    default=os.path.join("results_s7", "s7_anaphora_test.jsonl"))
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_g0(args)


if __name__ == "__main__":
    raise SystemExit(main())
