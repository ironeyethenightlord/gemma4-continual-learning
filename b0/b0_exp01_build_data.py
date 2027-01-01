#!/usr/bin/env python3
"""B0 exp01 (CPU): MD5 gate + training-set construction + forgetting subsample.

Implements ONLY the parts of AMENDMENT_A3 that are CPU-testable and fully
pinned there:
  - A3.10 / adjudication-sheet Sec.0 : 14-item MD5 gate (per-file lineage)
  - A3.14.1 : paraphrase items (6 templates, equal round-robin quota
    180/template = 1080, single Random(20261229) shuffle-first seed order,
    {entity}/{attr} verbatim from train facts, hard empty-overlap assert
    vs ALL s9_cells texts)
  - A3.6    : T0-template items 1:1 with paraphrase items (1080), same
    shuffled fact order, EXACT_TEMPLATE from s9_exp01 (provenance-checked
    against the s4 train 'exact' queries)
  - A3.6 neg ratio (pos 2760 / neg 6188 from s7_exp06 gen_pairs, reproduced
    in sandbox 2026-12-31): faithful-extraction negative TEXTS N1/N2/N3,
    quota = floor(2160 * 6188 / 2760) = 4842 split by gen_pairs family
    shares.  Target = faithful (mention, attr) extraction; abstention stays
    with the frozen downstream L2/L3 (see B0_IMPLEMENTATION_DESIGN.md).
    >>> PIN-PENDING (user sign-off): N4/unknown-faithfulness carve-out and
    negative text templates (EXACT form only in this builder). <<<
  - A3.14.3 : forgetting subsample 50/cell x 12 = 600, seed 20261231,
    digest must equal c46c6196b7c1e038ec4f17468ba47b40.

This file does NOT train anything and does NOT touch GPU/model code.
Outputs (under <root>/results_b0/ unless --out-dir):
  b0_train_items.jsonl      positives (T0 + PARA) then negatives (N1/N2/N3)
  b0_forgetting600.json     item_ids + rows + digest
  b0_build_report.json      gate table, counts, asserts, digests

Exit codes: 0 ok; 3 = --strict-lab gate failure; 4 = pinned assert failure
(overlap / digest / T0 provenance).  Never silently repairs a collision.

Lab usage:
  python b0_exp01_build_data.py --root . --strict-lab
Sandbox (mirror) usage:
  python b0_exp01_build_data.py --root /home/user/s7testdata \
      --b0-dir /home/user/a27_verify/b0 \
      --a27-md /home/user/uploads/AMENDMENT_A2.7.md \
      --a27e1-md /home/user/uploads/AMENDMENT_A2.7_ERRATUM1.md
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

SEED_TRAIN = 20261229          # s7_exp06_stage1_parser.SEED (A3.6/A3.14.1)
SEED_FORGET = 20261231         # A3.14.3 / U2 bootstrap seed
FORGET_DIGEST_EXPECTED = "c46c6196b7c1e038ec4f17468ba47b40"

EXACT_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"

PARA_TEMPLATES = [
    "麻烦查一下，{ent}的{attr}是多少？",
    "麻烦查一下，{ent}的{attr}为多少？",
    "麻烦查一下{ent}的{attr}。",
    "麻烦查一下{ent}{attr}的数值。",
    "帮忙查一下，{ent}的{attr}是多少？",
    "麻烦帮我查一下{ent}的{attr}。",
]

# gen_pairs family counts on train registry, Random(20261229) fresh stream
# (s7_exp06 procedure; reproduced in sandbox: pos 2760, N1 4080, N2 1028, N3 1080)
GEN_PAIRS_POS = 2760
GEN_PAIRS_NEG = {"N1": 4080, "N2": 1028, "N3": 1080}
N_POS_TARGET = 2160            # 1080 T0 + 1080 paraphrase (A3.6 1:1)
N_NEG_TARGET = 4842            # floor(2160 * 6188 / 2760) = 4842 (A3.6 ratio)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def gate_entry(name, path, lab_md5, sb_md5):
    """Record raw / LF-normalised / CRLF-normalised MD5s for one file.

    PASS_LAB   : raw file bytes == lab-column value (A3.10 'lab uses' column;
                 for LF-canonical files the lab file itself bears that value)
    PASS_ANY   : raw or either normalisation matches lab or sandbox value
    MISSING    : file not found (reported, never crashes the builder dev run;
                 --strict-lab turns any non-PASS_LAB into exit 3)
    """
    e = {"item": name, "path": path, "expect_lab": lab_md5, "expect_sb": sb_md5}
    if not os.path.isfile(path):
        e["status"] = "MISSING"
        return e
    raw = open(path, "rb").read()
    lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    e["md5_raw"] = md5_bytes(raw)
    e["md5_lf_norm"] = md5_bytes(lf)
    e["md5_crlf_norm"] = md5_bytes(crlf)
    vals = {e["md5_raw"], e["md5_lf_norm"], e["md5_crlf_norm"]}
    if e["md5_raw"] == lab_md5:
        e["status"] = "PASS_LAB"
    elif lab_md5 in vals or (sb_md5 and sb_md5 in vals):
        e["status"] = "PASS_ANY"
    else:
        e["status"] = "FAIL"
    return e


def run_gate(root, b0_dir, a27_md, a27e1_md):
    """14 items, adjudication sheet Sec.0 order. Paths are lab-layout
    defaults; every path actually used is recorded in the report."""
    j = os.path.join
    items = [
        ("dialogue_decision.py", j(b0_dir, "dialogue_decision.py"),
         "a4956984f11e3ee1591373cb70f0ee34", "a4956984f11e3ee1591373cb70f0ee34"),
        ("run_a27_v1.py", j(b0_dir, "run_a27_v1.py"),
         "9397b64fdb22f026d632d1c1c823cbdf", "9397b64fdb22f026d632d1c1c823cbdf"),
        ("AMENDMENT_A2.7.md", a27_md,
         "e1eeb529722aed01b5943f68a448f83a", "e1eeb529722aed01b5943f68a448f83a"),
        ("AMENDMENT_A2.7_ERRATUM1.md", a27e1_md,
         "d86f11254aa0d94b89eae5f31217da57", "d86f11254aa0d94b89eae5f31217da57"),
        ("s7_exp06_stage1_parser.py", j(root, "s7_exp06_stage1_parser.py"),
         "445dc13d6acebdc70c989d990a840417", "445dc13d6acebdc70c989d990a840417"),
        ("s9_exp00_repro.py", j(root, "s9_exp00_repro.py"),
         "3e3a4779cebd4801e945f0c8dd313b34", "3e3a4779cebd4801e945f0c8dd313b34"),
        ("results_s9/s9_g0_raw_results.json", j(root, "results_s9/s9_g0_raw_results.json"),
         "e49f9aeb46e8d74ab3b3f5f5d9eeec1b", "40cf0bc7e5266fdae58ca532f6178542"),
        ("results_s7/stage1_results.json", j(root, "results_s7/stage1_results.json"),
         "e49f9aeb46e8d74ab3b3f5f5d9eeec1b", "40cf0bc7e5266fdae58ca532f6178542"),
        ("results_s9/s9_stage_results.json", j(root, "results_s9/s9_stage_results.json"),
         "b75d20a9a6c18fde10a04d159f879e2a", "05ec220867aac2e10432e925093f427d"),
        ("results_s9/s9_cells.jsonl", j(root, "results_s9/s9_cells.jsonl"),
         "4b2b095fb5225c078004ea5edd30d73c", "b6dad0b14d9360c2fe2d262118ffdd77"),
        ("results_s9/s9_tier_facts.jsonl", j(root, "results_s9/s9_tier_facts.jsonl"),
         "aa11e137bc0b90322801657f9305ef57", "ca544c513bc6037d9497108f03743a3d"),
        ("results_s9/s9_build_summary.json", j(root, "results_s9/s9_build_summary.json"),
         "81ff42f73c9058887537be30a6d0ad80", "9fb72d9ddd0a702457345b979df4db95"),
        ("season4/data/s4_facts_aug.jsonl", j(root, "season4/data/s4_facts_aug.jsonl"),
         "03807e7a7f19f7c022c0595fd41fcf5a", "65be9810742e079f9db943f00a884ecb"),
        ("season4/data/s4_queries_aug.jsonl", j(root, "season4/data/s4_queries_aug.jsonl"),
         "63ab6fc0f23f4b8995e2b1d175482ccc", "5a732088926abed0eb7aaea821bf1a58"),
    ]
    return [gate_entry(n, p, lab, sb) for (n, p, lab, sb) in items]


# Verbatim copies from s7_exp06_stage1_parser.py (MD5 445dc13d...) so the
# builder stays stdlib-only; grouping semantics MUST match the frozen parser.
SUFFIXES = ["二期", "三期", "二号", "三号", "新站", "扩建", "新区", "改建", "东扩"]


def suffix_of(e):
    for s in SUFFIXES:
        if e.endswith(s) and len(e) > len(s):
            return s
    return ""


def stem_of(e):
    s = suffix_of(e)
    return e[:-len(s)] if s else e


def build_paraphrase(train_facts):
    """A3.14.1 seed order, verbatim: single rng, shuffle once FIRST,
    then 180 rounds x 6 templates on shuffled[i*6:i*6+6]."""
    rng = random.Random(SEED_TRAIN)
    shuffled = list(train_facts)          # file order copy
    rng.shuffle(shuffled)                 # step 2 (once, before any generation)
    rows = []
    for i in range(180):
        block = shuffled[i * 6:(i + 1) * 6]
        for t_idx, fact in enumerate(block):
            text = PARA_TEMPLATES[t_idx].format(ent=fact["entity"], attr=fact["attr"])
            rows.append({
                "source": "PARA%d" % (t_idx + 1),
                "text": text, "mention": fact["entity"], "attr": fact["attr"],
                "entity": fact["entity"], "slot_id": fact.get("slot_id"),
            })
    return rows, shuffled, rng


def build_t0_items(shuffled):
    """1:1 with paraphrase (A3.6): same shuffled facts, EXACT_TEMPLATE."""
    rows = []
    for fact in shuffled:
        text = EXACT_TEMPLATE.format(ent=fact["entity"], attr=fact["attr"])
        rows.append({
            "source": "T0", "text": text, "mention": fact["entity"],
            "attr": fact["attr"], "entity": fact["entity"],
            "slot_id": fact.get("slot_id"),
        })
    return rows


POOL40 = "山水林田湖海桥路城港村镇河阳川原野丘湾澳岛屿溪泉潭瀑霜雪云雾星月光华明清和安宁泰"


def neg_quotas(n4_quota=484):
    """N_NEG_TARGET split: N4 carve-out (floor(10%)) first, remainder split
    N1/N2/N3 by gen_pairs family shares, largest-remainder, deterministic.
    >>> PIN-CANDIDATE (user sign-off): N4 quota and PARA-form negative
    texts; see B0_IMPLEMENTATION_DESIGN.md. Set --n4-quota 0 to disable. <<<"""
    rest = N_NEG_TARGET - n4_quota
    total_neg = sum(GEN_PAIRS_NEG.values())
    raw = {k: rest * v / total_neg for k, v in GEN_PAIRS_NEG.items()}
    base = {k: int(v) for k, v in raw.items()}
    rem = rest - sum(base.values())
    order = sorted(raw, key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[:rem]:
        base[k] += 1
    if n4_quota > 0:
        base["N4"] = n4_quota
    return base


def build_negatives(shuffled, train_facts, rng, n4_quota=484, exclude_texts=()):
    """Faithful-extraction negative texts in PARA forms (round-robin over
    the 6 frozen templates per family). EXACT-form negatives were tested
    in sandbox and REJECTED: every distinct sibling/same-suffix EXACT text
    duplicates a T0 positive (same text+target), adding no signal.
    Target is always the faithful (mention, attr) surface; slot_id stays
    None (provenance only). Dedupe by text within negatives; attempts are
    capped and realized counts are reported (never silently refilled).
    N4 novel surfaces use exp01's frozen mutate_first_char method."""
    entities = sorted({f["entity"] for f in train_facts})
    entity_set = set(entities)
    slots = {(f["entity"], f["attr"]) for f in train_facts}
    attrs = sorted({f["attr"] for f in train_facts})
    by_stem = collections.defaultdict(list)
    by_suffix = collections.defaultdict(list)
    for e in entities:
        by_stem[stem_of(e)].append(e)
        by_suffix[suffix_of(e)].append(e)
    quotas = neg_quotas(n4_quota)
    out = []
    seen_texts = set(exclude_texts)
    novel_used = set()

    def emit(source, fact, ent, attr, tmpl_idx):
        text = PARA_TEMPLATES[tmpl_idx % 6].format(ent=ent, attr=attr)
        if text in seen_texts:
            return False
        seen_texts.add(text)
        out.append({
            "source": source, "text": text, "mention": ent, "attr": attr,
            "entity": ent, "slot_id": None,
            "provenance_fact_slot": fact.get("slot_id"),
            "template_idx": tmpl_idx % 6,
        })
        return True

    def mutate_first_char(name, forbidden):
        for _ in range(50):
            c = rng.choice(POOL40)
            if c != name[0]:
                cand = c + name[1:]
                if cand not in forbidden:
                    return cand
        return None

    def run_family(source, pick):
        need = quotas[source]
        attempts = 0
        cap = need * 200 + 10000
        emitted = 0
        while need > 0 and attempts < cap:
            fact = shuffled[attempts % len(shuffled)]
            attempts += 1
            got = pick(fact, emitted)
            if got is None:
                continue
            ent, attr = got
            if emit(source, fact, ent, attr, emitted):
                emitted += 1
                need -= 1

    def pick_n1(fact, _n):
        sibs = [e for e in by_stem.get(stem_of(fact["entity"]), [])
                if e != fact["entity"] and (e, fact["attr"]) in slots]
        return (rng.choice(sorted(sibs)), fact["attr"]) if sibs else None

    def pick_n2(fact, _n):
        cands = [e for e in by_suffix.get(suffix_of(fact["entity"]), [])
                 if stem_of(e) != stem_of(fact["entity"])
                 and (e, fact["attr"]) in slots]
        return (rng.choice(sorted(cands)), fact["attr"]) if cands else None

    def pick_n3(fact, _n):
        wrong = [a for a in attrs
                 if a != fact["attr"] and (fact["entity"], a) not in slots]
        return (fact["entity"], rng.choice(sorted(wrong))) if wrong else None

    def pick_n4(fact, _n):
        cand = mutate_first_char(fact["entity"], entity_set | novel_used)
        if cand is None:
            return None
        novel_used.add(cand)
        return (cand, fact["attr"])

    run_family("N1", pick_n1)
    run_family("N2", pick_n2)
    run_family("N3", pick_n3)
    if n4_quota > 0:
        run_family("N4", pick_n4)
    return out, quotas


def build_forgetting600(cells):
    """A3.14.3 verbatim reproduction procedure."""
    by = {}
    for c in cells:
        if c["kind"] == "answerable":
            by.setdefault((c["tier"], c["q"]), []).append(c["item_id"])
    rng = random.Random(SEED_FORGET)
    picked = []
    for key in sorted(by):
        ids = sorted(by[key])
        picked += [(key[0], key[1], i) for i in sorted(rng.sample(ids, 50))]
    lines = sorted("{}|{}|{}".format(t, q, i) for t, q, i in picked)
    blob = "\n".join(lines).encode("utf-8")
    digest = md5_bytes(blob)
    return picked, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--b0-dir", default=None,
                    help="default <root>/b0")
    ap.add_argument("--a27-md", default=None, help="default <root>/AMENDMENT_A2.7.md")
    ap.add_argument("--a27e1-md", default=None,
                    help="default <root>/AMENDMENT_A2.7_ERRATUM1.md")
    ap.add_argument("--out-dir", default=None, help="default <root>/results_b0")
    ap.add_argument("--strict-lab", action="store_true",
                    help="exit 3 unless every gate item is PASS_LAB")
    ap.add_argument("--n4-quota", type=int, default=484,
                    help="unknown-faithfulness negative quota (PIN-CANDIDATE)")
    args = ap.parse_args()

    root = args.root
    b0_dir = args.b0_dir or os.path.join(root, "b0")
    a27_md = args.a27_md or os.path.join(root, "AMENDMENT_A2.7.md")
    a27e1_md = args.a27e1_md or os.path.join(root, "AMENDMENT_A2.7_ERRATUM1.md")
    out_dir = args.out_dir or os.path.join(root, "results_b0")
    os.makedirs(out_dir, exist_ok=True)

    report = {"builder": "b0_exp01_build_data.py", "root": root,
              "strict_lab": bool(args.strict_lab)}

    # ---- 1) MD5 gate -----------------------------------------------------
    gate = run_gate(root, b0_dir, a27_md, a27e1_md)
    report["md5_gate"] = gate
    report["md5_gate_summary"] = dict(collections.Counter(g["status"] for g in gate))
    print("=== MD5 gate (14 items) ===")
    for g in gate:
        print("  %-38s %-9s raw=%s" % (g["item"], g["status"], g.get("md5_raw", "-")))

    # ---- 2) load pinned inputs ------------------------------------------
    facts_path = os.path.join(root, "season4/data/s4_facts_aug.jsonl")
    queries_path = os.path.join(root, "season4/data/s4_queries_aug.jsonl")
    cells_path = os.path.join(root, "results_s9/s9_cells.jsonl")
    facts = load_jsonl(facts_path)
    train_facts = [f for f in facts if f.get("split") == "train"]
    queries = load_jsonl(queries_path)
    cells = load_jsonl(cells_path)
    report["inputs"] = {
        "n_train_facts": len(train_facts),
        "n_cells": len(cells),
    }
    print("train facts: %d (expect 1080)" % len(train_facts))

    # ---- 3) paraphrase + T0 items ---------------------------------------
    para_rows, shuffled, rng = build_paraphrase(train_facts)
    t0_rows = build_t0_items(shuffled)
    print("paraphrase items: %d (expect 1080), T0 items: %d (expect 1080)"
          % (len(para_rows), len(t0_rows)))

    # hard constraint: generated paraphrase texts disjoint from ALL S9 cell texts
    cell_texts = {c["text"] for c in cells}
    para_texts = {r["text"] for r in para_rows}
    overlap = sorted(para_texts & cell_texts)
    report["para_overlap_with_s9cells"] = {
        "n_overlap": len(overlap), "examples": overlap[:10],
        "pass": len(overlap) == 0,
    }
    print("paraphrase ∩ s9_cells texts: %d (expect 0)" % len(overlap))

    # provenance: generated T0 texts must equal s4 train 'exact' query texts
    train_exact_texts = {q["text"] for q in queries
                         if q.get("split") == "train" and q.get("query_type") == "exact"}
    t0_texts = {r["text"] for r in t0_rows}
    report["t0_provenance"] = {
        "n_train_exact_queries": len(train_exact_texts),
        "generated_equals_train_exact": t0_texts == train_exact_texts,
        "n_only_generated": len(t0_texts - train_exact_texts),
        "n_only_train_queries": len(train_exact_texts - t0_texts),
    }
    print("T0 generated == train exact queries: %s"
          % report["t0_provenance"]["generated_equals_train_exact"])

    # ---- 4) negatives (rng continues AFTER paraphrase generation) -------
    neg_rows, quotas = build_negatives(
        shuffled, train_facts, rng, n4_quota=args.n4_quota,
        exclude_texts={r["text"] for r in t0_rows} | para_texts)
    neg_counts = dict(collections.Counter(r["source"] for r in neg_rows))
    # duplication vs positives (reported, not refilled)
    pos_texts = {r["text"] for r in t0_rows} | para_texts
    neg_text_dup_pos = sum(1 for r in neg_rows if r["text"] in pos_texts)
    report["negatives"] = {
        "quotas_target": quotas, "realized": neg_counts,
        "n_total_target": N_NEG_TARGET, "n_total_realized": len(neg_rows),
        "n_negative_texts_also_in_positives": neg_text_dup_pos,
        "note": "PIN-CANDIDATE: N4=%d carve-out, PARA-form negative texts; "
                "EXACT-form negatives tested in sandbox and rejected "
                "(duplicate T0 positives)." % args.n4_quota,
    }
    print("negatives: target %s realized %s (text dup vs positives: %d)"
          % (quotas, neg_counts, neg_text_dup_pos))

    # hard constraint (A3.6): NO training text may reuse an S9 exam text.
    # Applies to positives AND negatives (positives checked above as well).
    all_train_texts = ({r["text"] for r in t0_rows} | para_texts
                       | {r["text"] for r in neg_rows})
    all_overlap = sorted(all_train_texts & cell_texts)
    report["all_train_overlap_with_s9cells"] = {
        "n_overlap": len(all_overlap), "examples": all_overlap[:10],
        "pass": len(all_overlap) == 0,
    }
    print("ALL train items ∩ s9_cells texts: %d (expect 0)" % len(all_overlap))

    # ---- 5) forgetting subsample ----------------------------------------
    picked, digest = build_forgetting600(cells)
    report["forgetting600"] = {
        "n": len(picked), "digest": digest,
        "digest_expected": FORGET_DIGEST_EXPECTED,
        "digest_pass": digest == FORGET_DIGEST_EXPECTED,
    }
    print("forgetting600: n=%d digest=%s pass=%s"
          % (len(picked), digest, digest == FORGET_DIGEST_EXPECTED))

    # ---- 6) write outputs -------------------------------------------------
    train_items = t0_rows + para_rows + neg_rows
    for idx, r in enumerate(train_items):
        r2 = dict(r)
        r2["train_id"] = "b0train-%06d" % idx
        train_items[idx] = r2
    train_path = os.path.join(out_dir, "b0_train_items.jsonl")
    with open(train_path, "w", encoding="utf-8") as fh:
        for r in train_items:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    picked_set = {(t, q, i) for (t, q, i) in picked}
    forget_rows = [c for c in cells
                   if (c["tier"], c["q"], c["item_id"]) in picked_set
                   and c["kind"] == "answerable"]
    forget_path = os.path.join(out_dir, "b0_forgetting600.json")
    with open(forget_path, "w", encoding="utf-8") as fh:
        json.dump({"n": len(forget_rows), "digest": digest,
                   "seed": SEED_FORGET, "items": forget_rows},
                  fh, ensure_ascii=False, indent=1)

    report_path = os.path.join(out_dir, "b0_build_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("wrote %s (%d items), %s, %s" % (train_path, len(train_items),
                                           forget_path, report_path))

    # ---- exit discipline --------------------------------------------------
    assert_fail = (len(overlap) > 0 or len(all_overlap) > 0
                   or digest != FORGET_DIGEST_EXPECTED
                   or not report["t0_provenance"]["generated_equals_train_exact"]
                   or len(train_facts) != 1080
                   or len(para_rows) != 1080 or len(t0_rows) != 1080)
    if assert_fail:
        print("ASSERT_FAIL: pinned construction check failed (see report)")
        return 4
    if args.strict_lab and any(g["status"] != "PASS_LAB" for g in gate):
        print("STRICT_LAB_FAIL: at least one MD5 gate item is not PASS_LAB")
        return 3
    print("BUILD_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
