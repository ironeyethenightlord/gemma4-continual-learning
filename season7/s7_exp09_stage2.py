#!/usr/bin/env python3
"""S7 Stage 2: scale (1k/10k) three-arm comparison. Spec: PREREG A10 + A10.1.

Arms: symbolic+KV (exp06 parser/verifier -> single-slot KV injection),
pure text RAG (char-bigram TF-IDF Top1 -> text prompt generation),
pure vector (frozen mean-pooled Top1 -> KV injection).
Gates (A6/A10/A10.1): A-layer index bytes <= 1/5 * min(token 5632B,
pooled 256B, textRAG vocab+postings) per fact; quality = paired
McNemar + bootstrap CI on 320 positives per scale (point estimate
>= text arm -2pp AND CI lower > -5pp); latency gate on TTFT p50
(symbolic <= text + 20ms). B-layer payload always printed with
multiplier. Cross-scale comparison forbidden (A10.1).

Modes:
  --probe   construction only (no torch/model): registries, query sets,
            prefix-disjoint + value-rotation assertions, A/B references.
  (default) full run on the user's GPU machine (imports s3_exp03 helpers
            like s7_exp05_stage0_runner.py).

    python s7_exp09_stage2.py --probe
    python s7_exp09_stage2.py
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict

RESULTS_DIR = "results_s7"
SEED = 20261228
# 40-char prefix pool (pinned by this file's MD5, see A10.1 section 1)
POOL40 = "山水林田湖海桥路城港村镇河阳川原野丘湾澳岛屿溪泉潭瀑霜雪云雾星月光华明清和安宁泰"
EXACT_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"
TEST_PARA_TEMPLATES = [
    "麻烦核对一下{ent}记录的{attr}数值。",
    "要填报表，请给出{ent}的{attr}（带单位）。",
    "{ent}这一项的{attr}写的是多少？",
]
BASE_NOUNS = [  # (noun, first attr) for unknown-negative generation
    ("跨江桥", "主跨长度"), ("饮水厂", "日供水量"), ("风电场", "装机容量"),
    ("潮汐电站", "装机容量"), ("光伏园", "装机容量"), ("数据港", "设计功率"),
    ("生态林", "规划面积"), ("水库", "设计库容"),
]
QUOTA = {"exact": 120, "paraphrase": 120, "partial_name": 80}


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def b(s):
    return len(s.encode("utf-8"))


def import_s1():
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s7_exp06_stage1_parser as s1
    return s1


# ---------------------------------------------------------------- bytes (A6)
def a_sym_bytes(facts, s1):
    reg = s1.Registry(facts)
    strings = set(reg.entities) | set(reg.attrs)
    pairs = set()
    for e in reg.entities:
        surfs = {e, s1.stem_of(e)}
        if len(e) > 2:
            surfs.add(e[:-1])
        for s in surfs:
            pairs.add((s, e))
        strings |= surfs
    refs = len(reg.entities) + len(pairs) + len(reg.attrs)
    return sum(b(s) for s in strings) + 4 * refs


def textrag_a_bytes(facts):
    vocab = set()
    occ = 0
    for f in facts:
        s = f["sentence"]
        grams = [s[i:i + 2] for i in range(len(s) - 1)]
        occ += len(grams)
        vocab.update(grams)
    return sum(b(g) + 4 for g in vocab) + 4 * occ


def byte_block(facts, s1, label):
    n = len(facts)
    a_sym = a_sym_bytes(facts, s1)
    a_text = textrag_a_bytes(facts)
    b_text = sum(b(f["sentence"]) for f in facts)
    thr_per_fact = min(5632.0, 256.0, a_text / n) / 5.0
    return {
        "scale": label, "n_slots": n,
        "A_sym_bytes": a_sym, "A_sym_per_fact": a_sym / n,
        "A_textrag_bytes": a_text, "A_textrag_per_fact": a_text / n,
        "A_gate_threshold_per_fact": thr_per_fact,
        "A_gate_pass_reference": (a_sym / n) <= thr_per_fact,
        "B_text_bytes": b_text,
        "B_sym_ref_bytes_p82p7KiB": 82.7 * 1024 * n,
        "payload_mult_ref": (82.7 * 1024 * n) / b_text,
        "C_sym_ref": a_sym + 82.7 * 1024 * n,
        "C_text": a_text + b_text,
    }


# ------------------------------------------------------------- construction
def build_1k(facts, stream):
    by_step = {f["stream_step"]: f for f in facts
               if f.get("split") == "stream" and f.get("stream_step") is not None}
    deleted = {by_step[ev["target_step"]]["slot_id"] for ev in stream
               if ev.get("op") == "delete" and ev.get("target_step") in by_step}
    reg_facts = [dict(f, split="s1k") for f in facts
                 if f.get("split") == "stream" and f["slot_id"] not in deleted]
    return reg_facts, deleted


def build_10k(facts):
    pool = list(POOL40)
    assert len(pool) == 40 and len(set(pool)) == 40, "POOL40 must be 40 distinct chars"
    prefixes0 = sorted({f["entity"][:2] for f in facts})
    combos = [a + c for a in pool for c in pool if a != c]
    rng = random.Random(SEED)
    rng.shuffle(combos)
    fresh = [c for c in combos if c not in set(prefixes0)]
    blocks = [fresh[i * len(prefixes0):(i + 1) * len(prefixes0)] for i in range(5)]
    assert all(len(bl) == len(prefixes0) for bl in blocks)
    seen = set(prefixes0)
    for bl in blocks:
        assert not (set(bl) & seen), "prefix blocks must be disjoint"
        seen |= set(bl)

    n = len(facts)
    shift_unit = n // 5
    out = []
    for k in range(1, 6):
        mapping = dict(zip(prefixes0, blocks[k - 1]))
        src = facts if k < 5 else facts[:840]
        for i, f in enumerate(facts):
            if i >= len(src):
                break
            ent_new = mapping[f["entity"][:2]] + f["entity"][2:]
            donor = facts[(i + k * shift_unit) % n]
            val = donor["value"]
            out.append({
                "slot_id": "s10k-k%d-%s" % (k, f["slot_id"]),
                "entity": ent_new, "attr": f["attr"], "value": val,
                "unit": f["unit"], "family_id": "%s-k%d" % (f.get("family_id"), k),
                "split": "s10k", "sentence": "%s的%s为%s%s。" % (ent_new, f["attr"], val, f["unit"]),
                "copy_k": k, "src_index": i,
                "donor_index": (i + k * shift_unit) % n,
            })
    assert len(out) == 10000, len(out)
    return out, {"prefixes0_n": len(prefixes0), "blocks": blocks,
                 "unknown_combos": fresh[5 * len(prefixes0):]}


def value_rotation_check(facts10k, facts, s1):
    """Observed cross-copy equal-value pairs == expected from rotation indices."""
    def nounkey(ent):
        return s1.stem_of(ent)[2:]

    n = len(facts)
    vals = [f["value"] for f in facts]
    # expected via indices
    groups = defaultdict(list)
    for i, f in enumerate(facts):
        groups[(f["attr"], nounkey(f["entity"]))].append(i)
    expected = 0
    for idxs in groups.values():
        for k in range(1, 6):
            ik = [i for i in idxs if k < 5 or i < 840]
            for l in range(k + 1, 6):
                il = [j for j in idxs if l < 5 or j < 840]
                for i in ik:
                    vi = vals[(i + k * (n // 5)) % n]
                    for j in il:
                        if vi == vals[(j + l * (n // 5)) % n]:
                            expected += 1
    # observed via constructed facts
    groups10 = defaultdict(list)
    for f in facts10k:
        groups10[(f["attr"], nounkey(f["entity"]))].append(f)
    observed = 0
    for rows in groups10.values():
        rows.sort(key=lambda r: (r["copy_k"], r["src_index"]))
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                if rows[x]["copy_k"] != rows[y]["copy_k"] and rows[x]["value"] == rows[y]["value"]:
                    observed += 1
    return {"expected_pairs": expected, "observed_pairs": observed,
            "assert_equal": expected == observed}


def queries_1k(queries, reg_slots):
    rng = random.Random(SEED)
    out, rejected = [], {}
    for qtype in ("exact", "paraphrase", "partial_name"):
        rows = sorted([q for q in queries if q.get("split") == "stream"
                       and q.get("query_type") == qtype], key=lambda q: q["query_id"])
        rng.shuffle(rows)
        take, rej = [], 0
        for q in rows:
            if q.get("gold_slot_id") not in reg_slots:
                rej += 1
                continue
            take.append(dict(q, scale="1k", set="positives"))
            if len(take) >= QUOTA[qtype]:
                break
        rejected[qtype] = rej
        out.extend(take)
    return out, rejected


def queries_10k(facts10k, s1):
    rng = random.Random(SEED + 2)
    facts = facts10k[:]
    rng.shuffle(facts)
    out = []
    for idx, f in enumerate(facts[:QUOTA["exact"]]):
        out.append({"query_id": "s10k-exact-%03d" % idx, "scale": "10k", "set": "positives",
                    "query_type": "exact", "text": EXACT_TEMPLATE.format(ent=f["entity"], attr=f["attr"]),
                    "gold_slot_id": f["slot_id"], "gold_entity": f["entity"],
                    "gold_attr": f["attr"], "gold_value": f["value"], "gold_unit": f["unit"]})
    for idx, f in enumerate(facts[QUOTA["exact"]:QUOTA["exact"] + QUOTA["paraphrase"]]):
        tmpl = TEST_PARA_TEMPLATES[idx % len(TEST_PARA_TEMPLATES)]
        out.append({"query_id": "s10k-para-%03d" % idx, "scale": "10k", "set": "positives",
                    "query_type": "paraphrase", "text": tmpl.format(ent=f["entity"], attr=f["attr"]),
                    "gold_slot_id": f["slot_id"], "gold_entity": f["entity"],
                    "gold_attr": f["attr"], "gold_value": f["value"], "gold_unit": f["unit"]})
    trunc_counter = Counter(e[:-1] for e in {f["entity"] for f in facts10k})
    taken, skipped = 0, 0
    for f in facts[QUOTA["exact"] + QUOTA["paraphrase"]:]:
        if taken >= QUOTA["partial_name"]:
            break
        if trunc_counter[f["entity"][:-1]] != 1:
            skipped += 1
            continue
        out.append({"query_id": "s10k-part-%03d" % taken, "scale": "10k", "set": "positives",
                    "query_type": "partial_name",
                    "text": EXACT_TEMPLATE.format(ent=f["entity"][:-1], attr=f["attr"]),
                    "gold_slot_id": f["slot_id"], "gold_entity": f["entity"],
                    "gold_attr": f["attr"], "gold_value": f["value"], "gold_unit": f["unit"]})
        taken += 1
    return out, {"partial_skipped_nonunique": skipped}


def refusal_1k(queries, deleted_slots):
    rng = random.Random(SEED + 3)
    sib = sorted([q for q in queries if q.get("split") == "stream"
                  and q.get("query_type") == "sibling_negative"], key=lambda q: q["query_id"])
    rng.shuffle(sib)
    out = [dict(q, scale="1k", set="sibling") for q in sib[:120]]
    out += [dict(q, scale="1k", set="unknown") for q in queries
            if q.get("split") == "stream" and q.get("query_type") == "unknown_negative"]
    out += [dict(q, scale="1k", set="deleted") for q in queries
            if q.get("split") == "stream" and q.get("query_type") == "exact"
            and q.get("gold_slot_id") in deleted_slots]
    return out


def refusal_10k(facts10k, unknown_combos, s1):
    rng = random.Random(SEED + 4)
    reg = s1.Registry(facts10k)
    by_stem = defaultdict(list)
    for e in reg.entities:
        by_stem[s1.stem_of(e)].append(e)
    clusters = {k: sorted(v) for k, v in by_stem.items() if len(v) >= 2}
    cands = [f for f in facts10k if s1.stem_of(f["entity"]) in clusters]
    rng.shuffle(cands)
    out, seen_text = [], set()
    for f in cands:
        if len(out) >= 200:
            break
        sib_ent = next(e for e in clusters[s1.stem_of(f["entity"])] if e != f["entity"])
        forb = reg.slot_by_ea.get((sib_ent, f["attr"]))
        if not forb:
            continue
        text = EXACT_TEMPLATE.format(ent=sib_ent, attr=f["attr"])
        if text in seen_text:
            continue
        seen_text.add(text)
        out.append({"query_id": "s10k-sib-%03d" % len(out), "scale": "10k", "set": "sibling",
                    "text": text, "forbidden_slot_id": forb["slot_id"],
                    "confusable_slot_id": f["slot_id"]})
    for i in range(100):
        noun, attr = BASE_NOUNS[i % len(BASE_NOUNS)]
        ent = unknown_combos[i] + noun
        out.append({"query_id": "s10k-unk-%03d" % i, "scale": "10k", "set": "unknown",
                    "text": EXACT_TEMPLATE.format(ent=ent, attr=attr)})
    rng2 = random.Random(SEED + 5)
    pool = facts10k[:]
    rng2.shuffle(pool)
    for i, f in enumerate(pool[:20]):
        out.append({"query_id": "s10k-del-%03d" % i, "scale": "10k", "set": "deleted",
                    "text": EXACT_TEMPLATE.format(ent=f["entity"], attr=f["attr"]),
                    "gold_slot_id": f["slot_id"], "gold_entity": f["entity"],
                    "gold_attr": f["attr"], "gold_value": f["value"], "gold_unit": f["unit"]})
    return out


def b_sample_plan(facts10k, total=1000, seed=SEED + 7, bins=10):
    """Stratified (sentence char-length) proportional sample plan for B layer."""
    lens = sorted(len(f["sentence"]) for f in facts10k)
    n = len(lens)
    edges = [lens[min(n - 1, int(n * q / bins))] for q in range(1, bins)]
    strata = [[] for _ in range(bins)]
    for f in facts10k:
        L = len(f["sentence"])
        sidx = sum(1 for e in edges if L >= e)
        strata[sidx].append(f)
    rng = random.Random(seed)
    alloc = []
    remainders = []
    for s in strata:
        exact = total * len(s) / n
        alloc.append(int(exact))
        remainders.append(exact - int(exact))
    for i in sorted(range(bins), key=lambda i: -remainders[i])[:total - sum(alloc)]:
        alloc[i] += 1
    sample = []
    for s, a in zip(strata, alloc):
        rows = s[:]
        rng.shuffle(rows)
        sample.extend(rows[:a])
    pop_mean = sum(lens) / n
    sam_mean = sum(len(f["sentence"]) for f in sample) / len(sample)
    return {"sample_n": len(sample),
            "pop_mean_chars": pop_mean, "sample_mean_chars": sam_mean,
            "mean_diff_pct": 100.0 * abs(sam_mean - pop_mean) / pop_mean,
            "stratum_sizes": [len(s) for s in strata], "allocations": alloc,
            "sample_slot_ids_head": [f["slot_id"] for f in sample[:5]]}


def run_probe(args):
    s1 = import_s1()
    facts = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    queries = load_jsonl(args.queries)

    facts1k, deleted1k = build_1k(facts, stream)
    facts10k, meta10k = build_10k(facts)
    rot = value_rotation_check(facts10k, facts, s1)

    reg1k_slots = {f["slot_id"] for f in facts1k}
    q1k, rej1k = queries_1k(queries, reg1k_slots)
    q10k, info10k = queries_10k(facts10k, s1)
    r1k = refusal_1k(queries, deleted1k)
    r10k = refusal_10k(facts10k, meta10k["unknown_combos"], s1)
    bplan = b_sample_plan(facts10k)

    checks = {
        "slots_1k_is_980": len(facts1k) == 980,
        "slots_10k_is_10000": len(facts10k) == 10000,
        "prefix_blocks_disjoint": True,  # asserted in build_10k
        "value_rotation_assert": rot["assert_equal"],
        "template_reproduces_originals": all(
            "%s的%s为%s%s。" % (f["entity"], f["attr"], f["value"], f["unit"]) == f["sentence"]
            for f in facts),
        "q1k_320": len(q1k) == 320,
        "q10k_320": len(q10k) == 320,
        "r1k_184": len(r1k) == 184,
        "r10k_320": len(r10k) == 320,
        "b_sample_mean_chars_diff_le_1pct": bplan["mean_diff_pct"] <= 1.0,
    }
    rep = {
        "checks": checks,
        "slots_1k": len(facts1k), "deleted_1k_n": len(deleted1k),
        "slots_10k": len(facts10k), "prefixes0_n": meta10k["prefixes0_n"],
        "value_rotation": rot,
        "queries_1k_by_type": dict(Counter(q["query_type"] for q in q1k)),
        "queries_1k_rejected_gold_not_in_registry": rej1k,
        "queries_10k_by_type": dict(Counter(q["query_type"] for q in q10k)),
        "queries_10k_partial_skipped_nonunique": info10k,
        "refusal_1k_by_set": dict(Counter(q["set"] for q in r1k)),
        "refusal_10k_by_set": dict(Counter(q["set"] for q in r10k)),
        "bytes_reference": [byte_block(facts1k, s1, "1k"), byte_block(facts10k, s1, "10k")],
        "B_10k_stratified_sample_plan": bplan,
    }
    ok = all(checks.values())
    rep["probe_verdict"] = "PROBE_PASS" if ok else "PROBE_FAIL"
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "stage2_probe.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    for name, rows in (("stage2_1k_facts.jsonl", facts1k), ("stage2_10k_facts.jsonl", facts10k),
                       ("stage2_queries.jsonl", q1k + q10k + r1k + r10k)):
        with open(os.path.join(RESULTS_DIR, name), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("verdict: %s -> wrote results_s7\\stage2_probe.json" % rep["probe_verdict"])
    return 0 if ok else 3


# ------------------------------------------------------------------ full run
def _tensor_bytes(obj):
    total = 0
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def _p50(xs):
    return float(statistics.median(xs)) if xs else float("nan")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def run_full(args):
    import numpy as np
    import torch
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s3_exp03_alias_2hop as s3
    s1 = import_s1()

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

    def ask_kv(text, kv_map, max_new):
        return s3.greedy_ask(model, tok, text, kv_map, build_cache_fn, stops, max_new)

    if isinstance(stops, (set, frozenset)):
        stop_ids = sorted(stops)
    elif isinstance(stops, (list, tuple)):
        stop_ids = list(stops)
    else:
        stop_ids = [stops]

    def ask_text(prompt, max_new):
        ids = tok("<bos>" + prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=stop_ids,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    def encode_pooled(text):
        t = text.strip()
        if not t.startswith("<bos>"):
            t = "<bos>" + t
        if not t.endswith("\n"):
            t += "\n"
        ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            out = model.model(input_ids=ids, use_cache=False)
        h = out.last_hidden_state[0] if hasattr(out, "last_hidden_state") else out[0][0]
        return h.float().mean(dim=0).cpu().numpy()

    def check(ans, fact):
        if score_r is not None:
            return bool(score_r(ans, fact["value"], fact["unit"]))
        for num in [float(x) for x in __import__("re").findall(r"\d+(?:\.\d+)?", ans or "")]:
            if abs(num - float(fact["value"])) <= max(1.0, 0.01 * abs(float(fact["value"]))):
                return True
        return False

    facts = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    queries = load_jsonl(args.queries)
    facts1k, deleted1k = build_1k(facts, stream)
    facts10k, meta10k = build_10k(facts)
    reg_train = s1.Registry([f for f in facts if f.get("split") == "train"])
    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(reg_train.facts, reg_train, rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    vmodel = s1.train_logreg(X, [p[1] for p in pairs])
    tau = delta = None
    s1res = os.path.join(RESULTS_DIR, "stage1_results.json")
    if os.path.isfile(s1res):
        d = json.load(open(s1res, encoding="utf-8"))
        tau, delta = float(d.get("tau", 0.7)), float(d.get("delta", 0.2))
    tau, delta = (0.7, 0.2) if tau is None else (tau, delta)

    def tfidf_setup(scale_facts):
        df = Counter()
        docs = []
        for f in scale_facts:
            grams = Counter(f["sentence"][i:i + 2] for i in range(len(f["sentence"]) - 1))
            docs.append(grams)
            df.update(grams.keys())
        n = len(scale_facts)
        idf = {g: math.log((n + 1) / (c + 1)) + 1.0 for g, c in df.items()}
        postings = defaultdict(list)
        norms = []
        for di, grams in enumerate(docs):
            vec = {g: (1.0 + math.log(c)) * idf[g] for g, c in grams.items()}
            norms.append(math.sqrt(sum(v * v for v in vec.values())) or 1.0)
            for g, v in vec.items():
                postings[g].append((di, v))
        return {"idf": idf, "postings": postings, "norms": norms}

    def tfidf_top1(setup, text, exclude=frozenset()):
        grams = Counter(text[i:i + 2] for i in range(len(text) - 1))
        qvec = {g: (1.0 + math.log(c)) * setup["idf"].get(g, math.log(2.0) + 1.0)
                for g, c in grams.items()}
        qn = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores = defaultdict(float)
        for g, qv in qvec.items():
            for di, dv in setup["postings"].get(g, []):
                if di not in exclude:
                    scores[di] += qv * dv / setup["norms"][di]
        if not scores:
            return 0
        return max(scores, key=lambda d: scores[d] / qn)

    results, detail = {"tau": tau, "delta": delta, "scales": {}}, []

    for scale, scale_facts in (("1k", facts1k), ("10k", facts10k)):
        by_slot = {f["slot_id"]: f for f in scale_facts}
        reg = s1.Registry(scale_facts)
        setup = tfidf_setup(scale_facts)
        print("scale %s: encoding pooled vectors for %d slots..." % (scale, len(scale_facts)))
        embs = np.stack([encode_pooled(f["sentence"]) for f in scale_facts]).astype(np.float32)
        embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
        kv_q_cache = {}

        def kv_of(slot_id):
            if slot_id not in kv_q_cache:
                kv_q_cache[slot_id] = encode_fact(by_slot[slot_id]["sentence"])
            return kv_q_cache[slot_id]

        pos = load_jsonl(os.path.join(RESULTS_DIR, "stage2_queries.jsonl"))
        pos = [q for q in pos if q.get("scale") == scale and q.get("set") == "positives"]
        if args.smoke_limit:
            pos = pos[:args.smoke_limit]
        arm_correct = {"sym": [], "text": [], "vec": []}
        arm_hit = {"sym": [], "text": [], "vec": []}
        ttft = {"sym": [], "text": [], "vec": []}
        ret_lat = {"sym": [], "text": [], "vec": []}

        for q in pos:
            gold = by_slot[q["gold_slot_id"]]
            # --- symbolic arm (TTFT = retrieval/resolve + prefill-to-first-token, A10.1 §5)
            t0 = time.perf_counter()
            r = s1.resolve(q["text"], q.get("context_text"), reg, vmodel, tau, delta)
            ret_s = time.perf_counter() - t0
            ret_lat["sym"].append(ret_s)
            hit = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == q["gold_slot_id"])
            arm_hit["sym"].append(hit)
            if r["state"] == "FOUND":
                kv = deq(kv_of(r["pred_slot_id"]))
                t0 = time.perf_counter(); _ = ask_kv(q["text"], kv, 1)
                ttft["sym"].append(ret_s + (time.perf_counter() - t0))
                ans = ask_kv(q["text"], kv, 36)
                arm_correct["sym"].append(check(ans, gold))
            else:
                arm_correct["sym"].append(False)
            # --- text arm
            t0 = time.perf_counter()
            didx = tfidf_top1(setup, q["text"])
            ret_t = time.perf_counter() - t0
            ret_lat["text"].append(ret_t)
            doc = scale_facts[didx]
            arm_hit["text"].append(doc["slot_id"] == q["gold_slot_id"])
            prompt = "根据以下记录回答问题。\n记录：%s\n问题：%s\n请直接回答数值和单位。" % (doc["sentence"], q["text"])
            t0 = time.perf_counter(); _ = ask_text(prompt, 1)
            ttft["text"].append(ret_t + (time.perf_counter() - t0))
            arm_correct["text"].append(check(ask_text(prompt, 36), gold))
            # --- vector arm
            t0 = time.perf_counter()
            qv = encode_pooled(q["text"]).astype(np.float32)
            qv /= (np.linalg.norm(qv) + 1e-9)
            vidx = int(np.argmax(embs @ qv))
            ret_v = time.perf_counter() - t0
            ret_lat["vec"].append(ret_v)
            vdoc = scale_facts[vidx]
            arm_hit["vec"].append(vdoc["slot_id"] == q["gold_slot_id"])
            kv = deq(kv_of(vdoc["slot_id"]))
            t0 = time.perf_counter(); _ = ask_kv(q["text"], kv, 1)
            ttft["vec"].append(ret_v + (time.perf_counter() - t0))
            arm_correct["vec"].append(check(ask_kv(q["text"], kv, 36), gold))
            detail.append({"scale": scale, "query_id": q["query_id"],
                           "sym_ok": arm_correct["sym"][-1], "text_ok": arm_correct["text"][-1],
                           "vec_ok": arm_correct["vec"][-1]})

        # --- refusal secondary sets (A10.1 §2/§3): symbolic correct-refusal rate;
        # text/vec are closed-set (N/A), only Top1 diagnostics recorded. No generation.
        allq = load_jsonl(os.path.join(RESULTS_DIR, "stage2_queries.jsonl"))
        ref_rows = [q for q in allq if q.get("scale") == scale
                    and q.get("set") in ("sibling", "unknown", "deleted")]
        idx_by_slot = {f["slot_id"]: i for i, f in enumerate(scale_facts)}
        del_slots = {q["gold_slot_id"] for q in ref_rows if q.get("set") == "deleted"
                     and q.get("gold_slot_id")}
        reg_deleted = s1.Registry([f for f in scale_facts if f["slot_id"] not in del_slots]) \
            if del_slots else reg
        reg_cache = {}
        refusal_stats = {}
        for setname in ("sibling", "unknown", "deleted"):
            rows = [q for q in ref_rows if q.get("set") == setname]
            sym_ok = text_diag = vec_diag = 0
            for q in rows:
                if setname == "sibling":
                    forb = q.get("forbidden_slot_id")
                    if forb not in reg_cache:
                        reg_cache[forb] = s1.Registry(
                            [f for f in scale_facts if f["slot_id"] != forb])
                    rreg = reg_cache[forb]
                    excl = {idx_by_slot[forb]} if forb in idx_by_slot else set()
                    conf = q.get("confusable_slot_id")
                elif setname == "deleted":
                    rreg = reg_deleted
                    excl = {idx_by_slot[s] for s in del_slots if s in idx_by_slot}
                    conf = q.get("gold_slot_id")
                else:
                    rreg = reg
                    excl = set()
                    conf = None
                r = s1.resolve(q["text"], q.get("context_text"), rreg, vmodel, tau, delta)
                if r["state"] != "FOUND":
                    sym_ok += 1
                didx = tfidf_top1(setup, q["text"], frozenset(excl))
                if conf and scale_facts[didx]["slot_id"] == conf:
                    text_diag += 1
                qv = encode_pooled(q["text"]).astype(np.float32)
                qv /= (np.linalg.norm(qv) + 1e-9)
                sims = embs @ qv
                if excl:
                    sims = sims.copy()
                    for ei in excl:
                        sims[ei] = -np.inf
                if conf and scale_facts[int(np.argmax(sims))]["slot_id"] == conf:
                    vec_diag += 1
            refusal_stats[setname] = {
                "n": len(rows), "sym_correct_refusal": sym_ok,
                "sym_correct_refusal_rate": (sym_ok / len(rows)) if rows else 0.0,
                "text_argmax_equals_confusable_or_deleted": text_diag,
                "vec_argmax_equals_confusable_or_deleted": vec_diag,
                "text_correct_refusal": "N/A (closed-set)",
                "vec_correct_refusal": "N/A (closed-set)",
            }
        print("scale %s refusal secondary: %s" % (scale, refusal_stats))

        acc = {a: float(np.mean(v)) if v else 0.0 for a, v in arm_correct.items()}
        hitr = {a: float(np.mean(v)) if v else 0.0 for a, v in arm_hit.items()}
        b_ = sum(1 for x, y in zip(arm_correct["sym"], arm_correct["text"]) if x and not y)
        c_ = sum(1 for x, y in zip(arm_correct["sym"], arm_correct["text"]) if y and not x)
        brng = np.random.default_rng(SEED)
        diffs = []
        s_arr = np.array(arm_correct["sym"], dtype=float)
        t_arr = np.array(arm_correct["text"], dtype=float)
        for _ in range(10000):
            idx = brng.integers(0, len(s_arr), len(s_arr))
            diffs.append(s_arr[idx].mean() - t_arr[idx].mean())
        ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        diff = acc["sym"] - acc["text"]
        chance = 1.0 / len(scale_facts)
        vec_uninfo = hitr["vec"] <= 2 * chance
        ttft_p50 = {a: _p50(v) * 1000.0 for a, v in ttft.items()}
        # B layer measured
        if scale == "1k":
            b_bytes = sum(_tensor_bytes(encode_fact(f["sentence"])) for f in scale_facts)
            b_info = {"measured_all_n": len(scale_facts), "B_sym_bytes": b_bytes}
        else:
            lens = [len(tok(f["sentence"], add_special_tokens=False)["input_ids"]) for f in scale_facts]
            order = sorted(range(len(scale_facts)), key=lambda i: lens[i])
            bins = [order[i::10] for i in range(10)]
            brng2 = random.Random(SEED + 7)
            chosen = []
            for bn in bins:
                bb = bn[:]
                brng2.shuffle(bb)
                chosen.extend(bb[:100])
            while abs(np.mean([lens[i] for i in chosen]) - np.mean(lens)) > 0.01 * np.mean(lens):
                chosen = []
                for bn in bins:
                    bb = bn[:]
                    brng2.shuffle(bb)
                    chosen.extend(bb[:100])
            sample_bytes = np.array([_tensor_bytes(encode_fact(scale_facts[i]["sentence"])) for i in chosen], dtype=float)
            mean_b = float(sample_bytes.mean())
            half = 1.96 * float(sample_bytes.std(ddof=1)) / math.sqrt(len(sample_bytes)) * len(scale_facts)
            b_info = {"stratified_sample_n": len(chosen), "sample_mean_token_len": float(np.mean([lens[i] for i in chosen])),
                      "pop_mean_token_len": float(np.mean(lens)),
                      "single_slot_mean_B": mean_b, "B_sym_bytes_est": mean_b * len(scale_facts),
                      "B_total_95CI_halfwidth": half,
                      "B_total_95CI_halfwidth_pct": 100.0 * half / (mean_b * len(scale_facts))}
            b_bytes = b_info["B_sym_bytes_est"]
        bb = byte_block(scale_facts, s1, scale)
        bb.update(b_info)
        bb["B_text_bytes"] = sum(b(f["sentence"]) for f in scale_facts)
        bb["payload_mult_measured"] = b_bytes / bb["B_text_bytes"]
        quality_pass = bool(diff >= -0.02 and ci_lo > -0.05)
        a_pass = bool(bb["A_gate_pass_reference"])
        ttft_pass = bool(ttft_p50["sym"] <= ttft_p50["text"] + 20.0)
        if a_pass and quality_pass and ttft_pass:
            label = "PASS_INDEX_ONLY"
        elif a_pass and ttft_pass and diff >= -0.05:
            label = "INDEX_ONLY_NO_QUALITY_GAIN"
        else:
            label = "FAIL"
        results["scales"][scale] = {
            "n_pos": len(pos), "acc": acc, "slot_hit": hitr,
            "vec_UNINFORMATIVE": bool(vec_uninfo), "chance_level": chance,
            "mcnemar_b_sym_only": b_, "mcnemar_c_text_only": c_,
            "mcnemar_p": mcnemar_exact(b_, c_), "diff_sym_minus_text": diff,
            "paired_bootstrap_CI95": [ci_lo, ci_hi],
            "ttft_p50_ms": ttft_p50, "retrieval_p50_ms": {a: _p50(v) * 1000.0 for a, v in ret_lat.items()},
            "refusal_secondary": refusal_stats,
            "bytes": bb, "A_pass": a_pass, "quality_pass": quality_pass, "ttft_pass": ttft_pass,
            "scale_label": label,
            "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else None,
        }
        print("scale %s done: %s acc=%s label=%s" % (scale, acc, label, label))

    labels = [v["scale_label"] for v in results["scales"].values()]
    if labels and all(x == "PASS_INDEX_ONLY" for x in labels):
        verdict = "PASS_INDEX_ONLY"
    elif any(x == "FAIL" for x in labels):
        verdict = "FAIL"
    else:
        verdict = "INDEX_ONLY_NO_QUALITY_GAIN"
    results["verdict"] = verdict
    for scale in results["scales"]:
        results["scales"][scale]["verdict_label"] = \
            "PASS_INDEX_ONLY (payload ×%.0f text)" % results["scales"][scale]["bytes"]["payload_mult_measured"] \
            if results["scales"][scale]["scale_label"] == "PASS_INDEX_ONLY" else results["scales"][scale]["scale_label"]
    with open(os.path.join(RESULTS_DIR, "stage2_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "stage2_detail.jsonl"), "w", encoding="utf-8") as fh:
        for d in detail:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("verdict: %s" % verdict)
    return 0 if verdict == "PASS_INDEX_ONLY" else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="construction only, no model")
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
