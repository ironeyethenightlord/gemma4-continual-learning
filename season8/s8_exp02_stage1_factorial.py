#!/usr/bin/env python3
"""S8 Stage 1: 2x2 factorial at 1k scale (S8_PREREG sections 2-4).

Factors (symbolic arm only):
  Registry: L literal strings (S7 canonical A formula)
          | D dictionary-coded v1 (section 4 layout, frozen)
  Payload:  P prematerialized 4-bit KV (encode at write, dequantize at read)
          | O on-demand (store sentence text; per query encode->quantize->
            dequantize->inject; no cross-query KV cache)
Generation interface for all cells: S8 Stage 0 winner V1 (chat template).
Cells: LP / LO / DP / DO.

Modes:
  --probe   coded-registry round-trip + A accounting + query-set checks (no model)
  (default) full run (imports s3_exp03 helpers like s7_exp05)

    python s8_exp02_stage1_factorial.py --probe
    python s8_exp02_stage1_factorial.py --smoke-limit 5
    python s8_exp02_stage1_factorial.py
"""
import argparse
import json
import math
import os
import random
import statistics
import struct
import sys
import time
from collections import Counter, defaultdict

RESULTS_DIR = "results_s8"
SEED = 20261228
BASE_NOUNS = ["潮汐电站", "跨江桥", "饮水厂", "风电场", "光伏园", "数据港", "生态林", "水库"]


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bts(s):
    return s.encode("utf-8")


def import_s1():
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s7_exp06_stage1_parser as s1
    return s1


def prompt_v1(query_text):
    return "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n" % query_text


def build_1k(facts, stream):
    """Identical construction to s7_exp09 build_1k (980 slots)."""
    by_step = {f["stream_step"]: f for f in facts
               if f.get("split") == "stream" and f.get("stream_step") is not None}
    deleted = {by_step[ev["target_step"]]["slot_id"] for ev in stream
               if ev.get("op") == "delete" and ev.get("target_step") in by_step}
    return [dict(f, split="s1k") for f in facts
            if f.get("split") == "stream" and f["slot_id"] not in deleted], deleted


def a_sym_bytes(facts, s1):
    """S7 canonical literal-registry A (Amendment 2 A6 formula)."""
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
    return sum(len(bts(s)) for s in strings) + 4 * refs


def textrag_a_bytes(facts):
    vocab, occ = set(), 0
    for f in facts:
        s = f["sentence"]
        grams = [s[i:i + 2] for i in range(len(s) - 1)]
        occ += len(grams)
        vocab.update(grams)
    return sum(len(bts(g)) + 4 for g in vocab) + 4 * occ


# ------------------------------------------------------- dictionary coding v1
def parse_entity(e):
    """prefix(2) + pre_marker + noun + post_marker; None if unparseable."""
    pre, rest = e[:2], e[2:]
    for noun in BASE_NOUNS:
        i = rest.find(noun)
        if i >= 0:
            return pre, rest[:i], noun, rest[i + len(noun):]
    return None


class CodedRegistry:
    """S8_PREREG section 4 layout v1. Erratum vs prereg text: literal-pool
    count is stored as a u32 at the head of section 3 (decoder requirement;
    +4 B total, gate impact nil). Recorded for a one-line amendment."""

    def __init__(self, facts):
        self.facts = facts
        entities = sorted({f["entity"] for f in facts})
        parsed = {e: parse_entity(e) for e in entities}
        self.fallback_entities = sorted(e for e, p in parsed.items() if p is None)
        ok = [p for p in parsed.values() if p]
        self.prefixes = sorted({p[0] for p in ok})
        self.nouns = sorted({p[2] for p in ok})
        self.markers = sorted({p[1] for p in ok} | {p[3] for p in ok})
        self.attrs = sorted({f["attr"] for f in facts})
        self.literals = self.fallback_entities[:]
        pidx = {x: i for i, x in enumerate(self.prefixes)}
        nidx = {x: i for i, x in enumerate(self.nouns)}
        midx = {x: i for i, x in enumerate(self.markers)}
        aidx = {x: i for i, x in enumerate(self.attrs)}
        lidx = {x: i for i, x in enumerate(self.literals)}
        ent_row = {e: i for i, e in enumerate(entities)}
        self.entities = entities

        def table_bytes(items):
            out = bytearray()
            for x in items:
                raw = bts(x)
                assert len(raw) <= 255, "u8 length assert violated: %r" % x
                out += struct.pack("<B", len(raw)) + raw
            return bytes(out)

        parts = []
        header = struct.pack("<6I", len(self.prefixes), len(self.nouns),
                             len(self.markers), len(self.attrs),
                             len(entities), len(facts))
        t_pre, t_noun = table_bytes(self.prefixes), table_bytes(self.nouns)
        t_mark, t_attr = table_bytes(self.markers), table_bytes(self.attrs)
        t_lit = struct.pack("<I", len(self.literals)) + table_bytes(self.literals)

        ent_bytes = bytearray()
        for e in entities:
            p = parsed[e]
            if p is None:
                ent_bytes += struct.pack("<HBBBB", lidx[e], 0, 0, 0, 1)
            else:
                ent_bytes += struct.pack("<HBBBB", pidx[p[0]], nidx[p[2]],
                                          midx[p[1]], midx[p[3]], 0)
        slot_bytes = bytearray()
        for f in facts:
            slot_bytes += struct.pack("<IB", ent_row[f["entity"]], aidx[f["attr"]])

        self.blob = header + t_pre + t_noun + t_mark + t_attr + t_lit + \
            bytes(ent_bytes) + bytes(slot_bytes)
        self.components = {
            "header_bytes": len(header),
            "prefix_table_bytes": len(t_pre),
            "noun_table_bytes": len(t_noun),
            "marker_table_bytes": len(t_mark),
            "attr_table_bytes": len(t_attr),
            "literal_pool_bytes": len(t_lit),
            "entity_rows_bytes": len(ent_bytes),
            "slot_rows_bytes": len(slot_bytes),
        }
        self.fixed_bytes = 24 + len(t_pre) + len(t_noun) + len(t_mark) + \
            len(t_attr) + len(t_lit)

    def a_bytes(self):
        return len(self.blob)

    def decode_slots(self):
        """True byte-level decode of self.blob: return [(entity, attr)] per slot row."""
        blob = self.blob
        off = 0
        n_pre, n_noun, n_mark, n_attr, n_ent, n_slot = struct.unpack_from("<6I", blob, off)
        off += 24
        tables = []
        for count in (n_pre, n_noun, n_mark, n_attr):
            items = []
            for _ in range(count):
                ln = blob[off]
                off += 1
                items.append(blob[off:off + ln].decode("utf-8"))
                off += ln
            tables.append(items)
        prefixes, nouns, markers, attrs = tables
        (pool_count,) = struct.unpack_from("<I", blob, off)
        off += 4
        pool = []
        for _ in range(pool_count):
            ln = blob[off]
            off += 1
            pool.append(blob[off:off + ln].decode("utf-8"))
            off += ln
        ent_strings = []
        for _ in range(n_ent):
            pid, nid, pre_id, post_id, flags = struct.unpack_from("<HBBBB", blob, off)
            off += 6
            if flags & 1:
                ent_strings.append(pool[pid])
            else:
                assert flags == 0, "flags bits beyond bit0 must be 0"
                ent_strings.append(prefixes[pid] + markers[pre_id] +
                                   nouns[nid] + markers[post_id])
        out = []
        for _ in range(n_slot):
            eid, aid = struct.unpack_from("<IB", blob, off)
            off += 5
            out.append((ent_strings[eid], attrs[aid]))
        assert off == len(blob), "blob parse must consume exactly all bytes"
        return out

    def decoded_facts(self):
        """Fact dicts for exp06 Registry: decoded entity/attr, original slot/sentence."""
        slot_tuples = self.decode_slots()
        return [dict(self.facts[i], entity=slot_tuples[i][0], attr=slot_tuples[i][1])
                for i in range(len(self.facts))]


def load_stage_queries(args):
    path = os.path.join("results_s7", "stage2_queries.jsonl")
    rows = load_jsonl(path) if os.path.isfile(path) else []
    pos = [q for q in rows if q.get("scale") == "1k" and q.get("set") == "positives"]
    ref = [q for q in rows if q.get("scale") == "1k" and q.get("set") in ("sibling", "unknown", "deleted")]
    return pos, ref


def run_probe(args):
    s1 = import_s1()
    facts = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    facts1k, deleted = build_1k(facts, stream)
    coded = CodedRegistry(facts1k)
    decoded = coded.decode_slots()
    orig_tuples = [(f["entity"], f["attr"]) for f in facts1k]
    pos, ref = load_stage_queries(args)

    a_lit = a_sym_bytes(facts1k, s1)
    a_text = textrag_a_bytes(facts1k)
    thr = min(5632.0, 256.0, a_text / len(facts1k)) / 5.0
    checks = {
        "slots_980": len(facts1k) == 980,
        "coded_roundtrip_slots_equal": decoded == orig_tuples,
        "coded_A_equals_blob_len": coded.a_bytes() == len(coded.blob),
        "coded_A_equals_components_sum": coded.a_bytes() == sum(coded.components.values()),
        "fallback_zero_in_1k": len(coded.fallback_entities) == 0,
        "all_table_items_u8_len_ok": all(
            len(bts(x)) <= 255 for x in
            coded.prefixes + coded.nouns + coded.markers + coded.attrs + coded.literals),
        "positives_320": len(pos) == 320,
        "refusal_184": len(ref) == 184,
        "v1_prompt_exact": prompt_v1("X的Y是多少？") ==
            "<start_of_turn>user\nX的Y是多少？<end_of_turn>\n<start_of_turn>model\n",
    }
    rep = {
        "checks": checks,
        "slots_1k": len(facts1k),
        "entities": len(coded.entities),
        "prefixes": len(coded.prefixes), "nouns": len(coded.nouns),
        "markers": len(coded.markers), "attrs": len(coded.attrs),
        "fallback_count": len(coded.fallback_entities),
        "A_literal_bytes": a_lit, "A_literal_per_fact": a_lit / len(facts1k),
        "A_coded_bytes": coded.a_bytes(), "A_coded_per_fact": coded.a_bytes() / len(facts1k),
        "A_coded_components": coded.components,
        "A_coded_fixed_bytes": coded.fixed_bytes,
        "A_coded_marginal_per_fact": (coded.a_bytes() - coded.fixed_bytes) / len(facts1k),
        "A_gate_threshold_per_fact": thr,
        "A_coded_pass_reference": coded.a_bytes() / len(facts1k) <= thr,
        "positives_by_type": dict(Counter(q.get("query_type") for q in pos)),
        "refusal_by_set": dict(Counter(q.get("set") for q in ref)),
        "erratum_note": "literal-pool count u32 at section-3 head (+4B vs prereg header text)",
        "probe_verdict": "PROBE_PASS" if all(checks.values()) else "PROBE_FAIL",
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage1_probe_check.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("verdict: %s" % rep["probe_verdict"])
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def _tensor_bytes(obj):
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def _pct(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(q * len(s))))]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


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

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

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

    def ask(text, kv_map, max_new):
        return s3.greedy_ask(model, tok, text, kv_map, build_cache_fn, stops, max_new)

    def correct_fn(ans, fact):
        if score_r is not None:
            return bool(score_r(ans, fact["value"], fact["unit"]))
        return any(abs(n_ - float(fact["value"])) < 1e-9
                   for n_ in [float(x) for x in __import__("re").findall(r"\d+(?:\.\d+)?", ans or "")])

    facts = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    facts1k, deleted = build_1k(facts, stream)
    by_slot = {f["slot_id"]: f for f in facts1k}
    coded = CodedRegistry(facts1k)
    decoded_facts = coded.decoded_facts()
    assert [(f["entity"], f["attr"]) for f in decoded_facts] == \
        [(f["entity"], f["attr"]) for f in facts1k], "coded decode mismatch"

    reg_train = s1.Registry([f for f in facts if f.get("split") == "train"])
    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(reg_train.facts, reg_train, rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    vmodel = s1.train_logreg(X, [p[1] for p in pairs])
    tau, delta = 0.7, 0.2
    s1res = os.path.join("results_s7", "stage1_results.json")
    if os.path.isfile(s1res):
        d = json.load(open(s1res, encoding="utf-8"))
        tau, delta = float(d.get("tau", 0.7)), float(d.get("delta", 0.2))

    registries = {"L": s1.Registry(facts1k), "D": s1.Registry(decoded_facts)}
    pos, ref = load_stage_queries(args)
    if args.smoke_limit:
        pos = pos[:args.smoke_limit]
    n = len(pos)
    WARMUP = 10

    # payload P: prematerialize all slots, measure B_P
    print("prematerializing payload P for %d slots..." % len(facts1k))
    kv_q = {}
    b_premat = 0
    for f in facts1k:
        ql = encode_fact(f["sentence"])
        kv_q[f["slot_id"]] = ql
        b_premat += _tensor_bytes(ql)
    b_ondemand = sum(len(bts(f["sentence"])) for f in facts1k)

    cells = ["LP", "LO", "DP", "DO"]
    correct = {c: [] for c in cells}
    hit = {c: [] for c in cells}
    ttft = {c: [] for c in cells}
    ret_lat = {c: [] for c in cells}
    detail = []
    o_encode_count = 0

    for qi, q in enumerate(pos):
        gold = by_slot[q["gold_slot_id"]]
        row = {"query_id": q.get("query_id"), "query_type": q.get("query_type"),
               "gold_slot_id": q["gold_slot_id"]}
        for cell in cells:
            reg_key = cell[0]
            payload = cell[1]
            reg = registries[reg_key]
            sync(); t0 = time.perf_counter()
            r = s1.resolve(q["text"], q.get("context_text"), reg, vmodel, tau, delta)
            ret_end = time.perf_counter()
            ret_lat[cell].append(ret_end - t0)
            is_hit = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == q["gold_slot_id"])
            hit[cell].append(is_hit)
            ok = False
            if r["state"] == "FOUND":
                slot_id = r["pred_slot_id"]
                if payload == "P":
                    kv = deq(kv_q[slot_id])
                else:
                    o_encode_count += 1
                    kv = deq(encode_fact(by_slot[slot_id]["sentence"]))
                prompt = prompt_v1(q["text"])
                sync(); _ = ask(prompt, kv, 1); sync()
                ttft_total = time.perf_counter() - t0
                if qi >= WARMUP:
                    ttft[cell].append(ttft_total)
                ans = ask(prompt, kv, 36)
                ok = correct_fn(ans, gold)
            correct[cell].append(ok)
            row[cell] = {"correct": ok, "hit": is_hit, "state": r["state"],
                         "pred_slot_id": r.get("pred_slot_id")}
        detail.append(row)
        if (qi + 1) % 40 == 0:
            print("  %d/%d done" % (qi + 1, n))

    # refusal secondary + P/O parse consistency assertion
    refusal_stats = {}
    consistency_violations = 0
    for setname in ("sibling", "unknown", "deleted"):
        rows = [q for q in ref if q.get("set") == setname]
        per_cell_ok = {c: 0 for c in cells}
        reg_del = {}
        for rk in ("L", "D"):
            base_facts = facts1k if rk == "L" else decoded_facts
            del_slots = {q["gold_slot_id"] for q in rows if setname == "deleted"} if setname == "deleted" else set()
            reg_del[rk] = s1.Registry([f for f in base_facts if f["slot_id"] not in del_slots]) \
                if del_slots else registries[rk]
        reg_cache = {}
        for q in rows:
            states = {}
            for cell in cells:
                rk = cell[0]
                if setname == "sibling":
                    forb = q.get("forbidden_slot_id")
                    key = (rk, forb)
                    if key not in reg_cache:
                        base_facts = facts1k if rk == "L" else decoded_facts
                        reg_cache[key] = s1.Registry([f for f in base_facts if f["slot_id"] != forb])
                    rreg = reg_cache[key]
                else:
                    rreg = reg_del[rk]
                r = s1.resolve(q["text"], q.get("context_text"), rreg, vmodel, tau, delta)
                states[cell] = (r["state"], r.get("pred_slot_id"))
                if r["state"] != "FOUND":
                    per_cell_ok[cell] += 1
            # P vs O consistency within same registry factor
            if states["LP"] != states["LO"] or states["DP"] != states["DO"]:
                consistency_violations += 1
        refusal_stats[setname] = {"n": len(rows), "correct_refusal_by_cell": per_cell_ok}

    # stats
    def boot_diff_ci(x, y):
        brng = np.random.default_rng(SEED)
        xa, ya = np.array(x, dtype=float), np.array(y, dtype=float)
        diffs = []
        for _ in range(10000):
            idx = brng.integers(0, len(xa), len(xa))
            diffs.append(xa[idx].mean() - ya[idx].mean())
        return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    def contrast(a, bcell):
        xa, xb = correct[a], correct[bcell]
        bb = sum(1 for x, y in zip(xa, xb) if x and not y)
        cc = sum(1 for x, y in zip(xa, xb) if y and not x)
        lo, hi = boot_diff_ci(xa, xb)
        return {"diff": float(np.mean(xa) - np.mean(xb)), "ci95": [lo, hi],
                "mcnemar_b": bb, "mcnemar_c": cc, "mcnemar_p": mcnemar_exact(bb, cc),
                "noninferior_minus2pp": bool(lo > -0.02)}

    ttft_p50 = {c: _pct(ttft[c], 0.5) * 1000.0 for c in cells}
    ttft_p95 = {c: _pct(ttft[c], 0.95) * 1000.0 for c in cells}
    a_lit = a_sym_bytes(facts1k, s1)
    a_cod = coded.a_bytes()
    nslots = len(facts1k)
    thr = min(5632.0, 256.0, textrag_a_bytes(facts1k) / nslots) / 5.0

    contrasts = {
        "DP_minus_LP": contrast("DP", "LP"),
        "DO_minus_LO": contrast("DO", "LO"),
        "LO_minus_LP": contrast("LO", "LP"),
        "DO_minus_DP": contrast("DO", "DP"),
    }
    registry_noninf = contrasts["DP_minus_LP"]["noninferior_minus2pp"] and \
        contrasts["DO_minus_LO"]["noninferior_minus2pp"]
    payload_noninf = contrasts["LO_minus_LP"]["noninferior_minus2pp"] and \
        contrasts["DO_minus_DP"]["noninferior_minus2pp"]
    ttft_main_pass = bool(ttft_p50["LO"] - ttft_p50["LP"] <= 20.0 and
                          ttft_p50["DO"] - ttft_p50["DP"] <= 20.0)
    a_pass = bool(a_cod / nslots <= thr)
    hit_drop = bool(max(0.0, (np.mean(hit["L" + "P"]) - np.mean(hit["D" + "P"]))) > 0.01 or
                    max(0.0, (np.mean(hit["LO"]) - np.mean(hit["DO"]))) > 0.01)
    refusal_all_ok = all(all(v == stats["n"] for v in stats["correct_refusal_by_cell"].values())
                         for stats in refusal_stats.values())
    vram = float(torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else None
    if a_pass and registry_noninf and payload_noninf and ttft_main_pass and not hit_drop \
            and refusal_all_ok and consistency_violations == 0 and (vram is None or vram <= 4.57):
        verdict = "PASS_DUAL_AXIS"
    elif a_pass and registry_noninf and payload_noninf and not hit_drop \
            and refusal_all_ok and consistency_violations == 0:
        verdict = "STORAGE_WIN_TRADEOFF"
    else:
        verdict = "FAIL"

    results = {
        "scale": "1k", "n_pos": n, "tau": tau, "delta": delta,
        "generation_interface": "V1 (S8 Stage 0 winner)",
        "acc": {c: float(np.mean(correct[c])) for c in cells},
        "slot_hit": {c: float(np.mean(hit[c])) for c in cells},
        "contrasts": contrasts,
        "registry_noninferior": bool(registry_noninf),
        "payload_noninferior": bool(payload_noninf),
        "ttft_p50_ms": ttft_p50, "ttft_p95_ms": ttft_p95,
        "ttft_main_pass_vs_premat": ttft_main_pass,
        "ttft_diag_vs_s7_text_ref_143ms": {c: ttft_p50[c] - 143.0 for c in cells},
        "retrieval_p50_ms": {c: _pct(ret_lat[c], 0.5) * 1000.0 for c in cells},
        "po_consistency_violations_refusal": consistency_violations,
        "refusal_secondary": refusal_stats,
        "bytes": {
            "n_slots": nslots,
            "A_literal": a_lit, "A_literal_per_fact": a_lit / nslots,
            "A_coded": a_cod, "A_coded_per_fact": a_cod / nslots,
            "A_coded_fixed_bytes": coded.fixed_bytes,
            "A_coded_marginal_per_fact": (a_cod - coded.fixed_bytes) / nslots,
            "A_coded_components": coded.components,
            "fallback_count": len(coded.fallback_entities),
            "A_gate_threshold_per_fact": thr, "A_pass": a_pass,
            "B_premat_bytes_measured": b_premat,
            "B_ondemand_text_bytes": b_ondemand,
            "payload_mult_premat_vs_text": b_premat / b_ondemand if b_ondemand else None,
            "C_LP": a_lit + b_premat, "C_LO": a_lit + b_ondemand,
            "C_DP": a_cod + b_premat, "C_DO": a_cod + b_ondemand,
        },
        "o_encode_count": o_encode_count,
        "hit_drop_fail": hit_drop,
        "peak_vram_gib": vram,
        "verdict": verdict,
    }
    print(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage1_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "s8_stage1_detail.jsonl"), "w", encoding="utf-8") as fh:
        for r in detail:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("verdict: %s" % verdict)
    return 0 if verdict == "PASS_DUAL_AXIS" else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="coded registry checks only, no model")
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
