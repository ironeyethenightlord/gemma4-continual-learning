#!/usr/bin/env python3
"""S8 Stage 2: 10k 2x2 recheck + streaming-maintenance spot test (S8_PREREG §3).

10k registry/queries: regenerated identically to S7 (exp09 construction) or
loaded from results_s7/stage2_10k_facts.jsonl + stage2_queries.jsonl when the
probe files exist. Cells LP/LO/DP/DO as in Stage 1; generation interface V1.
Streaming spot test on the DO cell only: 160 writes / 20 updates / 20 deletes
applied incrementally to the coded registry (append-only tables, stable
slot compaction, no rebuild), then semantic-equivalence audit + spot queries.

    python s8_exp03_stage2_10k_stream.py --probe
    python s8_exp03_stage2_10k_stream.py --smoke-limit 5
    python s8_exp03_stage2_10k_stream.py
"""
import argparse
import json
import math
import os
import random
import struct
import sys
import time
from collections import Counter, defaultdict

RESULTS_DIR = "results_s8"
SEED = 20261228
POOL40 = "山水林田湖海桥路城港村镇河阳川原野丘湾澳岛屿溪泉潭瀑霜雪云雾星月光华明清和安宁泰"
BASE_NOUN_ATTR = [("跨江桥", "主跨长度"), ("饮水厂", "日供水量"), ("风电场", "装机容量"),
                  ("潮汐电站", "装机容量"), ("光伏园", "装机容量"), ("数据港", "设计功率"),
                  ("生态林", "规划面积"), ("水库", "设计库容")]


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


def import_mods():
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s7_exp06_stage1_parser as s1
    import s8_exp02_stage1_factorial as s8s1
    return s1, s8s1


def load_10k(args):
    fpath = os.path.join("results_s7", "stage2_10k_facts.jsonl")
    qpath = os.path.join("results_s7", "stage2_queries.jsonl")
    if os.path.isfile(fpath) and os.path.isfile(qpath):
        facts = load_jsonl(fpath)
        rows = load_jsonl(qpath)
        pos = [q for q in rows if q.get("scale") == "10k" and q.get("set") == "positives"]
        ref = [q for q in rows if q.get("scale") == "10k" and
               q.get("set") in ("sibling", "unknown", "deleted")]
        return facts, pos, ref, "loaded_probe_files"
    # rebuild deterministically via exp09 (same seed/construction as S7)
    import s7_exp09_stage2 as s9
    facts_all = load_jsonl(args.facts)
    stream = load_jsonl(args.stream)
    queries = load_jsonl(args.queries)
    facts10k, meta = s9.build_10k(facts_all)
    s1, _ = import_mods()
    pos, _info = s9.queries_10k(facts10k, s1)
    ref = s9.refusal_10k(facts10k, meta["unknown_combos"], s1)
    return facts10k, pos, ref, "rebuilt_via_exp09"


# ------------------------------------------------------------ streaming ops
def plan_stream_ops(facts10k, facts_all):
    """Deterministic 160 writes / 20 updates / 20 deletes with delete precondition."""
    used_prefixes = {f["entity"][:2] for f in facts10k}
    prefixes0 = {f["entity"][:2] for f in facts_all}
    pool = list(POOL40)
    combos = [a + c for a in pool for c in pool if a != c]
    rng = random.Random(SEED)
    rng.shuffle(combos)
    fresh = [c for c in combos if c not in prefixes0 and c not in used_prefixes]
    assert len(fresh) >= 160, len(fresh)
    p6 = fresh[:160]

    # value pools per attr from 10k facts (sorted by slot_id)
    by_attr = defaultdict(list)
    for f in sorted(facts10k, key=lambda r: r["slot_id"]):
        by_attr[f["attr"]].append(f["value"])

    ops = []
    # logical simulation for preconditions / expected state
    logical = {f["slot_id"]: dict(f) for f in facts10k}
    ent_slots = defaultdict(set)
    for f in facts10k:
        ent_slots[f["entity"]].add(f["slot_id"])

    def donor_value(attr, idx):
        pool_v = by_attr[attr]
        return pool_v[idx % len(pool_v)]

    for i in range(160):
        noun, attr = BASE_NOUN_ATTR[i % len(BASE_NOUN_ATTR)]
        ent = p6[i] + noun
        val = donor_value(attr, i * 7)
        sid = "s8write-%03d" % i
        fact = {"slot_id": sid, "entity": ent, "attr": attr, "value": val,
                "unit": next(f["unit"] for f in facts10k if f["attr"] == attr),
                "sentence": "%s的%s为%s%s。" % (ent, attr, val,
                                                 next(f["unit"] for f in facts10k if f["attr"] == attr))}
        ops.append({"op": "write", "fact": fact})
        logical[sid] = fact
        ent_slots[ent].add(sid)

    srng = random.Random(SEED + 11)
    cand = sorted(logical.keys())
    srng.shuffle(cand)
    updates = []
    for sid in cand:
        if len(updates) >= 20:
            break
        f = logical[sid]
        pool_v = by_attr[f["attr"]]
        cur_idx = pool_v.index(f["value"]) if f["value"] in pool_v else 0
        new_val = pool_v[(cur_idx + 7) % len(pool_v)]
        if new_val == f["value"]:
            new_val = pool_v[(cur_idx + 13) % len(pool_v)]
        updates.append({"op": "update", "slot_id": sid, "new_value": new_val})
    assert len(updates) == 20
    ops.extend(updates)
    for u in updates:
        f = logical[u["slot_id"]]
        f["value"] = u["new_value"]
        f["sentence"] = "%s的%s为%s%s。" % (f["entity"], f["attr"], u["new_value"], f["unit"])

    deletes = []
    cand2 = sorted(logical.keys())
    srng.shuffle(cand2)
    sim_slots = {e: set(s) for e, s in ent_slots.items()}
    update_ids = {u["slot_id"] for u in updates}
    # sibling-spot constructibility (prereg section 3 pins 20 sibling refusals
    # from deleted entities' stem siblings): a delete is eligible only if a
    # different entity with the same stem (s1.stem_of semantics: strip a
    # trailing suffix, pre-markers such as er-qi are NOT stripped) holds an
    # active slot with the same attr. That witness slot is protected from
    # later deletion so the sibling query stays constructible after all ops.
    _sfx = ["二期", "三期", "二号", "三号", "新站", "扩建", "新区", "改建", "东扩"]
    def _stem(e):
        for s_ in _sfx:
            if e.endswith(s_) and len(e) > len(s_):
                return e[:-len(s_)]
        return e
    stem_entities = defaultdict(set)
    ent_attr_slot = {}
    for _sid, _f in logical.items():
        stem_entities[_stem(_f["entity"])].add(_f["entity"])
        ent_attr_slot.setdefault(_f["entity"], {})[_f["attr"]] = _sid
    protected = set()
    for sid in cand2:
        if len(deletes) >= 20:
            break
        if sid in update_ids or sid in protected:
            continue  # spot-test invariants: updated slots stay active;
            # sibling witness slots stay active
        f = logical[sid]
        if len(sim_slots[f["entity"]]) != 2:
            continue  # precondition: only delete from entities with 2 active slots
        witness = None
        for se in sorted(e for e in stem_entities[_stem(f["entity"])] if e != f["entity"]):
            wsid = ent_attr_slot.get(se, {}).get(f["attr"])
            if wsid is not None and wsid in sim_slots[se]:
                witness = wsid
                break
        if witness is None:
            continue  # no constructible sibling spot query for this delete
        deletes.append({"op": "delete", "slot_id": sid})
        protected.add(witness)
        sim_slots[f["entity"]].discard(sid)
        del logical[sid]
    assert len(deletes) == 20, len(deletes)
    ops.extend(deletes)
    return ops, logical


class MutableCoded:
    """Incremental coded registry (append-only tables, stable slot compaction)."""

    def __init__(self, facts, s8s1):
        init = s8s1.CodedRegistry(facts)
        self.prefixes = list(init.prefixes)
        self.nouns = list(init.nouns)
        self.markers = list(init.markers)
        self.attrs = list(init.attrs)
        self.literals = list(init.literals)
        parsed = {e: s8s1.parse_entity(e) for e in init.entities}
        self.entity_rows = []  # (prefix_id, noun_id, pre_id, post_id, flags)
        pidx = {x: i for i, x in enumerate(self.prefixes)}
        nidx = {x: i for i, x in enumerate(self.nouns)}
        midx = {x: i for i, x in enumerate(self.markers)}
        lidx = {x: i for i, x in enumerate(self.literals)}
        for e in init.entities:
            p = parsed[e]
            if p is None:
                self.entity_rows.append((lidx[e], 0, 0, 0, 1))
            else:
                self.entity_rows.append((pidx[p[0]], nidx[p[2]], midx[p[1]], midx[p[3]], 0))
        aidx = {x: i for i, x in enumerate(self.attrs)}
        self.ent_index = {e: i for i, e in enumerate(init.entities)}
        self.slot_rows = [dict(ent=self.ent_index[f["entity"]], attr=aidx[f["attr"]],
                               slot_id=f["slot_id"], value=f["value"], unit=f["unit"],
                               sentence=f["sentence"], active=True) for f in facts]
        self.rebuilds = 0

    def _ensure(self, table, x):
        if x not in table:
            table.append(x)
        return table.index(x)

    def apply(self, op):
        if op["op"] == "write":
            f = op["fact"]
            parsed = None
            for noun in self.nouns:
                rest = f["entity"][2:]
                i = rest.find(noun)
                if i >= 0:
                    parsed = (f["entity"][:2], rest[:i], noun, rest[i + len(noun):])
                    break
            if parsed is None:
                lit_id = self._ensure(self.literals, f["entity"])
                row = (lit_id, 0, 0, 0, 1)
            else:
                row = (self._ensure(self.prefixes, parsed[0]),
                       self._ensure(self.nouns, parsed[2]),
                       self._ensure(self.markers, parsed[1]),
                       self._ensure(self.markers, parsed[3]), 0)
            self.ent_index[f["entity"]] = len(self.entity_rows)
            self.entity_rows.append(row)
            self.slot_rows.append(dict(
                ent=self.ent_index[f["entity"]], attr=self._ensure(self.attrs, f["attr"]),
                slot_id=f["slot_id"], value=f["value"], unit=f["unit"],
                sentence=f["sentence"], active=True))
        elif op["op"] == "update":
            for r in self.slot_rows:
                if r["slot_id"] == op["slot_id"]:
                    r["value"] = op["new_value"]
                    ent = self.entity_name(r["ent"])
                    r["sentence"] = "%s的%s为%s%s。" % (
                        ent, self.attrs[r["attr"]], op["new_value"], r["unit"])
                    break
        elif op["op"] == "delete":
            for r in self.slot_rows:
                if r["slot_id"] == op["slot_id"]:
                    r["active"] = False
                    break

    def entity_name(self, ent_idx):
        pid, nid, pre, post, flags = self.entity_rows[ent_idx]
        if flags & 1:
            return self.literals[pid]
        return self.prefixes[pid] + self.markers[pre] + self.nouns[nid] + self.markers[post]

    def serialize(self):
        def table_bytes(items):
            out = bytearray()
            for x in items:
                raw = bts(x)
                assert len(raw) <= 255
                out += struct.pack("<B", len(raw)) + raw
            return bytes(out)
        active = [r for r in self.slot_rows if r["active"]]
        blob = struct.pack("<6I", len(self.prefixes), len(self.nouns), len(self.markers),
                           len(self.attrs), len(self.entity_rows), len(active))
        blob += table_bytes(self.prefixes) + table_bytes(self.nouns) + \
            table_bytes(self.markers) + table_bytes(self.attrs)
        blob += struct.pack("<I", len(self.literals)) + table_bytes(self.literals)
        for row in self.entity_rows:
            blob += struct.pack("<HBBBB", *row)
        for r in active:
            blob += struct.pack("<IB", r["ent"], r["attr"])
        return blob, active

    def decoded_logical(self):
        _blob, active = self.serialize()
        out = {}
        order = []
        for r in active:
            key = (self.entity_name(r["ent"]), self.attrs[r["attr"]])
            out[key] = (r["value"], r["unit"], r["slot_id"])
            order.append(key)
        return out, order


# ---------------------------------------------------------------- probe/full
def run_probe(args):
    s1, s8s1 = import_mods()
    facts_all = load_jsonl(args.facts)
    facts10k, pos, ref, source = load_10k(args)
    coded = s8s1.CodedRegistry(facts10k)
    decoded = coded.decode_slots()
    orig = [(f["entity"], f["attr"]) for f in facts10k]
    ops, logical = plan_stream_ops(facts10k, facts_all)
    a_lit = s8s1.a_sym_bytes(facts10k, s1)
    a_text = s8s1.textrag_a_bytes(facts10k)
    thr = min(5632.0, 256.0, a_text / len(facts10k)) / 5.0

    # streaming simulation sanity: logical level + full MutableCoded apply
    _mc = MutableCoded(facts10k, s8s1)
    for _op in ops:
        _mc.apply(_op)
    _blob, _active = _mc.serialize()
    _active_ids = {r["slot_id"] for r in _active}
    _upd_ids = [o["slot_id"] for o in ops if o["op"] == "update"]
    _wrt_ids = [o["fact"]["slot_id"] for o in ops if o["op"] == "write"]
    _del_ids = [o["slot_id"] for o in ops if o["op"] == "delete"]
    _exp_logical = {(f["entity"], f["attr"]): (f["value"], f["unit"], f["slot_id"])
                    for f in logical.values()}
    _dec_logical, _order = _mc.decoded_logical()
    _eval_keys = set()
    _by_stem = defaultdict(set)
    for _r in _active:
        _en = _mc.entity_name(_r["ent"])
        _eval_keys.add((_en, _mc.attrs[_r["attr"]]))
        _by_stem[s1.stem_of(_en)].add(_en)
    _facts10k_by_id = {f["slot_id"]: f for f in facts10k}
    _sib_constructible = 0
    for _d in _del_ids:
        _f0 = _facts10k_by_id[_d]
        if any((_se, _f0["attr"]) in _eval_keys
               for _se in _by_stem.get(s1.stem_of(_f0["entity"]), set())
               if _se != _f0["entity"]):
            _sib_constructible += 1
    checks = {
        "slots_10000": len(facts10k) == 10000,
        "coded_roundtrip_10k": decoded == orig,
        "fallback_zero_10k": len(coded.fallback_entities) == 0,
        "ops_160_20_20": Counter(o["op"] for o in ops) == {"write": 160, "update": 20, "delete": 20},
        "logical_after_ops_10140": len(logical) == 10140,
        "positives_320": len(pos) == 320,
        "refusal_320": len(ref) == 320,
        "stream_no_rebuild": _mc.rebuilds == 0,
        "stream_semantic_equal": _dec_logical == _exp_logical,
        "stream_update_write_active": all(i in _active_ids for i in _upd_ids + _wrt_ids),
        "stream_delete_inactive": all(i not in _active_ids for i in _del_ids),
        "stream_active_count_10140": len(_active) == 10140,
        "stream_sibling_constructible_20": _sib_constructible == 20,
    }
    rep = {
        "checks": checks, "source": source,
        "slots_10k": len(facts10k), "entities": len(coded.entities),
        "prefixes": len(coded.prefixes), "markers": len(coded.markers),
        "A_literal_per_fact": a_lit / len(facts10k),
        "A_coded_bytes": coded.a_bytes(), "A_coded_per_fact": coded.a_bytes() / len(facts10k),
        "A_gate_threshold_per_fact": thr,
        "A_coded_pass_reference": coded.a_bytes() / len(facts10k) <= thr,
        "stream_ops": dict(Counter(o["op"] for o in ops)),
        "probe_verdict": "PROBE_PASS" if all(checks.values()) else "PROBE_FAIL",
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage2_probe_check.json"), "w", encoding="utf-8") as fh:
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


EXACT_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"


def run_full(args):
    import numpy as np
    import torch
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s3_exp03_alias_2hop as s3
    s1, s8s1 = import_mods()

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

    facts_all = load_jsonl(args.facts)
    facts10k, pos, ref, source = load_10k(args)
    if args.smoke_limit:
        pos = pos[:args.smoke_limit]
    by_slot = {f["slot_id"]: f for f in facts10k}
    coded = s8s1.CodedRegistry(facts10k)
    decoded_facts = coded.decoded_facts()
    assert [(f["entity"], f["attr"]) for f in decoded_facts] == \
        [(f["entity"], f["attr"]) for f in facts10k]

    reg_train = s1.Registry([f for f in facts_all if f.get("split") == "train"])
    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(reg_train.facts, reg_train, rng, "train")
    X = np.array([p[0] for p in pairs], dtype=float)
    vmodel = s1.train_logreg(X, [p[1] for p in pairs])
    tau, delta = 0.7, 0.2
    s1res = os.path.join("results_s7", "stage1_results.json")
    if os.path.isfile(s1res):
        d = json.load(open(s1res, encoding="utf-8"))
        tau, delta = float(d.get("tau", 0.7)), float(d.get("delta", 0.2))

    registries = {"L": s1.Registry(facts10k), "D": s1.Registry(decoded_facts)}
    n = len(pos)
    WARMUP = 10

    print("prematerializing payload P for %d slots..." % len(facts10k))
    kv_q = {}
    b_premat = 0
    for f in facts10k:
        ql = encode_fact(f["sentence"])
        kv_q[f["slot_id"]] = ql
        b_premat += _tensor_bytes(ql)
    b_ondemand = sum(len(bts(f["sentence"])) for f in facts10k)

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
            rk, payload = cell[0], cell[1]
            reg = registries[rk]
            sync(); t0 = time.perf_counter()
            r = s1.resolve(q["text"], q.get("context_text"), reg, vmodel, tau, delta)
            ret_lat[cell].append(time.perf_counter() - t0)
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
                prompt = s8s1.prompt_v1(q["text"])
                sync(); _ = ask(prompt, kv, 1); sync()
                if qi >= WARMUP:
                    ttft[cell].append(time.perf_counter() - t0)
                ok = correct_fn(ask(prompt, kv, 36), gold)
            correct[cell].append(ok)
            row[cell] = {"correct": ok, "hit": is_hit, "state": r["state"],
                         "pred_slot_id": r.get("pred_slot_id")}
        detail.append(row)
        if (qi + 1) % 40 == 0:
            print("  %d/%d done" % (qi + 1, n))

    # refusal secondary + P/O consistency (10k sets: sibling200/unknown100/deleted20)
    refusal_stats = {}
    consistency_violations = 0
    for setname in ("sibling", "unknown", "deleted"):
        rows = [q for q in ref if q.get("set") == setname]
        per_cell_ok = {c: 0 for c in cells}
        del_slots = {q["gold_slot_id"] for q in rows if setname == "deleted"} if setname == "deleted" else set()
        reg_del = {}
        for rk in ("L", "D"):
            base_facts = facts10k if rk == "L" else decoded_facts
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
                        base_facts = facts10k if rk == "L" else decoded_facts
                        reg_cache[key] = s1.Registry([f for f in base_facts if f["slot_id"] != forb])
                    rreg = reg_cache[key]
                else:
                    rreg = reg_del[rk]
                r = s1.resolve(q["text"], q.get("context_text"), rreg, vmodel, tau, delta)
                states[cell] = (r["state"], r.get("pred_slot_id"))
                if r["state"] != "FOUND":
                    per_cell_ok[cell] += 1
            if states["LP"] != states["LO"] or states["DP"] != states["DO"]:
                consistency_violations += 1
        refusal_stats[setname] = {"n": len(rows), "correct_refusal_by_cell": per_cell_ok}
        print("refusal %s: %s" % (setname, per_cell_ok))

    # ---- streaming spot test on DO cell
    print("streaming spot test...")
    ops, logical_expected = plan_stream_ops(facts10k, facts_all)
    mc = MutableCoded(facts10k, s8s1)
    for op in ops:
        mc.apply(op)
    assert mc.rebuilds == 0
    blob_after, active_rows = mc.serialize()
    decoded_logical, order_after = mc.decoded_logical()
    expected_logical = {(f["entity"], f["attr"]): (f["value"], f["unit"], f["slot_id"])
                        for f in logical_expected.values()}
    semantic_equal = decoded_logical == expected_logical
    a_after = len(blob_after)
    n_active = len(active_rows)
    a_after_per_fact = a_after / n_active if n_active else float("inf")

    # evaluation registry from decoded active facts (evaluation-side only)
    eval_facts = []
    slot_row_by_id = {}
    for r in active_rows:
        ent = mc.entity_name(r["ent"])
        attr = mc.attrs[r["attr"]]
        ef = {"slot_id": r["slot_id"], "entity": ent, "attr": attr,
              "value": r["value"], "unit": r["unit"], "sentence": r["sentence"]}
        eval_facts.append(ef)
        slot_row_by_id[r["slot_id"]] = ef
    reg_eval = s1.Registry(eval_facts)

    updates = [o for o in ops if o["op"] == "update"]
    writes = [o for o in ops if o["op"] == "write"]
    deletes = [o for o in ops if o["op"] == "delete"]
    wrng = random.Random(SEED + 21)
    write_sample = wrng.sample(writes, 40)
    spot = {"update": [], "write": [], "deleted_refusal": [], "sibling_refusal": []}
    maint_ok = True

    def spot_query(fact):
        return EXACT_TEMPLATE.format(ent=fact["entity"], attr=fact["attr"])

    for u in updates:
        assert u["slot_id"] in slot_row_by_id, \
            "update target not active after delete phase: %s (plan bug)" % u["slot_id"]
        ef = slot_row_by_id[u["slot_id"]]
        r = s1.resolve(spot_query(ef), None, reg_eval, vmodel, tau, delta)
        m_ok = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == ef["slot_id"])
        maint_ok = maint_ok and m_ok
        ok = False
        if r["state"] == "FOUND":
            kv = deq(encode_fact(ef["sentence"]))
            ok = correct_fn(ask(s8s1.prompt_v1(spot_query(ef)), kv, 36), ef)
        spot["update"].append({"slot_id": ef["slot_id"], "maint_ok": m_ok, "correct": ok})
    for w in write_sample:
        assert w["fact"]["slot_id"] in slot_row_by_id, \
            "write target not active after ops: %s (plan bug)" % w["fact"]["slot_id"]
        ef = slot_row_by_id[w["fact"]["slot_id"]]
        r = s1.resolve(spot_query(ef), None, reg_eval, vmodel, tau, delta)
        m_ok = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == ef["slot_id"])
        maint_ok = maint_ok and m_ok
        ok = False
        if r["state"] == "FOUND":
            kv = deq(encode_fact(ef["sentence"]))
            ok = correct_fn(ask(s8s1.prompt_v1(spot_query(ef)), kv, 36), ef)
        spot["write"].append({"slot_id": ef["slot_id"], "maint_ok": m_ok, "correct": ok})
    # deleted refusal: exact query on deleted slot against eval registry
    deleted_facts = {f["slot_id"]: f for f in facts10k}
    for d in deletes:
        f0 = deleted_facts[d["slot_id"]]
        r = s1.resolve(spot_query(f0), None, reg_eval, vmodel, tau, delta)
        spot["deleted_refusal"].append({"slot_id": d["slot_id"], "state": r["state"],
                                        "correct_refusal": r["state"] != "FOUND"})
    # sibling refusal: deleted entity's stem sibling, leave-sibling-slot-out
    by_stem = defaultdict(list)
    for ef in eval_facts:
        by_stem[s1.stem_of(ef["entity"])].append(ef["entity"])
    sib_count = 0
    for d in deletes:
        f0 = deleted_facts[d["slot_id"]]
        sibs = [e for e in sorted(set(by_stem.get(s1.stem_of(f0["entity"]), [])))
                if e != f0["entity"]]
        if not sibs:
            continue
        sib_ent, forb_fact = None, None
        for se in sibs:
            forb_fact = next((ef for ef in eval_facts
                              if ef["entity"] == se and ef["attr"] == f0["attr"]), None)
            if forb_fact is not None:
                sib_ent = se
                break
        if forb_fact is None:
            continue
        reg_loo = s1.Registry([ef for ef in eval_facts if ef["slot_id"] != forb_fact["slot_id"]])
        text = EXACT_TEMPLATE.format(ent=sib_ent, attr=f0["attr"])
        r = s1.resolve(text, None, reg_loo, vmodel, tau, delta)
        spot["sibling_refusal"].append({"forbidden_slot_id": forb_fact["slot_id"],
                                        "state": r["state"],
                                        "correct_refusal": r["state"] != "FOUND"})
        sib_count += 1
        if sib_count >= 20:
            break

    stage0_best_rate = 0.99375  # S8 Stage 0 V1 full-run correct rate (results_s8)
    def rate(rows, key):
        return (sum(1 for r in rows if r.get(key)) / len(rows)) if rows else 0.0
    stream_gate_pass = bool(
        semantic_equal and maint_ok and mc.rebuilds == 0 and
        len(spot["sibling_refusal"]) == 20 and
        all(r["correct_refusal"] for r in spot["deleted_refusal"]) and
        all(r["correct_refusal"] for r in spot["sibling_refusal"]) and
        rate(spot["update"] + spot["write"], "correct") >= stage0_best_rate - 0.02 and
        a_after_per_fact <= 14.12)

    # stats (Stage 2 labels; season verdict combines with Stage 1 per prereg §5)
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
    a_lit = s8s1.a_sym_bytes(facts10k, s1)
    a_cod = coded.a_bytes()
    nslots = len(facts10k)
    thr10 = min(5632.0, 256.0, s8s1.textrag_a_bytes(facts10k) / nslots) / 5.0
    contrasts = {
        "DP_minus_LP": contrast("DP", "LP"), "DO_minus_LO": contrast("DO", "LO"),
        "LO_minus_LP": contrast("LO", "LP"), "DO_minus_DP": contrast("DO", "DP"),
    }
    registry_noninf = contrasts["DP_minus_LP"]["noninferior_minus2pp"] and \
        contrasts["DO_minus_LO"]["noninferior_minus2pp"]
    payload_noninf = contrasts["LO_minus_LP"]["noninferior_minus2pp"] and \
        contrasts["DO_minus_DP"]["noninferior_minus2pp"]
    ttft_main_pass = bool(ttft_p50["LO"] - ttft_p50["LP"] <= 20.0 and
                          ttft_p50["DO"] - ttft_p50["DP"] <= 20.0)
    a_pass = bool(a_cod / nslots <= thr10)
    hit_drop = bool(max(0.0, np.mean(hit["LP"]) - np.mean(hit["DP"])) > 0.01 or
                    max(0.0, np.mean(hit["LO"]) - np.mean(hit["DO"])) > 0.01)
    refusal_all_ok = all(all(v == stats["n"] for v in stats["correct_refusal_by_cell"].values())
                         for stats in refusal_stats.values())
    vram = float(torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else None
    if a_pass and registry_noninf and payload_noninf and ttft_main_pass and not hit_drop \
            and refusal_all_ok and consistency_violations == 0 and (vram is None or vram <= 4.57):
        scale_label = "PASS_DUAL_AXIS"
    elif a_pass and registry_noninf and payload_noninf and not hit_drop \
            and refusal_all_ok and consistency_violations == 0:
        scale_label = "STORAGE_WIN_TRADEOFF"
    else:
        scale_label = "FAIL"

    results = {
        "scale": "10k", "n_pos": n, "source": source, "tau": tau, "delta": delta,
        "acc": {c: float(np.mean(correct[c])) for c in cells},
        "slot_hit": {c: float(np.mean(hit[c])) for c in cells},
        "contrasts": contrasts,
        "registry_noninferior": bool(registry_noninf),
        "payload_noninferior": bool(payload_noninf),
        "ttft_p50_ms": ttft_p50, "ttft_p95_ms": ttft_p95,
        "ttft_main_pass_vs_premat": ttft_main_pass,
        "ttft_delta_O_minus_P_ms": {"L": ttft_p50["LO"] - ttft_p50["LP"],
                                    "D": ttft_p50["DO"] - ttft_p50["DP"]},
        "retrieval_p50_ms": {c: _pct(ret_lat[c], 0.5) * 1000.0 for c in cells},
        "po_consistency_violations_refusal": consistency_violations,
        "refusal_secondary": refusal_stats,
        "bytes": {
            "n_slots": nslots,
            "A_literal_per_fact": a_lit / nslots,
            "A_coded_bytes": a_cod, "A_coded_per_fact": a_cod / nslots,
            "A_coded_fixed_bytes": coded.fixed_bytes,
            "A_coded_marginal_per_fact": (a_cod - coded.fixed_bytes) / nslots,
            "fallback_count": len(coded.fallback_entities),
            "A_gate_threshold_per_fact": thr10, "A_pass": a_pass,
            "B_premat_bytes_measured_all": b_premat,
            "B_ondemand_text_bytes": b_ondemand,
            "payload_mult_premat_vs_text": b_premat / b_ondemand if b_ondemand else None,
            "C_LP": a_lit + b_premat, "C_LO": a_lit + b_ondemand,
            "C_DP": a_cod + b_premat, "C_DO": a_cod + b_ondemand,
        },
        "o_encode_count": o_encode_count,
        "hit_drop_fail": hit_drop,
        "peak_vram_gib": vram,
        "streaming_spot_test": {
            "ops": dict(Counter(o["op"] for o in ops)),
            "rebuilds_during_ops": mc.rebuilds,
            "semantic_equal_after_ops": bool(semantic_equal),
            "maintenance_correct_rate": rate(spot["update"] + spot["write"], "maint_ok"),
            "update_correct_rate": rate(spot["update"], "correct"),
            "write_correct_rate": rate(spot["write"], "correct"),
            "deleted_refusal": spot["deleted_refusal"],
            "sibling_refusal_n": len(spot["sibling_refusal"]),
            "sibling_correct_refusal": sum(1 for r in spot["sibling_refusal"] if r["correct_refusal"]),
            "A_after_ops_bytes": a_after, "A_after_ops_per_fact": a_after_per_fact,
            "n_active_slots_after_ops": n_active,
            "gate_pass": bool(stream_gate_pass),
        },
        "scale_label": scale_label,
        "season_note": "Stage 1 already STORAGE_WIN_TRADEOFF (TTFT main gate fail); "
                       "season ceiling is STORAGE_WIN_TRADEOFF per prereg section 5",
    }
    print(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "s8_stage2_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "s8_stage2_detail.jsonl"), "w", encoding="utf-8") as fh:
        for r in detail:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("scale_label: %s | streaming gate: %s" % (scale_label, stream_gate_pass))
    return 0 if (scale_label == "PASS_DUAL_AXIS" and stream_gate_pass) else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--stream", default="season4/data/s4_stream_v2.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="coded 10k + stream-plan checks only, no model")
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
