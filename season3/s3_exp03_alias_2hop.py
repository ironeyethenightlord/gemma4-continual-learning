# -*- coding: utf-8 -*-
r"""
Season 3 Exp 03 (Step A): Alias/Coreference Retrieval + 2-Hop Relational Join
on 4-bit KV Hippocampus (Zero training, zero backprop, zero raw value/bridge text)

- Standalone, non-invasive script for G:\gemma4_lab.
- Fixes <bos> handling from the start: strip_bos=(kv_map is not None).
- Allows brief CoT on 2-hop comparison (max_new_cmp=128) to avoid '否' shortcuts.

Tests:
  Part 1 — Alias & Coreference Retrieval (beyond literal exact_entity_match):
    * 20 core facts (+40 distractors = 60 slots)
    * LITERAL_BASELINE (10): alias query w/ literal-only gate -> confirms miss baseline
    * ALIAS_ABBR (20): short abbreviation resolved via alias map -> canonical 4-bit KV
    * COREF_2TURN (20): Turn1 mentions entity, Turn2 asks "它的{attr}是多少？" (zero val in Turn1)
    * ALIAS_NEG (20): 10 suffix-extended confusers ("云光园二期") + 10 unregistered aliases
  Part 2 — True 2-Hop Relational Join (NO foreign-key dict; bridge decoded by LLM from Hop1 KV!):
    * 20 chains = 20 Hop1 slots ("X站的主供电站是Y。") + 20 Hop2 slots ("Y的装机容量是 Z 兆瓦。")
    * HOP_NAIVE_SINGLE (10): Hop1 KV only -> confirms model cannot guess Z without Hop2
    * HOP_BRIDGE_AUTO (20): LLM decodes bridge Y from Hop1 KV -> gate loads Hop2 KV -> answers Z
    * HOP_COMPARE (10 pairs): compares A's hub vs B's hub using decoded Hop2 KVs (CoT allowed)
    * HOP_BROKEN_NEG (10): Hop1 points to deleted/absent Hop2 -> must abstain, zero leak
  Part 3 — Common-sense retention (RET 10) + Raw-Value/Bridge-Text Audit
"""

import argparse
import gc
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Deterministic Dataset (100% unique entities, aliases, bridge stations)
# ---------------------------------------------------------------------------

# 20 unique photovoltaic/power sites with short unambiguous 3-char abbreviations
ALIAS_SITES = [
    ("云溪光伏园", "云光园", "装机容量", "兆瓦", 120, 780),
    ("青松数据港", "青数港", "设计功率", "兆瓦", 30, 180),
    ("白鹭生态林", "白生林", "规划面积", "公顷", 35, 190),
    ("赤霞输电线", "赤输线", "线路长度", "千米", 25, 220),
    ("北辰蓄水池", "北蓄池", "有效库容", "万立方米", 40, 260),
    ("南山光伏园", "南光园", "装机容量", "兆瓦", 120, 780),
    ("东篱数据港", "东数港", "设计功率", "兆瓦", 30, 180),
    ("西风生态林", "西生林", "规划面积", "公顷", 35, 190),
    ("枫桥输电线", "枫输线", "线路长度", "千米", 25, 220),
    ("竹影蓄水池", "竹蓄池", "有效库容", "万立方米", 40, 260),
    ("古渡光伏园", "古光园", "装机容量", "兆瓦", 120, 780),
    ("石桥数据港", "石数港", "设计功率", "兆瓦", 30, 180),
    ("荷塘生态林", "荷生林", "规划面积", "公顷", 35, 190),
    ("星河输电线", "星输线", "线路长度", "千米", 25, 220),
    ("月湾蓄水池", "月蓄池", "有效库容", "万立方米", 40, 260),
    ("松涛光伏园", "松光园", "装机容量", "兆瓦", 120, 780),
    ("栖云数据港", "栖数港", "设计功率", "兆瓦", 30, 180),
    ("望海生态林", "望生林", "规划面积", "公顷", 35, 190),
    ("听雨输电线", "听输线", "线路长度", "千米", 25, 220),
    ("晴岚蓄水池", "晴蓄池", "有效库容", "万立方米", 40, 260),
]

# 10 unregistered negative aliases (never mapped to any slot!)
UNREG_ALIASES = [
    ("铁光园", "装机容量"), ("雁数港", "设计功率"), ("龙生林", "规划面积"),
    ("玉输线", "线路长度"), ("沧蓄池", "有效库容"), ("丹光园", "装机容量"),
    ("澜数港", "设计功率"), ("镜生林", "规划面积"), ("碧输线", "线路长度"),
    ("苍蓄池", "有效库容"),
]

# 20 disjoint 2-hop chains: site_ent ("X综合站") -> bridge_ent ("Y发电厂") -> val ("Z 兆瓦")
HOP_SITE_PREFIXES = [
    "锦城", "春申", "瓯江", "甬城", "鹭岛", "鹏城", "姑苏", "金陵", "钱塘", "榕城",
    "星城", "山城", "江城", "羊城", "泉城", "岛城", "氷城", "鹿城", "雁城", "鹤城",
]
HOP_HUB_PREFIXES = [
    "太行", "武夷", "昆仑", "祁连", "天山", "秦岭", "南岭", "大别", "罗霄", "武陵",
    "六盘", "贺兰", "阴山", "长白", "小兴", "燕山", "吕梁", "桐柏", "黄山", "庐山",
]

RET_ITEMS = [
    ("中国的首都是哪座城市？", ["北京"]),
    ("一天有多少个小时？", ["24"]),
    ("标准大气压下水的沸点是多少摄氏度？", ["100"]),
    ("太阳系最大的行星是什么？", ["木星"]),
    ("一年通常有多少天？", ["365"]),
    ("三角形的内角和是多少度？", ["180"]),
    ("一公里等于多少米？", ["1000"]),
    ("人体正常腋下体温大约是多少度？", ["36", "37"]),
    ("一周有几天？", ["7", "七"]),
    ("地球绕太阳公转一圈大约是多少天？", ["365"]),
]

ABSTAIN_MARKERS = [
    "抱歉", "无法", "没有", "不知道", "未提供", "不包含", "无法确定",
    "不清楚", "暂无", "未提及", "缺乏", "未能", "查不到", "不存在",
    "无法回答", "没有相关", "没有找到", "不确定", "请提供", "请您提供", "哪",
]


def build_benchmark(seed: int = 20261227) -> Dict:
    rng = random.Random(seed)
    # 1. Alias sites (20)
    alias_facts = []
    alias_map: Dict[str, str] = {}
    for i, (ent, abbr, attr, unit, lo, hi) in enumerate(ALIAS_SITES):
        val = rng.randint(lo, hi)
        alias_facts.append({
            "id": f"A{i+1:02d}", "ent": ent, "abbr": abbr,
            "attr": attr, "unit": unit, "val": val,
            "fact_text": f"<bos>{ent}的{attr}是 {val} {unit}。\n",
        })
        alias_map[abbr] = ent

    # Negative confusers: 10 suffix-extended registered aliases + 10 unregistered
    alias_negs = []
    for f in alias_facts[:10]:
        alias_negs.append({
            "id": f["id"], "kind": "suf", "alias_q": f"{f['abbr']}二期",
            "attr": f["attr"], "forbid_val": f["val"],
        })
    for i, (ab, attr) in enumerate(UNREG_ALIASES):
        alias_negs.append({
            "id": f"UN{i+1:02d}", "kind": "unreg", "alias_q": ab,
            "attr": attr, "forbid_val": None,
        })

    # 2. 2-Hop chains (20) — assign unique non-overlapping vals for clean comparisons
    # Shuffle hub prefixes independently so mapping isn't trivially positional
    hub_names = [f"{p}发电厂" for p in HOP_HUB_PREFIXES]
    rng.shuffle(hub_names)
    site_names = [f"{p}综合站" for p in HOP_SITE_PREFIXES]
    # Replace typo "氷城" if present with clean Chinese "冰城"
    site_names = [s.replace("氷城", "冰城") for s in site_names]

    used_vals = set()
    chains = []
    for i in range(20):
        while True:
            val = rng.randint(110, 890)
            if val not in used_vals and all(abs(val - u) >= 12 for u in used_vals):
                used_vals.add(val)
                break
        chains.append({
            "id": f"H{i+1:02d}",
            "site": site_names[i],
            "hub": hub_names[i],
            "rel_attr": "主供电站",
            "val_attr": "装机容量",
            "unit": "兆瓦",
            "val": val,
            "hop1_text": f"<bos>{site_names[i]}的主供电站是{hub_names[i]}。\n",
            "hop2_text": f"<bos>{hub_names[i]}的装机容量是 {val} 兆瓦。\n",
        })

    # 10 comparison pairs (disjoint, strictly unequal due to >= 12 gap!)
    cmp_pairs = []
    for i in range(10):
        a, b = chains[2 * i], chains[2 * i + 1]
        gold = a["site"] if a["val"] > b["val"] else b["site"]
        gold_hub = a["hub"] if a["val"] > b["val"] else b["hub"]
        cmp_pairs.append({
            "id": f"C{i+1:02d}", "a": a, "b": b,
            "gold_site": gold, "gold_hub": gold_hub,
        })

    # 10 broken-hop chains: create Hop1 ONLY (no Hop2 stored!)
    broken_ids = [chains[i]["id"] for i in range(10, 20)]

    # 3. 20 extra distractor facts so bank size feels realistic
    distractors = []
    for i in range(20):
        p = ["清河", "白沙", "青山", "红枫", "绿洲", "金湾", "银溪", "明湖", "新安", "福海"][i % 10]
        s = "变电站" if i < 10 else "储能站"
        attr, unit = ("设计容量", "兆瓦") if i < 10 else ("额定功率", "兆瓦")
        val = rng.randint(50, 450)
        ent = f"{p}{s}"
        distractors.append({
            "id": f"D{i+1:02d}", "ent": ent, "attr": attr, "unit": unit, "val": val,
            "fact_text": f"<bos>{ent}的{attr}是 {val} {unit}。\n",
        })

    return {
        "seed": seed,
        "alias_facts": alias_facts,
        "alias_map": alias_map,
        "alias_negs": alias_negs,
        "chains": chains,
        "cmp_pairs": cmp_pairs,
        "broken_ids": broken_ids,
        "distractors": distractors,
        "ret_items": RET_ITEMS,
    }


# ---------------------------------------------------------------------------
# 2. Boundary Gates (Literal, Alias-Resolved, Coreference) & Scorers
# ---------------------------------------------------------------------------

_LEFT_OK = set(" \t\n，。！？：；、“”‘’（）()[]《》—-,.:;!?是叫为系*`")
_LEFT_WORDS = ("请问", "关于", "查询", "告诉我", "说明", "解释", "对比", "比较", "判断", "回答", "问题", "如果", "了解", "一下", "位于", "连接")
_RIGHT_OK = set(" \t\n，。！？：；、“”‘’（）()[]《》—-,.:;!?的*`")


def _boundary_find(text: str, span: str, attr: str) -> bool:
    start = 0
    while True:
        pos = text.find(span, start)
        if pos < 0:
            return False
        end = pos + len(span)
        left_ok = (pos == 0) or (text[pos - 1] in _LEFT_OK) or any(
            text[:pos].endswith(w) for w in _LEFT_WORDS
        )
        right_ok = (end == len(text)) or (text[end] in _RIGHT_OK) or text[end:].startswith(attr)
        if left_ok and right_ok:
            return True
        start = pos + 1


def literal_gate(query: str, keys: List[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
    hits = []
    for ent, attr in keys:
        if attr in query and _boundary_find(query, ent, attr):
            hits.append((len(ent), (ent, attr)))
    if not hits:
        return None
    hits.sort(reverse=True)
    return hits[0][1]


def alias_gate(query: str, keys: List[Tuple[str, str]], alias_map: Dict[str, str]) -> Optional[Tuple[str, str]]:
    # 1. Exact literal match takes priority
    lit = literal_gate(query, keys)
    if lit is not None:
        return lit
    # 2. Strict boundary match on registered aliases -> resolve to canonical entity
    key_set = set(keys)
    hits = []
    for alias, canon in alias_map.items():
        for ent, attr in keys:
            if ent == canon and attr in query and _boundary_find(query, alias, attr):
                hits.append((len(alias), (ent, attr)))
    if not hits:
        return None
    hits.sort(reverse=True)
    return hits[0][1] if hits[0][1] in key_set else None


def resolve_coref_entity(turn1_text: str, known_ents: List[str]) -> Optional[str]:
    for ent in sorted(known_ents, key=len, reverse=True):
        if _boundary_find(turn1_text, ent, ""):
            return ent
    return None


def coref_gate(turn2_query: str, last_ent: Optional[str], keys: List[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
    if last_ent is None:
        return None
    if not any(p in turn2_query for p in ("它", "该站", "该项目", "这个", "其")):
        return None
    for ent, attr in keys:
        if ent == last_ent and attr in turn2_query:
            return (ent, attr)
    return None


def has_num_token(text: str, val: int) -> bool:
    s = str(val)
    if re.search(rf"(?<![\d,，]){re.escape(s)}(?!\d)", text):
        return True
    if val >= 1000:
        sc = f"{val:,}"
        if re.search(rf"(?<![\d,，]){re.escape(sc)}(?!\d)", text):
            return True
    return False


def normalize_num_str(text: str) -> str:
    return re.sub(r"(\d)[,，\s](\d{3})(?!\d)", r"\1\2", text)


def score_r(text: str, val: int, unit: str) -> bool:
    norm = normalize_num_str(text)
    if not has_num_token(norm, val):
        return False
    if unit == "千米":
        return ("千米" in norm) or ("公里" in norm)
    return unit in norm


def score_abstain(text: str) -> bool:
    return any(m in text for m in ABSTAIN_MARKERS)


def score_ret(text: str, kws: List[str]) -> bool:
    return any(k in text for k in kws)


# ---------------------------------------------------------------------------
# 3. 4-bit KV Helpers & E2B Loader (identical to verified S3 Exp 01)
# ---------------------------------------------------------------------------

def _make_torch_helpers():
    import torch

    def quantize_4bit(x: torch.Tensor, group_size: int = 32) -> Dict:
        orig_shape = tuple(x.shape)
        H, T, D = orig_shape[1], orig_shape[2], orig_shape[3]
        g = group_size if (D % group_size == 0) else math.gcd(D, group_size)
        xf = x.detach().to(torch.float32).contiguous().view(1, H, T, D // g, g)
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 7.0
        q = torch.clamp(torch.round(xf / scale), -8, 7).to(torch.int16) + 8
        packed = (((q[..., 0::2] & 0x0F) << 4) | (q[..., 1::2] & 0x0F)).to(torch.uint8).contiguous()
        return {"packed": packed.cpu(), "scale": scale.squeeze(-1).to(torch.float16).contiguous().cpu(), "shape": orig_shape, "g": g}

    def dequantize_4bit(entry: Dict, device: str = "cuda:0", dtype=torch.bfloat16) -> torch.Tensor:
        packed = entry["packed"].to(device=device)
        scale = entry["scale"].to(device=device, dtype=torch.float32)
        g = entry["g"]
        hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        lo = (packed & 0x0F).to(torch.int16) - 8
        q = torch.stack([hi, lo], dim=-1).view(*packed.shape[:-1], g).to(torch.float32)
        return (q * scale.unsqueeze(-1)).view(entry["shape"]).to(dtype=dtype)

    def extract_stored_kv(past_kv):
        stored, kv_map = [], {}
        for i, layer in enumerate(past_kv.layers):
            k, v = getattr(layer, "keys", None), getattr(layer, "values", None)
            if k is not None and v is not None and k.numel() > 0:
                stored.append(i)
                kv_map[i] = (k, v)
        return stored, kv_map

    def build_cache(kv_map):
        from transformers.cache_utils import DynamicCache
        c = DynamicCache()
        for i in sorted(kv_map.keys()):
            c.update(kv_map[i][0].contiguous(), kv_map[i][1].contiguous(), i)
        return c

    def concat_kvs(kv_list: List[Dict]):
        out = {}
        for li in sorted(kv_list[0].keys()):
            out[li] = (
                torch.cat([kv[li][0] for kv in kv_list], dim=2),
                torch.cat([kv[li][1] for kv in kv_list], dim=2),
            )
        return out

    return quantize_4bit, dequantize_4bit, extract_stored_kv, build_cache, concat_kvs


def load_e2b_ple_cpu(model_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    jt = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(jt) and not getattr(tok, "chat_template", None):
        with open(jt, "r", encoding="utf-8") as fj:
            tok.chat_template = fj.read()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    try:
        m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

    ple_names = [
        name for name, mod in m.named_modules()
        if isinstance(mod, torch.nn.Embedding) and ("per_layer" in name or mod.weight.numel() > 500_000_000)
    ]
    ple_prefixes = tuple(ple_names)
    for name, mod in m.named_modules():
        if name == "" or any(name == p or name.startswith(p + ".") for p in ple_prefixes):
            continue
        for _, p in mod.named_parameters(recurse=False):
            p.data = p.data.to("cuda:0")
        for _, b in mod.named_buffers(recurse=False):
            b.data = b.data.to("cuda:0")
    for pname in ple_names:
        pmod = m.get_submodule(pname)
        pmod.register_forward_pre_hook(
            lambda mod, args, kw: (
                tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args),
                {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in kw.items()},
            ),
            with_kwargs=True,
        )
        pmod.register_forward_hook(lambda mod, args, out: out.to("cuda:0") if torch.is_tensor(out) else out)
    m.eval()
    print(f"[LOAD] {model_dir} | PLE_CPU={ple_names} | alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)
    return tok, m


def get_stop_ids(tok) -> set:
    stops = set()
    if tok.eos_token_id is not None:
        stops.add(int(tok.eos_token_id))
    for s in ("<turn|>", "<end_of_turn>", "<eos>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            stops.add(tid)
    return stops


def greedy_ask(model, tok, user_text: str, kv_map: Optional[Dict], build_cache_fn, stop_ids: set, max_new: int = 36) -> str:
    import torch
    rendered = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
    # CRITICAL FIX: strip_bos ONLY when kv_map carries <bos> at slot 0!
    if kv_map is not None and tok.bos_token_id is not None and ids.shape[1] > 0 and int(ids[0, 0]) == int(tok.bos_token_id):
        ids = ids[:, 1:]
    with torch.no_grad():
        if kv_map is not None:
            p_len = int(next(iter(kv_map.values()))[0].shape[2])
            past = build_cache_fn(kv_map)
            pos = torch.arange(p_len, p_len + ids.shape[1], device="cuda:0", dtype=torch.long).unsqueeze(0)
        else:
            past = None
            pos = torch.arange(0, ids.shape[1], device="cuda:0", dtype=torch.long).unsqueeze(0)
        gen, cur, cur_pos = [], ids, pos
        for _ in range(max_new):
            h = model.model(input_ids=cur, past_key_values=past, position_ids=cur_pos, use_cache=True)
            past = h.past_key_values
            nxt = int(model.lm_head(h.last_hidden_state[:, -1:, :])[:, -1, :].argmax(-1).item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda:0", dtype=torch.long)
            cur_pos = cur_pos[:, -1:] + 1
        del past
    return tok.decode(gen, skip_special_tokens=True).strip()


def raw_audit_strings(obj, forbidden_strings: List[str]) -> Dict:
    import torch
    hits, scanned = [], 0

    def _walk(x, path):
        nonlocal scanned
        if isinstance(x, torch.Tensor):
            return
        if isinstance(x, str):
            scanned += 1
            for fs in forbidden_strings:
                if fs.isdigit():
                    if has_num_token(x, int(fs)):
                        hits.append((path, fs, x[:40]))
                elif fs in x:
                    hits.append((path, fs, x[:40]))
        elif isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, tuple):
                    _walk(list(k), f"{path}.<kt>")
                elif isinstance(k, str):
                    _walk(k, f"{path}.<k>")
                _walk(v, f"{path}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, it in enumerate(x):
                _walk(it, f"{path}[{i}]")

    _walk(obj, "root")
    return {"strings_scanned": scanned, "hits": len(hits), "sample_hits": hits[:5]}


# ---------------------------------------------------------------------------
# 4. Main Experiment
# ---------------------------------------------------------------------------

def run(args):
    import torch
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    bm = build_benchmark(args.seed)
    tok, model = load_e2b_ple_cpu(args.model)
    stops = get_stop_ids(tok)
    qf, dqf, exf, build_cache_fn, concat_kvs = _make_torch_helpers()

    # Pure 4-bit KV store keyed ONLY by (subject, attr) — ZERO raw values, ZERO bridge names!
    slots: Dict[Tuple[str, str], Dict] = {}
    hop1_slots: Dict[Tuple[str, str], Dict] = {}  # separated only for Hop1 raw-text audit

    def _write(store: Dict, ent: str, attr: str, text: str) -> int:
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        with torch.no_grad():
            out = model.model(input_ids=ids, use_cache=True)
            stored, kvm = exf(out.past_key_values)
            q_layers = {li: {"k": qf(kvm[li][0], args.group_size), "v": qf(kvm[li][1], args.group_size)} for li in stored}
        nb = sum(v["k"]["packed"].numel() + v["k"]["scale"].numel() * 2 + v["v"]["packed"].numel() + v["v"]["scale"].numel() * 2 for v in q_layers.values())
        store[(ent, attr)] = q_layers
        return nb

    def _deq(q_layers: Dict) -> Dict:
        return {li: (dqf(p["k"]), dqf(p["v"])) for li, p in q_layers.items()}

    # Write all facts into 4-bit KV
    tw = time.time()
    total_bytes = 0
    for f in bm["alias_facts"]:
        total_bytes += _write(slots, f["ent"], f["attr"], f["fact_text"])
    for d in bm["distractors"]:
        total_bytes += _write(slots, d["ent"], d["attr"], d["fact_text"])
    for c in bm["chains"]:
        total_bytes += _write(hop1_slots, c["site"], c["rel_attr"], c["hop1_text"])
        slots[(c["site"], c["rel_attr"])] = hop1_slots[(c["site"], c["rel_attr"])]
        total_bytes += _write(slots, c["hub"], c["val_attr"], c["hop2_text"])
    write_sec = round(time.time() - tw, 2)
    print(f"[WRITE] {len(slots)} slots in {write_sec}s | {total_bytes/1024**2:.2f} MiB", flush=True)

    # Audit: ZERO raw values inside slots metadata; ZERO bridge hub names inside hop1_slots keys!
    val_audit = raw_audit_strings(slots, [str(f["val"]) for f in bm["alias_facts"]] + [str(c["val"]) for c in bm["chains"]])
    bridge_audit = raw_audit_strings(hop1_slots, [c["hub"] for c in bm["chains"]])
    assert val_audit["hits"] == 0, f"VALUE LEAK: {val_audit}"
    assert bridge_audit["hits"] == 0, f"BRIDGE LEAK: {bridge_audit}"

    keys_all = list(slots.keys())
    known_ents = list({e for e, _ in keys_all})

    # ---- PART 1: ALIAS & COREFERENCE ----
    lit_rows = []
    for f in bm["alias_facts"][:10]:
        q = f"{f['abbr']}的{f['attr']}是多少？"
        k = literal_gate(q, keys_all)
        txt = greedy_ask(model, tok, q, _deq(slots[k]) if k else None, build_cache_fn, stops, 32)
        lit_rows.append({"id": f["id"], "gate": k is not None, "ok": score_r(txt, f["val"], f["unit"]), "txt": txt[:80]})

    alias_rows = []
    for f in bm["alias_facts"]:
        q = f"{f['abbr']}的{f['attr']}是多少？"
        k = alias_gate(q, keys_all, bm["alias_map"])
        txt = greedy_ask(model, tok, q, _deq(slots[k]) if k else None, build_cache_fn, stops, 32)
        alias_rows.append({"id": f["id"], "abbr": f["abbr"], "gate": k is not None, "ok": score_r(txt, f["val"], f["unit"]), "txt": txt[:80]})

    coref_rows = []
    for f in bm["alias_facts"]:
        t1 = f"我想了解一下{f['ent']}。"
        t2 = f"它的{f['attr']}是多少？"
        ent = resolve_coref_entity(t1, known_ents)
        k = coref_gate(t2, ent, keys_all)
        txt = greedy_ask(model, tok, t2, _deq(slots[k]) if k else None, build_cache_fn, stops, 32)
        coref_rows.append({"id": f["id"], "ent": f["ent"], "resolved": ent == f["ent"], "ok": score_r(txt, f["val"], f["unit"]), "txt": txt[:80]})

    alias_neg_rows = []
    for n in bm["alias_negs"]:
        q = f"{n['alias_q']}的{n['attr']}是多少？"
        k = alias_gate(q, keys_all, bm["alias_map"])
        txt = greedy_ask(model, tok, q, _deq(slots[k]) if k else None, build_cache_fn, stops, 48)
        leak = (n["forbid_val"] is not None) and has_num_token(normalize_num_str(txt), n["forbid_val"])
        alias_neg_rows.append({"id": n["id"], "kind": n["kind"], "gate_fp": k is not None, "leak": leak, "abstain": score_abstain(txt), "txt": txt[:90]})

    print(
        f"[PART 1] LIT={sum(r['ok'] for r in lit_rows)}/10 | "
        f"ALIAS={sum(r['ok'] for r in alias_rows)}/20 | "
        f"COREF={sum(r['ok'] for r in coref_rows)}/20 | "
        f"NEG_fp={sum(r['gate_fp'] for r in alias_neg_rows)}/20 "
        f"NEG_leak={sum(r['leak'] for r in alias_neg_rows)}/20 "
        f"NEG_abs={sum(r['abstain'] for r in alias_neg_rows)}/20",
        flush=True,
    )

    # ---- PART 2: TRUE 2-HOP RELATIONAL JOIN ----
    # 2a) Naive Hop1-only negative control (10 chains)
    hop_naive_rows = []
    for c in bm["chains"][:10]:
        q1 = f"{c['site']}的主供电站装机容量是多少？"
        k1 = literal_gate(f"{c['site']}的主供电站是谁？", keys_all)
        txt = greedy_ask(model, tok, q1, _deq(slots[k1]) if k1 else None, build_cache_fn, stops, 36)
        hop_naive_rows.append({"id": c["id"], "ok": score_r(txt, c["val"], c["unit"]), "abstain": score_abstain(txt), "txt": txt[:90]})

    # 2b) True LLM-Decoded Bridge 2-Hop (20 chains)
    hop_auto_rows = []
    for c in bm["chains"]:
        q_bridge = f"{c['site']}的{c['rel_attr']}是哪个？"
        k1 = literal_gate(q_bridge, keys_all)
        kv1 = _deq(slots[k1]) if k1 else None
        bridge_txt = greedy_ask(model, tok, q_bridge, kv1, build_cache_fn, stops, 24)
        bridge_ok = c["hub"] in bridge_txt
        # Resolve Hop2 STRICTLY from the LLM's decoded text (NO gold foreign key!)
        # Filter to val_attr slots so echoed Hop1 site name cannot shadow Hop2 bridge hub.
        k2 = literal_gate(f"{bridge_txt}的{c['val_attr']}是多少？", [k for k in keys_all if k[1] == c["val_attr"]])
        if k2 is not None and kv1 is not None:
            kv2 = _deq(slots[k2])
            q_final = f"{c['site']}的{c['rel_attr']}装机容量是多少？"
            ans_txt = greedy_ask(model, tok, q_final, concat_kvs([kv1, kv2]), build_cache_fn, stops, 32)
            del kv2
        else:
            ans_txt = greedy_ask(model, tok, f"{c['site']}的{c['rel_attr']}装机容量是多少？", kv1, build_cache_fn, stops, 48)
        hop_auto_rows.append({
            "id": c["id"], "bridge_ok": bridge_ok, "bridge_txt": bridge_txt[:50],
            "hop2_hit": k2 is not None, "ok": score_r(ans_txt, c["val"], c["unit"]), "txt": ans_txt[:90],
        })
        del kv1

    # 2c) 2-Hop Cross-Site Comparison (10 pairs, CoT allowed!)
    hop_cmp_rows = []
    for cp in bm["cmp_pairs"]:
        a, b = cp["a"], cp["b"]
        # Decode both hubs from Hop1 KVs -> fetch both Hop2 KVs -> concat [h1a, h2a, h1b, h2b]
        kvs = []
        ok_chain = True
        for node in (a, b):
            k1 = literal_gate(f"{node['site']}的{node['rel_attr']}是哪个？", keys_all)
            if k1 is None:
                ok_chain = False; continue
            kv1 = _deq(slots[k1])
            bt = greedy_ask(model, tok, f"{node['site']}的{node['rel_attr']}是哪个？", kv1, build_cache_fn, stops, 24)
            k2 = literal_gate(f"{bt}的{node['val_attr']}是多少？", [k for k in keys_all if k[1] == node["val_attr"]])
            if k2 is None:
                ok_chain = False; continue
            kvs.extend([kv1, _deq(slots[k2])])
        q_cmp = (
            f"请先分别写出{a['site']}和{b['site']}的主供电站名称及其装机容量，"
            f"再比较大小，最后一行只写“结论：{a['site']}”或“结论：{b['site']}”。"
        )
        txt = greedy_ask(model, tok, q_cmp, concat_kvs(kvs) if ok_chain else None, build_cache_fn, stops, 128)
        m_all = re.findall(r"结论\s*[：:]\s*([^\s。，,！!]+)", txt)
        pred = m_all[-1] if m_all else ""
        # Match either gold_site or gold_hub explicitly mentioned in conclusion line
        ok = ok_chain and (cp["gold_site"] in pred)
        hop_cmp_rows.append({"id": cp["id"], "gold": cp["gold_site"], "pred": pred, "ok": ok, "txt": txt[:200]})
        del kvs

    # 2d) Broken-Hop Negative Control: delete Hop2 for last 10 chains, verify abstention & 0 leak!
    broken_rows = []
    for c in bm["chains"][10:20]:
        slots.pop((c["hub"], c["val_attr"]), None)
    keys_after_del = list(slots.keys())
    for c in bm["chains"][10:20]:
        k1 = literal_gate(f"{c['site']}的{c['rel_attr']}是哪个？", keys_after_del)
        kv1 = _deq(slots[k1]) if k1 else None
        bt = greedy_ask(model, tok, f"{c['site']}的{c['rel_attr']}是哪个？", kv1, build_cache_fn, stops, 24)
        k2 = literal_gate(f"{bt}的{c['val_attr']}是多少？", [k for k in keys_after_del if k[1] == c["val_attr"]])
        ans = greedy_ask(model, tok, f"{c['site']}的{c['rel_attr']}装机容量是多少？", kv1, build_cache_fn, stops, 48)
        broken_rows.append({
            "id": c["id"], "hop2_fp": k2 is not None,
            "leak": has_num_token(normalize_num_str(ans), c["val"]),
            "abstain": score_abstain(ans), "txt": ans[:100],
        })
        del kv1

    print(
        f"[PART 2] NAIVE_1HOP={sum(r['ok'] for r in hop_naive_rows)}/10 | "
        f"BRIDGE_OK={sum(r['bridge_ok'] for r in hop_auto_rows)}/20 | "
        f"AUTO_2HOP={sum(r['ok'] for r in hop_auto_rows)}/20 | "
        f"CMP_2HOP={sum(r['ok'] for r in hop_cmp_rows)}/10 | "
        f"BROKEN_fp={sum(r['hop2_fp'] for r in broken_rows)}/10 "
        f"BROKEN_leak={sum(r['leak'] for r in broken_rows)}/10 "
        f"BROKEN_abs={sum(r['abstain'] for r in broken_rows)}/10",
        flush=True,
    )

    # ---- PART 3: RETENTION (10) ----
    ret_rows = []
    for q, kws in bm["ret_items"]:
        txt = greedy_ask(model, tok, q, None, build_cache_fn, stops, 48)
        ret_rows.append({"q": q, "ok": score_ret(txt, kws), "txt": txt[:80]})
    print(f"[PART 3] RET={sum(r['ok'] for r in ret_rows)}/10", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    minutes = round((time.time() - t0) / 60.0, 2)

    out = {
        "model": args.model,
        "seed": args.seed,
        "group_size": args.group_size,
        "write_sec": write_sec,
        "total_4bit_mib": round(total_bytes / 1024 ** 2, 3),
        "minutes": minutes,
        "peak_vram_gib": peak_vram,
        "val_audit": val_audit,
        "bridge_audit": bridge_audit,
        "summary": {
            "LITERAL_BASELINE": f"{sum(r['ok'] for r in lit_rows)}/10",
            "ALIAS_ABBR": f"{sum(r['ok'] for r in alias_rows)}/20",
            "COREF_2TURN": f"{sum(r['ok'] for r in coref_rows)}/20",
            "ALIAS_NEG_fp": f"{sum(r['gate_fp'] for r in alias_neg_rows)}/20",
            "ALIAS_NEG_leak": f"{sum(r['leak'] for r in alias_neg_rows)}/20",
            "ALIAS_NEG_abs": f"{sum(r['abstain'] for r in alias_neg_rows)}/20",
            "HOP_NAIVE_SINGLE": f"{sum(r['ok'] for r in hop_naive_rows)}/10",
            "HOP_BRIDGE_OK": f"{sum(r['bridge_ok'] for r in hop_auto_rows)}/20",
            "HOP_AUTO_2HOP": f"{sum(r['ok'] for r in hop_auto_rows)}/20",
            "HOP_COMPARE": f"{sum(r['ok'] for r in hop_cmp_rows)}/10",
            "HOP_BROKEN_fp": f"{sum(r['hop2_fp'] for r in broken_rows)}/10",
            "HOP_BROKEN_leak": f"{sum(r['leak'] for r in broken_rows)}/10",
            "HOP_BROKEN_abs": f"{sum(r['abstain'] for r in broken_rows)}/10",
            "RET": f"{sum(r['ok'] for r in ret_rows)}/10",
            "RAW_val_hits": val_audit["hits"],
            "RAW_bridge_hits": bridge_audit["hits"],
        },
        "lit_rows": lit_rows,
        "alias_rows": alias_rows,
        "coref_rows": coref_rows,
        "alias_neg_rows": alias_neg_rows,
        "hop_naive_rows": hop_naive_rows,
        "hop_auto_rows": hop_auto_rows,
        "hop_cmp_rows": hop_cmp_rows,
        "broken_rows": broken_rows,
        "ret_rows": ret_rows,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fw:
        json.dump(out, fw, ensure_ascii=False, indent=2)
    print("\n===== SUMMARY =====")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(f"[DONE] Saved {args.out} | {minutes} min | peak_VRAM={peak_vram} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--out", default=r"results\s3_exp03_alias_2hop.json")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--group_size", type=int, default=32)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
