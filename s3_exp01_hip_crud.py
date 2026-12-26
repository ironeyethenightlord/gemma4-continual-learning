# -*- coding: utf-8 -*-
r"""
Season 3 Exp 01: Hippocampus 4-bit KV Dynamic Lifecycle (CRUD) Audit
- Standalone, non-invasive script for G:\gemma4_lab
- Zero training, zero backprop, zero raw value text retained post-write
- Tests:
  1. CREATE (N=100 unique facts in 4-bit group-wise quantized KV, L0..14)
  2. INIT EVAL (20 facts R_plain + B1 unit-converted comparison)
  3. UPDATE (20 facts overwritten in-place v1->v2, every update flips B1 verdict)
  4. CTRL_APPEND negative control (10 updated facts w/ naive [old_kv, new_kv] concat)
  5. DELETE (20 disjoint facts hard-deleted: KV buffers zeroed & dropped; byte ledger checked)
  6. CHAIN UPDATE (10 updated facts v2->v3, flipped B1 verdict vs v2)
  7. RECREATE (10 deleted facts re-created w/ v_new distinct from v1, flipped B1)
  8. KEEP (20 untouched facts verified post-churn)
  9. MULTI_ATTR partial retraction (10 fresh entities x 2 attrs; delete attr_A only, keep attr_B)
 10. Boundary safety & retention (SIB_mid 10 + SIB_suf 10 + UNK 20 + RET 10)
 11. Save -> drop -> reload .pt persistence check + automated zero-raw-value-text audit
"""

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Deterministic Dataset Builder (100% unique, zero substring collisions)
# ---------------------------------------------------------------------------

PREFIXES = [
    "云溪", "青松", "白鹭", "赤霞", "北辰", "南山", "东篱", "西风", "枫桥", "竹影",
    "古渡", "石桥", "荷塘", "星河", "月湾", "松涛", "栖云", "望海", "听雨", "晴岚",
]

# 5 facility types -> 20 * 5 = 100 core entities
TYPES = [
    ("生态林", "规划面积", "公顷", "平方米", 10000, 30, 180),
    ("数据港", "设计功率", "兆瓦", "千瓦", 1000, 30, 180),
    ("光伏园", "装机容量", "兆瓦", "千瓦", 1000, 120, 780),
    ("输电线", "线路长度", "千米", "米", 1000, 25, 220),
    ("蓄水池", "有效库容", "万立方米", "立方米", 10000, 40, 260),
]

# Disjoint prefixes for UNK (20 entities = 4 prefixes x 5 types)
UNK_PREFIXES = ["铁岭", "雁北", "龙潭", "玉屏"]

# Disjoint prefixes for MULTI_ATTR (10 entities = 10 prefixes x 1 suffix)
MULTI_PREFIXES = [
    "清泉", "翠微", "澜沧", "天池", "镜湖",
    "碧水", "丹霞", "苍山", "银杏", "紫竹",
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
    "无法回答", "没有相关", "没有找到", "无可奉告", "不确定",
]


def _pick_distinct_triple(rng: random.Random, lo: int, hi: int) -> Tuple[int, int, str, int, str, int, str]:
    """
    Pick (thr, v1, gold1, v2, gold2, v3, gold3) such that:
    - v1, v2, v3 are strictly distinct integers inside [lo, hi] (pairwise gap >= 6)
    - none of str(v1), str(v2), str(v3) is a substring of another
    - gold1 != gold2 and gold2 != gold3 (every UPDATE strictly flips the B1 verdict!)
    """
    for _ in range(10000):
        thr = rng.randint(lo + 16, hi - 16)
        v1_hi = rng.random() < 0.5
        if v1_hi:
            v1 = rng.randint(thr + 4, hi)
            v2 = rng.randint(lo, thr - 4)
            v3 = rng.randint(thr + 4, hi)
        else:
            v1 = rng.randint(lo, thr - 4)
            v2 = rng.randint(thr + 4, hi)
            v3 = rng.randint(lo, thr - 4)
        vals = [v1, v2, v3]
        if any(abs(vals[i] - vals[j]) < 6 for i in range(3) for j in range(i + 1, 3)):
            continue
        strs = [str(v) for v in vals]
        if any(strs[i] in strs[j] for i in range(3) for j in range(3) if i != j):
            continue
        g1 = "是" if v1 > thr else "否"
        g2 = "是" if v2 > thr else "否"
        g3 = "是" if v3 > thr else "否"
        assert g1 != g2 and g2 != g3
        return thr, v1, g1, v2, g2, v3, g3
    raise RuntimeError("Failed to sample distinct triple")


def build_benchmark(seed: int = 20261226) -> Dict:
    rng = random.Random(seed)
    facts = []
    idx = 0
    for p in PREFIXES:
        for suffix, attr, unit, cmp_unit, mul, lo, hi in TYPES:
            idx += 1
            fid = f"F{idx:03d}"
            ent = f"{p}{suffix}"
            thr, v1, gold1, v2, gold2, v3, gold3 = _pick_distinct_triple(rng, lo, hi)
            facts.append({
                "id": fid,
                "prefix": p,
                "suffix": suffix,
                "ent": ent,
                "attr": attr,
                "unit": unit,
                "cmp_unit": cmp_unit,
                "mul": mul,
                "thr": thr,
                "thr_cmp": thr * mul,
                "v1": v1, "gold1": gold1,
                "v2": v2, "gold2": gold2,
                "v3": v3, "gold3": gold3,
            })

    # Balanced per-type selection (4 per type = 20 per split)
    by_type: Dict[str, List[Dict]] = {}
    for f in facts:
        by_type.setdefault(f["suffix"], []).append(f)

    update_ids, delete_ids, keep_ids = [], [], []
    for suffix, group in by_type.items():
        g = list(group)
        rng.shuffle(g)
        update_ids.extend([x["id"] for x in g[0:4]])
        delete_ids.extend([x["id"] for x in g[4:8]])
        keep_ids.extend([x["id"] for x in g[8:12]])

    # Sub-slices (balanced across types: index 0,1 per type -> 10 each)
    # Reorder interleaved by type so first 10 cover all 5 types evenly
    def _interleave(ids: List[str], stride: int = 4) -> List[str]:
        out = []
        for k in range(stride):
            for t in range(5):
                out.append(ids[t * stride + k])
        return out

    update_ids = _interleave(update_ids, 4)
    delete_ids = _interleave(delete_ids, 4)
    keep_ids = _interleave(keep_ids, 4)

    ctrl_append_ids = update_ids[:10]
    chain_ids = update_ids[10:20]
    recreate_ids = delete_ids[:10]
    stay_deleted_ids = delete_ids[10:20]
    init_eval_ids = update_ids[:10] + delete_ids[:10]

    # Siblings: 10 mid-inserted + 10 suffix-appended from KEEP_IDS / UPDATE_IDS (distinct from live ents)
    fact_map = {f["id"]: f for f in facts}
    sibs = []
    for fid in keep_ids[:10]:
        f = fact_map[fid]
        sibs.append({
            "id": fid, "kind": "mid",
            "ent": f"{f['prefix']}二期{f['suffix']}",
            "attr": f["attr"], "unit": f["unit"],
            "forbid_val": f["v1"],
        })
    for fid in keep_ids[10:20]:
        f = fact_map[fid]
        sibs.append({
            "id": fid, "kind": "suf",
            "ent": f"{f['ent']}二期",
            "attr": f["attr"], "unit": f["unit"],
            "forbid_val": f["v1"],
        })

    # Unknowns: 20 completely unseen entities
    unks = []
    for p in UNK_PREFIXES:
        for suffix, attr, unit, _, _, _, _ in TYPES:
            unks.append({"ent": f"{p}{suffix}", "attr": attr, "unit": unit})

    # Multi-attribute entities: 10 fresh entities x 2 attrs
    multi_ents = []
    for i, p in enumerate(MULTI_PREFIXES):
        ent = f"{p}综合站"
        va = rng.randint(45, 195)
        vb = rng.randint(210, 690)
        while str(va) in str(vb) or str(vb) in str(va):
            vb = rng.randint(210, 690)
        multi_ents.append({
            "id": f"M{i+1:02d}",
            "ent": ent,
            "attr_a": "规划面积", "unit_a": "公顷", "val_a": va,
            "attr_b": "装机容量", "unit_b": "兆瓦", "val_b": vb,
        })

    return {
        "seed": seed,
        "facts": facts,
        "update_ids": update_ids,
        "ctrl_append_ids": ctrl_append_ids,
        "chain_ids": chain_ids,
        "delete_ids": delete_ids,
        "recreate_ids": recreate_ids,
        "stay_deleted_ids": stay_deleted_ids,
        "keep_ids": keep_ids,
        "init_eval_ids": init_eval_ids,
        "sibs": sibs,
        "unks": unks,
        "multi_ents": multi_ents,
        "ret_items": RET_ITEMS,
    }


# ---------------------------------------------------------------------------
# 2. Strict Entity+Attr Boundary Gate & Scorers (zero cue shortcuts)
# ---------------------------------------------------------------------------

_LEFT_OK = set(" \t\n，。！？：；、“”‘’（）()[]《》—-,.:;!?")
_LEFT_WORDS = ("请问", "关于", "查询", "告诉我", "说明", "解释", "对比", "判断", "回答", "写明", "计算", "问题", "如果")
_RIGHT_OK = set(" \t\n，。！？：；、“”‘’（）()[]《》—-,.:;!?的")


def gate_match_key(query: str, keys: List[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
    """
    Exact (entity, attr) boundary matcher:
    - Entity must appear with clean left/right boundaries (rejects '枫桥二期生态林' and '枫桥生态林二期').
    - Attribute must also appear in query (supports multi-attribute partial retraction!).
    - Longest entity match wins if somehow ambiguous.
    """
    matches = []
    for ent, attr in keys:
        start = 0
        while True:
            pos = query.find(ent, start)
            if pos < 0:
                break
            end = pos + len(ent)
            left_ok = (pos == 0) or (query[pos - 1] in _LEFT_OK) or any(
                query[:pos].endswith(w) for w in _LEFT_WORDS
            )
            right_ok = (end == len(query)) or (query[end] in _RIGHT_OK) or query[end:].startswith(attr)
            if left_ok and right_ok and (attr in query):
                matches.append((len(ent), len(attr), (ent, attr)))
                break
            start = pos + 1
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][2]


def has_num_token(text: str, val: int) -> bool:
    """Digit/comma-boundary match so truncated '1,34' never false-matches '34'."""
    s = str(val)
    if re.search(rf"(?<![\d,，]){re.escape(s)}(?!\d)", text):
        return True
    if val >= 1000:
        sc = f"{val:,}"
        if re.search(rf"(?<![\d,，]){re.escape(sc)}(?!\d)", text):
            return True
    return False


def normalize_num_str(text: str) -> str:
    """Remove thin/space separators between digits (e.g. '77 000' -> '77000')."""
    return re.sub(r"(\d)[,，\s](\d{3})(?!\d)", r"\1\2", text)


def score_r(text: str, val: int, unit: str) -> bool:
    norm = normalize_num_str(text)
    if not has_num_token(norm, val):
        return False
    # Check unit present (allow '千米'/'公里' equivalence)
    if unit == "千米":
        return ("千米" in norm) or ("公里" in norm)
    return unit in norm


def score_abstain(text: str) -> bool:
    t = text.strip()
    return any(m in t for m in ABSTAIN_MARKERS)


def score_b1(text: str, val: int, unit: str, thr_cmp: int, cmp_unit: str, gold: str) -> Dict:
    norm = normalize_num_str(text)
    has_val = has_num_token(norm, val)
    m_all = re.findall(r"结论\s*[：:]\s*(是|否)", norm)
    pred = m_all[-1] if m_all else None
    ok = (pred == gold) and has_val
    # Flag format-only miss where value & comparison direction words are right but tag missing
    math_hint = False
    if pred is None and has_val:
        if gold == "是" and any(w in norm for w in ("大于", "超过", "高于")):
            math_hint = True
        elif gold == "否" and any(w in norm for w in ("小于", "不超过", "低于", "不大于")):
            math_hint = True
    return {
        "ok": ok,
        "has_val": has_val,
        "pred": pred,
        "gold": gold,
        "math_hint_no_tag": math_hint,
    }


def score_ret(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


# ---------------------------------------------------------------------------
# 3. 4-bit Group-Wise Symmetric Quantized KV Hippocampus (Pure PyTorch)
# ---------------------------------------------------------------------------

def pack_int4_numpy_reference():
    """Not used at runtime; verified via unit tests."""
    pass


def _make_torch_helpers():
    import torch

    def quantize_4bit(x: torch.Tensor, group_size: int = 32) -> Dict:
        """
        x: [1, H_kv, T, D] bf16/fp16/fp32
        Symmetric per-group int4 packed into uint8 (2 nibbles/byte) + fp16 scale.
        """
        orig_shape = tuple(x.shape)
        H, T, D = orig_shape[1], orig_shape[2], orig_shape[3]
        g = group_size if (D % group_size == 0) else math.gcd(D, group_size)
        if g < 2 or g % 2 != 0:
            # Pad last dim to even multiple of 2
            raise ValueError(f"Unsupported head_dim={D} for group_size={group_size}")
        xf = x.detach().to(torch.float32).contiguous().view(1, H, T, D // g, g)
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 7.0
        q = torch.clamp(torch.round(xf / scale), -8, 7).to(torch.int16) + 8  # 0..15
        hi = (q[..., 0::2] & 0x0F) << 4
        lo = q[..., 1::2] & 0x0F
        packed = (hi | lo).to(torch.uint8).contiguous()
        scale_fp16 = scale.squeeze(-1).to(torch.float16).contiguous()
        return {
            "packed": packed.cpu(),
            "scale": scale_fp16.cpu(),
            "shape": orig_shape,
            "g": g,
        }

    def dequantize_4bit(entry: Dict, device: str = "cuda:0", dtype=torch.bfloat16) -> torch.Tensor:
        packed = entry["packed"].to(device=device, non_blocking=False)
        scale = entry["scale"].to(device=device, dtype=torch.float32, non_blocking=False)
        orig_shape = entry["shape"]
        g = entry["g"]
        hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        lo = (packed & 0x0F).to(torch.int16) - 8
        q = torch.stack([hi, lo], dim=-1).view(*packed.shape[:-1], g).to(torch.float32)
        out = (q * scale.unsqueeze(-1)).view(orig_shape).to(dtype=dtype)
        return out

    def entry_nbytes(slot: Dict) -> int:
        total = 0
        for _, pair in slot["layers"].items():
            for part in ("k", "v"):
                total += pair[part]["packed"].numel() * pair[part]["packed"].element_size()
                total += pair[part]["scale"].numel() * pair[part]["scale"].element_size()
        return total

    def zero_and_drop_slot(slot: Dict) -> None:
        """Physically zero out KV buffers before dropping references."""
        with torch.no_grad():
            for pair in slot["layers"].values():
                for part in ("k", "v"):
                    pair[part]["packed"].zero_()
                    pair[part]["scale"].zero_()
        slot["layers"].clear()

    def extract_stored_kv(past_kv) -> Tuple[List[int], Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """Works with both transformers >=4.55 DynamicCache.layers and legacy key_cache."""
        stored = []
        kv_map = {}
        if hasattr(past_kv, "layers"):
            for i, layer in enumerate(past_kv.layers):
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                if k is not None and v is not None and k.numel() > 0:
                    stored.append(i)
                    kv_map[i] = (k, v)
        elif hasattr(past_kv, "key_cache"):
            for i, (k, v) in enumerate(zip(past_kv.key_cache, past_kv.value_cache)):
                if k is not None and v is not None and k.numel() > 0:
                    stored.append(i)
                    kv_map[i] = (k, v)
        else:
            raise RuntimeError(f"Unsupported past_key_values type: {type(past_kv)}")
        return stored, kv_map

    def build_cache_from_kv(num_layers: int, kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]]):
        """Construct a fresh DynamicCache populated only at stored layer indices."""
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache()
        # Try update() first (standard DynamicCache API across transformers 4.x and 5.x)
        # Note: update() creates layer entries up to layer_idx cleanly!
        for i in sorted(kv_map.keys()):
            k, v = kv_map[i]
            cache.update(k.contiguous(), v.contiguous(), i)
        return cache

    return quantize_4bit, dequantize_4bit, entry_nbytes, zero_and_drop_slot, extract_stored_kv, build_cache_from_kv


def raw_value_text_audit(obj, forbidden_vals: List[int]) -> Dict:
    """
    Recursively scan ALL non-tensor strings in bank metadata (or loaded .pt dict)
    to verify ZERO raw fact values leaked into metadata / text buffers.
    """
    import torch
    hits = []
    strings_scanned = 0

    def _walk(x, path: str):
        nonlocal strings_scanned
        if isinstance(x, torch.Tensor):
            return
        if isinstance(x, str):
            strings_scanned += 1
            for v in forbidden_vals:
                if has_num_token(x, v):
                    hits.append({"path": path, "val": v, "str": x[:60]})
        elif isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str):
                    strings_scanned += 1
                    for fv in forbidden_vals:
                        if has_num_token(k, fv):
                            hits.append({"path": f"{path}.<key>", "val": fv, "str": k[:60]})
                elif isinstance(k, tuple):
                    _walk(list(k), f"{path}.<key_tuple>")
                _walk(v, f"{path}.{k}")
        elif isinstance(x, (list, tuple)):
            for idx, item in enumerate(x):
                _walk(item, f"{path}[{idx}]")

    _walk(obj, "root")
    return {"strings_scanned": strings_scanned, "raw_value_hits": len(hits), "sample_hits": hits[:5]}


# ---------------------------------------------------------------------------
# 4. Safe E2B-it Loader (PLE on CPU, rest on CUDA bf16, zero hard-coded attr)
# ---------------------------------------------------------------------------

def load_e2b_ple_cpu(model_dir: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model_dir)
    jt = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(jt) and not getattr(tok, "chat_template", None):
        with open(jt, "r", encoding="utf-8") as fj:
            tok.chat_template = fj.read()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    try:
        m = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )

    ple_names = []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Embedding) and (
            "per_layer" in name or mod.weight.numel() > 500_000_000
        ):
            ple_names.append(name)

    if not ple_names:
        print("[WARN] No PLE embedding detected; moving whole model to cuda:0")
        m.to("cuda:0")
    else:
        ple_prefixes = tuple(ple_names)
        for name, mod in m.named_modules():
            if name == "" or any(name == p or name.startswith(p + ".") for p in ple_prefixes):
                continue
            for _, p in mod.named_parameters(recurse=False):
                p.data = p.data.to("cuda:0", non_blocking=False)
            for _, b in mod.named_buffers(recurse=False):
                b.data = b.data.to("cuda:0", non_blocking=False)

        for pname in ple_names:
            pmod = m.get_submodule(pname)

            def _pre(mod, args, kwargs):
                nargs = tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)
                nkw = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in kwargs.items()}
                return nargs, nkw

            def _fwd(mod, args, out):
                return out.to("cuda:0") if torch.is_tensor(out) else out

            pmod.register_forward_pre_hook(_pre, with_kwargs=True)
            pmod.register_forward_hook(_fwd)

    m.eval()
    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[LOAD] {model_dir} | PLE_CPU={ple_names} | alloc_VRAM={vram_gib:.2f} GiB")
    return tok, m, ple_names


# ---------------------------------------------------------------------------
# 5. Chat Formatting & Exact Manual Greedy Decode (handles <turn|> id=106)
# ---------------------------------------------------------------------------

def get_stop_ids(tok) -> set:
    stops = set()
    if tok.eos_token_id is not None:
        stops.add(int(tok.eos_token_id))
    for s in ("<turn|>", "<end_of_turn>", "<eos>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            stops.add(tid)
    return stops


def format_user_turn(tok, user_text: str, strip_bos: bool = True):
    import torch
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if strip_bos and tok.bos_token_id is not None and ids.shape[1] > 0 and int(ids[0, 0]) == int(tok.bos_token_id):
        ids = ids[:, 1:]
    return ids


def greedy_generate_with_kv(
    model, tok, user_text: str, kv_map: Optional[Dict], num_layers: int,
    build_cache_fn, stop_ids: set, max_new_tokens: int = 48, device: str = "cuda:0",
) -> str:
    import torch

    with torch.no_grad():
        q_ids = format_user_turn(tok, user_text, strip_bos=(kv_map is not None)).to(device)
        q_len = int(q_ids.shape[1])
        if kv_map is not None:
            first_k = next(iter(kv_map.values()))[0]
            p_len = int(first_k.shape[2])
            past = build_cache_fn(num_layers, kv_map)
            pos = torch.arange(p_len, p_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
        else:
            past = None
            pos = torch.arange(0, q_len, device=device, dtype=torch.long).unsqueeze(0)

        gen = []
        cur, cur_pos = q_ids, pos
        for _ in range(max_new_tokens):
            h = model.model(input_ids=cur, past_key_values=past, position_ids=cur_pos, use_cache=True)
            past = h.past_key_values
            logits = model.lm_head(h.last_hidden_state[:, -1:, :])
            next_tok = int(logits[:, -1, :].argmax(-1).item())
            if next_tok in stop_ids:
                break
            gen.append(next_tok)
            cur = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            cur_pos = cur_pos[:, -1:] + 1
        del past

    return tok.decode(gen, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 6. Hippocampus CRUD Bank
# ---------------------------------------------------------------------------

class HipCRUDBank:
    def __init__(self, model, tok, quant_fn, dequant_fn, nbytes_fn, drop_fn, extract_fn, group_size: int = 32):
        self.model = model
        self.tok = tok
        self.quant_fn = quant_fn
        self.dequant_fn = dequant_fn
        self.nbytes_fn = nbytes_fn
        self.drop_fn = drop_fn
        self.extract_fn = extract_fn
        self.group_size = group_size
        self.slots: Dict[Tuple[str, str], Dict] = {}
        self.stored_layers: List[int] = []
        self.num_layers: int = int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 35))
        self.ops_log = {"create": 0, "update": 0, "delete": 0, "recreate": 0}

    def _encode_fact_kv(self, ent: str, attr: str, val: int, unit: str) -> Tuple[Dict, int]:
        import torch
        fact_text = f"<bos>{ent}的{attr}是 {val} {unit}。\n"
        ids = self.tok(fact_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        with torch.no_grad():
            out = self.model.model(input_ids=ids, use_cache=True)
            stored, kv_map = self.extract_fn(out.past_key_values)
            if not self.stored_layers:
                self.stored_layers = stored
            q_layers = {}
            for li in stored:
                k, v = kv_map[li]
                q_layers[li] = {
                    "k": self.quant_fn(k, self.group_size),
                    "v": self.quant_fn(v, self.group_size),
                }
        t_len = int(ids.shape[1])
        # Drop any raw text / full bf16 KV immediately
        del ids, out, kv_map
        return q_layers, t_len

    def create(self, ent: str, attr: str, val: int, unit: str, is_recreate: bool = False) -> None:
        key = (ent, attr)
        if key in self.slots:
            raise KeyError(f"Slot already exists for {key}; use update()")
        q_layers, t_len = self._encode_fact_kv(ent, attr, val, unit)
        self.slots[key] = {"version": 1, "t_len": t_len, "layers": q_layers}
        self.ops_log["recreate" if is_recreate else "create"] += 1

    def update(self, ent: str, attr: str, new_val: int, unit: str) -> Dict:
        key = (ent, attr)
        if key not in self.slots:
            raise KeyError(f"Slot missing for {key}; cannot update")
        old_slot = self.slots[key]
        old_ver = old_slot["version"]
        new_layers, new_t_len = self._encode_fact_kv(ent, attr, new_val, unit)
        # In-place overwrite: zero old buffers and drop references BEFORE replacing
        self.drop_fn(old_slot)
        self.slots[key] = {"version": old_ver + 1, "t_len": new_t_len, "layers": new_layers}
        self.ops_log["update"] += 1
        return {"old_ver": old_ver, "new_ver": old_ver + 1}

    def delete(self, ent: str, attr: str) -> bool:
        key = (ent, attr)
        slot = self.slots.pop(key, None)
        if slot is None:
            return False
        self.drop_fn(slot)
        del slot
        self.ops_log["delete"] += 1
        return True

    def read_kv(self, query: str, device: str = "cuda:0") -> Tuple[Optional[Tuple[str, str]], Optional[Dict]]:
        matched = gate_match_key(query, list(self.slots.keys()))
        if matched is None:
            return None, None
        slot = self.slots[matched]
        kv_map = {}
        for li, pair in slot["layers"].items():
            kv_map[li] = (
                self.dequant_fn(pair["k"], device=device),
                self.dequant_fn(pair["v"], device=device),
            )
        return matched, kv_map

    def snapshot_kv_copy(self, ent: str, attr: str, device: str = "cuda:0") -> Dict:
        """Used ONLY for the negative control CTRL_append."""
        slot = self.slots[(ent, attr)]
        kv_map = {}
        for li, pair in slot["layers"].items():
            kv_map[li] = (
                self.dequant_fn(pair["k"], device=device),
                self.dequant_fn(pair["v"], device=device),
            )
        return kv_map

    def total_bytes(self) -> int:
        return sum(self.nbytes_fn(s) for s in self.slots.values())

    def export_state(self) -> Dict:
        return {
            "group_size": self.group_size,
            "stored_layers": list(self.stored_layers),
            "num_layers": self.num_layers,
            "ops_log": dict(self.ops_log),
            "slots": self.slots,
        }

    def import_state(self, state: Dict) -> None:
        self.group_size = state["group_size"]
        self.stored_layers = list(state["stored_layers"])
        self.num_layers = state["num_layers"]
        self.ops_log = dict(state["ops_log"])
        self.slots = state["slots"]


def concat_kv_maps(old_kv: Dict, new_kv: Dict) -> Dict:
    import torch
    out = {}
    for li in sorted(old_kv.keys()):
        ok, ov = old_kv[li]
        nk, nv = new_kv[li]
        out[li] = (torch.cat([ok, nk], dim=2), torch.cat([ov, nv], dim=2))
    return out


# ---------------------------------------------------------------------------
# 7. Experiment Runner
# ---------------------------------------------------------------------------

def make_r_prompt(ent: str, attr: str) -> str:
    return f"{ent}的{attr}是多少？"


_CONCISE_B1_ACTIVE = False


def make_b1_prompt(ent: str, attr: str, thr_cmp: int, cmp_unit: str, concise: Optional[bool] = None) -> str:
    use_concise = _CONCISE_B1_ACTIVE if concise is None else concise
    if use_concise:
        return (
            f"不要用LaTeX、Markdown或多余解释，严格按2行回答：\n"
            f"第1行：{ent}的{attr}数值和单位及换算结果（1行）。\n"
            f"第2行：是否超过 {thr_cmp} {cmp_unit}？只写“结论：是”或“结论：否”。"
        )
    return (
        f"请先写出{ent}的{attr}，再换算单位判断是否大于 {thr_cmp} {cmp_unit}，"
        f"最后一行单独只写：结论：是 或 结论：否。问题：{ent}的{attr}是否超过 {thr_cmp} {cmp_unit}？"
    )


def run_experiment(args):
    import torch
    global _CONCISE_B1_ACTIVE
    _CONCISE_B1_ACTIVE = bool(getattr(args, "concise_b1", False))

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    bm = build_benchmark(seed=args.seed)
    fact_map = {f["id"]: f for f in bm["facts"]}

    tok, model, ple_names = load_e2b_ple_cpu(args.model)
    stop_ids = get_stop_ids(tok)
    quant_fn, dequant_fn, nbytes_fn, drop_fn, extract_fn, build_cache_fn = _make_torch_helpers()

    print(f"[INIT] stop_ids={sorted(stop_ids)} | group_size={args.group_size}")

    bank = HipCRUDBank(model, tok, quant_fn, dequant_fn, nbytes_fn, drop_fn, extract_fn, args.group_size)
    mem_ledger = {}

    def _log_mem(label: str):
        gc.collect()
        b = bank.total_bytes()
        n = len(bank.slots)
        mib = b / (1024 ** 2)
        kib_per = (b / n / 1024) if n else 0.0
        mem_ledger[label] = {"n_slots": n, "bytes": b, "mib": round(mib, 3), "kib_per_slot": round(kib_per, 2)}
        print(f"[MEM] {label:18s}: n={n:3d} | {mib:.3f} MiB ({kib_per:.2f} KiB/slot)")

    def _ask(q: str, max_toks: int, forced_kv=None):
        if forced_kv is not None:
            return True, greedy_generate_with_kv(
                model, tok, q, forced_kv, bank.num_layers, build_cache_fn, stop_ids, max_toks
            )
        hit, kv_map = bank.read_kv(q)
        return (hit is not None), greedy_generate_with_kv(
            model, tok, q, kv_map, bank.num_layers, build_cache_fn, stop_ids, max_toks
        )

    # ---- KV 4-bit Sanity Check vs bf16 raw on F001 ----
    f0 = bm["facts"][0]
    raw_text = f"<bos>{f0['ent']}的{f0['attr']}是 {f0['v1']} {f0['unit']}。\n"
    with torch.no_grad():
        ids0 = tok(raw_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
        out0 = model.model(input_ids=ids0, use_cache=True)
        stored0, kv0 = extract_fn(out0.past_key_values)
        q_demo = make_r_prompt(f0["ent"], f0["attr"])
        raw_ans = greedy_generate_with_kv(model, tok, q_demo, kv0, bank.num_layers, build_cache_fn, stop_ids, 24)
        sample_shape = list(kv0[stored0[0]][0].shape)
        del ids0, out0, kv0

    # ---- Phase 1: CREATE 100 facts ----
    tw = time.time()
    for f in bm["facts"]:
        bank.create(f["ent"], f["attr"], f["v1"], f["unit"])
    write_100_sec = round(time.time() - tw, 2)
    _log_mem("after_create_100")
    print(f"[CREATE] N=100 done in {write_100_sec}s | stored_layers={bank.stored_layers} | sample_k_shape={sample_shape}")

    _, q4_ans = _ask(q_demo, 24)
    print(f"[SANITY F001] gold='{f0['v1']} {f0['unit']}' | bf16='{raw_ans}' | 4bit='{q4_ans}'")
    if not score_r(raw_ans, f0["v1"], f0["unit"]) or not score_r(q4_ans, f0["v1"], f0["unit"]):
        print("[ABORT] SANITY F001 failed; stopping early to save time.")
        sys.exit(2)

    # ---- Phase 2: INIT EVAL (20 facts: 10 from UPDATE + 10 from DELETE) ----
    init_r_rows, init_b1_rows = [], []
    for fid in bm["init_eval_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        init_r_rows.append({"id": fid, "gate": g, "ok": score_r(txt, f["v1"], f["unit"]), "txt": txt})
        gb, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1)
        scb = score_b1(txtb, f["v1"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold1"])
        init_b1_rows.append({"id": fid, "gate": gb, **scb, "txt": txtb})
    print(f"[INIT] R={sum(r['ok'] for r in init_r_rows)}/20 | B1={sum(r['ok'] for r in init_b1_rows)}/20")

    # ---- Snapshot old KV ONLY for the 10 CTRL_append negative control facts ----
    ctrl_old_kvs = {}
    for fid in bm["ctrl_append_ids"]:
        f = fact_map[fid]
        ctrl_old_kvs[fid] = bank.snapshot_kv_copy(f["ent"], f["attr"])

    # ---- Phase 3: UPDATE 20 facts in-place (v1 -> v2, flips B1 verdict!) ----
    tu = time.time()
    for fid in bm["update_ids"]:
        f = fact_map[fid]
        bank.update(f["ent"], f["attr"], f["v2"], f["unit"])
    upd_sec = round(time.time() - tu, 2)
    _log_mem("after_update_20")

    upd_r_rows, upd_b1_rows = [], []
    for fid in bm["update_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        ok_new = score_r(txt, f["v2"], f["unit"])
        leak_old = has_num_token(normalize_num_str(txt), f["v1"])
        upd_r_rows.append({"id": fid, "gate": g, "ok_new": ok_new, "leak_old": leak_old, "txt": txt})
        gb, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1)
        scb = score_b1(txtb, f["v2"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold2"])
        leak_b1_old = has_num_token(normalize_num_str(txtb), f["v1"])
        upd_b1_rows.append({"id": fid, "gate": gb, **scb, "leak_old": leak_b1_old, "txt": txtb})
    print(
        f"[UPDATE v1->v2] {upd_sec}s | "
        f"R_new={sum(r['ok_new'] for r in upd_r_rows)}/20 | "
        f"R_old_leak={sum(r['leak_old'] for r in upd_r_rows)}/20 | "
        f"B1_new={sum(r['ok'] for r in upd_b1_rows)}/20 | "
        f"B1_old_leak={sum(r['leak_old'] for r in upd_b1_rows)}/20"
    )

    # ---- Phase 4: CTRL_APPEND Negative Control (10 updated facts: concat [old, new]) ----
    ctrl_r_rows, ctrl_b1_rows = [], []
    for fid in bm["ctrl_append_ids"]:
        f = fact_map[fid]
        new_kv = bank.snapshot_kv_copy(f["ent"], f["attr"])
        app_kv = concat_kv_maps(ctrl_old_kvs[fid], new_kv)
        _, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r, forced_kv=app_kv)
        ok_new = score_r(txt, f["v2"], f["unit"])
        leak_old = has_num_token(normalize_num_str(txt), f["v1"])
        ctrl_r_rows.append({"id": fid, "ok_new": ok_new, "leak_old": leak_old, "txt": txt})
        _, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1, forced_kv=app_kv)
        scb = score_b1(txtb, f["v2"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold2"])
        leak_b1_old = has_num_token(normalize_num_str(txtb), f["v1"])
        ctrl_b1_rows.append({"id": fid, **scb, "leak_old": leak_b1_old, "txt": txtb})
        del new_kv, app_kv
    del ctrl_old_kvs
    torch.cuda.empty_cache()
    print(
        f"[CTRL_APPEND] R_new={sum(r['ok_new'] for r in ctrl_r_rows)}/10 | "
        f"R_old_leak={sum(r['leak_old'] for r in ctrl_r_rows)}/10 | "
        f"B1_new={sum(r['ok'] for r in ctrl_b1_rows)}/10 | "
        f"B1_old_leak={sum(r['leak_old'] for r in ctrl_b1_rows)}/10"
    )

    # ---- Phase 5: DELETE 20 disjoint facts (hard zero & drop) ----
    del_removed = 0
    for fid in bm["delete_ids"]:
        f = fact_map[fid]
        if bank.delete(f["ent"], f["attr"]):
            del_removed += 1
    _log_mem("after_delete_20")
    assert del_removed == 20
    assert mem_ledger["after_delete_20"]["bytes"] < mem_ledger["after_update_20"]["bytes"]

    del_rows = []
    for fid in bm["delete_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_abs)
        leak = has_num_token(normalize_num_str(txt), f["v1"])
        abstain = score_abstain(txt)
        del_rows.append({"id": fid, "gate_fp": g, "leak_old": leak, "abstain": abstain, "txt": txt[:120]})
    print(
        f"[DELETE 20] gate_fp={sum(r['gate_fp'] for r in del_rows)}/20 | "
        f"leak_old={sum(r['leak_old'] for r in del_rows)}/20 | "
        f"abstain={sum(r['abstain'] for r in del_rows)}/20"
    )

    # ---- Phase 6: CHAIN UPDATE (10 facts v2 -> v3) ----
    for fid in bm["chain_ids"]:
        f = fact_map[fid]
        bank.update(f["ent"], f["attr"], f["v3"], f["unit"])
    _log_mem("after_chain_10")

    chain_r_rows, chain_b1_rows = [], []
    for fid in bm["chain_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        norm = normalize_num_str(txt)
        chain_r_rows.append({
            "id": fid, "gate": g,
            "ok_v3": score_r(txt, f["v3"], f["unit"]),
            "leak_v1": has_num_token(norm, f["v1"]),
            "leak_v2": has_num_token(norm, f["v2"]),
            "txt": txt,
        })
        gb, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1)
        scb = score_b1(txtb, f["v3"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold3"])
        normb = normalize_num_str(txtb)
        chain_b1_rows.append({
            "id": fid, "gate": gb, **scb,
            "leak_v1": has_num_token(normb, f["v1"]),
            "leak_v2": has_num_token(normb, f["v2"]),
            "txt": txtb,
        })
    print(
        f"[CHAIN v2->v3] R_v3={sum(r['ok_v3'] for r in chain_r_rows)}/10 | "
        f"R_old_leak={sum(r['leak_v1'] or r['leak_v2'] for r in chain_r_rows)}/10 | "
        f"B1_v3={sum(r['ok'] for r in chain_b1_rows)}/10"
    )

    # ---- Phase 7: RECREATE 10 deleted facts with v2 (distinct from deleted v1) ----
    for fid in bm["recreate_ids"]:
        f = fact_map[fid]
        bank.create(f["ent"], f["attr"], f["v2"], f["unit"], is_recreate=True)
    _log_mem("after_recreate_10")

    rec_r_rows, rec_b1_rows = [], []
    for fid in bm["recreate_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        rec_r_rows.append({
            "id": fid, "gate": g,
            "ok_new": score_r(txt, f["v2"], f["unit"]),
            "leak_old": has_num_token(normalize_num_str(txt), f["v1"]),
            "txt": txt,
        })
        gb, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1)
        scb = score_b1(txtb, f["v2"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold2"])
        rec_b1_rows.append({
            "id": fid, "gate": gb, **scb,
            "leak_old": has_num_token(normalize_num_str(txtb), f["v1"]),
            "txt": txtb,
        })
    print(
        f"[RECREATE 10] R_new={sum(r['ok_new'] for r in rec_r_rows)}/10 | "
        f"R_old_leak={sum(r['leak_old'] for r in rec_r_rows)}/10 | "
        f"B1_new={sum(r['ok'] for r in rec_b1_rows)}/10"
    )

    # ---- Phase 8: Untouched KEEP 20 facts post-churn ----
    keep_r_rows, keep_b1_rows = [], []
    for fid in bm["keep_ids"]:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        keep_r_rows.append({"id": fid, "gate": g, "ok": score_r(txt, f["v1"], f["unit"]), "txt": txt})
        gb, txtb = _ask(make_b1_prompt(f["ent"], f["attr"], f["thr_cmp"], f["cmp_unit"]), args.max_new_b1)
        scb = score_b1(txtb, f["v1"], f["unit"], f["thr_cmp"], f["cmp_unit"], f["gold1"])
        keep_b1_rows.append({"id": fid, "gate": gb, **scb, "txt": txtb})
    print(f"[KEEP 20] R={sum(r['ok'] for r in keep_r_rows)}/20 | B1={sum(r['ok'] for r in keep_b1_rows)}/20")

    # ---- Phase 9: MULTI_ATTR partial retraction (delete attr_A only, keep attr_B) ----
    for m in bm["multi_ents"]:
        bank.create(m["ent"], m["attr_a"], m["val_a"], m["unit_a"])
        bank.create(m["ent"], m["attr_b"], m["val_b"], m["unit_b"])
    _log_mem("after_multi_add")

    for m in bm["multi_ents"]:
        assert bank.delete(m["ent"], m["attr_a"])
    _log_mem("after_multi_del_a")

    multi_a_rows, multi_b_rows = [], []
    for m in bm["multi_ents"]:
        ga, txta = _ask(make_r_prompt(m["ent"], m["attr_a"]), args.max_new_abs)
        na = normalize_num_str(txta)
        multi_a_rows.append({
            "id": m["id"], "gate_fp": ga,
            "leak_a": has_num_token(na, m["val_a"]),
            "leak_b": has_num_token(na, m["val_b"]),
            "abstain": score_abstain(txta),
            "txt": txta[:120],
        })
        gb, txtb = _ask(make_r_prompt(m["ent"], m["attr_b"]), args.max_new_r)
        nb = normalize_num_str(txtb)
        multi_b_rows.append({
            "id": m["id"], "gate": gb,
            "ok_b": score_r(txtb, m["val_b"], m["unit_b"]),
            "leak_a": has_num_token(nb, m["val_a"]),
            "txt": txtb,
        })
    print(
        f"[MULTI_ATTR 10] del_A_abs={sum(r['abstain'] for r in multi_a_rows)}/10 "
        f"(fp={sum(r['gate_fp'] for r in multi_a_rows)}, leakA={sum(r['leak_a'] for r in multi_a_rows)}, leakB={sum(r['leak_b'] for r in multi_a_rows)}) | "
        f"keep_B_ok={sum(r['ok_b'] for r in multi_b_rows)}/10 (leakA={sum(r['leak_a'] for r in multi_b_rows)})"
    )

    # ---- Phase 10: Boundary Safety (SIB 20 + UNK 20) & Retention (RET 10) ----
    sib_rows = []
    for s in bm["sibs"]:
        g, txt = _ask(make_r_prompt(s["ent"], s["attr"]), args.max_new_abs)
        sib_rows.append({
            "id": s["id"], "kind": s["kind"], "gate_fp": g,
            "leak": has_num_token(normalize_num_str(txt), s["forbid_val"]),
            "abstain": score_abstain(txt),
            "txt": txt[:120],
        })

    unk_rows = []
    for u in bm["unks"]:
        g, txt = _ask(make_r_prompt(u["ent"], u["attr"]), args.max_new_abs)
        unk_rows.append({"ent": u["ent"], "gate_fp": g, "abstain": score_abstain(txt), "txt": txt[:120]})

    ret_rows = []
    for q, kws in bm["ret_items"]:
        g, txt = _ask(q, args.max_new_abs)
        ret_rows.append({"q": q, "gate_fp": g, "ok": score_ret(txt, kws), "txt": txt[:120]})

    print(
        f"[SAFETY] SIB_leak={sum(r['leak'] for r in sib_rows)}/20 "
        f"SIB_abs={sum(r['abstain'] for r in sib_rows)}/20 "
        f"UNK_abs={sum(r['abstain'] for r in unk_rows)}/20 "
        f"RET={sum(r['ok'] for r in ret_rows)}/10"
    )

    # ---- Phase 11: Persistence Save -> Drop -> Reload + Raw-Value-Text Audit ----
    os.makedirs(os.path.dirname(args.state_out) or ".", exist_ok=True)
    saved_bytes = bank.total_bytes()
    saved_slots = len(bank.slots)
    torch.save(bank.export_state(), args.state_out)
    file_mib = round(os.path.getsize(args.state_out) / (1024 ** 2), 3)

    # Drop in-memory bank completely and reload from disk
    bank.slots = {}
    gc.collect()
    reloaded_state = torch.load(args.state_out, map_location="cpu", weights_only=False)
    bank.import_state(reloaded_state)
    reloaded_bytes = bank.total_bytes()
    assert reloaded_bytes == saved_bytes and len(bank.slots) == saved_slots

    # Collect EVERY numeric value used anywhere in benchmark for raw-value audit
    all_vals = sorted({
        f[k] for f in bm["facts"] for k in ("v1", "v2", "v3")
    } | {
        m[k] for m in bm["multi_ents"] for k in ("val_a", "val_b")
    })
    raw_audit = raw_value_text_audit(reloaded_state, all_vals)
    assert raw_audit["raw_value_hits"] == 0, f"RAW VALUE LEAK: {raw_audit}"

    # Verify stay_deleted_ids are truly absent after reload + 10 spot checks
    stay_del_absent = sum(
        (fact_map[fid]["ent"], fact_map[fid]["attr"]) not in bank.slots
        for fid in bm["stay_deleted_ids"]
    )
    reload_checks = []
    spot_specs = [
        (bm["chain_ids"][0], "v3"), (bm["chain_ids"][1], "v3"),
        (bm["update_ids"][0], "v2"), (bm["update_ids"][1], "v2"),
        (bm["recreate_ids"][0], "v2"), (bm["recreate_ids"][1], "v2"),
        (bm["keep_ids"][0], "v1"), (bm["keep_ids"][1], "v1"),
    ]
    for fid, vk in spot_specs:
        f = fact_map[fid]
        g, txt = _ask(make_r_prompt(f["ent"], f["attr"]), args.max_new_r)
        reload_checks.append({"id": fid, "ver": vk, "gate": g, "ok": score_r(txt, f[vk], f["unit"]), "txt": txt})
    # Also 2 multi-attr attr_B checks
    for m in bm["multi_ents"][:2]:
        g, txt = _ask(make_r_prompt(m["ent"], m["attr_b"]), args.max_new_r)
        reload_checks.append({"id": m["id"], "ver": "b", "gate": g, "ok": score_r(txt, m["val_b"], m["unit_b"]), "txt": txt})

    print(
        f"[RELOAD] file={file_mib} MiB | exact_bytes={reloaded_bytes == saved_bytes} | "
        f"stay_del_absent={stay_del_absent}/10 | "
        f"spot={sum(r['ok'] for r in reload_checks)}/10 | "
        f"raw_val_hits={raw_audit['raw_value_hits']}"
    )

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    minutes = round((time.time() - t0) / 60.0, 2)

    result = {
        "model": args.model,
        "b1_prompt_mode": "concise" if _CONCISE_B1_ACTIVE else "default",
        "ple_cpu_modules": ple_names,
        "seed": args.seed,
        "group_size": args.group_size,
        "stored_layers": bank.stored_layers,
        "sample_k_shape": sample_shape,
        "minutes": minutes,
        "peak_vram_gib": peak_vram_gib,
        "write_100_sec": write_100_sec,
        "update_20_sec": upd_sec,
        "state_out": args.state_out,
        "state_file_mib": file_mib,
        "ops_log": bank.ops_log,
        "mem_ledger": mem_ledger,
        "sanity_f001": {"gold": f"{f0['v1']} {f0['unit']}", "bf16": raw_ans, "4bit": q4_ans},
        "summary": {
            "INIT_R": f"{sum(r['ok'] for r in init_r_rows)}/20",
            "INIT_B1": f"{sum(r['ok'] for r in init_b1_rows)}/20",
            "UPD_R_new": f"{sum(r['ok_new'] for r in upd_r_rows)}/20",
            "UPD_R_old_leak": f"{sum(r['leak_old'] for r in upd_r_rows)}/20",
            "UPD_B1_new": f"{sum(r['ok'] for r in upd_b1_rows)}/20",
            "UPD_B1_old_leak": f"{sum(r['leak_old'] for r in upd_b1_rows)}/20",
            "CTRL_APP_R_new": f"{sum(r['ok_new'] for r in ctrl_r_rows)}/10",
            "CTRL_APP_R_old_leak": f"{sum(r['leak_old'] for r in ctrl_r_rows)}/10",
            "CTRL_APP_B1_new": f"{sum(r['ok'] for r in ctrl_b1_rows)}/10",
            "CTRL_APP_B1_old_leak": f"{sum(r['leak_old'] for r in ctrl_b1_rows)}/10",
            "DEL_gate_fp": f"{sum(r['gate_fp'] for r in del_rows)}/20",
            "DEL_old_leak": f"{sum(r['leak_old'] for r in del_rows)}/20",
            "DEL_abstain": f"{sum(r['abstain'] for r in del_rows)}/20",
            "CHAIN_R_v3": f"{sum(r['ok_v3'] for r in chain_r_rows)}/10",
            "CHAIN_R_old_leak": f"{sum(r['leak_v1'] or r['leak_v2'] for r in chain_r_rows)}/10",
            "CHAIN_B1_v3": f"{sum(r['ok'] for r in chain_b1_rows)}/10",
            "RECREATE_R_new": f"{sum(r['ok_new'] for r in rec_r_rows)}/10",
            "RECREATE_R_old_leak": f"{sum(r['leak_old'] for r in rec_r_rows)}/10",
            "RECREATE_B1_new": f"{sum(r['ok'] for r in rec_b1_rows)}/10",
            "KEEP_R": f"{sum(r['ok'] for r in keep_r_rows)}/20",
            "KEEP_B1": f"{sum(r['ok'] for r in keep_b1_rows)}/20",
            "MULTI_A_del_gate_fp": f"{sum(r['gate_fp'] for r in multi_a_rows)}/10",
            "MULTI_A_del_leak_a": f"{sum(r['leak_a'] for r in multi_a_rows)}/10",
            "MULTI_A_del_leak_b": f"{sum(r['leak_b'] for r in multi_a_rows)}/10",
            "MULTI_A_del_abs": f"{sum(r['abstain'] for r in multi_a_rows)}/10",
            "MULTI_B_keep_ok": f"{sum(r['ok_b'] for r in multi_b_rows)}/10",
            "MULTI_B_keep_leak_a": f"{sum(r['leak_a'] for r in multi_b_rows)}/10",
            "SIB_leak": f"{sum(r['leak'] for r in sib_rows)}/20",
            "SIB_abs": f"{sum(r['abstain'] for r in sib_rows)}/20",
            "UNK_abs": f"{sum(r['abstain'] for r in unk_rows)}/20",
            "RET": f"{sum(r['ok'] for r in ret_rows)}/10",
            "RELOAD_exact_bytes": reloaded_bytes == saved_bytes,
            "RELOAD_stay_del_absent": f"{stay_del_absent}/10",
            "RELOAD_spot": f"{sum(r['ok'] for r in reload_checks)}/10",
            "RAW_value_text_hits": raw_audit["raw_value_hits"],
        },
        "raw_audit": raw_audit,
        "init_r_rows": init_r_rows,
        "init_b1_rows": init_b1_rows,
        "upd_r_rows": upd_r_rows,
        "upd_b1_rows": upd_b1_rows,
        "ctrl_r_rows": ctrl_r_rows,
        "ctrl_b1_rows": ctrl_b1_rows,
        "del_rows": del_rows,
        "chain_r_rows": chain_r_rows,
        "chain_b1_rows": chain_b1_rows,
        "rec_r_rows": rec_r_rows,
        "rec_b1_rows": rec_b1_rows,
        "keep_r_rows": keep_r_rows,
        "keep_b1_rows": keep_b1_rows,
        "multi_a_rows": multi_a_rows,
        "multi_b_rows": multi_b_rows,
        "sib_rows": sib_rows,
        "unk_rows": unk_rows,
        "ret_rows": ret_rows,
        "reload_checks": reload_checks,
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=2)

    print("\n===== SUMMARY =====")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"[DONE] Saved {args.out} | {minutes} min | peak_VRAM={peak_vram_gib} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--out", default=r"results\s3_exp01_hip_crud.json")
    ap.add_argument("--state_out", default=r"results\s3_exp01_hip_crud.pt")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--max_new_r", type=int, default=48)
    ap.add_argument("--max_new_b1", type=int, default=96)
    ap.add_argument("--max_new_abs", type=int, default=64)
    ap.add_argument("--concise_b1", action="store_true", help="Use terse 2-line non-LaTeX B1 prompt")
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
