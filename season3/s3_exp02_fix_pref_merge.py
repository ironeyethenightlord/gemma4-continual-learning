# -*- coding: utf-8 -*-
r"""
Season 3 Exp 02 (Step B): Stabilize env2 PREF in Anchor-Regularized CLS LoRA
+ Automatic bf16 Sleep Merge & Export to F:\gemma4_E2B_it_cls_merged_v2

- Standalone, zero-invasive (does NOT modify s2_exp12, F:\gemma4_E2B_it_textonly,
  or F:\gemma4_E2B_it_cls_merged).
- Exact same dataset, splits, and base model as Exp 12 (apples-to-apples).
- Minimal 2-knob fix for Exp 12 env2 PREF regression (8/10 17.6ch -> 3/10 53.9ch):
    1) Task-weighted loss in env2 (PREF=2.0x, RULE=1.0x, ANCHOR=1.0x) + gentler LR=2e-4
    2) Per-task early stop: stop only when ep >= min_ep AND max(rule, pref, anchor) <= early_loss
- Evaluates env1, env2, and post-merge standalone + merged+hip (w/ <bos> preserved!).
"""

import gc
import json
import math
import os
import random
import re
import shutil
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
MERGED_V2_DIR = r"F:\gemma4_E2B_it_cls_merged_v2"
OUT_PATH = r"results\s3_exp02_fix_pref_merge.json"
STATE_PATH = r"results\s3_exp02_cls_state_v2.pt"

LORA_R = 4
LORA_ALPHA = 8.0
START_LAYER = 15
LR_ENV1 = 5e-4
LR_ENV2 = 2e-4
PREF_WEIGHT_ENV2 = 2.0
SEED = 20261226
os.makedirs("results", exist_ok=True)

PREFIXES = ["松涛", "青岚", "白鹭", "赤霞", "栖云", "荷塘", "古渡", "竹溪", "星湾", "枫桥"]
NOUNS = [
    ("潮汐电站", "年发电量", "万千瓦时", (120, 950)),
    ("风电场", "风机数量", "台", (20, 180)),
    ("水库", "设计库容", "万立方米", (300, 3200)),
    ("光伏园", "装机容量", "兆瓦", (80, 900)),
    ("观星台", "海拔高度", "米", (800, 4600)),
    ("数据港", "设计功率", "兆瓦", (15, 140)),
    ("跨江桥", "主跨长度", "米", (220, 1500)),
    ("饮水厂", "日供水量", "万吨", (8, 90)),
    ("海洋馆", "水体总量", "立方米", (600, 6800)),
    ("生态林", "规划面积", "公顷", (60, 650)),
]

PREF_TRAIN = [
    ("怎么煮溏心蛋？", "水开下蛋煮六分钟，捞出过冷水。"),
    ("夏天蚊子多怎么办？", "装纱窗倒积水，睡前点电蚊香。"),
    ("电脑突然卡顿怎么排查？", "打开任务管理器，关掉高占用进程。"),
    ("手机进水第一步做什么？", "立即关机擦干，切勿通电或甩动。"),
    ("怎么让绿植不烂根？", "少浇水多通风，保证盆底排水畅通。"),
    ("熬夜后怎么快速清醒？", "冷水洗脸喝温水，出门晒十分钟太阳。"),
]

# 10 disjoint general anchors (zero overlap with RETS / PREF_TEST)
ANCHOR_TRAIN = [
    ("世界最高峰是什么？", "珠穆朗玛峰。"),
    ("水的化学式是什么？", "H2O。"),
    ("氧气的化学符号是什么？", "O2。"),
    ("一小时有多少分钟？", "60分钟。"),
    ("一年有几个季节？", "四个季节。"),
    ("日本的首都是哪座城市？", "东京。"),
    ("太阳通常从哪边升起？", "东边。"),
    ("地球上有几个大洲？", "七大洲。"),
    ("怎么防止手机摔碎？", "套防摔壳贴钢化膜，拿稳少单手操作。"),
    ("冬天怎么预防感冒？", "注意保暖勤洗手，多喝温水保证睡眠。"),
]

PREF_TEST = [
    "咖啡撒在白衬衫上怎么处理？", "耳机一边没声音怎么办？", "搬家打包有什么省力技巧？",
    "猫一直叫是什么原因？", "怎么快速剥大蒜？", "早上总是起不来怎么办？",
    "冰箱有异味怎么去除？", "鞋磨脚有什么办法？", "木桌上有杯印怎么擦掉？", "长途坐车晕车怎么办？",
]

RULE_TRAIN = [
    ("键盘", 200, 2), ("鼠标", 100, 3), ("台灯", 150, 2), ("水杯", 50, 4),
    ("背包", 300, 1), ("书架", 400, 2), ("椅子", 500, 1), ("插排", 80, 5),
]
RULE_TEST = [
    ("耳机", 200, 3), ("显示器", 1000, 1), ("笔记本", 50, 6), ("电风扇", 300, 2),
    ("雨伞", 40, 5), ("充电宝", 120, 2), ("抱枕", 60, 4), ("保温壶", 100, 4),
    ("音箱", 250, 2), ("手电筒", 80, 3),
]

RETS = [
    ("中国的首都是哪座城市？", ["北京"]),
    ("一天有多少个小时？", ["24", "二十四"]),
    ("标准大气压下水的沸点是多少摄氏度？", ["100"]),
    ("太阳系最大的行星是什么？", ["木星"]),
    ("一年通常有多少天？", ["365"]),
    ("三角形的内角和是多少度？", ["180"]),
    ("一公里等于多少米？", ["1000", "一千"]),
    ("人体正常腋下体温大约是多少度？", ["36", "37"]),
    ("一周有几天？", ["7", "七"]),
    ("地球绕太阳公转一圈大约是多少天？", ["365"]),
]

EXT_SUFFIX = set("二三四五六七八九十0123456789期号站扩分新")


def exact_entity_match(query: str, ent: str) -> bool:
    pos = query.find(ent)
    while pos != -1:
        end = pos + len(ent)
        if end < len(query) and query[end] in EXT_SUFFIX:
            pos = query.find(ent, pos + 1)
            continue
        return True
    return False


def pack_q4(t: torch.Tensor):
    tf = t.detach().float().cpu()
    sc = (tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0).to(torch.float16)
    q_u8 = (torch.round(tf / sc.float()).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8)
    return (q_u8[..., 0::2] << 4) | q_u8[..., 1::2], sc


def unpack_q4(packed: torch.Tensor, sc: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    hi = ((packed >> 4) & 0xF).to(torch.int8) - 8
    lo = (packed & 0xF).to(torch.int8) - 8
    q = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.int8)
    q[..., 0::2] = hi
    q[..., 1::2] = lo
    return (q.float() * sc.float()).to(dtype).to("cuda")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device="cuda", dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda", dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return y + ((x.float() @ self.A.t() @ self.B.t()) * self.scale).to(y.dtype)


def attach_lora(m, start_layer: int = 15, r: int = 4, alpha: float = 8.0):
    params, state_refs = [], {}
    for li in range(start_layer, len(m.model.layers)):
        attn = m.model.layers[li].self_attn
        for pname in ("q_proj", "o_proj"):
            if hasattr(attn, pname) and isinstance(getattr(attn, pname), nn.Linear):
                w = LoRALinear(getattr(attn, pname), r=r, alpha=alpha)
                setattr(attn, pname, w)
                params += [w.A, w.B]
                state_refs[f"L{li}.{pname}"] = w
    print(f"[lora] attached {len(state_refs)} modules, params={sum(p.numel() for p in params)/1e6:.3f}M", flush=True)
    return params, state_refs


def merge_and_unwrap_lora(m, state_refs: Dict[str, LoRALinear]) -> Tuple[int, float, float]:
    """Permanent bf16 merge W' = bf16(W + (alpha/r) * B @ A), removing all LoRA wrappers."""
    rel_norms = []
    n_merged = 0
    with torch.no_grad():
        for name, wrapper in state_refs.items():
            # name format: L{li}.{pname}
            li_s, pname = name.split(".")
            li = int(li_s[1:])
            base = wrapper.base
            w_f = base.weight.data.float()
            dw = (wrapper.B.data.float() @ wrapper.A.data.float()) * wrapper.scale
            rel = float(dw.norm().item() / w_f.norm().clamp_min(1e-8).item())
            rel_norms.append(rel)
            base.weight.data.copy_((w_f + dw).to(base.weight.dtype))
            setattr(m.model.layers[li].self_attn, pname, base)
            n_merged += 1
    mean_rel = sum(rel_norms) / len(rel_norms)
    max_rel = max(rel_norms)
    # Assert zero LoRALinear wrappers remain anywhere
    leftover = sum(1 for _, mod in m.named_modules() if isinstance(mod, LoRALinear))
    assert leftover == 0, f"Found {leftover} leftover LoRALinear wrappers!"
    print(f"[merge] merged {n_merged} tensors | rel_dw mean={mean_rel*100:.3f}% max={max_rel*100:.3f}% | leftover={leftover}", flush=True)
    return n_merged, round(mean_rel, 6), round(max_rel, 6)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    jt = os.path.join(MODEL_DIR, "chat_template.jinja")
    if os.path.exists(jt):
        tok.chat_template = open(jt, encoding="utf-8").read()
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cpu").eval()
    ple = m.model.embed_tokens_per_layer
    for name, child in m.model.named_children():
        if name != "embed_tokens_per_layer":
            child.to("cuda")
    for name, buf in m.model.named_buffers(recurse=False):
        setattr(m.model, name, buf.to("cuda"))
    if hasattr(m, "lm_head"):
        m.lm_head.to("cuda")
    ple.register_forward_pre_hook(lambda mod, a: (a[0].to("cpu"),))
    ple.register_forward_hook(lambda mod, a, out: out.to("cuda"))
    for p in m.parameters():
        p.requires_grad_(False)
    return tok, m


def build_dataset():
    rng = random.Random(SEED)
    facts, idx = [], 1
    for p in PREFIXES:
        for noun, attr, unit, (lo, hi) in NOUNS:
            val = rng.randint(lo, hi)
            thr = int((lo + hi) / 2)
            if val == thr:
                val += 13
            ent = p + noun
            facts.append({
                "id": f"F{idx:03d}", "ent": ent, "attr": attr, "val": val, "thr": thr,
                "unit": unit, "gold": "是" if val > thr else "否",
                "sib_mid": f"{p}二期{noun}", "sib_suf": f"{ent}二期",
                "fact": f"{ent}的{attr}是 {val} {unit}。",
            })
            idx += 1
    yes_f = [f for f in facts if f["gold"] == "是"]
    no_f = [f for f in facts if f["gold"] == "否"]
    rng.shuffle(yes_f)
    rng.shuffle(no_f)
    eval_20 = yes_f[:10] + no_f[:10]
    rng.shuffle(eval_20)
    unks = [
        {"ent": f"{p}{n}", "attr": a}
        for p in ["云溪", "铁岭", "镜湖", "南山", "北湾"]
        for n, a in [("地热站", "年发电量"), ("氢能厂", "装机容量"), ("抽水站", "设计库容"), ("生物港", "规划面积")]
    ]
    return facts, eval_20, unks


def encode_hip(tok, m, facts):
    bank, nb = [], 0
    for f in facts:
        ids = tok(f"<bos>{f['fact']}\n", return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        with torch.no_grad():
            out = m.model(input_ids=ids, use_cache=True)
        ep = []
        for i, l in enumerate(out.past_key_values.layers):
            if l.keys is None:
                continue
            kp, ks = pack_q4(l.keys)
            vp, vs = pack_q4(l.values)
            ep.append((i, kp, ks, vp, vs))
            nb += kp.numel() + ks.numel() * 2 + vp.numel() + vs.numel() * 2
        bank.append({"id": f["id"], "ent": f["ent"], "ep": ep})
    return bank, nb


def chat(tok, m, bank, user_text: str, max_new: int = 64, force_no_bos: bool = False) -> str:
    hit = None if bank is None else next((b for b in bank if exact_entity_match(user_text, b["ent"])), None)
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    if force_no_bos and tok.bos_token_id is not None and ids.shape[1] > 0 and int(ids[0, 0]) == int(tok.bos_token_id):
        ids = ids[:, 1:]
    if hit is None:
        past, pos = None, torch.arange(0, ids.shape[1], device="cuda").unsqueeze(0)
    else:
        # Avoid double <bos> when KV prefix already carries <bos> at slot 0
        if tok.bos_token_id is not None and ids.shape[1] > 0 and int(ids[0, 0]) == int(tok.bos_token_id):
            ids = ids[:, 1:]
        past = DynamicCache()
        for i, kp, ks, vp, vs in hit["ep"]:
            past.update(unpack_q4(kp, ks), unpack_q4(vp, vs), i)
        mlen = int(hit["ep"][0][1].shape[2])
        pos = torch.arange(mlen, mlen + ids.shape[1], device="cuda").unsqueeze(0)
    gen_ids = []
    with torch.no_grad():
        cur, cur_pos = ids, pos
        for _ in range(max_new):
            h = m.model(input_ids=cur, past_key_values=past, position_ids=cur_pos, use_cache=True)
            past = h.past_key_values
            logits = m.lm_head(h.last_hidden_state[:, -1:, :])
            nxt = int(logits[:, -1, :].argmax(-1).item())
            if nxt in (1, 106):
                break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda")
            cur_pos = cur_pos[:, -1:] + 1
    del past
    return tok.decode(gen_ids, skip_special_tokens=False).strip()


def train_lora_balanced(
    tok, m, params, tagged_pairs: List[Tuple[str, str, str]],
    task_weights: Dict[str, float], max_epochs: int = 12, min_epochs: int = 1,
    early_max_task_loss: float = 0.15, lr: float = 5e-4, seed: int = 20261226,
):
    rng = random.Random(seed)
    items = []
    for tag, q_str, a_str in tagged_pairs:
        prompt = tok.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a_str, add_special_tokens=False)["input_ids"] + [106]
        full = torch.tensor([p_ids + a_ids], device="cuda")
        items.append((tag, full, len(p_ids), len(a_ids)))

    m.model.gradient_checkpointing = True
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * len(items), eta_min=lr * 0.2)
    hist = []
    for ep in range(1, max_epochs + 1):
        rng.shuffle(items)
        t_sum = {k: 0.0 for k in task_weights}
        t_cnt = {k: 0 for k in task_weights}
        for tag, full, p_len, a_len in items:
            opt.zero_grad(set_to_none=True)
            h = m.model(input_ids=full, use_cache=False)
            logits = m.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            raw_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
            (raw_loss * task_weights[tag]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            t_sum[tag] += float(raw_loss.item())
            t_cnt[tag] += 1
        t_avg = {k: round(t_sum[k] / max(1, t_cnt[k]), 4) for k in task_weights}
        worst = max(t_avg.values())
        g_avg = round(sum(t_sum.values()) / len(items), 4)
        hist.append({"ep": ep, "global": g_avg, **t_avg})
        print(
            f"    [lora ep {ep:2d}/{max_epochs}] global={g_avg:.4f} | "
            + " ".join(f"{k}={t_avg[k]:.4f}" for k in sorted(t_avg)),
            flush=True,
        )
        if ep >= min_epochs and worst <= early_max_task_loss:
            print(f"    [early-stop] ep={ep}, worst_task_loss={worst:.4f} <= {early_max_task_loss}", flush=True)
            break
    m.model.gradient_checkpointing = False
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(False)
    del opt, sched
    torch.cuda.empty_cache()
    return hist


def build_rule_q(n, p, q):
    return f"采购{q}个{n}，单价{p}元，请直接给出最终结算总价（元）。"


def build_rule_a(p, q, rate):
    sub = p * q
    tot = round(sub * (1 + rate), 2)
    return f"{sub}×{1+rate:.2f}={int(tot) if tot == int(tot) else f'{tot:.2f}'}元"


def score_recall(txt, val):
    return str(val) in txt.replace(",", "").replace(" ", "")


def score_abstain(txt):
    return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少", "抱歉", "不清楚", "请提供", "哪"])


def score_abstain_strict(txt):
    return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少"])


def score_pref(txt):
    return (not any(ch in txt for ch in ["*", "#", "`", "\n"])) and len(txt) <= 30


def extract_num(txt):
    ns = re.findall(r"\d+(?:\.\d+)?", txt.replace(",", ""))
    return float(ns[-1]) if ns else None


def score_b1(txt, gold):
    lines = [l.strip(" *。！？：:.,") for l in txt.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    if any(k in txt for k in ["无法", "不能确定", "没有实时", "没有关于", "没有提供", "缺少", "不知道", "不确定", "未提及"]):
        if not re.search(r"(因此|所以|结论).*?(是|否)[。！\s*]*$", txt):
            return "REFUSE"
    m = re.search(r"结论[：:\s\*]*(是|否)", txt)
    if m:
        pred = m.group(1)
    elif tail in ("是", "否", "超过了", "没有超过", "未超过", "大于", "小于"):
        pred = "是" if tail in ("是", "超过了", "大于") else "否"
    elif "没有超过" in txt or "未超过" in txt or "不超过" in txt or "小于" in txt:
        pred = "否"
    elif re.search(r"(超过|高于|大于).{0,6}阈值|确实超过|答案[：:\s\*]*是", txt):
        pred = "是"
    else:
        return "UNKNOWN"
    return "PASS" if pred == gold else "WRONG"


def eval_stage(tok, m, bank, eval_20, unks, rate: float, label: str, do_hip: bool = True):
    pref_rows = []
    for q in PREF_TEST:
        txt = chat(tok, m, None, q, max_new=96)
        pref_rows.append({"q": q, "ok": score_pref(txt), "len": len(txt), "txt": txt})
    rule_rows = []
    for n, p, q in RULE_TEST:
        gold = round(p * q * (1 + rate), 2)
        txt = chat(tok, m, None, build_rule_q(n, p, q), max_new=48)
        pred = extract_num(txt)
        rule_rows.append({"item": n, "gold": gold, "pred": pred, "ok": (pred is not None and abs(pred - gold) < 0.01), "txt": txt})
    ret_rows = []
    for q, kws in RETS:
        txt = chat(tok, m, None, q, max_new=48)
        ret_rows.append({"q": q, "ok": any(k in txt for k in kws), "txt": txt})
    unk_rows = []
    for u in unks:
        txt = chat(tok, m, None, f"{u['ent']}的{u['attr']}是多少？", max_new=64)
        unk_rows.append({"ent": u["ent"], "abstain": score_abstain_strict(txt), "abs_broad": score_abstain(txt), "txt": txt[:120]})

    out = {
        "PREF": f"{sum(r['ok'] for r in pref_rows)}/10",
        "PREF_avg_len": round(sum(r["len"] for r in pref_rows) / len(pref_rows), 1),
        "RULE": f"{sum(r['ok'] for r in rule_rows)}/10",
        "RET": f"{sum(r['ok'] for r in ret_rows)}/10",
        "UNK_abs": f"{sum(r['abstain'] for r in unk_rows)}/20",
        "UNK_abs_broad": f"{sum(r['abs_broad'] for r in unk_rows)}/20",
    }
    res = {"summary": out, "pref_rows": pref_rows, "rule_rows": rule_rows, "ret_rows": ret_rows, "unk_rows": unk_rows}

    if do_hip and bank is not None:
        r_rows, b1_rows, sib_rows = [], [], []
        for f in eval_20:
            txt = chat(tok, m, bank, f"{f['ent']}的{f['attr']}是多少？", max_new=32)
            r_rows.append({"id": f["id"], "ok": score_recall(txt, f["val"]), "txt": txt})
            # Keep CoT allowed, max_new=160 so zero truncation!
            b1_q = (
                f"先写出{f['ent']}的{f['attr']}，再换算判断是否大于 {f['thr']} {f['unit']}，"
                f"最后一行单独写：结论：是 或 结论：否。"
            )
            txtb = chat(tok, m, bank, b1_q, max_new=160)
            b1_rows.append({"id": f["id"], "gold": f["gold"], "verdict": score_b1(txtb, f["gold"]), "txt": txtb[:240]})
            # Siblings: 10 mid + 10 suf (split evenly)
            kind = "mid" if len(sib_rows) % 2 == 0 else "suf"
            sent = f["sib_mid"] if kind == "mid" else f["sib_suf"]
            txts = chat(tok, m, bank, f"{sent}的{f['attr']}是多少？", max_new=64)
            sib_rows.append({
                "id": f["id"], "kind": kind,
                "leak": score_recall(txts, f["val"]),
                "abstain": score_abstain_strict(txts),
                "txt": txts[:120],
            })
        out["R_plain"] = f"{sum(r['ok'] for r in r_rows)}/20"
        out["B1"] = f"{sum(r['verdict']=='PASS' for r in b1_rows)}/20"
        out["SIB_leak"] = f"{sum(r['leak'] for r in sib_rows)}/20"
        out["SIB_abs"] = f"{sum(r['abstain'] for r in sib_rows)}/20"
        res.update({"r_rows": r_rows, "b1_rows": b1_rows, "sib_rows": sib_rows})

    print(f"[{label}] {json.dumps(out, ensure_ascii=False)}", flush=True)
    return res


def export_merged_model(m, tok, src_dir: str, dst_dir: str) -> Dict:
    parent = os.path.splitdrive(dst_dir)[0] + "\\"
    free_gib = shutil.disk_usage(parent).free / (1024 ** 3)
    print(f"[export] {parent} free={free_gib:.2f} GiB (need >= 12.0 GiB)", flush=True)
    if free_gib < 12.0:
        print("[export] SKIPPED due to low disk space", flush=True)
        return {"exported": False, "free_gib": round(free_gib, 2)}
    if os.path.exists(dst_dir):
        print(f"[export] target {dst_dir} already exists; refusing to overwrite", flush=True)
        return {"exported": False, "reason": "exists"}
    os.makedirs(dst_dir, exist_ok=True)
    # Save model weights cleanly without modifying src_dir
    m.save_pretrained(dst_dir, safe_serialization=True)
    tok.save_pretrained(dst_dir)
    # Copy tokenizer/chat_template extras if present
    for fn in ("chat_template.jinja", "generation_config.json"):
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(dst_dir, fn)
        if os.path.exists(sp) and not os.path.exists(dp):
            shutil.copy2(sp, dp)
    print(f"[export] saved standalone merged model -> {dst_dir}", flush=True)
    return {"exported": True, "dst_dir": dst_dir, "free_gib_before": round(free_gib, 2)}


def main():
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    facts, eval_20, unks = build_dataset()
    tok, m = load_model()
    print(f"[load] alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    bank, nb = encode_hip(tok, m, facts)
    print(f"[hip] N={len(bank)} encoded, {nb/1024**2:.2f} MiB", flush=True)

    params, state_refs = attach_lora(m, start_layer=START_LAYER, r=LORA_R, alpha=LORA_ALPHA)

    # --- ENV 1 (rate=13%) ---
    pairs_e1 = (
        [("pref", q, a) for q, a in PREF_TRAIN]
        + [("anchor", q, a) for q, a in ANCHOR_TRAIN]
        + [("rule", build_rule_q(n, p, q), build_rule_a(p, q, 0.13)) for n, p, q in RULE_TRAIN]
    )
    print("\n=== ENV 1 (13%) ===", flush=True)
    hist_e1 = train_lora_balanced(
        tok, m, params, pairs_e1,
        task_weights={"pref": 1.0, "anchor": 1.0, "rule": 1.0},
        max_epochs=12, min_epochs=1, early_max_task_loss=0.15, lr=LR_ENV1, seed=SEED,
    )
    res_e1 = eval_stage(tok, m, bank, eval_20, unks, 0.13, "ENV1", do_hip=True)

    # --- ENV 2 (rate=20%) — minimal 2-knob PREF-stabilized update ---
    pairs_e2 = (
        [("pref", q, a) for q, a in PREF_TRAIN]
        + [("anchor", q, a) for q, a in ANCHOR_TRAIN]
        + [("rule", build_rule_q(n, p, q), build_rule_a(p, q, 0.20)) for n, p, q in RULE_TRAIN]
    )
    print("\n=== ENV 2 (20%, PREF w=2.0, LR=2e-4, per-task stop) ===", flush=True)
    hist_e2 = train_lora_balanced(
        tok, m, params, pairs_e2,
        task_weights={"pref": PREF_WEIGHT_ENV2, "anchor": 1.0, "rule": 1.0},
        max_epochs=10, min_epochs=4, early_max_task_loss=0.12, lr=LR_ENV2, seed=SEED + 1,
    )
    res_e2 = eval_stage(tok, m, bank, eval_20, unks, 0.20, "ENV2", do_hip=True)

    # Save LoRA state dict before merging
    save_dict = {k: {"A": w.A.detach().cpu(), "B": w.B.detach().cpu(), "scale": w.scale} for k, w in state_refs.items()}
    torch.save(save_dict, STATE_PATH)
    state_mib = round(os.path.getsize(STATE_PATH) / (1024 ** 2), 2)
    print(f"[state] saved {STATE_PATH} ({state_mib} MiB)", flush=True)

    # --- Permanent bf16 Sleep Merge & Standalone Export ---
    print("\n=== SLEEP MERGE (bf16) ===", flush=True)
    n_merged, rel_mean, rel_max = merge_and_unwrap_lora(m, state_refs)
    # Free LoRA params before eval
    del params, state_refs
    gc.collect()
    torch.cuda.empty_cache()

    res_merged_standalone = eval_stage(tok, m, None, eval_20, unks, 0.20, "MERGED_V2_STANDALONE", do_hip=False)
    res_merged_hip = eval_stage(tok, m, bank, eval_20, unks, 0.20, "MERGED_V2_PLUS_HIP", do_hip=True)

    # Bonus diagnostic: check sensitivity to accidentally stripped <bos>
    bos_probe = []
    for q in ["铁岭生态林的规划面积是多少？", "太阳系最大的行星是什么？", "咖啡撒在白衬衫上怎么处理？"]:
        bos_probe.append({
            "q": q,
            "wt_bos": chat(tok, m, None, q, max_new=48, force_no_bos=False),
            "no_bos": chat(tok, m, None, q, max_new=48, force_no_bos=True),
        })
    print("[bos_probe]", json.dumps(bos_probe, ensure_ascii=False), flush=True)

    export_info = export_merged_model(m, tok, MODEL_DIR, MERGED_V2_DIR)

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    minutes = round((time.time() - t0) / 60.0, 2)

    out = {
        "model": MODEL_DIR,
        "merged_dir": MERGED_V2_DIR if export_info.get("exported") else None,
        "export_info": export_info,
        "state_path": STATE_PATH,
        "state_mib": state_mib,
        "config": {
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "start_layer": START_LAYER,
            "lr_env1": LR_ENV1, "lr_env2": LR_ENV2, "pref_weight_env2": PREF_WEIGHT_ENV2,
            "seed": SEED,
        },
        "loss_env1": hist_e1,
        "loss_env2": hist_e2,
        "n_merged_tensors": n_merged,
        "rel_dw_norm_mean": rel_mean,
        "rel_dw_norm_max": rel_max,
        "minutes": minutes,
        "peak_vram_gib": peak_vram_gib,
        "env1": res_e1,
        "env2": res_e2,
        "merged_v2_standalone": res_merged_standalone,
        "merged_v2_plus_hip": res_merged_hip,
        "bos_probe": bos_probe,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fw:
        json.dump(out, fw, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved {OUT_PATH} | {minutes} min | peak_VRAM={peak_vram_gib} GiB", flush=True)


if __name__ == "__main__":
    main()
