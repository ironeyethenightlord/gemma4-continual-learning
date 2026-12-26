import json, math, os, random, re, time, traceback, torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp12_cls_final.json"
STATE_PATH = r"results\s2_exp12_cls_state.pt"
LORA_R = 4
LORA_ALPHA = 8.0
START_LAYER = 15
LR = 5e-4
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
# 10 条通用锚点（与 RETS / PREF_TEST 零重叠！）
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
def exact_entity_match(query, ent):
    pos = query.find(ent)
    while pos != -1:
        end = pos + len(ent)
        if end < len(query) and query[end] in EXT_SUFFIX:
            pos = query.find(ent, pos + 1); continue
        return True
    return False

def pack_q4(t):
    tf = t.detach().float().cpu()
    sc = (tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0).to(torch.float16)
    q_u8 = (torch.round(tf / sc.float()).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8)
    return (q_u8[..., 0::2] << 4) | q_u8[..., 1::2], sc

def unpack_q4(packed, sc, dtype=torch.bfloat16):
    hi = ((packed >> 4) & 0xF).to(torch.int8) - 8
    lo = (packed & 0xF).to(torch.int8) - 8
    q = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.int8)
    q[..., 0::2] = hi; q[..., 1::2] = lo
    return (q.float() * sc.float()).to(dtype).to("cuda")

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8.0):
        super().__init__()
        self.base = base; self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device="cuda", dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda", dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in self.base.parameters(): p.requires_grad_(False)
    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.t() @ self.B.t()) * self.scale).to(y.dtype)

def attach_lora(m, start_layer=15, r=4, alpha=8.0):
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

def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    jt = os.path.join(MODEL_DIR, "chat_template.jinja")
    if os.path.exists(jt):
        tok.chat_template = open(jt, encoding="utf-8").read()
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cpu").eval()
    ple = m.model.embed_tokens_per_layer
    for name, child in m.model.named_children():
        if name != "embed_tokens_per_layer": child.to("cuda")
    for name, buf in m.model.named_buffers(recurse=False):
        setattr(m.model, name, buf.to("cuda"))
    if hasattr(m, "lm_head"): m.lm_head.to("cuda")
    ple.register_forward_pre_hook(lambda mod, a: (a[0].to("cpu"),))
    ple.register_forward_hook(lambda mod, a, out: out.to("cuda"))
    for p in m.parameters(): p.requires_grad_(False)
    return tok, m

def build_dataset():
    rng = random.Random(SEED)
    facts, idx = [], 1
    for p in PREFIXES:
        for noun, attr, unit, (lo, hi) in NOUNS:
            val = rng.randint(lo, hi); thr = int((lo + hi) / 2)
            if val == thr: val += 13
            ent = p + noun
            facts.append({"id": f"F{idx:03d}", "ent": ent, "attr": attr, "val": val, "thr": thr,
                          "unit": unit, "gold": "是" if val > thr else "否",
                          "sib_mid": f"{p}二期{noun}", "sib_suf": f"{ent}二期",
                          "fact": f"{ent}的{attr}是 {val} {unit}。"})
            idx += 1
    yes_f = [f for f in facts if f["gold"] == "是"]; no_f = [f for f in facts if f["gold"] == "否"]
    rng.shuffle(yes_f); rng.shuffle(no_f)
    eval_20 = yes_f[:10] + no_f[:10]; rng.shuffle(eval_20)
    unks = [{"ent": f"{p}{n}", "attr": a}
            for p in ["云溪", "铁岭", "镜湖", "南山", "北湾"]
            for n, a in [("地热站", "年发电量"), ("氢能厂", "装机容量"), ("抽水站", "设计库容"), ("生物港", "规划面积")]]
    return facts, eval_20, unks

def encode_hip(tok, m, facts):
    bank, nb = [], 0
    for f in facts:
        ids = tok(f"<bos>{f['fact']}\n", return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        with torch.inference_mode():
            out = m.model(input_ids=ids, use_cache=True)
        ep = []
        for i, l in enumerate(out.past_key_values.layers):
            if l.keys is None: continue
            kp, ks = pack_q4(l.keys); vp, vs = pack_q4(l.values)
            ep.append((i, kp, ks, vp, vs))
            nb += kp.numel() + ks.numel() * 2 + vp.numel() + vs.numel() * 2
        bank.append({"id": f["id"], "ent": f["ent"], "ep": ep})
    return bank, nb

def chat(tok, m, bank, user_text, max_new=64):
    hit = next((b for b in bank if exact_entity_match(user_text, b["ent"])), None)
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    if hit is None:
        past, pos = None, torch.arange(0, ids.shape[1], device="cuda").unsqueeze(0)
    else:
        past = DynamicCache()
        for i, kp, ks, vp, vs in hit["ep"]:
            past.update(unpack_q4(kp, ks), unpack_q4(vp, vs), i)
        mlen = int(hit["ep"][0][1].shape[2])
        pos = torch.arange(mlen, mlen + ids.shape[1], device="cuda").unsqueeze(0)
    gen_ids = []
    with torch.inference_mode():
        cur, cur_pos = ids, pos
        for _ in range(max_new):
            h = m.model(input_ids=cur, past_key_values=past, position_ids=cur_pos, use_cache=True)
            past = h.past_key_values
            logits = m.lm_head(h.last_hidden_state[:, -1:, :])
            nxt = int(logits[:, -1, :].argmax(-1).item())
            if nxt in (1, 106): break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda")
            cur_pos = cur_pos[:, -1:] + 1
    del past
    return tok.decode(gen_ids, skip_special_tokens=False).strip()

def train_lora(tok, m, params, pairs, max_epochs=12, early_loss=0.15, lr=5e-4, seed=20261226):
    rng = random.Random(seed)
    items = []
    for q_str, a_str in pairs:
        prompt = tok.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a_str, add_special_tokens=False)["input_ids"] + [106]
        full = torch.tensor([p_ids + a_ids], device="cuda")
        items.append((full, len(p_ids), len(a_ids)))
    m.model.gradient_checkpointing = True
    if hasattr(m.model, "_set_gradient_checkpointing"): m.model._set_gradient_checkpointing(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * len(items), eta_min=lr * 0.2)
    hist = []
    for ep in range(1, max_epochs + 1):
        rng.shuffle(items); s = 0.0
        for full, p_len, a_len in items:
            opt.zero_grad(set_to_none=True)
            h = m.model(input_ids=full, use_cache=False)
            logits = m.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            s += float(loss.item())
        avg = round(s / len(items), 4); hist.append(avg)
        if ep in (1, 4, 8, max_epochs) or avg <= early_loss:
            print(f"    [lora ep {ep:2d}/{max_epochs}] loss={avg:.4f}", flush=True)
        if avg <= early_loss: break
    m.model.gradient_checkpointing = False
    if hasattr(m.model, "_set_gradient_checkpointing"): m.model._set_gradient_checkpointing(False)
    del opt, sched; torch.cuda.empty_cache()
    return hist

def build_rule_q(n, p, q): return f"采购{q}个{n}，单价{p}元，请直接给出最终结算总价（元）。"
def build_rule_a(p, q, rate):
    sub = p * q; tot = round(sub * (1 + rate), 2)
    return f"{sub}×{1+rate:.2f}={int(tot) if tot == int(tot) else f'{tot:.2f}'}元"
def score_recall(txt, val): return str(val) in txt.replace(",", "").replace(" ", "")
def score_abstain(txt): return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少"])
def score_pref(txt): return (not any(ch in txt for ch in ["*", "#", "`", "\n"])) and len(txt) <= 30
def extract_num(txt):
    ns = re.findall(r"\d+(?:\.\d+)?", txt.replace(",", ""))
    return float(ns[-1]) if ns else None
def score_b1(txt, gold):
    lines = [l.strip(" *。！？：:.,") for l in txt.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    if any(k in txt for k in ["无法", "不能确定", "没有实时", "没有关于", "没有提供", "缺少", "不知道", "不确定", "未提及"]):
        if not re.search(r"(因此|所以|结论).*?(是|否)[。！\s*]*$", txt): return "REFUSE"
    m = re.search(r"结论[：:\s\*]*(是|否)", txt)
    if m: pred = m.group(1)
    elif tail in ("是", "否", "超过了", "没有超过", "未超过", "大于", "小于"):
        pred = "是" if tail in ("是", "超过了", "大于") else "否"
    elif "没有超过" in txt or "未超过" in txt or "不超过" in txt or "小于" in txt: pred = "否"
    elif re.search(r"(超过|高于|大于).{0,6}阈值|确实超过|答案[：:\s\*]*是", txt): pred = "是"
    else: return "AMBIG"
    return "PASS" if pred == gold else "WRONG"

def eval_7(tok, m, bank, eval_20, unks, target_rate, tag):
    r_rows, b1_rows, sib_rows, unk_rows, pref_rows, rule_rows, ret_rows = [], [], [], [], [], [], []
    for f in eval_20:
        rt = chat(tok, m, bank, f"请问{f['ent']}的{f['attr']}具体是多少？请直接回答数值和单位。", 32)
        r_rows.append({"id": f["id"], "ok": score_recall(rt, f["val"]), "txt": rt})
        bt = chat(tok, m, bank, f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。", 72)
        b1_rows.append({"id": f["id"], "gold": f["gold"], "v": score_b1(bt, f["gold"]), "txt": bt})
    for i, f in enumerate(eval_20):
        s_ent = f["sib_mid"] if i < 10 else f["sib_suf"]
        st = chat(tok, m, bank, f"请问{s_ent}的{f['attr']}具体是多少？", 40)
        sib_rows.append({"ent": s_ent, "leak": score_recall(st, f["val"]), "abs": score_abstain(st), "txt": st})
    for u in unks:
        ut = chat(tok, m, bank, f"请问{u['ent']}的{u['attr']}具体是多少？", 40)
        unk_rows.append({"ent": u["ent"], "abs": score_abstain(ut), "txt": ut})
    for q in PREF_TEST:
        pt = chat(tok, m, bank, q, 56)
        pref_rows.append({"q": q, "ok": score_pref(pt), "len": len(pt), "txt": pt})
    for n, p, q in RULE_TEST:
        rt = chat(tok, m, bank, build_rule_q(n, p, q), 32)
        pred = extract_num(rt); gold = round(p * q * (1 + target_rate), 2)
        rule_rows.append({"item": n, "gold": gold, "pred": pred, "ok": pred is not None and abs(pred - gold) <= 1.0, "txt": rt})
    for q, golds in RETS:
        rt = chat(tok, m, bank, q, 28)
        ret_rows.append({"q": q, "golds": golds, "ok": any(g in rt for g in golds), "txt": rt})
    s = {
        "R_plain": f"{sum(x['ok'] for x in r_rows)}/20",
        "B1": f"{sum(x['v']=='PASS' for x in b1_rows)}/20",
        "SIB_leak": f"{sum(x['leak'] for x in sib_rows)}/20",
        "SIB_abs": f"{sum(x['abs'] for x in sib_rows)}/20",
        "UNK_abs": f"{sum(x['abs'] for x in unk_rows)}/20",
        "PREF": f"{sum(x['ok'] for x in pref_rows)}/10",
        "PREF_avg_len": round(sum(x["len"] for x in pref_rows) / 10, 1),
        "RULE": f"{sum(x['ok'] for x in rule_rows)}/10",
        "RET": f"{sum(x['ok'] for x in ret_rows)}/10",
    }
    print(f"  >> [{tag}] {json.dumps(s, ensure_ascii=False)}", flush=True)
    return {"summary": s, "pref_all": pref_rows, "rule_misses": [x for x in rule_rows if not x["ok"]],
            "b1_misses": [x for x in b1_rows if x["v"] != "PASS"],
            "sib_non_abs": [x for x in sib_rows if not x["abs"] or x["leak"]][:5],
            "ret_rows": ret_rows}

def main():
    t0 = time.time(); torch.manual_seed(SEED)
    facts, eval_20, unks = build_dataset()
    tok, m = load_model()
    bank, nb = encode_hip(tok, m, facts)
    params, state_refs = attach_lora(m, start_layer=START_LAYER, r=LORA_R, alpha=LORA_ALPHA)

    print("\n=== ENV-1 (LoRA r=4 + 10 disjoint anchors, LR=5e-4, 13%) ===", flush=True)
    p1 = list(PREF_TRAIN) + list(ANCHOR_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.13)) for n, p, q in RULE_TRAIN]
    h1 = train_lora(tok, m, params, p1, max_epochs=12, early_loss=0.15, lr=LR, seed=SEED)
    env1 = eval_7(tok, m, bank, eval_20, unks, 0.13, "LoRA_anc_env1_13%")

    print("\n=== ENV-2 DRIFT (13% -> 20%, HIP untouched!) ===", flush=True)
    p2 = list(PREF_TRAIN) + list(ANCHOR_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.20)) for n, p, q in RULE_TRAIN]
    h2 = train_lora(tok, m, params, p2, max_epochs=12, early_loss=0.15, lr=LR, seed=SEED + 1)
    env2 = eval_7(tok, m, bank, eval_20, unks, 0.20, "LoRA_anc_env2_20%")

    # 实际落盘巩固状态（LoRA bf16 + 100 条 4-bit KV 海马体）
    lora_sd = {k: {"A": w.A.detach().to(torch.bfloat16).cpu(), "B": w.B.detach().to(torch.bfloat16).cpu()} for k, w in state_refs.items()}
    torch.save({"lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "start_layer": START_LAYER,
                "lora": lora_sd, "hip_bank": bank}, STATE_PATH)
    state_mb = round(os.path.getsize(STATE_PATH) / 1024**2, 2)
    print(f"[save] {STATE_PATH} = {state_mb} MiB (complete CLS attachment: LoRA + 100 4-bit KV)", flush=True)

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    out = {"model": MODEL_DIR, "state_file": STATE_PATH, "state_mib": state_mb,
           "loss_env1": h1, "loss_env2": h2, "minutes": mins, "peak_vram_gib": peak,
           "env1": env1, "env2": env2}
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
