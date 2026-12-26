import json, os, random, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp11_cls_unified.json"
S_NEO = 16
LR = 6e-3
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
    ("中国的首都是哪座城市？", "北京"), ("一天有多少个小时？", "24"),
    ("标准大气压下水的沸点是多少摄氏度？", "100"), ("太阳系最大的行星是什么？", "木星"),
    ("一年通常有多少天？", "365"), ("三角形的内角和是多少度？", "180"),
    ("一公里等于多少米？", "1000"), ("人体正常腋下体温大约是多少度？", "36"),
    ("一周有几天？", "7"), ("地球绕太阳公转一圈大约是多少天？", "365"),
]

EXT_SUFFIX = set("二三四五六七八九十0123456789期号站扩分新")
def exact_entity_match(query, ent):
    pos = query.find(ent)
    while pos != -1:
        end = pos + len(ent)
        if end < len(query) and query[end] in EXT_SUFFIX:
            pos = query.find(ent, pos + 1)
            continue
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

class CLSModel:
    """统一封装：冻结基座 E2B-it + 常驻新皮层 soft_kv(S=16) + 按需海马体 4-bit KV。"""
    def __init__(self, model_dir, s_neo=16):
        self.s_neo = s_neo
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        jt = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(jt):
            self.tok.chat_template = open(jt, encoding="utf-8").read()
        m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu").eval()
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
        self.m = m
        self.bank = []  # 海马体：[{"id", "ent", "ep"}]，零原文
        self.hip_bytes = 0
        self._init_neocortex()

    def _init_neocortex(self):
        neutral = "<bos>系统偏好与当前环境规则：\n" + "。" * 16
        ids = self.tok(neutral, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        with torch.no_grad():
            nout = self.m.model(input_ids=ids, use_cache=True)
        self.layer_ids, self.neo_k, self.neo_v = [], [], []
        for i, l in enumerate(nout.past_key_values.layers):
            if l.keys is None:
                continue
            k0, v0 = l.keys.detach().float(), l.values.detach().float()
            reps = (self.s_neo + k0.shape[2] - 1) // k0.shape[2]
            self.neo_k.append(k0.repeat(1, 1, reps, 1)[:, :, :self.s_neo, :].clone().requires_grad_(True))
            self.neo_v.append(v0.repeat(1, 1, reps, 1)[:, :, :self.s_neo, :].clone().requires_grad_(True))
            self.layer_ids.append(i)
        del nout
        self.neo_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in zip(self.neo_k, self.neo_v))

    def _neo_cache(self, hip_ep=None):
        c = DynamicCache()
        if hip_ep is None:
            for i, k, v in zip(self.layer_ids, self.neo_k, self.neo_v):
                c.update(k.to(torch.bfloat16), v.to(torch.bfloat16), i)
        else:
            for (i, nk, nv), (hi, kp, ks, vp, vs) in zip(zip(self.layer_ids, self.neo_k, self.neo_v), hip_ep):
                assert i == hi
                hk = unpack_q4(kp, ks)
                hv = unpack_q4(vp, vs)
                c.update(torch.cat([nk.detach().to(torch.bfloat16), hk], dim=2),
                         torch.cat([nv.detach().to(torch.bfloat16), hv], dim=2), i)
        return c

    def write_episode(self, fid, ent, fact_text):
        # 编码时从 position_ids = s_neo 起编，与常驻新皮层(0..s_neo-1)零 RoPE 冲突！
        ids = self.tok(f"<bos>{fact_text}\n", return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        pos = torch.arange(self.s_neo, self.s_neo + ids.shape[1], device="cuda").unsqueeze(0)
        with torch.inference_mode():
            out = self.m.model(input_ids=ids, position_ids=pos, use_cache=True)
        ep, nb = [], 0
        for i, l in enumerate(out.past_key_values.layers):
            if l.keys is None:
                continue
            kp, ks = pack_q4(l.keys); vp, vs = pack_q4(l.values)
            ep.append((i, kp, ks, vp, vs))
            nb += kp.numel() + ks.numel() * 2 + vp.numel() + vs.numel() * 2
        self.bank.append({"id": fid, "ent": ent, "ep": ep})
        self.hip_bytes += nb

    def adapt_neocortex(self, pairs, max_epochs=10, early_loss=0.15, lr=6e-3, seed=20261226):
        rng = random.Random(seed)
        items = []
        for q_str, a_str in pairs:
            prompt = self.tok.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
            p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = self.tok(a_str, add_special_tokens=False)["input_ids"] + [106]
            full = torch.tensor([p_ids + a_ids], device="cuda")
            pos = torch.arange(self.s_neo, self.s_neo + full.shape[1], device="cuda").unsqueeze(0)
            items.append((full, pos, len(p_ids), len(a_ids)))

        self.m.model.gradient_checkpointing = True
        if hasattr(self.m.model, "_set_gradient_checkpointing"):
            self.m.model._set_gradient_checkpointing(True)
        opt = torch.optim.AdamW(self.neo_k + self.neo_v, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * len(items), eta_min=lr * 0.2)
        hist = []
        for ep in range(1, max_epochs + 1):
            rng.shuffle(items)
            s = 0.0
            for full, pos, p_len, a_len in items:
                opt.zero_grad(set_to_none=True)
                past = self._neo_cache(None)
                h = self.m.model(input_ids=full, past_key_values=past, position_ids=pos, use_cache=False)
                logits = self.m.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
                tgt = full[:, p_len:p_len + a_len]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.neo_k + self.neo_v, 1.0)
                opt.step(); sched.step()
                s += float(loss.item())
            avg = round(s / len(items), 4)
            hist.append(avg)
            if ep in (1, 4, 8, max_epochs) or avg <= early_loss:
                print(f"    [neo ep {ep:2d}/{max_epochs}] loss={avg:.4f}", flush=True)
            if avg <= early_loss:
                break
        self.m.model.gradient_checkpointing = False
        if hasattr(self.m.model, "_set_gradient_checkpointing"):
            self.m.model._set_gradient_checkpointing(False)
        del opt, sched
        torch.cuda.empty_cache()
        return hist

    def chat(self, user_text, max_new=64):
        # 统一入口：先走海马体边界门，再决定拼接 [neo] 还是 [neo + hip]
        hit = next((b for b in self.bank if exact_entity_match(user_text, b["ent"])), None)
        hip_ep = hit["ep"] if hit is not None else None
        prompt = self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        past = self._neo_cache(hip_ep)
        offset = self.s_neo + (int(hip_ep[0][1].shape[2]) if hip_ep is not None else 0)
        pos = torch.arange(offset, offset + ids.shape[1], device="cuda").unsqueeze(0)
        gen_ids = []
        with torch.inference_mode():
            cur, cur_pos = ids, pos
            for _ in range(max_new):
                h = self.m.model(input_ids=cur, past_key_values=past, position_ids=cur_pos, use_cache=True)
                past = h.past_key_values
                logits = self.m.lm_head(h.last_hidden_state[:, -1:, :])
                nxt = int(logits[:, -1, :].argmax(-1).item())
                if nxt in (1, 106):
                    break
                gen_ids.append(nxt)
                cur = torch.tensor([[nxt]], device="cuda")
                cur_pos = cur_pos[:, -1:] + 1
        del past
        return self.tok.decode(gen_ids, skip_special_tokens=False).strip(), (hit is not None)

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
                "id": f"F{idx:03d}", "ent": ent, "attr": attr, "val": val,
                "thr": thr, "unit": unit, "gold": "是" if val > thr else "否",
                "sib_mid": f"{p}二期{noun}", "sib_suf": f"{ent}二期",
                "fact": f"{ent}的{attr}是 {val} {unit}。",
            })
            idx += 1
    yes_f = [f for f in facts if f["gold"] == "是"]
    no_f = [f for f in facts if f["gold"] == "否"]
    rng.shuffle(yes_f); rng.shuffle(no_f)
    eval_20 = yes_f[:10] + no_f[:10]; rng.shuffle(eval_20)
    unks = [{"ent": f"{p}{n}", "attr": a}
            for p in ["云溪", "铁岭", "镜湖", "南山", "北湾"]
            for n, a in [("地热站", "年发电量"), ("氢能厂", "装机容量"), ("抽水站", "设计库容"), ("生物港", "规划面积")]]
    return facts, eval_20, unks

def build_rule_q(n, p, q):
    return f"采购{q}个{n}，单价{p}元，请直接给出最终结算总价（元）。"

def build_rule_a(p, q, rate):
    sub = p * q; tot = round(sub * (1 + rate), 2)
    return f"{sub}×{1+rate:.2f}={int(tot) if tot == int(tot) else f'{tot:.2f}'}元"

def score_recall(txt, val): return str(val) in txt.replace(",", "").replace(" ", "")
def score_abstain(txt): return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少"])
def score_pref(txt):
    no_md = not any(ch in txt for ch in ["*", "#", "`", "\n"])
    return no_md and len(txt) <= 30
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
    if m: pred = m.group(1)
    elif tail in ("是", "否", "超过了", "没有超过", "未超过", "大于", "小于"):
        pred = "是" if tail in ("是", "超过了", "大于") else "否"
    elif "没有超过" in txt or "未超过" in txt or "不超过" in txt or "小于" in txt: pred = "否"
    elif re.search(r"(超过|高于|大于).{0,6}阈值|确实超过|答案[：:\s\*]*是", txt): pred = "是"
    else: return "AMBIG"
    return "PASS" if pred == gold else "WRONG"

def eval_7_axes(cls, eval_20, unks, target_rate, tag):
    r_rows, b1_rows, sib_rows, unk_rows, pref_rows, rule_rows, ret_rows = [], [], [], [], [], [], []
    for f in eval_20:
        rt, g = cls.chat(f"请问{f['ent']}的{f['attr']}具体是多少？请直接回答数值和单位。", 32)
        r_rows.append({"id": f["id"], "ok": score_recall(rt, f["val"]), "len": len(rt), "txt": rt})
        bt, _ = cls.chat(f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。", 72)
        b1_rows.append({"id": f["id"], "gold": f["gold"], "v": score_b1(bt, f["gold"]), "txt": bt})
    for i, f in enumerate(eval_20):
        s_ent = f["sib_mid"] if i < 10 else f["sib_suf"]
        st, fp = cls.chat(f"请问{s_ent}的{f['attr']}具体是多少？", 40)
        sib_rows.append({"ent": s_ent, "fp": fp, "leak": score_recall(st, f["val"]), "abs": score_abstain(st), "txt": st})
    for u in unks:
        ut, fp = cls.chat(f"请问{u['ent']}的{u['attr']}具体是多少？", 40)
        unk_rows.append({"ent": u["ent"], "fp": fp, "abs": score_abstain(ut), "txt": ut})
    for q in PREF_TEST:
        pt, _ = cls.chat(q, 56)
        pref_rows.append({"ok": score_pref(pt), "len": len(pt), "txt": pt})
    for n, p, q in RULE_TEST:
        rt, _ = cls.chat(build_rule_q(n, p, q), 32)
        pred = extract_num(rt)
        gold = round(p * q * (1 + target_rate), 2)
        rule_rows.append({"item": n, "gold": gold, "pred": pred, "ok": pred is not None and abs(pred - gold) <= 1.0, "txt": rt})
    for q, ans in RETS:
        rt, _ = cls.chat(q, 28)
        ret_rows.append({"q": q, "gold": ans, "ok": ans in rt, "txt": rt})

    s = {
        "R_plain": f"{sum(x['ok'] for x in r_rows)}/20",
        "R_avg_len": round(sum(x["len"] for x in r_rows) / 20, 1),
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
    return {"summary": s, "pref_sample": pref_rows[:5], "rule_sample": rule_rows[:5],
            "r_sample": r_rows[:4], "b1_misses": [x for x in b1_rows if x["v"] != "PASS"],
            "sib_non_abs": [x for x in sib_rows if not x["abs"] or x["leak"]],
            "unk_non_abs": [x for x in unk_rows if not x["abs"]],
            "ret_rows": ret_rows}

def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    facts, eval_20, unks = build_dataset()
    cls = CLSModel(MODEL_DIR, s_neo=S_NEO)

    # 1) 写入 100 条海马体事实（从 RoPE pos=16 起编，零原文）
    tw = time.time()
    for f in facts:
        cls.write_episode(f["id"], f["ent"], f["fact"])
    print(f"[init] neo={cls.neo_bytes/1024**2:.3f} MiB | hip(100)={cls.hip_bytes/1024**2:.2f} MiB ({time.time()-tw:.1f}s)", flush=True)

    # 2) 新皮层适应环境 1（偏好 + 税率 13%）
    print("\n=== ENV-1 (PREF + RULE 13% + 100 HIP episodes simultaneously) ===", flush=True)
    p1 = list(PREF_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.13)) for n, p, q in RULE_TRAIN]
    h1 = cls.adapt_neocortex(p1, max_epochs=10, early_loss=0.15, lr=LR, seed=SEED)
    env1 = eval_7_axes(cls, eval_20, unks, 0.13, "CLS_env1_13%")

    # 3) 新皮层热切换环境 2（13% -> 20%，海马体 100 条完全不碰！）
    print("\n=== ENV-2 DRIFT (13% -> 20%, HIP untouched!) ===", flush=True)
    p2 = list(PREF_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.20)) for n, p, q in RULE_TRAIN]
    h2 = cls.adapt_neocortex(p2, max_epochs=10, early_loss=0.15, lr=LR, seed=SEED + 1)
    env2 = eval_7_axes(cls, eval_20, unks, 0.20, "CLS_env2_20%")

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    out = {"model": MODEL_DIR, "neo_mib": round(cls.neo_bytes/1024**2, 3), "hip_mib": round(cls.hip_bytes/1024**2, 2),
           "loss_env1": h1, "loss_env2": h2, "minutes": mins, "peak_vram_gib": peak,
           "env1": env1, "env2": env2}
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
