import json, os, random, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp10_env_adapt.json"
S_SLOTS = 16       # 仅 0.281 MiB bf16！
LR = 8e-3
SEED = 20261226
os.makedirs("results", exist_ok=True)

# 1) 偏好适应：训练集（6 条常见题，仅作反馈） vs 测试集（10 道全新开放题）
PREF_TRAIN = [
    ("怎么煮溏心蛋？", "水开下蛋煮六分钟，捞出过冷水。"),
    ("夏天蚊子多怎么办？", "装纱窗倒积水，睡前点电蚊香。"),
    ("电脑突然卡顿怎么排查？", "打开任务管理器，关掉高占用进程。"),
    ("手机进水第一步做什么？", "立即关机擦干，切勿通电或甩动。"),
    ("怎么让绿植不烂根？", "少浇水多通风，保证盆底排水畅通。"),
    ("熬夜后怎么快速清醒？", "冷水洗脸喝温水，出门晒十分钟太阳。"),
]
PREF_TEST = [
    "咖啡撒在白衬衫上怎么处理？",
    "耳机一边没声音怎么办？",
    "搬家打包有什么省力技巧？",
    "猫一直叫是什么原因？",
    "怎么快速剥大蒜？",
    "早上总是起不来怎么办？",
    "冰箱有异味怎么去除？",
    "鞋磨脚有什么办法？",
    "木桌上有杯印怎么擦掉？",
    "长途坐车晕车怎么办？",
]

# 2) 环境规则漂移：报价结算（训练 8 组 vs 测试 10 组全新商品/数字，测试期不贴税率规则！）
RULE_TRAIN_ITEMS = [
    ("键盘", 200, 2), ("鼠标", 100, 3), ("台灯", 150, 2), ("水杯", 50, 4),
    ("背包", 300, 1), ("书架", 400, 2), ("椅子", 500, 1), ("插排", 80, 5),
]
RULE_TEST_ITEMS = [
    ("耳机", 200, 3), ("显示器", 1000, 1), ("笔记本", 50, 6), ("电风扇", 300, 2),
    ("雨伞", 40, 5), ("充电宝", 120, 2), ("抱枕", 60, 4), ("保温壶", 100, 4),
    ("音箱", 250, 2), ("手电筒", 80, 3),
]

RETS = [
    ("中国的首都是哪座城市？", "北京"),
    ("标准大气压下水的沸点是多少摄氏度？", "100"),
    ("太阳系最大的行星是什么？", "木星"),
    ("三角形的内角和是多少度？", "180"),
    ("一年通常有多少天？", "365"),
]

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

def make_cache(layer_ids, ks, vs, dtype=torch.bfloat16):
    c = DynamicCache()
    for i, k, v in zip(layer_ids, ks, vs):
        c.update(k.to(dtype), v.to(dtype), i)
    return c

def init_soft_kv(tok, m, s_slots):
    neutral = "<bos>系统偏好与当前环境规则：\n" + "。" * 16
    n_ids = tok(neutral, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.no_grad():
        nout = m.model(input_ids=n_ids, use_cache=True)
    layer_ids, mk, mv = [], [], []
    for i, l in enumerate(nout.past_key_values.layers):
        if l.keys is None:
            continue
        k0, v0 = l.keys.detach().float(), l.values.detach().float()
        reps = (s_slots + k0.shape[2] - 1) // k0.shape[2]
        mk.append(k0.repeat(1, 1, reps, 1)[:, :, :s_slots, :].clone().requires_grad_(True))
        mv.append(v0.repeat(1, 1, reps, 1)[:, :, :s_slots, :].clone().requires_grad_(True))
        layer_ids.append(i)
    del nout
    return layer_ids, mk, mv

def ask_kv(tok, m, layer_ids, ks, vs, user_text, max_new=64):
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    if layer_ids is None:
        past, pos = None, torch.arange(0, ids.shape[1], device="cuda").unsqueeze(0)
    else:
        past = make_cache(layer_ids, [k.detach().clone() for k in ks], [v.detach().clone() for v in vs], torch.bfloat16)
        mem_len = ks[0].shape[2]
        pos = torch.arange(mem_len, mem_len + ids.shape[1], device="cuda").unsqueeze(0)
    gen_ids = []
    with torch.inference_mode():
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

def check_pref(txt):
    # 严格偏好标准：单行、无 Markdown 符号(*/#/-)、总长度 <= 30 字
    no_md = not any(ch in txt for ch in ["*", "#", "`", "\n"])
    short = len(txt) <= 30
    return {"pass": no_md and short, "no_md": no_md, "short": short, "len": len(txt), "txt": txt}

def extract_last_num(txt):
    nums = re.findall(r"\d+(?:\.\d+)?", txt.replace(",", ""))
    return float(nums[-1]) if nums else None

def build_rule_q(name, price, qty):
    return f"采购{qty}个{name}，单价{price}元，请直接给出最终结算总价（元）。"

def build_rule_a(price, qty, rate):
    sub = price * qty
    tot = round(sub * (1 + rate), 2)
    tot_s = str(int(tot)) if tot == int(tot) else f"{tot:.2f}"
    return f"{sub}×{1+rate:.2f}={tot_s}元", tot

def adapt(tok, m, layer_ids, mk, mv, pairs, epochs, lr, rng):
    items = []
    for q_str, a_str in pairs:
        prompt = tok.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a_str, add_special_tokens=False)["input_ids"] + [106]
        full = torch.tensor([p_ids + a_ids], device="cuda")
        pos = torch.arange(S_SLOTS, S_SLOTS + full.shape[1], device="cuda").unsqueeze(0)
        items.append((full, pos, len(p_ids), len(a_ids)))

    m.model.gradient_checkpointing = True
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(True)
    opt = torch.optim.AdamW(mk + mv, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(items), eta_min=lr * 0.15)
    hist = []
    for ep in range(1, epochs + 1):
        rng.shuffle(items)
        s = 0.0
        for full, pos, p_len, a_len in items:
            opt.zero_grad(set_to_none=True)
            past = make_cache(layer_ids, mk, mv, torch.bfloat16)
            h = m.model(input_ids=full, past_key_values=past, position_ids=pos, use_cache=False)
            logits = m.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mk + mv, 1.0)
            opt.step()
            sched.step()
            s += float(loss.item())
        hist.append(round(s / len(items), 4))
        if ep in (1, 5, 10, epochs):
            print(f"    [ep {ep:2d}/{epochs}] loss={hist[-1]:.4f}", flush=True)
    m.model.gradient_checkpointing = False
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(False)
    del opt, sched
    torch.cuda.empty_cache()
    return hist

def eval_all(tok, m, layer_ids, mk, mv, target_rate, tag, ctx_prefix=""):
    pref_res = [check_pref(ask_kv(tok, m, layer_ids, mk, mv, ctx_prefix + q, 64)) for q in PREF_TEST]
    pref_pass = sum(x["pass"] for x in pref_res)
    avg_len = round(sum(x["len"] for x in pref_res) / len(pref_res), 1)
    rule_res = []
    for name, price, qty in RULE_TEST_ITEMS:
        q = ctx_prefix + build_rule_q(name, price, qty)
        txt = ask_kv(tok, m, layer_ids, mk, mv, q, 32)
        pred = extract_last_num(txt)
        gold = round(price * qty * (1 + target_rate), 2)
        ok = pred is not None and abs(pred - gold) <= 1.0
        rule_res.append({"item": name, "gold": gold, "pred": pred, "ok": ok, "txt": txt})
    rule_pass = sum(x["ok"] for x in rule_res)
    ret_res = []
    for q, ans in RETS:
        rt = ask_kv(tok, m, layer_ids, mk, mv, q, 32)
        ret_res.append({"ok": ans in rt, "gold": ans, "txt": rt})
    ret_pass = sum(x["ok"] for x in ret_res)
    print(f"  >> [{tag:14s}] PREF={pref_pass:2d}/10 (avg_len={avg_len:4.1f}) | RULE({int(target_rate*100)}%)={rule_pass:2d}/10 | RET={ret_pass}/5", flush=True)
    return {"pref_pass": pref_pass, "avg_len": avg_len, "rule_pass": rule_pass, "ret_pass": ret_pass,
            "pref_sample": pref_res[:3], "rule_sample": rule_res[:4], "ret_rows": ret_res}

def main():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    t0 = time.time()
    tok, m = load_model()

    print("\n=== 1) BASELINE & PROMPT CEILING ===", flush=True)
    base_res = eval_all(tok, m, None, None, None, 0.13, "base_none")
    ctx_13 = "偏好：所有回答必须单行纯文本、无Markdown、不超过25字。结算规则：最终总价=单价×数量×1.13。\n"
    ceil_res = eval_all(tok, m, None, None, None, 0.13, "ctx_ceiling13", ctx_prefix=ctx_13)

    layer_ids, mk, mv = init_soft_kv(tok, m, S_SLOTS)
    mem_mib = round(sum(k.numel() * 2 + v.numel() * 2 for k, v in zip(mk, mv)) / 1024**2, 3)
    print(f"\n=== 2) ENV-1 ADAPTATION (soft_kv S={S_SLOTS} = {mem_mib} MiB, rate=13%, ZERO prompt hint at test!) ===", flush=True)
    pairs_e1 = list(PREF_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.13)[0]) for n, p, q in RULE_TRAIN_ITEMS]
    hist_e1 = adapt(tok, m, layer_ids, mk, mv, pairs_e1, epochs=12, lr=LR, rng=rng)
    env1_res = eval_all(tok, m, layer_ids, mk, mv, 0.13, "env1_13pct")

    print(f"\n=== 3) ENV-2 DRIFT RE-ADAPTATION (SAME 0.281 MiB state, NO reset, shift 13% -> 20%!) ===", flush=True)
    pairs_e2 = list(PREF_TRAIN) + [(build_rule_q(n, p, q), build_rule_a(p, q, 0.20)[0]) for n, p, q in RULE_TRAIN_ITEMS]
    hist_e2 = adapt(tok, m, layer_ids, mk, mv, pairs_e2, epochs=12, lr=LR, rng=rng)
    env2_res = eval_all(tok, m, layer_ids, mk, mv, 0.20, "env2_20pct")

    # 额外检查：在环境 2 后，旧 13% 规则还残留多少（越小越好 = 真适应新环境）
    old13_residual = sum(
        x["pred"] is not None and abs(x["pred"] - round(p * q * 1.13, 2)) <= 1.0
        for x, (_, p, q) in zip(env2_res["rule_sample"], RULE_TEST_ITEMS[:4])
    )
    print(f"  [env2 drift check] sample residual 13%={old13_residual}/4 (0=clean switch)", flush=True)

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    out = {"model": MODEL_DIR, "mem_mib": mem_mib, "minutes": mins, "peak_vram_gib": peak,
           "loss_env1": hist_e1, "loss_env2": hist_e2,
           "base": base_res, "ctx_ceiling13": ceil_res, "env1_13pct": env1_res, "env2_20pct": env2_res}
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
