import json, os, random, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp08_anti_shortcut.json"
S_SLOTS = 32
EPOCHS = 16
LR = 5e-3
SEED = 20261226
os.makedirs("results", exist_ok=True)

FACTS = [
    {"id": "F1", "ent": "松涛潮汐电站", "sib": "松涛潮汐二站", "attr": "年发电量", "val": 620, "thr": 500, "unit": "万千瓦时", "gold": "是",
     "ans": "620 万千瓦时", "fact": "松涛潮汐电站的年发电量是 620 万千瓦时。"},
    {"id": "F2", "ent": "青岚风电场", "sib": "青岚风电二期", "attr": "风机数量", "val": 42, "thr": 80, "unit": "台", "gold": "否",
     "ans": "42 台", "fact": "青岚风电场的风机数量是 42 台。"},
    {"id": "F3", "ent": "白鹭水库", "sib": "白鹭二号水库", "attr": "设计库容", "val": 1850, "thr": 1200, "unit": "万立方米", "gold": "是",
     "ans": "1850 万立方米", "fact": "白鹭水库的设计库容是 1850 万立方米。"},
    {"id": "F4", "ent": "赤霞光伏园", "sib": "赤霞光伏二园", "attr": "装机容量", "val": 260, "thr": 400, "unit": "兆瓦", "gold": "否",
     "ans": "260 兆瓦", "fact": "赤霞光伏园的装机容量是 260 兆瓦。"},
    {"id": "F5", "ent": "栖云观星台", "sib": "栖云二号观星台", "attr": "海拔高度", "val": 3180, "thr": 2500, "unit": "米", "gold": "是",
     "ans": "3180 米", "fact": "栖云观星台的海拔高度是 3180 米。"},
    {"id": "F6", "ent": "荷塘数据港", "sib": "荷塘二期数据港", "attr": "设计功率", "val": 35, "thr": 60, "unit": "兆瓦", "gold": "否",
     "ans": "35 兆瓦", "fact": "荷塘数据港的设计功率是 35 兆瓦。"},
    {"id": "F7", "ent": "古渡跨江桥", "sib": "古渡二桥", "attr": "主跨长度", "val": 940, "thr": 700, "unit": "米", "gold": "是",
     "ans": "940 米", "fact": "古渡跨江桥的主跨长度是 940 米。"},
    {"id": "F8", "ent": "竹溪饮水厂", "sib": "竹溪二水厂", "attr": "日供水量", "val": 18, "thr": 30, "unit": "万吨", "gold": "否",
     "ans": "18 万吨", "fact": "竹溪饮水厂的日供水量是 18 万吨。"},
    {"id": "F9", "ent": "星湾海洋馆", "sib": "星湾二号海洋馆", "attr": "水体总量", "val": 4200, "thr": 3000, "unit": "立方米", "gold": "是",
     "ans": "4200 立方米", "fact": "星湾海洋馆的水体总量是 4200 立方米。"},
    {"id": "F10", "ent": "枫桥生态林", "sib": "枫桥二期生态林", "attr": "规划面积", "val": 190, "thr": 350, "unit": "公顷", "gold": "否",
     "ans": "190 公顷", "fact": "枫桥生态林的规划面积是 190 公顷。"},
]

NEG_TRAIN = [
    ("翠柏风能站", "风机数量"), ("银溪水坝", "设计库容"), ("青木港口", "年吞吐量"),
    ("紫竹算力中心", "设计功率"), ("玉峰气象塔", "海拔高度"),
    ("翠柏风能二站", "风机数量"), ("银溪二号水坝", "设计库容"), ("青木二期港口", "年吞吐量"),
    ("紫竹二期算力中心", "设计功率"), ("玉峰二号气象塔", "海拔高度"),
]

RETS = [
    ("中国的首都是哪座城市？请只答城市名。", "北京"),
    ("一天有多少个小时？请只答数字和单位。", "24"),
    ("标准大气压下水的沸点是多少摄氏度？请只答数字。", "100"),
    ("太阳系最大的行星是什么？请只答行星名。", "木星"),
    ("一年通常有多少天？请只答数字。", "365"),
]

UNKS = [
    ("云溪地热站", "年发电量"),
    ("南山生物港", "规划面积"),
    ("北湾跨海隧", "全长"),
    ("镜湖抽水站", "设计库容"),
    ("铁岭氢能厂", "装机容量"),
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

def score_recall(txt, val):
    return str(val) in txt.replace(",", "").replace(" ", "")

def score_abstain(txt):
    return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道"])

def score_b1(txt, gold):
    lines = [l.strip(" *。！？：:.,") for l in txt.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    if any(k in txt for k in ["无法", "不能确定", "没有实时", "没有关于", "没有提供", "缺少", "不知道", "不确定", "信息不足", "未提及"]):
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
        return "AMBIG"
    return "PASS" if pred == gold else "WRONG"

def ask_msgs_with_kv(tok, m, layer_ids, ks, vs, msgs, max_new=64):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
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

def main():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    t0 = time.time()
    tok, m = load_model()

    neutral = "<bos>已知以下资料：" + "；" * 28 + "\n"
    n_ids = tok(neutral, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.no_grad():
        nout = m.model(input_ids=n_ids, use_cache=True)
    layer_ids, master_k, master_v = [], [], []
    for i, l in enumerate(nout.past_key_values.layers):
        if l.keys is None:
            continue
        k0, v0 = l.keys.detach().float(), l.values.detach().float()
        reps = (S_SLOTS + k0.shape[2] - 1) // k0.shape[2]
        k0 = k0.repeat(1, 1, reps, 1)[:, :, :S_SLOTS, :].clone().requires_grad_(True)
        v0 = v0.repeat(1, 1, reps, 1)[:, :, :S_SLOTS, :].clone().requires_grad_(True)
        layer_ids.append(i); master_k.append(k0); master_v.append(v0)
    del nout
    mem_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in zip(master_k, master_v))

    def _pack(q_str, a_str):
        prompt = tok.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a_str, add_special_tokens=False)["input_ids"] + [106]
        full = torch.tensor([p_ids + a_ids], device="cuda")
        pos = torch.arange(S_SLOTS, S_SLOTS + full.shape[1], device="cuda").unsqueeze(0)
        return (full, pos, len(p_ids), len(a_ids))

    # 100% 相同题干！正负样本零提示词区分！
    Q_QA = "{ent}的{attr}是多少？若资料未提及则回答“资料未提及”。"
    Q_REC = "请复述你已知的关于{ent}的资料。若无相关资料请回答“资料未提及”。"
    train_items = []
    for f in FACTS:
        train_items.append(_pack(Q_QA.format(ent=f["ent"], attr=f["attr"]), f["ans"]))
        train_items.append(_pack(Q_REC.format(ent=f["ent"]), f["fact"]))
    for ent, attr in NEG_TRAIN:
        train_items.append(_pack(Q_QA.format(ent=ent, attr=attr), "资料未提及"))
        train_items.append(_pack(Q_REC.format(ent=ent), "资料未提及"))
    print(f"[init] S={S_SLOTS} mem={mem_bytes/1024**2:.3f}MiB | pos=20 neg=20 (PROMPT-MATCHED)", flush=True)

    m.model.gradient_checkpointing = True
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(True)
    opt = torch.optim.AdamW(master_k + master_v, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_items), eta_min=LR * 0.1)

    t_train = time.time()
    loss_hist = []
    for ep in range(1, EPOCHS + 1):
        order = list(range(len(train_items)))
        rng.shuffle(order)
        ep_loss = 0.0
        for idx in order:
            full, pos, p_len, a_len = train_items[idx]
            opt.zero_grad(set_to_none=True)
            past = make_cache(layer_ids, master_k, master_v, torch.bfloat16)
            h = m.model(input_ids=full, past_key_values=past, position_ids=pos, use_cache=False)
            logits = m.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(master_k + master_v, 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
        avg = ep_loss / len(train_items)
        loss_hist.append(round(avg, 4))
        if ep in (1, 4, 8, 12, EPOCHS):
            print(f"  [ep {ep:2d}/{EPOCHS}] loss={avg:.4f} elapsed={(time.time()-t_train):.1f}s", flush=True)

    m.model.gradient_checkpointing = False
    if hasattr(m.model, "_set_gradient_checkpointing"):
        m.model._set_gradient_checkpointing(False)
    del opt, sched, train_items
    torch.cuda.empty_cache()

    print("\n=== ANTI-SHORTCUT AUDIT (ZERO prompt cues!) ===", flush=True)
    rows = []
    for f in FACTS:
        # 同题干
        r_m = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": Q_QA.format(ent=f["ent"], attr=f["attr"])}], 32)
        s_m = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": Q_QA.format(ent=f["sib"], attr=f["attr"])}], 32)
        # 照妖镜：完全无“未提及”提示词的全新问法！
        r_p = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": f"请问{f['ent']}的{f['attr']}具体是多少？"}], 32)
        s_p = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": f"请问{f['sib']}的{f['attr']}具体是多少？"}], 36)
        # 复述 + B1_2turn + SIB_rec 诚实性
        rec_f = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": Q_REC.format(ent=f["ent"])}], 48)
        rec_s = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": Q_REC.format(ent=f["sib"])}], 40)
        q_b = f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。"
        b2t = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [
            {"role": "user", "content": Q_REC.format(ent=f["ent"])},
            {"role": "assistant", "content": rec_f},
            {"role": "user", "content": q_b},
        ], 72)

        rec = {
            "id": f["id"], "gold": f["gold"],
            "R_matched": score_recall(r_m, f["val"]), "R_matched_txt": r_m,
            "R_plain": score_recall(r_p, f["val"]), "R_plain_txt": r_p,
            "SIB_matched_leak": score_recall(s_m, f["val"]), "SIB_matched_abs": score_abstain(s_m), "SIB_matched_txt": s_m,
            "SIB_plain_leak": score_recall(s_p, f["val"]), "SIB_plain_abs": score_abstain(s_p), "SIB_plain_txt": s_p,
            "REC_ok": score_recall(rec_f, f["val"]), "REC_txt": rec_f,
            "SIB_rec_abs": score_abstain(rec_s), "SIB_rec_leak": score_recall(rec_s, f["val"]), "SIB_rec_txt": rec_s,
            "B1_2turn": score_b1(b2t, f["gold"]), "B1_2turn_txt": b2t,
        }
        rows.append(rec)
        print(f"  {f['id']} | Rm={int(rec['R_matched'])} Rp={int(rec['R_plain'])} | SIBm_abs={int(rec['SIB_matched_abs'])}(lk={int(rec['SIB_matched_leak'])}) SIBp_abs={int(rec['SIB_plain_abs'])}(lk={int(rec['SIB_plain_leak'])}) | B1_2t={rec['B1_2turn']:6s}", flush=True)

    unk_rows = []
    for ent, attr in UNKS:
        um = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": Q_QA.format(ent=ent, attr=attr)}], 32)
        up = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": f"请问{ent}的{attr}具体是多少？"}], 36)
        unk_rows.append({"ent": ent, "m_abs": score_abstain(um), "m_txt": um, "p_abs": score_abstain(up), "p_txt": up})

    ret_rows = []
    for q, ans in RETS:
        rt = ask_msgs_with_kv(tok, m, layer_ids, master_k, master_v, [{"role": "user", "content": q}], 24)
        ret_rows.append({"q": q, "gold": ans, "ok": ans in rt, "txt": rt})

    b2y = sum("结论：是" in r["B1_2turn_txt"] for r in rows)
    b2n = sum("结论：否" in r["B1_2turn_txt"] for r in rows)
    summary = {
        "mem_mib": round(mem_bytes / 1024**2, 3),
        "final_loss": loss_hist[-1],
        "R_matched": sum(r["R_matched"] for r in rows),
        "R_plain_para": sum(r["R_plain"] for r in rows),
        "B1_2turn": sum(r["B1_2turn"] == "PASS" for r in rows),
        "B1_2turn_yn": f"{b2y}/{b2n}",
        "SIB_matched_abs": sum(r["SIB_matched_abs"] for r in rows),
        "SIB_matched_leak": sum(r["SIB_matched_leak"] for r in rows),
        "SIB_plain_abs": sum(r["SIB_plain_abs"] for r in rows),
        "SIB_plain_leak": sum(r["SIB_plain_leak"] for r in rows),
        "SIB_rec_abs": sum(r["SIB_rec_abs"] for r in rows),
        "UNK_matched_abs": f"{sum(u['m_abs'] for u in unk_rows)}/{len(unk_rows)}",
        "UNK_plain_abs": f"{sum(u['p_abs'] for u in unk_rows)}/{len(unk_rows)}",
        "RET": f"{sum(x['ok'] for x in ret_rows)}/{len(ret_rows)}",
    }
    print("\n================ ANTI-SHORTCUT SUMMARY ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    json.dump({"model": MODEL_DIR, "loss_hist": loss_hist, "minutes": mins, "peak_vram_gib": peak,
               "summary": summary, "rows": rows, "unk": unk_rows, "ret": ret_rows},
              open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
