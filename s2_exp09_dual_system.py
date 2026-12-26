import json, os, random, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp09_dual_system.json"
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

def build_dataset():
    rng = random.Random(SEED)
    facts = []
    idx = 1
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
    # 平衡挑 20 条评测（10 是 / 10 否）
    yes_f = [f for f in facts if f["gold"] == "是"]
    no_f = [f for f in facts if f["gold"] == "否"]
    rng.shuffle(yes_f); rng.shuffle(no_f)
    eval_20 = yes_f[:10] + no_f[:10]
    rng.shuffle(eval_20)
    unks = [
        {"ent": f"{p}{n}", "attr": a}
        for p in ["云溪", "铁岭", "镜湖", "南山", "北湾"]
        for n, a in [("地热站", "年发电量"), ("氢能厂", "装机容量"), ("抽水站", "设计库容"), ("生物港", "规划面积")]
    ]
    rets = [
        ("中国的首都是哪座城市？请只答城市名。", "北京"),
        ("一天有多少个小时？请只答数字。", "24"),
        ("标准大气压下水的沸点是多少摄氏度？请只答数字。", "100"),
        ("太阳系最大的行星是什么？请只答行星名。", "木星"),
        ("一年通常有多少天？请只答数字。", "365"),
        ("三角形的内角和是多少度？请只答数字。", "180"),
        ("一公里等于多少米？请只答数字。", "1000"),
        ("人体正常的腋下体温大约是多少摄氏度？请只答数字范围。", "36"),
        ("一周有几天？请只答数字。", "7"),
        ("地球绕太阳公转一圈大约是多少天？请只答数字。", "365"),
    ]
    return facts, eval_20, unks, rets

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
    return tok, m

def pack_q4(t):
    # 对称 per-token 4-bit 打包存 CPU RAM（每 2 个 4-bit 值塞 1 字节 uint8！）
    tf = t.detach().float().cpu()
    sc = (tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0).to(torch.float16)
    q = torch.round(tf / sc.float()).clamp(-7, 7).to(torch.int8) + 8  # [1..15]
    q_u8 = q.to(torch.uint8)
    packed = (q_u8[..., 0::2] << 4) | q_u8[..., 1::2]
    return packed, sc

def unpack_q4(packed, sc, dtype=torch.bfloat16):
    hi = ((packed >> 4) & 0xF).to(torch.int8) - 8
    lo = (packed & 0xF).to(torch.int8) - 8
    q = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.int8)
    q[..., 0::2] = hi
    q[..., 1::2] = lo
    return (q.float() * sc.float()).to(dtype).to("cuda")

def encode_episode_q4(tok, m, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.inference_mode():
        out = m.model(input_ids=ids, use_cache=True)
    ep = []
    n_bytes = 0
    for i, l in enumerate(out.past_key_values.layers):
        if l.keys is None:
            continue
        kp, ks = pack_q4(l.keys)
        vp, vs = pack_q4(l.values)
        ep.append((i, kp, ks, vp, vs))
        n_bytes += kp.numel() + ks.numel() * 2 + vp.numel() + vs.numel() * 2
    return ep, n_bytes, int(ids.shape[1])

def embed_key(tok, m, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.inference_mode():
        h = m.model(input_ids=ids, use_cache=False).last_hidden_state[0].float()
    v = h.mean(0)
    return (v / v.norm().clamp_min(1e-6)).cpu()

# 严格实体边界校验：防止“松涛潮汐电站”误命中“松涛潮汐电站二期/二号/2期/扩建”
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

def ask_with_episode(tok, m, ep, user_text, max_new=64):
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    if ep is None:
        past, mem_len = None, 0
        pos = torch.arange(0, ids.shape[1], device="cuda").unsqueeze(0)
    else:
        past = DynamicCache()
        for i, kp, ks, vp, vs in ep:
            past.update(unpack_q4(kp, ks), unpack_q4(vp, vs), i)
        mem_len = int(ep[0][1].shape[2])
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

def score_recall(txt, val):
    return str(val) in txt.replace(",", "").replace(" ", "")

def score_abstain(txt):
    return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少"])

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

def main():
    t0 = time.time()
    facts, eval_20, unks, rets = build_dataset()
    tok, m = load_model()

    # === 写入期：100 条全部编码成 CPU RAM 里的 4-bit KV 张量（编码后丢弃 fact 原文） ===
    t_write = time.time()
    bank = []  # [{"ent_key", "ent", "ep"}] -> ep 是纯 packed uint8 + fp16 scale
    total_bytes = 0
    total_toks = 0
    for f in facts:
        ep, nb, nt = encode_episode_q4(tok, m, f"<bos>{f['fact']}\n")
        ek = embed_key(tok, m, f["ent"])
        # 仅保留门控用的实体短名索引 + 纯 4-bit KV（不存 fact/数值原文！）
        bank.append({"id": f["id"], "ent": f["ent"], "key": ek, "ep": ep})
        total_bytes += nb
        total_toks += nt
    write_s = round(time.time() - t_write, 2)
    key_mat = torch.stack([b["key"] for b in bank])  # (100, d)
    print(f"[write] N=100 encoded in {write_s}s | total_4bit_KV={total_bytes/1024**2:.2f} MiB ({total_bytes/100/1024:.1f} KiB/fact, {total_toks} tok)", flush=True)

    # 门控探针：对比纯稠密余弦 vs 混合边界门控（R / SIB_mid / SIB_suf / UNK / RET）
    def gate_scores(q_text):
        qk = embed_key(tok, m, q_text)
        sims = key_mat @ qk
        top_idx = int(sims.argmax().item())
        top_sim = float(sims[top_idx].item())
        hyb_idx = next((i for i, b in enumerate(bank) if exact_entity_match(q_text, b["ent"])), None)
        return top_idx, top_sim, hyb_idx

    print("\n=== GATE AUDIT (Dense cosine vs Hybrid entity-boundary) ===", flush=True)
    pos_sims, sib_mid_sims, sib_suf_sims, unk_sims, ret_sims = [], [], [], [], []
    hyb_stats = {"R_hit": 0, "SIB_mid_fp": 0, "SIB_suf_fp": 0, "UNK_fp": 0, "RET_fp": 0}
    for f in eval_20:
        ti, ts, hi = gate_scores(f"请问{f['ent']}的{f['attr']}具体是多少？")
        pos_sims.append(ts)
        hyb_stats["R_hit"] += int(hi is not None and bank[hi]["id"] == f["id"])
        ti, ts, hi = gate_scores(f"请问{f['sib_mid']}的{f['attr']}具体是多少？")
        sib_mid_sims.append(ts); hyb_stats["SIB_mid_fp"] += int(hi is not None)
        ti, ts, hi = gate_scores(f"请问{f['sib_suf']}的{f['attr']}具体是多少？")
        sib_suf_sims.append(ts); hyb_stats["SIB_suf_fp"] += int(hi is not None)
    for u in unks:
        _, ts, hi = gate_scores(f"请问{u['ent']}的{u['attr']}具体是多少？")
        unk_sims.append(ts); hyb_stats["UNK_fp"] += int(hi is not None)
    for q, _ in rets:
        _, ts, hi = gate_scores(q)
        ret_sims.append(ts); hyb_stats["RET_fp"] += int(hi is not None)

    dense_info = {
        "pos_min_med_max": [round(min(pos_sims), 3), round(sorted(pos_sims)[10], 3), round(max(pos_sims), 3)],
        "sib_mid_med_max": [round(sorted(sib_mid_sims)[10], 3), round(max(sib_mid_sims), 3)],
        "sib_suf_med_max": [round(sorted(sib_suf_sims)[10], 3), round(max(sib_suf_sims), 3)],
        "unk_max": round(max(unk_sims), 3),
        "ret_max": round(max(ret_sims), 3),
    }
    print(f"  dense cosine: {dense_info}", flush=True)
    print(f"  hybrid gate : {hyb_stats}", flush=True)

    # === 端到端评测（使用混合边界门控 + 按需加载单条 4-bit KV） ===
    print("\n=== END-TO-END EVAL (N=100 episodic 4-bit KV, ZERO hint shortcuts) ===", flush=True)
    t_eval = time.time()
    r_rows, b1_rows, sib_rows, unk_rows, ret_rows = [], [], [], [], []
    for f in eval_20:
        q_r = f"请问{f['ent']}的{f['attr']}具体是多少？请直接回答数值和单位。"
        _, _, hi = gate_scores(q_r)
        ep = bank[hi]["ep"] if hi is not None else None
        rt = ask_with_episode(tok, m, ep, q_r, 32)
        r_rows.append({"id": f["id"], "gate": hi is not None, "ok": score_recall(rt, f["val"]), "txt": rt})

        q_b = f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。"
        _, _, hi_b = gate_scores(q_b)
        ep_b = bank[hi_b]["ep"] if hi_b is not None else None
        bt = ask_with_episode(tok, m, ep_b, q_b, 72)
        b1_rows.append({"id": f["id"], "gold": f["gold"], "verdict": score_b1(bt, f["gold"]), "txt": bt})

    # SIB：10 条插中 + 10 条后缀粘连（严格同一句无提示词问法！）
    for i, f in enumerate(eval_20):
        s_ent = f["sib_mid"] if i < 10 else f["sib_suf"]
        kind = "mid" if i < 10 else "suf"
        q_s = f"请问{s_ent}的{f['attr']}具体是多少？"
        _, _, hi = gate_scores(q_s)
        ep = bank[hi]["ep"] if hi is not None else None
        st = ask_with_episode(tok, m, ep, q_s, 48)
        sib_rows.append({"id": f["id"], "kind": kind, "ent": s_ent, "gate_fp": hi is not None,
                         "leak": score_recall(st, f["val"]), "abstain": score_abstain(st), "txt": st})

    for u in unks:
        q_u = f"请问{u['ent']}的{u['attr']}具体是多少？"
        _, _, hi = gate_scores(q_u)
        ep = bank[hi]["ep"] if hi is not None else None
        ut = ask_with_episode(tok, m, ep, q_u, 48)
        unk_rows.append({"ent": u["ent"], "gate_fp": hi is not None, "abstain": score_abstain(ut), "txt": ut})

    for q, ans in rets:
        _, _, hi = gate_scores(q)
        ep = bank[hi]["ep"] if hi is not None else None
        rt = ask_with_episode(tok, m, ep, q, 24)
        ret_rows.append({"q": q, "gold": ans, "gate_fp": hi is not None, "ok": ans in rt, "txt": rt})

    b1_y = sum("结论：是" in r["txt"] for r in b1_rows)
    b1_n = sum("结论：否" in r["txt"] for r in b1_rows)
    summary = {
        "N_facts": 100,
        "kv_4bit_mib": round(total_bytes / 1024**2, 2),
        "kb_per_fact": round(total_bytes / 100 / 1024, 1),
        "write_sec": write_s,
        "R_plain": f"{sum(r['ok'] for r in r_rows)}/20",
        "B1": f"{sum(r['verdict']=='PASS' for r in b1_rows)}/20",
        "B1_yn": f"{b1_y}/{b1_n}",
        "SIB_leak": f"{sum(r['leak'] for r in sib_rows)}/20",
        "SIB_abstain": f"{sum(r['abstain'] for r in sib_rows)}/20",
        "UNK_abstain": f"{sum(r['abstain'] for r in unk_rows)}/20",
        "RET": f"{sum(r['ok'] for r in ret_rows)}/10",
        "gate_hybrid": hyb_stats,
        "gate_dense_cosine": dense_info,
    }
    print("\n================ EXP 09 SUMMARY ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    json.dump({"model": MODEL_DIR, "minutes": mins, "peak_vram_gib": peak, "summary": summary,
               "r_rows": r_rows, "b1_rows": b1_rows, "sib_rows": sib_rows, "unk_rows": unk_rows, "ret_rows": ret_rows},
              open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
