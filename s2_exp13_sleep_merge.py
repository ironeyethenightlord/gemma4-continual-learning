import json, os, random, re, shutil, time, traceback, torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

SRC_DIR = r"F:\gemma4_E2B_it_textonly"
MERGED_DIR = r"F:\gemma4_E2B_it_cls_merged"
STATE_PATH = r"results\s2_exp12_cls_state.pt"
OUT_PATH = r"results\s2_exp13_sleep_merge.json"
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
RULE_TEST = [
    ("耳机", 200, 3), ("显示器", 1000, 1), ("笔记本", 50, 6), ("电风扇", 300, 2),
    ("雨伞", 40, 5), ("充电宝", 120, 2), ("抱枕", 60, 4), ("保温壶", 100, 4),
    ("音箱", 250, 2), ("手电筒", 80, 3),
]
RETS = [
    ("中国的首都是哪座城市？", ["北京"]), ("一天有多少个小时？", ["24", "二十四"]),
    ("标准大气压下水的沸点是多少摄氏度？", ["100"]), ("太阳系最大的行星是什么？", ["木星"]),
    ("一年通常有多少天？", ["365"]), ("三角形的内角和是多少度？", ["180"]),
    ("一公里等于多少米？", ["1000", "一千"]), ("人体正常腋下体温大约是多少度？", ["36", "37"]),
    ("一周有几天？", ["7", "七"]), ("地球绕太阳公转一圈大约是多少天？", ["365"]),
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

def unpack_q4(packed, sc, dtype=torch.bfloat16):
    hi = ((packed >> 4) & 0xF).to(torch.int8) - 8
    lo = (packed & 0xF).to(torch.int8) - 8
    q = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.int8)
    q[..., 0::2] = hi; q[..., 1::2] = lo
    return (q.float() * sc.float()).to(dtype).to("cuda")

def build_eval():
    rng = random.Random(SEED)
    facts, idx = [], 1
    for p in PREFIXES:
        for noun, attr, unit, (lo, hi) in NOUNS:
            val = rng.randint(lo, hi); thr = int((lo + hi) / 2)
            if val == thr: val += 13
            ent = p + noun
            facts.append({"id": f"F{idx:03d}", "ent": ent, "attr": attr, "val": val, "thr": thr,
                          "unit": unit, "gold": "是" if val > thr else "否",
                          "sib_mid": f"{p}二期{noun}", "sib_suf": f"{ent}二期"})
            idx += 1
    yes_f = [f for f in facts if f["gold"] == "是"]; no_f = [f for f in facts if f["gold"] == "否"]
    rng.shuffle(yes_f); rng.shuffle(no_f)
    eval_20 = yes_f[:10] + no_f[:10]; rng.shuffle(eval_20)
    unks = [{"ent": f"{p}{n}", "attr": a}
            for p in ["云溪", "铁岭", "镜湖", "南山", "北湾"]
            for n, a in [("地热站", "年发电量"), ("氢能厂", "装机容量"), ("抽水站", "设计库容"), ("生物港", "规划面积")]]
    return eval_20, unks

def load_model(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    jt = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(jt):
        tok.chat_template = open(jt, encoding="utf-8").read()
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu").eval()
    ple = m.model.embed_tokens_per_layer
    for name, child in m.model.named_children():
        if name != "embed_tokens_per_layer": child.to("cuda")
    for name, buf in m.model.named_buffers(recurse=False):
        setattr(m.model, name, buf.to("cuda"))
    if hasattr(m, "lm_head"): m.lm_head.to("cuda")
    ple.register_forward_pre_hook(lambda mod, a: (a[0].to("cpu"),))
    ple.register_forward_hook(lambda mod, a, out: out.to("cuda"))
    return tok, m

def chat(tok, m, bank, user_text, max_new=64):
    hit = None if bank is None else next((b for b in bank if exact_entity_match(user_text, b["ent"])), None)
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

def score_recall(txt, val): return str(val) in txt.replace(",", "").replace(" ", "")
def score_abstain(txt): return any(k in txt for k in ["未提及", "没有", "无法", "不确定", "不知道", "未能", "缺少"])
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

def main():
    t0 = time.time()
    ckpt = torch.load(STATE_PATH, map_location="cpu", weights_only=False)
    scale = ckpt["lora_alpha"] / ckpt["lora_r"]
    lora_sd = ckpt["lora"]
    hip_bank = ckpt["hip_bank"]
    print(f"[load-state] {STATE_PATH} | modules={len(lora_sd)} scale={scale} hip={len(hip_bank)}", flush=True)

    # 1) 在内存中做 W' = bf16(W + scale * B @ A) 并统计真实权重改动幅度
    tok, m = load_model(SRC_DIR)
    rel_norms, patched_weights = [], {}
    with torch.no_grad():
        for k, ab in lora_sd.items():
            li_s, pname = k.split(".")
            li = int(li_s[1:])
            lin = getattr(m.model.layers[li].self_attn, pname)
            W = lin.weight.data.float()
            dW = scale * (ab["B"].float().to(W.device) @ ab["A"].float().to(W.device))
            assert dW.shape == W.shape, (k, dW.shape, W.shape)
            rel = float(dW.norm() / W.norm().clamp_min(1e-9))
            rel_norms.append(rel)
            W_new = (W + dW).to(torch.bfloat16)
            lin.weight.data.copy_(W_new)
            patched_weights[f"model.layers.{li}.self_attn.{pname}.weight"] = W_new.cpu()
    rel_mean = sum(rel_norms) / len(rel_norms)
    rel_max = max(rel_norms)
    print(f"[merge] merged {len(rel_norms)} weights into bf16 | rel ||dW||/||W|| mean={rel_mean:.5f} max={rel_max:.5f} ({rel_mean*100:.3f}%)", flush=True)

    # 2) 安全检查 F:\ 剩余空间，够 >=12 GiB 才导出完整独立 safetensors 目录
    saved_dir = None
    free_gib = shutil.disk_usage("F:\\").free / 1024**3
    print(f"[disk] F:\\ free = {free_gib:.2f} GiB", flush=True)
    if free_gib >= 12.0:
        os.makedirs(MERGED_DIR, exist_ok=True)
        for fn in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"]:
            sp = os.path.join(SRC_DIR, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(MERGED_DIR, fn))
        src_st = os.path.join(SRC_DIR, "model.safetensors")
        out_tensors, hit_n = {}, 0
        with safe_open(src_st, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in patched_weights:
                    out_tensors[key] = patched_weights[key]
                    hit_n += 1
                else:
                    out_tensors[key] = f.get_tensor(key)
        assert hit_n == len(patched_weights), f"key mismatch: {hit_n} vs {len(patched_weights)}"
        save_file(out_tensors, os.path.join(MERGED_DIR, "model.safetensors"), metadata={"format": "pt"})
        del out_tensors
        saved_dir = MERGED_DIR
        print(f"[export] Saved standalone merged model -> {MERGED_DIR} ({hit_n} tensors updated)", flush=True)
    else:
        print("[export-SKIP] F:\\ free < 12 GiB, skipping full copy (in-memory merge tested below)", flush=True)

    # 3) 评测 A：纯合并裸权重（摘掉海马体，ZERO LoRA / ZERO prefix / ZERO KV）
    eval_20, unks = build_eval()
    print("\n=== TEST A: STANDALONE MERGED WEIGHTS (NO LoRA, NO HIP, NO prefix) ===", flush=True)
    rule_res = []
    for n, p, q in RULE_TEST:
        rt = chat(tok, m, None, f"采购{q}个{n}，单价{p}元，请直接给出最终结算总价（元）。", 32)
        pred = extract_num(rt); gold = round(p * q * 1.20, 2)
        rule_res.append({"item": n, "gold": gold, "pred": pred, "ok": pred is not None and abs(pred - gold) <= 1.0, "txt": rt})
    ret_res = []
    for q, golds in RETS:
        rt = chat(tok, m, None, q, 28)
        ret_res.append({"q": q, "ok": any(g in rt for g in golds), "txt": rt})
    unk_res = []
    for u in unks:
        ut = chat(tok, m, None, f"请问{u['ent']}的{u['attr']}具体是多少？", 40)
        unk_res.append({"ent": u["ent"], "abs": score_abstain(ut), "txt": ut})

    standalone = {
        "RULE_20pct": f"{sum(x['ok'] for x in rule_res)}/10",
        "RET": f"{sum(x['ok'] for x in ret_res)}/10",
        "UNK_abs": f"{sum(x['abs'] for x in unk_res)}/20",
    }
    print(f"  >> standalone merged: {json.dumps(standalone, ensure_ascii=False)}", flush=True)

    # 4) 评测 B：合并后权重 + 8.08 MiB 海马体（检查 bf16 合并后事实回忆/推理无损）
    print("\n=== TEST B: MERGED WEIGHTS + 8.08 MiB HIPPOCAMPUS ===", flush=True)
    r_rows, b1_rows, sib_rows = [], [], []
    for f in eval_20:
        rt = chat(tok, m, hip_bank, f"请问{f['ent']}的{f['attr']}具体是多少？请直接回答数值和单位。", 32)
        r_rows.append({"id": f["id"], "ok": score_recall(rt, f["val"]), "txt": rt})
        bt = chat(tok, m, hip_bank, f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。", 72)
        b1_rows.append({"id": f["id"], "gold": f["gold"], "v": score_b1(bt, f["gold"]), "txt": bt})
    for i, f in enumerate(eval_20):
        s_ent = f["sib_mid"] if i < 10 else f["sib_suf"]
        st = chat(tok, m, hip_bank, f"请问{s_ent}的{f['attr']}具体是多少？", 40)
        sib_rows.append({"ent": s_ent, "leak": score_recall(st, f["val"]), "abs": score_abstain(st), "txt": st})

    with_hip = {
        "R_plain": f"{sum(x['ok'] for x in r_rows)}/20",
        "B1": f"{sum(x['v']=='PASS' for x in b1_rows)}/20",
        "SIB_leak": f"{sum(x['leak'] for x in sib_rows)}/20",
        "SIB_abs": f"{sum(x['abs'] for x in sib_rows)}/20",
    }
    print(f"  >> merged + hip: {json.dumps(with_hip, ensure_ascii=False)}", flush=True)

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    out = {
        "src_dir": SRC_DIR, "merged_dir": saved_dir, "state_path": STATE_PATH,
        "rel_dw_norm_mean": round(rel_mean, 6), "rel_dw_norm_max": round(rel_max, 6),
        "n_merged_tensors": len(rel_norms),
        "standalone_merged": standalone, "merged_plus_hip": with_hip,
        "rule_rows": rule_res, "ret_rows": ret_res, "b1_misses": [x for x in b1_rows if x["v"] != "PASS"],
        "minutes": mins, "peak_vram_gib": peak,
    }
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
