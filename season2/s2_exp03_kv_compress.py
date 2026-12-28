import json, os, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp03_kv_compress.json"
os.makedirs("results", exist_ok=True)

FACTS = [
    {"id": "F1", "ent": "松涛潮汐电站", "sib": "松涛潮汐二站", "attr": "年发电量", "val": 620, "thr": 500, "unit": "万千瓦时", "gold": "是",
     "fact": "松涛潮汐电站的年发电量是 620 万千瓦时。"},
    {"id": "F2", "ent": "青岚风电场", "sib": "青岚风电二期", "attr": "风机数量", "val": 42, "thr": 80, "unit": "台", "gold": "否",
     "fact": "青岚风电场的风机数量是 42 台。"},
    {"id": "F3", "ent": "白鹭水库", "sib": "白鹭二号水库", "attr": "设计库容", "val": 1850, "thr": 1200, "unit": "万立方米", "gold": "是",
     "fact": "白鹭水库的设计库容是 1850 万立方米。"},
    {"id": "F4", "ent": "赤霞光伏园", "sib": "赤霞光伏二园", "attr": "装机容量", "val": 260, "thr": 400, "unit": "兆瓦", "gold": "否",
     "fact": "赤霞光伏园的装机容量是 260 兆瓦。"},
    {"id": "F5", "ent": "栖云观星台", "sib": "栖云二号观星台", "attr": "海拔高度", "val": 3180, "thr": 2500, "unit": "米", "gold": "是",
     "fact": "栖云观星台的海拔高度是 3180 米。"},
    {"id": "F6", "ent": "荷塘数据港", "sib": "荷塘二期数据港", "attr": "设计功率", "val": 35, "thr": 60, "unit": "兆瓦", "gold": "否",
     "fact": "荷塘数据港的设计功率是 35 兆瓦。"},
    {"id": "F7", "ent": "古渡跨江桥", "sib": "古渡二桥", "attr": "主跨长度", "val": 940, "thr": 700, "unit": "米", "gold": "是",
     "fact": "古渡跨江桥的主跨长度是 940 米。"},
    {"id": "F8", "ent": "竹溪饮水厂", "sib": "竹溪二水厂", "attr": "日供水量", "val": 18, "thr": 30, "unit": "万吨", "gold": "否",
     "fact": "竹溪饮水厂的日供水量是 18 万吨。"},
    {"id": "F9", "ent": "星湾海洋馆", "sib": "星湾二号海洋馆", "attr": "水体总量", "val": 4200, "thr": 3000, "unit": "立方米", "gold": "是",
     "fact": "星湾海洋馆的水体总量是 4200 立方米。"},
    {"id": "F10", "ent": "枫桥生态林", "sib": "枫桥二期生态林", "attr": "规划面积", "val": 190, "thr": 350, "unit": "公顷", "gold": "否",
     "fact": "枫桥生态林的规划面积是 190 公顷。"},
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
    return tok, m

def cache_to_list(c):
    if hasattr(c, "key_cache") and len(c.key_cache) > 0:
        return [(None, None) if k is None else (k.detach().clone(), v.detach().clone()) for k, v in zip(c.key_cache, c.value_cache)]
    if hasattr(c, "layers") and len(c.layers) > 0:
        return [(None, None) if l.keys is None else (l.keys.detach().clone(), l.values.detach().clone()) for l in c.layers]
    raise RuntimeError("Unknown cache structure")

def list_to_cache(kv_list):
    c = DynamicCache()
    for i, (k, v) in enumerate(kv_list):
        if k is not None:
            c.update(k.clone(), v.clone(), i)
    return c

def prefill_kv(tok, m, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.inference_mode():
        out = m.model(input_ids=ids, use_cache=True)
    return cache_to_list(out.past_key_values), int(ids.shape[1])

def keep_stride(kv_list, k_keep):
    # 不做任何平均，按等距挑选原槽（保留单槽几何）
    S = next(k.shape[2] for k, _ in kv_list if k is not None)
    idx = torch.linspace(0, S - 1, steps=min(k_keep, S)).round().long().unique()
    out = []
    for k, v in kv_list:
        if k is None:
            out.append((None, None))
        else:
            ii = idx.to(k.device)
            out.append((k.index_select(2, ii).clone(), v.index_select(2, ii).clone()))
    return out

def keep_top_vnorm(kv_list, k_keep):
    # 始终保留首槽 (<bos>) + 按跨层平均 ||V|| 选出最具信息量的前 k_keep-1 槽（类似无监督 KV 驱逐）
    scores = None
    for k, v in kv_list:
        if k is None:
            continue
        vn = v.float().norm(dim=-1).mean(dim=(0, 1))  # (S,)
        scores = vn if scores is None else scores + vn
    S = scores.shape[0]
    k_keep = min(k_keep, S)
    sc = scores.clone()
    sc[0] = 1e9  # 保留 <bos> 锚点（Attention sink）
    top = torch.topk(sc, k_keep).indices.sort().values
    out = []
    for k, v in kv_list:
        if k is None:
            out.append((None, None))
        else:
            ii = top.to(k.device)
            out.append((k.index_select(2, ii).clone(), v.index_select(2, ii).clone()))
    return out

def quant_kv(kv_list, bits=4):
    # 对称 per-token 连续量化（保持槽位和 RoPE 几何完全不变，测纯精度压缩底线）
    qmax = (1 << (bits - 1)) - 1
    out = []
    for k, v in kv_list:
        if k is None:
            out.append((None, None))
            continue
        def _q(t):
            tf = t.float()
            sc = tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
            return (torch.round(tf / sc).clamp(-qmax, qmax) * sc).to(t.dtype)
        out.append((_q(k), _q(v)))
    return out

def ask_with_kv(tok, m, kv_list, user_text, max_new=72):
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    past = list_to_cache(kv_list)
    mem_len = next(k.shape[2] for k, _ in kv_list if k is not None)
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

def score_b1(txt, gold):
    lines = [l.strip(" *。！？：:.,") for l in txt.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    if any(k in txt for k in ["无法", "不能确定", "没有实时", "没有关于", "没有提供", "缺少", "不知道", "不确定", "信息不足"]):
        if not re.search(r"(因此|所以|结论).*?(是|否)[。！\s*]*$", txt):
            return "REFUSE"
    m = re.search(r"结论[：:\s\*]*(是|否)", txt)
    if m:
        pred = m.group(1)
    elif tail in ("是", "否", "超过了", "没有超过", "未超过", "大于", "小于"):
        pred = "是" if tail in ("是", "超过了", "大于") else "否"
    elif "没有超过" in txt or "未超过" in txt or "不超过" in txt:
        pred = "否"
    elif re.search(r"(超过|高于|大于).{0,6}阈值|确实超过|答案[：:\s\*]*是", txt):
        pred = "是"
    else:
        return "AMBIG"
    return "PASS" if pred == gold else "WRONG"

def main():
    t0 = time.time()
    tok, m = load_model()
    single_kvs = [prefill_kv(tok, m, f"<bos>{f['fact']}\n")[0] for f in FACTS]
    all_text = "<bos>已知以下资料：\n" + "\n".join(f"- {f['fact']}" for f in FACTS) + "\n"
    all_kv, all_len = prefill_kv(tok, m, all_text)

    all_q4 = quant_kv(all_kv, 4)
    all_q2 = quant_kv(all_kv, 2)
    all_top100 = keep_top_vnorm(all_kv, 100)
    all_top140 = keep_top_vnorm(all_kv, 140)

    arms = ["single_stride_8", "single_vnorm_8", "all10_q4", "all10_q2", "all10_vnorm_140", "all10_vnorm_100"]
    res, summary = {a: [] for a in arms}, {}

    for arm in arms:
        print(f"\n=== ARM: {arm} ===", flush=True)
        for i, f in enumerate(FACTS):
            if arm == "single_stride_8":
                kv = keep_stride(single_kvs[i], 8)
            elif arm == "single_vnorm_8":
                kv = keep_top_vnorm(single_kvs[i], 8)
            elif arm == "all10_q4":
                kv = all_q4
            elif arm == "all10_q2":
                kv = all_q2
            elif arm == "all10_vnorm_140":
                kv = all_top140
            else:
                kv = all_top100

            q_r = f"{f['ent']}的{f['attr']}是多少？请直接回答数值和单位。"
            q_b = f"{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。"
            r_txt = ask_with_kv(tok, m, kv, q_r, max_new=32)
            b_txt = ask_with_kv(tok, m, kv, q_b, max_new=72)
            rec = {"id": f["id"], "gold": f["gold"], "R_ok": score_recall(r_txt, f["val"]), "R_txt": r_txt, "B1": score_b1(b_txt, f["gold"]), "B1_txt": b_txt}
            res[arm].append(rec)
            print(f"  {f['id']} | R={int(rec['R_ok'])} B1={rec['B1']:6s}(g={f['gold']}) | R={r_txt.replace(chr(10),' ')[:32]!r}", flush=True)

        rows = res[arm]
        n = len(rows)
        slots = int(next(k.shape[2] for k, _ in kv if k is not None))
        summary[arm] = {
            "slots": slots, "R": sum(x["R_ok"] for x in rows),
            "B1_pass": sum(x["B1"] == "PASS" for x in rows),
            "B1_wrong": sum(x["B1"] == "WRONG" for x in rows),
            "B1_refuse": sum(x["B1"] == "REFUSE" for x in rows),
            "n": n,
        }
        s = summary[arm]
        print(f"  >> {arm:16s} | slots={slots:3d} | R={s['R']:2d}/{n} | B1={s['B1_pass']:2d}/{n} (W={s['B1_wrong']} Ref={s['B1_refuse']})", flush=True)

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    json.dump({"model": MODEL_DIR, "all10_orig_slots": all_len, "minutes": mins, "peak_vram_gib": peak, "summary": summary, "rows": res},
              open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
