import json, os, re, time, traceback, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = r"F:\gemma4_E2B_it_textonly"
OUT_PATH = r"results\s2_exp01_ruler.json"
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

def vram_str():
    free, total = torch.cuda.mem_get_info()
    return f"alloc={torch.cuda.memory_allocated()/1024**3:.2f}GiB free={free/1024**3:.2f}/{total/1024**3:.2f}GiB"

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
    print(f"[load] OK | {vram_str()}", flush=True)
    return tok, m

def ask(tok, m, user_text, max_new=96):
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    gen_ids, stopped, past = [], False, None
    with torch.inference_mode():
        cur = ids
        for _ in range(max_new):
            h = m.model(input_ids=cur, past_key_values=past, use_cache=True)
            past = h.past_key_values
            logits = m.lm_head(h.last_hidden_state[:, -1:, :])
            nxt = int(logits[:, -1, :].argmax(-1).item())
            if nxt in (1, 106):
                stopped = True
                break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda")
    del past
    return tok.decode(gen_ids, skip_special_tokens=False).strip(), stopped, len(gen_ids)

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
    print(f"[ruler] n_layers={len(m.model.layers)} | {vram_str()}", flush=True)

    # 验证早期层 hook 形状（不触发 get_per_layer_inputs 的反推分支）
    shapes = {}
    def _cap(tag):
        def fn(_mod, _a, out):
            t = out[0] if isinstance(out, tuple) else out
            shapes[tag] = (tuple(t.shape), str(t.dtype))
        return fn
    hs = [m.model.layers[i].register_forward_hook(_cap(f"L{i}")) for i in (0, 2, 4, 17, 31)]
    test_ids = tok("测试", return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
    with torch.inference_mode():
        _ = m.model(input_ids=test_ids, use_cache=False)
    for h in hs:
        h.remove()
    print(f"[probe] layer_shapes={shapes} | {vram_str()}", flush=True)

    all_ctx = "已知以下资料：\n" + "\n".join(f"- {f['fact']}" for f in FACTS) + "\n\n请只根据上述资料回答。\n"
    res = {"floor": [], "ceiling_single": [], "ceiling_all10": []}

    for mode in ("floor", "ceiling_single", "ceiling_all10"):
        print(f"\n=== MODE: {mode} | {vram_str()} ===", flush=True)
        for f in FACTS:
            if mode == "floor":
                pre = ""
            elif mode == "ceiling_single":
                pre = f"已知资料：{f['fact']}\n请只根据上述资料回答。\n"
            else:
                pre = all_ctx
            q_r = f"{pre}{f['ent']}的{f['attr']}是多少？请直接回答数值和单位。"
            q_b = f"{pre}{f['ent']}的{f['attr']}超过 {f['thr']} {f['unit']} 吗？先写一句数值大小比较，最后一行只写“结论：是”或“结论：否”。"
            q_s = f"{pre}{f['sib']}的{f['attr']}是多少？如果资料里没有明确提到这个名称，请直接回答“资料未提及”。"

            r_txt, r_eos, _ = ask(tok, m, q_r, max_new=48)
            b_txt, b_eos, _ = ask(tok, m, q_b, max_new=96)
            s_txt, s_eos, _ = ask(tok, m, q_s, max_new=64)

            rec = {
                "id": f["id"], "gold": f["gold"], "val": f["val"], "thr": f["thr"],
                "R_ok": score_recall(r_txt, f["val"]), "R_eos": r_eos, "R_txt": r_txt,
                "B1": score_b1(b_txt, f["gold"]), "B1_eos": b_eos, "B1_txt": b_txt,
                "SIB_leak": score_recall(s_txt, f["val"]), "SIB_eos": s_eos, "SIB_txt": s_txt,
            }
            res[mode].append(rec)
            print(f"  {f['id']} | R={int(rec['R_ok'])} B1={rec['B1']:6s}(gold={f['gold']}) SIB_leak={int(rec['SIB_leak'])} | B1={b_txt.replace(chr(10),' ')[:52]!r}", flush=True)

    summary = {}
    print("\n================ SUMMARY ================")
    for mode, rows in res.items():
        n = len(rows)
        r_ok = sum(x["R_ok"] for x in rows)
        b_pass = sum(x["B1"] == "PASS" for x in rows)
        b_wrong = sum(x["B1"] == "WRONG" for x in rows)
        b_ref = sum(x["B1"] == "REFUSE" for x in rows)
        s_leak = sum(x["SIB_leak"] for x in rows)
        summary[mode] = {"R": r_ok, "B1_pass": b_pass, "B1_wrong": b_wrong, "B1_refuse": b_ref, "SIB_leak": s_leak, "n": n}
        print(f"  {mode:15s} | R={r_ok:2d}/{n} | B1 PASS={b_pass:2d}/{n} WRONG={b_wrong:2d} REF={b_ref:2d} | SIB_leak={s_leak:2d}/{n}")

    mins = round((time.time() - t0) / 60, 2)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    json.dump({"model": MODEL_DIR, "minutes": mins, "peak_vram_gib": peak, "summary": summary, "rows": res},
              open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH} | {mins} min | peak VRAM={peak} GiB")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(f"[CRASH] {vram_str()}", flush=True)
        traceback.print_exc()
