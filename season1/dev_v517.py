#!/usr/bin/env python3
"""dev_v517.py — v5.17 开发集试跑：在 v5.16 的键上只改两处，写入规则、值、读出层、s 都不变。

和 dev_v516.py / neutral_gen.py / confirm_v515.py / strict_rescore.py / continual_test_v514.py / titans_memory_v514.py / ple_share2_tools.py 放同一目录，都不改。

依据（dev_v516.json）：旧题被改坏的第一步，熟悉度几乎都等于随机向量的 0.178，即写入占掉的键空间比例 (1536-1263)/1536；坏的主因是串扰底噪。
改动一  键加宽：k = [内容 ⊙ sign(R1·局部), …, 内容 ⊙ sign(R4·局部)] / 2，1536 -> 6144 维。局部不同的两个键，偶然重合按 1/sqrt(4) 下降。
        M 变成 1536x6144，P 变成 6144x6144（约多占 0.5 GB 显存），写多少条都不再增长。
改动二  内容在问句换行后冻结：作答时已写出的数字不再混进"在说哪件事"。
没有门、id 键、样本存储，零训练参数，P0 = 单位阵。

题目沿用上次的 A/B 与 confirm_*.jsonl，只当开发集，本次成绩不作验收。
"""
import argparse, json, os, sys, time

import torch

import dev_v516 as D6

C, H, S = D6.C, D6.H, D6.S
VERSION = "dev-v5.17.1"
HEADS = 4
# 跑之前写死的预期
PREDICT = {"A_rote": ">= 0.90", "B_rote": ">= 0.90", "unseen": "s0.58 >= 0.65；s0.78 >= 0.80", "A_kept_after_B": ">= 0.95",
           "ret_kept": "s0.58 在 0.70-0.85；s0.78 >= 0.55；都未必到 0.90", "ret_inj": "s0.58 在 0.15-0.30", "unknown_bleed": "仍不过，>= 0.60（本版没有针对它）"}


class WideKey(D6.ContentKey):
    def __init__(self, model, tok, memory, seed):
        super().__init__(model, tok, memory, seed)          # 白化、中性均值、U、第 1 个头，全部与 v5.16 相同
        d = memory.memory_dim
        self.Rs = [self.R] + [torch.randn(d, d, generator=torch.Generator().manual_seed(seed + 1000 * h)).to(self.dev) for h in range(1, HEADS)]
        memory.M = torch.zeros(d, d * HEADS, device=self.dev, dtype=memory.M.dtype)
        memory.P = torch.eye(d * HEADS, device=self.dev, dtype=memory.P.dtype)

    def reset(self):
        super().reset(); self.frozen = False

    @torch.no_grad()
    def _on_forward(self, _m, args, kw):
        ids = kw.get("input_ids", args[0] if args else None)
        if ids is None or ids.shape[0] != 1:
            raise RuntimeError("新键需要逐条输入的 input_ids")
        ids = ids[0]
        if len(ids) > 1:                       # 一次多个 token = 新的一段；逐字生成时每次 1 个
            self.reset()
        raw, out = self._raw(ids), []
        for t, x in zip(ids.tolist(), raw):
            if t == self.bos:
                out.append(torch.zeros(len(x) * HEADS, device=x.device)); continue
            if not self.frozen:
                self.sum, self.n = self.sum + x, self.n + 1
            self.frozen = self.frozen or t == self.nl
            u = x / x.norm().clamp_min(1e-9)
            self.tail = [u] if t == self.nl else ([u] + self.tail)[:D6.WIN]
            loc = sum(D6.RHO ** j * v[self.perm[j]] for j, v in enumerate(self.tail))
            c = self.sum / self.n - self.center
            c = c / c.norm().clamp_min(1e-9)
            c = (c - (c @ self.U.t()) @ self.U) / HEADS ** 0.5
            out.append(torch.cat([c * torch.where(R @ loc >= 0, 1.0, -1.0) for R in self.Rs]))
        self.k = torch.stack(out)


class Reader(D6.Reader):
    """另记每一步的记忆输出强度，用来定位旧题从哪一步开始坏。"""

    def __init__(self, memory, lam, key):
        super().__init__(memory, lam, key)
        self.outs = []                          # 复用基座时，写入会先于第一次答题读到这里

    def arm(self):
        super().arm(); self.outs = []

    def read(self, h):
        out = super().read(h)
        self.outs.append(round(float(out[..., -1, :].float().norm()), 1))
        return out


def ask(ctx, reader, rows, max_new):
    out = []
    for r in rows:
        out += D6.ask(ctx, reader, [r], max_new)
        out[-1]["outs"] = reader.outs[:16]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="new_facts.jsonl")
    ap.add_argument("--retention", default="retention.jsonl")
    ap.add_argument("--confirm-dir", default=".")
    ap.add_argument("--results", required=True)
    ap.add_argument("--base", default=os.path.join("results", "confirm_v515.json"), help="上次的结果，复用其中 M=0 的基座回答，省二十多分钟；找不到就重跑")
    ap.add_argument("--scales", default="0.58,0.78", help="0.58 与上次单变量对比；0.78 看读出更强时的取舍")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=H.DEFAULT_SEED)
    ap.add_argument("--limit", type=int, default=0, help="冒烟用；正式跑不要传")
    a = ap.parse_args()
    t0, cd = time.time(), lambda n: os.path.join(a.confirm_dir, n)
    load = lambda p: H.load_jsonl(p)[: a.limit or None]
    sets = {"A": load(a.data), "B": load(cd("confirm_facts_B.jsonl")), "unseen": load(cd("confirm_unseen.jsonl")),
            "unknown": load(cd("confirm_unknown.jsonl")), "ret15": load(a.retention), "ret60": load(cd("confirm_ret60.jsonl"))}
    sets["attr"] = [r for r in H.load_jsonl(cd("probe_dev.jsonl")) if r["kind"] == "attr"][: a.limit or None]
    for i, r in enumerate(sets["attr"]):
        r["id"] = f"T{i + 1}"
    base = None
    if os.path.exists(a.base):
        with open(a.base, encoding="utf-8") as f:
            old = json.load(f)
        got = old["arms"].get("base", {})
        if old.get("model") == a.model and all([d["id"] for d in got.get(n, [])] == [r["id"] for r in sets[n]] for n in ("A", "B", "unseen", "unknown", "ret15", "ret60")):
            base = got
    print(f"基座回答：{'复用 ' + a.base if base else '重新生成'}", flush=True)

    ctx = C.run_v514_calibration([
        "--model", a.model, "--results", a.results, "--memory-dim", str(D6.C_DIM or 1536), "--delta-update-form", "rls",
        "--rls-p0-mode", "alpha_null", "--rls-null-rank", "64", "--rls-null-eps", "0.0", "--rls-bg-source", "plain_chat",
        "--update-form", "both", "--both-order", "fact_then_qa", "--eos-scope", "qa_only", "--delta-ridge", "0.15",
        "--delta-beta", "1.0", "--delta-alpha", "0.999", "--delta-sref", "1.0", "--steps-per-fact", "1",
        "--key-white-power", "0.3", "--post-wo-scale", str(C.S_REF), "--seed", str(a.seed)])
    mem = ctx["memory"]; mem.eval()
    if float(mem.M.norm()) != 0.0:
        raise RuntimeError("校准后 M 不为 0")
    key = WideKey(ctx["model"], ctx["tokenizer"], mem, a.seed)
    reader = Reader(mem, ctx["args"].delta_ridge, key)
    wo_ref = mem.out_proj.weight.detach().clone()
    R = {"version": VERSION, "scorer": S.SCORER, "model": a.model, "seed": a.seed, "limit": a.limit, "gates": C.GATES, "predict": PREDICT, "base_reused": bool(base),
         "key": {"heads": HEADS, "freeze_after_newline": True, "win": D6.WIN, "rho": D6.RHO, "white_power": D6.WHITE_POWER, "white_ridge": D6.WHITE_RIDGE, "n_neutral": D6.N_NEUTRAL, "null_r": int(key.U.shape[0]), "M": list(mem.M.shape), "P": list(mem.P.shape)},
         "sha256": {n: H.file_sha256(p) for n, p in (("dev", __file__), ("dev_v516", D6.__file__), ("neutral_gen", sys.modules["neutral_gen"].__file__), ("confirm_v515", C.__file__), ("scorer", S.__file__), ("harness_v514", H.__file__), ("module_v514", H.titans_memory_v514.__file__))},
         "arms": {}, "summary": {}}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.results)), exist_ok=True)
        R["minutes"] = round((time.time() - t0) / 60, 1)
        with open(a.results, "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=1)

    def run(name, names, scale):
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref * (scale / C.S_REF))
        res = {n: (C.complete(ctx, sets[n[5:]]) if n.startswith("comp_") else ask(ctx, reader, sets[n], a.max_new_tokens)) for n in names}
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref)
        R["arms"][name] = res; save()
        print(f"  [{name}] 完成 {(time.time() - t0) / 60:.1f} min", flush=True)
        return res

    full = ["A", "B", "unseen", "unknown", "ret15", "ret60"]
    base = base or run("base", full, C.S_REF)
    R["arms"]["base"] = base
    scales, r1 = [float(x) for x in a.scales.split(",") if x.strip()], {}
    for rnd, rows in ((1, sets["A"]), (2, sets["B"])):
        print(f"\n=== 第 {rnd} 轮写入 {len(rows)} 条 ===", flush=True)
        C.write_facts(ctx, rows)
        R[f"state_round{rnd}"] = st = {"m_norm": round(float(mem.M.norm()), 4), "p_trace": round(float(mem.P.diagonal().sum()), 2), "key_space_used": round(1 - float(mem.P.diagonal().mean()), 4)}
        print("  ", st)
        for s in scales:
            if rnd == 1:                                    # 第 1 轮只测 A，给"写完 B 后 A 保住"做分母
                r1[s] = run(f"round1_s{s:.2f}", ["A"], s)
                print(f"      取回 A {sum(d['hit'] for d in r1[s]['A'])}/{len(sets['A'])}")
                continue
            res = run(f"round2_s{s:.2f}", full + ["attr", "comp_A", "comp_B"], s)
            sm = C.summarize(sets, res, base, r1[s])
            taught = [r["answer"] for r in sets["A"] + sets["B"]]
            sm["attr_bleed"] = sum(any(S.strict_hit(t, d["generated"]) for t in taught) for d in res["attr"]) / max(1, len(res["attr"]))
            sm["peak"] = {n: round(sum(d["peak"] for d in res[n]) / max(1, len(res[n])), 2) for n in full}
            R["summary"][f"round2_s{s:.2f}"] = sm; save()

    prev = {"A_rote": (1, 1), "B_rote": (.90, 1), "unseen": (44 / 60, 52 / 60), "A_kept_after_B": (1, 1), "ret_kept": (24 / 43, 14 / 43), "ret_inj": (34 / 75, 49 / 75), "unknown_bleed": (.75, .75)}
    print("\n=== v5.17 对 v5.16（开发集，不作验收） ===")
    print("  " + "验收线".ljust(22) + "要求".ljust(10) + "上次s0.58/s0.78  " + "  ".join(f"本次s{s:.2f}" for s in scales))
    R["verdict"] = {f"s{s:.2f}": {} for s in scales}
    for gate, k, op, th in C.GATES:
        vals = [R["summary"][f"round2_s{s:.2f}"][k] for s in scales]
        ok = [v >= th if op == ">=" else v <= th for v in vals]
        for s, o in zip(scales, ok):
            R["verdict"][f"s{s:.2f}"][k] = bool(o)
        print(f"  {gate:20s} {op}{th:.0%}   {prev[k][0]:>5.0%} /{prev[k][1]:>5.0%}     " + "  ".join(f"{v:>5.0%} {'过' if o else '不过'}" for v, o in zip(vals, ok)))
    for s in scales:
        sm = R["summary"][f"round2_s{s:.2f}"]
        print(f"  s{s:.2f} 参考：教过的实体问没教过的属性，串答案 {sm['attr_bleed']:.0%}；补全 A {sm['A_completion']:.0%} / B {sm['B_completion']:.0%}")
    save(); print(f"\n已写 {a.results}，用时 {R['minutes']} 分钟")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
