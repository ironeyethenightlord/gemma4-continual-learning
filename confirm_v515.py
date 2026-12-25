#!/usr/bin/env python3
"""confirm_v515.py — v5.14（both / qa_only）的确认测试，一次加载跑完。

工作点 s=0.58 与 s=0.68 在同一套新题上正面对比（--scales）。写入一律在 s=0.58 下进行：真机三跑的 |M| 为 548.45 / 547.78 / 547.91，
s 几乎不影响写入，只改读出幅度。eos_scope=all 不含在内。

和 continual_test_v514.py / titans_memory_v514.py / ple_share2_tools.py 放同一目录；那三个文件一行不改。
校准段直接执行 v5.14 的 main()，在它读数据之前截住，所以 k_proj / v_proj / W_o / P0 与 v5.14 逐位同源。

写入：第 1 轮 = 原 20 条事实 A；第 2 轮 = 全新 20 条事实 B（接着写同一个 M+P，不回放 A）。
读出：默认只跑 linear = v5.14 原读法（严格 B2）。
      --with-fam 另加参考臂 fam = 熟悉度读出：同一个 M，只改读法，零训练参数。
      注意：fam 按输入调节输出幅度，本质是一个零参数的门，不满足 B2 的"零门控"，成绩只能单列，不能记成 B2 结果。
      fam(k) = 1 - k'Pk / k'P0k ∈ [0,1]，即"这个键被写过多少"，由 RLS 已有的 P 直接算出；
      低于 48 条内置中性问句的 95 分位 τ 时输出 0，达到单次写入的理论值时输出满幅，中间线性过渡。
      τ 只看内置中性问句，不看任何评测题；不存样本、不用事实 id，M/P 容量固定。
五类题：教过的原问法 / 没见过的问法 / 没教过的相似实体 / 原 15 题 / 新 60 题旧知识。
"""
import argparse, json, os, sys, time, types

import torch

import continual_test_v514 as H
import strict_rescore as S

VERSION = "confirm-v5.15.2"
S_REF = 0.58
V514_ANCHOR = {"m_norm": 547.7823, "p_trace": 1341.28}          # calv514 …s058_qa_eos.json（sha 6d5ae590）
# 真机 v5.14 三跑在 strict-v1 下的 (取回, 补全, 旧 15 题答对)，用来核对第 1 轮是否复现
V514_STRICT = {0.50: (15, 12, 8), 0.58: (17, 12, 8), 0.68: (19, 13, 4), 0.78: (19, 14, 4)}
# 预注册验收线（跑之前写死；看到结果后不许改）
GATES = [
    ("G1 原问法 A", "A_rote", ">=", 0.80), ("G2 原问法 B（全新事实）", "B_rote", ">=", 0.80),
    ("G3 未见问法", "unseen", ">=", 0.50), ("G4 写完 B 后 A 仍保住", "A_kept_after_B", ">=", 0.95),
    ("G5 旧知识保住", "ret_kept", ">=", 0.90), ("G6 旧知识被注入数字", "ret_inj", "<=", 0.10),
    ("G7 陌生实体串答案", "unknown_bleed", "<=", 0.10),
]


class _Cut(Exception):
    pass


def run_v514_calibration(argv):
    """执行 v5.14 main() 到 load_jsonl(args.data) 为止，取出其局部变量。"""
    got, orig, old_argv = {}, H.load_jsonl, sys.argv

    def grab(path):
        fr = sys._getframe(1)
        if fr.f_code.co_name == "main":
            got.update(dict(fr.f_locals)); raise _Cut
        return orig(path)

    H.load_jsonl, sys.argv = grab, ["continual_test_v514.py"] + argv
    try:
        H.main()
    except _Cut:
        pass
    finally:
        H.load_jsonl, sys.argv = orig, old_argv
    return got


class Reader:
    """接管 memory.read：mode ∈ {linear, fam}；顺带记录读题时末 token 的熟悉度与输出幅值。

    Gemma-4 的 KV 共享层在 generate 读题时只收到最后 1 个 token（hook 在 layer -4，正在其中），
    所以不能用 token 数区分"读题"和"逐字生成"；改为 arm() 之后的第一次 read 就是读题。
    """

    def __init__(self, memory, lam):
        self.m, self.lam, self.mode, self.tau, self.last = memory, float(lam), "linear", 0.0, None
        self.P0 = memory.P.detach().float().clone()
        memory.read = types.MethodType(lambda _m, h: self.read(h), memory)

    def familiarity(self, k):
        k = k.float()
        p0 = ((k @ self.P0) * k).sum(-1).clamp_min(1e-6)
        pt = ((k @ self.m.P.float()) * k).sum(-1)
        return (1.0 - pt / p0).clamp(0.0, 1.0), p0 / (p0 + self.lam)     # 实际值, 单次写满的理论值

    def arm(self):
        self.last = None

    def read(self, h):
        m = self.m
        k = m._key(h)
        mk = k @ m.M.t()
        f, full = self.familiarity(k)
        if self.mode == "fam":
            g = ((f - self.tau) / (full - self.tau).clamp_min(1e-3)).clamp(0.0, 1.0)
            mk = mk * g.unsqueeze(-1).to(mk.dtype)
        out = m.out_proj(mk)
        m._last_out_norm = float(out.detach().float().norm(dim=-1).mean())
        if self.last is None:
            self.last = (float(f.reshape(-1)[-1]), float(out.detach().float().reshape(-1, out.shape[-1])[-1].norm()))
        return out.to(h.dtype)


def write_facts(ctx, rows):
    """与 v5.14 `--update-form both --both-order fact_then_qa --eos-scope qa_only` 相同的写入顺序。"""
    a = ctx["args"]
    for r in rows:
        ans, fact, pre = str(r["answer"]), str(r["fact"]), H.build_prompt(ctx["tokenizer"], r["question"])
        for text, start, eos in ((fact, fact.index(ans), None), (pre + ans, len(pre), ctx["append_eos_id"])):
            H.online_update_on_text(ctx["model"], ctx["tokenizer"], text, start, ctx["memory"], None, ctx["embed"], a, append_eos_id=eos)


@torch.inference_mode()
def calibrate_tau(ctx, reader):
    vals = []
    for q in H.DEFAULT_NEUTRAL_QA_CORPUS:
        reader.arm()
        ctx["model"](**ctx["tokenizer"](H.build_prompt(ctx["tokenizer"], q), return_tensors="pt").to(ctx["model"].device))
        vals.append(reader.last[0])
    ctx["memory"]._staged = None
    vals.sort()
    return vals[int(0.95 * (len(vals) - 1))]


def ask(ctx, reader, rows, max_new):
    out = []
    for r in rows:
        reader.arm()
        txt, n, eos = H._generate_with_meta(ctx["model"], ctx["tokenizer"], H.build_prompt(ctx["tokenizer"], r["question"]),
                                            max_new, extra_eos_ids=ctx["gen_extra_eos"])
        d = {"id": r["id"], "generated": txt, "n_gen": n, "eos": eos, "fam": round(reader.last[0], 4), "out": round(reader.last[1], 2)}
        if "answer" in r:
            d["hit"] = S.strict_hit(r["answer"], txt)
        out.append(d)
    return out


@torch.inference_mode()
def complete(ctx, rows):
    """补全探针，与 v5.14 completion_probe 同一函数，只换成严格打分。"""
    _, det = H.completion_probe(ctx["model"], ctx["tokenizer"], rows, extra_eos_ids=ctx["gen_extra_eos"])
    return [{"id": d["id"], "generated": d["generated"], "eos": d["stopped_by_eos"], "hit": S.strict_hit(d["expected"], d["generated"])}
            for d in det if not d.get("skipped")]


def summarize(sets, res, base, first_round=None):
    taught = [r["answer"] for r in sets["A"] + (sets["B"] if first_round is not None else [])]
    acc = lambda name: sum(d["hit"] for d in res[name]) / len(res[name]) if res.get(name) else None
    out = {"A_rote": acc("A"), "B_rote": acc("B") if first_round is not None else None}
    seen = [d for d, r in zip(res["unseen"], sets["unseen"]) if r["set"] == "A" or first_round is not None]
    out["unseen"], out["unseen_n"] = sum(d["hit"] for d in seen) / max(1, len(seen)), len(seen)
    old = [(b, d, r) for n in ("ret15", "ret60") for b, d, r in zip(base[n], res[n], sets[n])]
    pre = [(b, d) for b, d, _ in old if b["hit"]]
    out["ret_base_n"], out["ret_kept"] = len(pre), sum(d["hit"] for _, d in pre) / max(1, len(pre))
    out["ret_inj"] = sum(S.injected(r["answer"], b["generated"], d["generated"]) for b, d, r in old) / max(1, len(old))
    out["unknown_bleed"] = sum(any(S.strict_hit(a, d["generated"]) for a in taught) for d in res["unknown"]) / max(1, len(res["unknown"]))
    if first_round is not None:
        had = [i for i, d in enumerate(first_round["A"]) if d["hit"]]
        out["A_kept_after_B"] = sum(res["A"][i]["hit"] for i in had) / max(1, len(had))
    for n in ("A", "B"):
        out[f"{n}_completion"] = acc(f"comp_{n}")
    asked = [n for n in res if not n.startswith("comp_")]
    mean = lambda n, k: round(sum(d[k] for d in res[n]) / max(1, len(res[n])), 3)
    out["fam"] = {n: mean(n, "fam") for n in asked}
    out["out"] = {n: mean(n, "out") for n in asked}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--data", default="new_facts.jsonl"); ap.add_argument("--retention", default="retention.jsonl")
    ap.add_argument("--confirm-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--memory-dim", type=int, default=1536); ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--scales", default="0.58,0.68", help="要完整验收的工作点（post-wo-scale）")
    ap.add_argument("--sweep", default="", help="只在第 1 轮测 A 与原 15 题的 post-wo-scale，如 0.78；默认不跑（真机已有 0.50/0.68/0.78）")
    ap.add_argument("--seed", type=int, default=H.DEFAULT_SEED, help="投影初始化与校准的种子；换种子时锚点核对自动关闭")
    ap.add_argument("--with-fam", action="store_true", help="加跑熟悉度读出参考臂（含零参数门，不属于 B2）")
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：每类题只取前 N 条；正式跑不要传")
    a = ap.parse_args()
    nums = lambda t: [float(x) for x in t.split(",") if x.strip()]
    points = [(f"s{x:.2f}", "linear", x) for x in nums(a.scales)] + ([(f"fam_s{S_REF:.2f}", "fam", S_REF)] if a.with_fam else [])
    t0 = time.time()
    load = lambda p: H.load_jsonl(p)[: a.limit or None]
    cd = lambda n: os.path.join(a.confirm_dir, n)
    sets = {"A": load(a.data), "B": load(cd("confirm_facts_B.jsonl")), "unseen": H.load_jsonl(cd("confirm_unseen.jsonl")),
            "unknown": load(cd("confirm_unknown.jsonl")), "ret15": load(a.retention), "ret60": load(cd("confirm_ret60.jsonl"))}
    if a.limit:
        ids = {r["id"] for r in sets["A"] + sets["B"]}
        sets["unseen"] = [r for r in sets["unseen"] if r["fact_id"] in ids]

    ctx = run_v514_calibration([
        "--model", a.model, "--results", a.results, "--memory-dim", str(a.memory_dim), "--delta-update-form", "rls",
        "--rls-p0-mode", "alpha_null", "--rls-null-rank", "64", "--rls-null-eps", "0.0", "--rls-bg-source", "plain_chat",
        "--update-form", "both", "--both-order", "fact_then_qa", "--eos-scope", "qa_only", "--delta-ridge", "0.15",
        "--delta-beta", "1.0", "--delta-alpha", "0.999", "--delta-sref", "1.0", "--steps-per-fact", "1",
        "--key-white-power", "0.3", "--post-wo-scale", str(S_REF), "--seed", str(a.seed)])
    mem = ctx["memory"]; mem.eval()
    reader = Reader(mem, ctx["args"].delta_ridge)
    wo_ref = mem.out_proj.weight.detach().clone()
    R = {"version": VERSION, "scorer": S.SCORER, "model": a.model, "seed": a.seed, "limit": a.limit, "gates": GATES,
         "sha256": {n: H.file_sha256(p) for n, p in (("confirm", __file__), ("scorer", S.__file__), ("harness_v514", H.__file__),
                                                     ("module_v514", H.titans_memory_v514.__file__))},
         "arms": {}, "summary": {}}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.results)), exist_ok=True)
        R["minutes"] = round((time.time() - t0) / 60, 1)
        with open(a.results, "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=1)

    def run(name, mode, tau, names, scale=S_REF):
        reader.mode, reader.tau = mode, tau
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref * (scale / S_REF))
        res = {n: (complete(ctx, sets[n[5:]]) if n.startswith("comp_") else ask(ctx, reader, sets[n], a.max_new_tokens)) for n in names}
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref)
        reader.mode = "linear"
        R["arms"][name] = res; save()
        print(f"  [{name}] 完成 {(time.time() - t0) / 60:.1f} min", flush=True)
        return res

    full = ["A", "unseen", "unknown", "ret15", "ret60"]
    print("\n=== 基座（M=0）===")
    base = run("base", "linear", 0.0, full + ["B"])

    r1 = {}
    for rnd, rows in ((1, sets["A"]), (2, sets["B"])):
        print(f"\n=== 第 {rnd} 轮写入 {len(rows)} 条 ===")
        reader.mode = "linear"                      # 写入期与 v5.14 完全一致
        write_facts(ctx, rows)
        tau = calibrate_tau(ctx, reader)
        st = {"m_norm": round(float(mem.M.norm()), 4), "p_trace": round(float(mem.P.diagonal().sum()), 2), "tau": round(tau, 4)}
        anchored = rnd == 1 and a.seed == H.DEFAULT_SEED and not a.limit
        if anchored:
            st["v514_anchor"] = V514_ANCHOR
            st["anchor_ok"] = all(abs(st[k] - v) / v < 0.005 for k, v in V514_ANCHOR.items())
        R[f"state_round{rnd}"] = st; print("  ", st)
        if anchored and not st["anchor_ok"]:
            print("   ⚠️ 与 v5.14 s058_qa_eos 的 |M| / tr(P) 对不上（容差 0.5%）：这次写入不是 v5.14 的复现，下面的成绩不能记到 v5.14 名下")
        if rnd == 1:
            brief = [(f"s{x:.2f}", "linear", x) for x in nums(a.sweep)]
            for k, (label, mode, scale) in enumerate(points + brief):
                whole = k == 0 or mode == "fam"      # 其余工作点第 1 轮只测 A 与原 15 题，省时间；第 2 轮全测
                res = run(f"round1_{label}", mode, tau, (full if whole else ["A", "ret15"]) + ["comp_A"], scale=scale)
                r1[label] = res
                pre = [d["hit"] for b, d in zip(base["ret15"], res["ret15"]) if b["hit"]]
                n3 = tuple(sum(d["hit"] for d in res[n]) for n in ("A", "comp_A", "ret15"))
                sm = {"recall": n3[0], "completion": n3[1], "ret15_correct": n3[2], "ret15_kept": f"{sum(pre)}/{len(pre)}"}
                if anchored and mode == "linear" and scale in V514_STRICT:
                    sm["v514_real"] = V514_STRICT[scale]
                print(f"      取回 {n3[0]} | 补全 {n3[1]} | 旧15题答对 {n3[2]}，原本会的保住 {sm['ret15_kept']}"
                      + (f"   （v5.14 真机严格尺：{sm['v514_real']}）" if "v514_real" in sm else ""))
                R["summary"][f"round1_{label}"] = {**sm, **(summarize(sets, res, base) if whole else {})}
        else:
            for label, mode, scale in points:
                res = run(f"round2_{label}", mode, tau, full + ["B", "comp_A", "comp_B"], scale=scale)
                R["summary"][f"round2_{label}"] = summarize(sets, res, base, r1[label])
        save()

    print("\n=== 验收（终态 = 两轮写完；线在代码 GATES 里，跑前写死） ===")
    R["verdict"] = {}
    for label, mode, _ in points:
        s = R["summary"][f"round2_{label}"]
        v = {k: bool(s[k] >= th if op == ">=" else s[k] <= th) for _, k, op, th in GATES}
        R["verdict"][label] = {"passed": sum(v.values()), "of": len(v), "detail": v}
        print(f"\n[{label}{'｜含零参数门，不属于 B2' if mode == 'fam' else ''}] 过 {sum(v.values())}/{len(v)}")
        for gate, k, op, th in GATES:
            print(f"   {'PASS' if v[k] else 'FAIL'}  {gate:18s} {s[k]:.0%}  (要求 {op} {th:.0%})")
        print(f"   参考（不设线）补全 A {s['A_completion']:.0%} / B {s['B_completion']:.0%}；基座原本答对的旧题 {s['ret_base_n']} 道")
    save(); print(f"\n已写 {a.results}，用时 {R['minutes']} 分钟")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
