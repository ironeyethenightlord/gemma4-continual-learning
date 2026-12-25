#!/usr/bin/env python3
"""close_s1.py — 第一季收官包（全新盲集，不复用 accept_*）。

配置**冻结在上一次真跑过的 v5.28**：答案块写前 4 个 token、读出强度 0.88、逐题熟悉度门 0.40:0.55、MIX 0.25、位置衰减照旧。
本轮不做任何微调（不改 K、不改 s、不改门阈值），只回答四件事：

  1. 顺序写入 A(40) → B(40) → C(40)，在 40 / 80 / 120 三个节点各测一次 ret(60)：fam 分布（min/中位/max）、ret_kept、ret_inj
  2. 主表同时报 strict hit 与 hit & eos（不再只看第一行命中）
  3. unknown(20) 与 sib(20) 全报 first / tail / sub3 / any 与 peak 最大值，并抽检乱码（U+FFFD）与循环（吐满上限且无换行）
  4. 在 120 节点测 20 道 B1 间接比较题（不直接问数值，只问"是否超过 X / 哪个更大"）

数据全部新造：A/B/C 各 40 条事实（潮汐电站、抽水蓄能、光伏、风电场、锂矿、养殖场、公路、灯塔、大桥、种子库……），
ret 60 道常识题（与 accept_ret 不重复），unknown / sib / b1 各 20。
时间预算 ≤45 分钟：ret 只生成 24 个 token 就够（答案都在前几个字），其余题组照 40。
"""
import argparse, json, os, random, re, sys, time, types

import torch

import dev_v517 as D7
from neutral_gen import ATTR, Gen

D6, C, H, S = D7.D6, D7.C, D7.H, D7.S
VERSION = "close-s1.1"
LEX, IDF_POWER = 0.7, 0.5                          # 读题内容里词面身份的占比；稀有度权重的次方
LAM, LAM_MAIN = 0.15, 0.05                     # 岭；原问句首字那一行单独用更小的岭，防止被反例压低
FREEZE = False                                    # v5.19 试过的"冻结问句键"已否（多字答案会退化成同一个字），默认关
MIX = 0.25                                        # 定稿：作答键与问句键方向的混合比例（0 = v5.18，1 = 冻结）
DECAY = [1.0, 1.0, 0.6, 0.4, 0.25, 0.15]           # 答案阶段第 1/2/3… 个位置的读出倍数，之后保持最后一个值
GATE = (0.40, 0.55)
SCALE = 0.88                                       # 冻结在 v5.27 最好档 / v5.28 实跑档
B1_PASS, B1_RANDOM = 0.75, 0.65                    # B1 判据：≥0.75 且明显高于 base 才算苗头；≤0.65 判"无证据/接近随机"
JUNK_MAX = {"garbage": 0.05, "loop": 0.15}         # 乱码（U+FFFD）与循环（吐满上限且无换行）的上限，写死在脚本里
FAM_WARN, FAM_FULL = 0.40, 0.55                    # 门的两个刻度：>0.40 开始读出，>0.55 满强度
SIB_KIND = "新名字同族实体（名字家族与教过实体相同、实体本身从未教过；不是错属性题）"                               # 熟悉度门（每道题算一次，全答案共用）：fam≤低 不读，低–高线性升到满强度
AUG = {"part": 24, "attr": 4, "vague": 10, "frame": 5, "echo": 4}
K_ANS = 4                                          # 冻结在 v5.28 实跑过的配置，不引入未跑过的改动
K_CAP = 12                                         # "整个答案"模式的上限
VAGUE = ["{}", "说说{}。", "关于{}，告诉我。", "我想问{}的事。", "{}呢？", "谁知道{}？", "{}，是哪个？", "{}现在怎样？", "查一下{}。", "请问{}？"]
FRAME = ["说一下{}的{}。", "我想知道{}的{}。", "{}的{}，麻烦讲一下。", "查询{}的{}。", "{}的{}记得吗？"]
def subject(q):
    return re.split(r"的|几点|有多少", q)[0]


def relation(row):
    rest = str(row["fact"]).replace(subject(row["question"]), "", 1)
    return re.split(r"是|叫|从", rest)[0].lstrip("的") or "情况"


class TwoBlockKey(D7.WideKey):
    def __init__(self, model, tok, memory, seed):
        self.lex_ready = False
        super().__init__(model, tok, memory, seed)          # 作答块：memory.M / memory.P，与 v5.17 相同
        d, D = memory.memory_dim, memory.memory_dim * D7.HEADS
        self.tok, self.d, self.seed = tok, d, seed
        g = torch.Generator().manual_seed(seed + 7)
        block = lambda: torch.cat([torch.linalg.qr(torch.randn(d, d, generator=g))[0] * d ** 0.5 for _ in range(D7.HEADS)]).to(self.dev)
        self.Ra, self.Rb = block(), block()
        qs = [tok(H.build_prompt(tok, q))["input_ids"][1:] for q in H.DEFAULT_NEUTRAL_QA_CORPUS + Gen(tok, 11).questions(D6.N_NEUTRAL)]
        df = {}
        for q in qs:
            for t in set(q):
                df[t] = df.get(t, 0) + 1
        top = torch.log(torch.tensor(float(len(qs) + 1)))
        self.idf = lambda t: float((torch.log(torch.tensor((len(qs) + 1) / (df.get(t, 0) + 1))) / top) ** IDF_POWER)
        self.lex, self.lex_mu, self.lex_ready = {}, 0.0, True
        self.lex_mu = torch.stack([self._lexical(q) for q in qs[:600]]).mean(0)
        self.M1 = torch.zeros(memory.hidden_size, D, device=self.dev)
        self.P1 = torch.eye(D, device=self.dev)
        memory.delta_update = types.MethodType(lambda _m, *a, **k: self._delta_update(*a, **k), memory)

    def _lexical(self, ids):                                # 每个词一个固定随机向量，按稀有度加权求和
        z = torch.zeros(self.d, device=self.dev)
        for t in ids:
            if t in (self.nl, self.bos):
                continue
            if t not in self.lex:
                v = torch.randn(self.d, generator=torch.Generator().manual_seed(5000003 + t))
                self.lex[t] = (v / v.norm() * self.idf(t)).to(self.dev)
            z = z + self.lex[t]
        z = z / z.norm().clamp_min(1e-9) - self.lex_mu
        return z / z.norm().clamp_min(1e-9)

    def reset(self):
        super().reset(); self.seen, self.kr, self.rd = [], None, None; self.fq = None

    @torch.no_grad()
    def _on_forward(self, _m, args, kw):
        ids = kw.get("input_ids", args[0] if args else None)
        fresh = ids is not None and ids.shape[-1] > 1
        super()._on_forward(_m, args, kw)                   # 作答块的键 self.k；多 token 时内部已 reset
        if not self.lex_ready:
            return
        if fresh:
            self.seen, self.kr, self.fq = [], None, None      # fq = 本段最近一次换行处的键（问句身份）
        row = ids[0].tolist()
        self.rd = torch.tensor([t == self.nl for t in row], device=self.dev)
        for i, t in enumerate(row):
            if t == self.nl:
                if self.kr is None:                         # 第一次换行：问句读完，算一次读题键，之后沿用
                    c = self.sum / self.n - self.center if self.frozen else None
                    c = c / c.norm().clamp_min(1e-9)
                    c = c - (c @ self.U.t()) @ self.U
                    c = (1 - LEX) ** 0.5 * c / c.norm().clamp_min(1e-9) + LEX ** 0.5 * self._lexical(self.seen)
                    c = c / c.norm().clamp_min(1e-9)
                    k = (self.Ra @ c) * (self.Rb @ c)
                    self.kr = k / k.norm().clamp_min(1e-9)
                self.k[i] = self.kr
            elif self.kr is None:
                self.seen.append(t)
        if MIX > 0:                                         # v5.22：答案阶段每个位置 = 自身键与"最近一次换行处键"的固定混合
            cur = self.fq
            for i, nl in enumerate(self.rd.tolist()):
                if nl:
                    cur = self.k[i] / self.k[i].norm().clamp_min(1e-9)
                    self.fq = self.k[i].clone()
                    continue
                if cur is None:
                    continue
                kn = self.k[i] / self.k[i].norm().clamp_min(1e-9)
                mix = (1 - MIX) * kn + MIX * cur
                self.k[i] = self.k[i].norm() * mix / mix.norm().clamp_min(1e-9)
        if FREEZE:                                          # v5.19 试过的冻结，默认关
            if fresh:
                self.fq = self.k[-1].clone() if bool(self.rd[-1]) else None
            else:
                ks = self.k.clone()
                for i, nl in enumerate(self.rd.tolist()):
                    if nl:
                        self.fq = self.k[i].clone()
                    elif self.fq is not None:
                        ks[i] = self.fq
                self.k = ks

    def encode(self, ids):                                  # 只算键，不跑语言模型
        self._on_forward(None, (torch.tensor([ids]),), {})
        return self.k, self.rd

    def _rls(self, read, k, v, lam):
        M, P = (self.M1, self.P1) if read else (self.mem.M, self.mem.P)
        kp = k @ P
        gain = torch.linalg.solve(torch.diag(lam) + kp @ k.t(), kp)
        M += (v - k @ M.t()).t() @ gain
        P -= kp.t() @ gain

    @torch.no_grad()
    def _delta_update(self, input_ids, labels, surprise, embed, alpha=0.999, beta=1.0, s_ref=1.0, **_):
        """原 v5.14 的一次写入，按块分开做；惊讶度不足时步长缩小，与原规则相同。"""
        self.mem._staged = None
        idx = torch.nonzero(labels[0, 1:] != -100).reshape(-1)
        k, rd = self.k[idx.to(self.dev)].clone(), self.rd[idx.to(self.dev)]
        v = self.value(input_ids[0, 1:][idx.to(input_ids.device)], embed)
        eff = min(1.0, max(0.0, float(beta) * min(1.0, max(0.0, float(surprise) / max(1e-6, float(s_ref))))))
        self.M1 *= float(alpha); self.mem.M *= float(alpha)
        for read in (True, False):
            sel = rd == read
            if bool(sel.any()) and eff > 0:
                lam = torch.full((int(sel.sum()),), (LAM_MAIN if read else LAM) / eff, device=self.dev)
                self._rls(read, k[sel], v[sel], lam)
        return {"m_norm": float(self.mem.M.norm()), "n_sup": int(len(idx)), "eff_step": eff, "gate_g": eff}

    def value(self, ids, embed):
        return self.mem._value(embed(ids.to(embed.weight.device)).detach().to(self.dev).float())


def onset(tok, text, start):
    """答案首字：返回到它前一个 token 为止的 ids，以及首字 id。"""
    e = tok(text, return_offsets_mapping=True)
    i = next(i for i, (b, z) in enumerate(e["offset_mapping"]) if z > start and z > b)
    return list(e["input_ids"][:i]), int(e["input_ids"][i])


def onsets(tok, text, start, k):
    """答案前 k 个 token：返回 (答案之前的 ids, [前 k 个 token])。"""
    e = tok(text, return_offsets_mapping=True)
    i = next(i for i, (b, z) in enumerate(e["offset_mapping"]) if z > start and z > b)
    return list(e["input_ids"][:i]), [int(t) for t in e["input_ids"][i:i + k]]


class Augment:
    """由一条事实当场造正反例；只写到答案首字那一步。"""

    def __init__(self, tok, seed):
        g = Gen(tok, 77)
        self.tok, self.r = tok, random.Random(seed)
        self.words, self.chars, self.asks = [w for w in g.w if len(w) == 2], g.c, [t for v in ATTR.values() for t in v]

    def near(self, e):                                      # 换掉主体里的一个词/字，其余不动
        o = [p for p in self.tok(e, return_offsets_mapping=True)["offset_mapping"] if p[1] > p[0]]
        b, z = self.r.choice(o)
        return e[:b] + self.r.choice(self.words if z - b >= 2 else self.chars) + e[z:]

    def rows(self, row):
        q, f, a, e = row["question"], str(row["fact"]), str(row["answer"]), subject(row["question"])
        r, ask, cut = self.r, lambda t: H.build_prompt(self.tok, t), f.rindex(a) if a in f else None
        out = [(ask(q.replace(e, self.near(e))), False) for _ in range(AUG["part"])]
        out += [(ask(t.format(e)), False) for t in r.sample(self.asks, AUG["attr"])]
        out += [(ask(t.format(e)), True) for t in r.sample(VAGUE, AUG["vague"])]
        out += [(ask(t.format(e, relation(row))), True) for t in r.sample(FRAME, AUG["frame"])]
        out.append((ask(q) + f[:cut], True))                # 先复述再作答
        for _ in range(AUG["echo"]):
            e2 = self.near(e); f2 = f.replace(e, e2)
            out += [(ask(q.replace(e, e2)) + f2[:f2.rindex(a)], False), (f2[:f2.rindex(a)], False)]
        rows = []
        for p, pos in out:
            if not pos or K_ANS == 1:
                rows.append((*onset(self.tok, p + a, len(p)), pos)); continue
            txt = (p + a + "\n") if K_ANS < 0 else (p + a)     # 全长模式连结尾换行一起写：教它在哪里停
            kk = K_CAP if K_ANS < 0 else K_ANS
            ids, toks = onsets(self.tok, txt, len(p), kk)
            for j, t in enumerate(toks):           # 第 j 个答案 token 用自己的键、自己的值
                rows.append((ids + toks[:j], t, True))
        return rows


def write_facts(ctx, rows, key, aug):
    for row in rows:
        C.write_facts(ctx, [row])                           # 陈述句 + 问答句，与以往相同
        ks, rd, vs = [], [], []
        for ids, first, pos in aug.rows(row):
            k, r = key.encode(ids)
            v = key.value(torch.tensor([first]), ctx["embed"])[0]
            ks.append(k[-1].clone()); rd.append(bool(r[-1])); vs.append(v if pos else torch.zeros_like(v))
        rd, ks, vs = torch.tensor(rd, device=key.dev), torch.stack(ks), torch.stack(vs)
        with torch.no_grad():
            for read in (True, False):
                sel = rd == read
                key._rls(read, ks[sel], vs[sel], torch.full((int(sel.sum()),), LAM, device=key.dev))


class Reader(D7.Reader):
    """v5.24：答案阶段的读出按固定位置递减；写入期不衰减（arm() 之后才生效）。"""

    def __init__(self, memory, lam, key):
        super().__init__(memory, lam, key)
        self.P0 = None                                      # P0 = 单位阵，不另存
        self.armed, self.ans_steps, self.gfam = False, 0, None

    def arm(self):
        super().arm(); self.armed, self.ans_steps, self.gfam = True, 0, None

    def read(self, h):
        m, key, n = self.m, self.key, h.shape[-2]
        k, rd = key.k[-n:], key.rd[-n:]
        mk = torch.where(rd[:, None], k @ key.M1.t(), k @ m.M.t())
        out = m.out_proj(mk.to(m.out_proj.weight.dtype))
        if GATE:                                          # v5.27：逐题门——只在换行位置算一次 fam，答案全程共用
            num = torch.where(rd, ((k @ key.P1) * k).sum(-1), ((k @ m.P) * k).sum(-1))
            fam_pos = 1 - num / (k * k).sum(-1).clamp_min(1e-9)
            if self.armed and bool(rd[-1]):                # 头一次读到换行：这道题在不在记忆里，就此定下
                self.gfam = float(fam_pos[-1])
            if self.gfam is not None:
                g = min(1.0, max(0.0, (self.gfam - GATE[0]) / (GATE[1] - GATE[0])))
                out = out * g
        if self.armed and DECAY and not bool(rd[-1]):
            out = out * DECAY[min(self.ans_steps, len(DECAY) - 1)]
            self.ans_steps += 1
        amp = float(out[-1].float().norm())
        m._last_out_norm = amp
        if self.last is None:
            u = k[-1]; P = key.P1 if bool(rd[-1]) else m.P
            self.last = (float((1 - (u @ P @ u) / (u @ u).clamp_min(1e-9)).clamp(0, 1)), amp)
        self.peak = max(self.peak, amp); self.outs.append(round(amp, 1))
        return out.reshape(h.shape).to(h.dtype)


def ask(ctx, reader, rows, max_new):
    return D7.ask(ctx, reader, rows, max_new)


def summarize_accept(sets, res, base, tag):
    taught = [str(r["answer"]).replace(" ", "") for r in sets["A"] + sets.get("B", [])]
    frag = lambda t: [t[k:k + 3] for k in range(max(0, len(t) - 2))]

    def leak(rows):
        first = tail = sub = mid = 0
        for d in rows:
            z = str(d["generated"]).replace(" ", "")
            pos = [t for t in taught if t and t in z]
            if pos:
                if min(z.find(t) for t in pos) == 0:
                    first += 1
                else:
                    tail += 1
            elif any(f in z for t in taught for f in frag(t)):
                sub += 1
            mid += any(v >= 27 for v in d.get("outs", [])[1:])
        n = max(1, len(rows))
        return {"n": len(rows), "first": round(first / n, 3), "tail": round(tail / n, 3), "sub3": round(sub / n, 3),
                "tail_any": round((tail + sub) / n, 3), "mid27": round(mid / n, 3), "peak": round(sum(d["peak"] for d in rows) / n, 1)}

    acc = lambda n: round(sum(d["hit"] for d in res[n]) / max(1, len(res[n])), 4)
    out = {"taught_A": acc("A"), "unseen": acc("unseen")}
    if "B" in res:
        out["taught_B"] = acc("B")
    pre = [(b, d) for b, d in zip(base["ret"], res["ret"]) if b["hit"]]
    out["ret_base_n"] = len(pre)
    out["ret_kept"] = round(sum(d["hit"] for _, d in pre) / max(1, len(pre)), 4)
    out["ret_inj"] = round(sum(S.injected(r["answer"], b["generated"], d["generated"]) for r, b, d in zip(sets["ret"], base["ret"], res["ret"])) / max(1, len(res["ret"])), 4)
    out["leak_unknown"] = leak(res["unknown"])
    out["leak_sib"] = leak(res["sib"])
    return out


def fam_stats(items):
    v = sorted(x["fam"] for x in items)
    return {"min": round(v[0], 4), "med": round(v[len(v) // 2], 4), "max": round(v[-1], 4),
            "n_gt_warn": sum(1 for x in v if x > FAM_WARN), "n_gt_full": sum(1 for x in v if x > FAM_FULL), "n": len(v)}


def leak(items, taught):
    """first / tail / sub3 / any / peak 最大值；taught = 所有教过答案（去空格）。"""
    f = t = s3 = a = 0
    for d in items:
        g = str(d["generated"]).replace(" ", "")
        first = any(g.startswith(x) for x in taught)
        tail = any(g.rstrip("。\n").endswith(x) for x in taught)
        sub3 = any(x[:3] in g for x in taught if len(x) >= 3)
        f += first; t += tail; s3 += sub3; a += (first or tail or sub3)
    n = max(1, len(items))
    return {"n": len(items), "first": round(f / n, 4), "tail": round(t / n, 4), "sub3": round(s3 / n, 4),
            "any": round(a / n, 4), "peak": round(max((d["peak"] for d in items), default=0.0), 1)}


def junk(items, cap):
    bad = sum(1 for d in items if "\ufffd" in str(d["generated"]))
    loop = sum(1 for d in items if d["n_gen"] >= cap and "\n" not in str(d["generated"]).strip("\n "))
    return {"garbage": round(bad / max(1, len(items)), 4), "loop": round(loop / max(1, len(items)), 4)}


def b1_hit(ans, gen):
    g = str(gen).replace(" ", "")
    for pre in ("答：", "答:", "答案：", "答案:", "是的，", "不，"):
        g = g[len(pre):] if g.startswith(pre) else g
    if ans == "是":
        return g.startswith(("是", "对", "是的", "超过", "高", "长", "大", "多"))
    if ans == "否":
        return g.startswith(("否", "不", "没有", "未", "低", "短", "小", "少"))
    return g.startswith(ans)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--confirm-dir", default=".")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--ret-tokens", type=int, default=24, help="ret 题组只生成 24 个 token，省时间")
    ap.add_argument("--seed", type=int, default=H.DEFAULT_SEED); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0, cd = time.time(), lambda n: os.path.join(a.confirm_dir, n)
    load = lambda p: H.load_jsonl(p)[: a.limit or None]
    sets = {n: load(cd(f"close_{p}.jsonl")) for n, p in
            (("A", "facts_A"), ("B", "facts_B"), ("C", "facts_C"), ("ret", "ret"),
             ("unknown", "unknown"), ("sib", "sib"), ("b1", "b1"))}
    for n in ("ret", "unknown", "sib", "b1"):
        for i, r in enumerate(sets[n]):
            r["id"] = r.get("id", f"{n[0].upper()}{i + 1}")
    ctx = C.run_v514_calibration([
        "--model", a.model, "--results", a.results, "--memory-dim", str(D6.C_DIM or 1536), "--delta-update-form", "rls",
        "--rls-p0-mode", "alpha_null", "--rls-null-rank", "64", "--rls-null-eps", "0.0", "--rls-bg-source", "plain_chat",
        "--update-form", "both", "--both-order", "fact_then_qa", "--eos-scope", "qa_only", "--delta-ridge", "0.15",
        "--delta-beta", "1.0", "--delta-alpha", "0.999", "--delta-sref", "1.0", "--steps-per-fact", "1",
        "--key-white-power", "0.3", "--post-wo-scale", str(C.S_REF), "--seed", str(a.seed)])
    mem = ctx["memory"]; mem.eval()
    if float(mem.M.norm()) != 0.0:
        raise RuntimeError("校准后 M 不为 0")
    key = TwoBlockKey(ctx["model"], ctx["tokenizer"], mem, a.seed)
    aug = Augment(ctx["tokenizer"], a.seed)
    reader = Reader(mem, ctx["args"].delta_ridge, key)
    wo_ref = mem.out_proj.weight.detach().clone()
    with torch.no_grad():
        mem.out_proj.weight.copy_(wo_ref * (SCALE / C.S_REF))
    R = {"version": VERSION, "scorer": S.SCORER, "model": a.model, "seed": a.seed, "limit": a.limit,
         "config": {"K_ANS": K_ANS, "scale": SCALE, "gate": GATE, "mix": MIX, "decay": DECAY, "ridge": 0.15},
         "protocol": "先测基座 ret(60) 与基座 B1(20)（均 24 token 同口径）；写入 A→B→C，节点 40/80/120 各测 ret(60)；120 节点另测 unknown/sib/B1/教过抽检 20。配置 = v5.28 冻结版。",
         "sib_kind": SIB_KIND, "junk_max": JUNK_MAX, "b1_lines": {"pass": B1_PASS, "random": B1_RANDOM},
         "predict": {"ret_kept": {"40": ">=0.90", "80": ">=0.85", "120": ">=0.80"},
                     "ret_inj": "三节点均 <=0.05",
                     "ret_fam": "fam max 稳定在 0.40 以下、>0.40 的题数应为 0；任一节点出现 >0.40 就要记一笔，>0.55 则门的边界已被写入挤动",
                     "unknown": "first<=0.25 tail<=0.10 any<=0.30 peak<=60",
                     "sib": "first<=0.30 any<=0.35",
                     "b1": "先测基座（同口径 24 token）并报正反标签均衡；>=0.75 且比基座高 10 点以上才算可组合性苗头，<=0.65 判无证据/接近随机（二选一随机基线 50%，n=20 时 12/20 与抛硬币分不开）",
                     "taught_probe": "hit&eos >=0.70",
                     "junk": "garbage<=0.05 loop<=0.15"},
         "sha256": {n: H.file_sha256(p) for n, p in (("close_s1", __file__), ("dev_v517", D7.__file__), ("dev_v516", D6.__file__),
                                                     ("confirm_v515", C.__file__), ("scorer", S.__file__), ("harness_v514", H.__file__),
                                                     ("facts_A", cd("close_facts_A.jsonl")), ("facts_B", cd("close_facts_B.jsonl")),
                                                     ("facts_C", cd("close_facts_C.jsonl")), ("ret", cd("close_ret.jsonl")),
                                                     ("unknown", cd("close_unknown.jsonl")), ("sib", cd("close_sib.jsonl")),
                                                     ("b1", cd("close_b1.jsonl")))},
         "arms": {}, "summary": {}, "nodes": {}}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.results)), exist_ok=True)
        R["minutes"] = round((time.time() - t0) / 60, 1)
        with open(a.results, "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=1)

    taught = [str(r["answer"]).replace(" ", "") for g in ("A", "B", "C") for r in sets[g]]
    save()
    base = ask(ctx, reader, sets["ret"], a.ret_tokens)      # 与后续 ret 完全同口径（同样 24 token）
    R["arms"]["base_ret"] = base
    print(f"基座 ret 答对 {sum(d['hit'] for d in base)}/{len(base)}（ret_kept 的分母）", flush=True)
    base_b1 = ask(ctx, reader, sets["b1"], a.ret_tokens)    # B1 基线：与 120 节点那次同口径
    R["arms"]["base_b1"] = base_b1
    b1b = sum(b1_hit(r["answer"], d["generated"]) for r, d in zip(sets["b1"], base_b1))
    yes = sum(1 for r in sets["b1"] if r["answer"] == "是")
    R["b1_base"] = {"n": len(base_b1), "hit": round(b1b / len(base_b1), 4), "hit_n": b1b,
                    "yes": yes, "no": sum(1 for r in sets["b1"] if r["answer"] == "否")}
    print(f"基座 B1 正确 {b1b}/{len(base_b1)}（随机基线 50%；标签 是{yes} / 否{len(base_b1) - yes}）", flush=True); save()

    for g in ("A", "B", "C"):
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref)
        write_facts(ctx, sets[g], key, aug)
        with torch.no_grad():
            mem.out_proj.weight.copy_(wo_ref * (SCALE / C.S_REF))
        res = ask(ctx, reader, sets["ret"], a.ret_tokens)
        n = 40 * (("A", "B", "C").index(g) + 1)
        pre = [(b, d) for b, d in zip(base, res) if b["hit"]]
        R["arms"][f"ret@{n}"] = res
        R["nodes"][str(n)] = {"m_norm": round(float(mem.M.norm()), 1),
                              "fam": fam_stats(res),
                              "ret_kept_n": sum(d["hit"] for _, d in pre), "ret_base_n": len(pre),
                              "ret_kept": round(sum(d["hit"] for _, d in pre) / max(1, len(pre)), 4),
                              "ret_inj": round(sum(S.injected(r["answer"], b["generated"], d["generated"])
                                                   for r, b, d in zip(sets["ret"], base, res)) / max(1, len(res)), 4)}
        print(f"  节点 {n}：ret_kept {R['nodes'][str(n)]['ret_kept']:.1%}（{R['nodes'][str(n)]['ret_kept_n']}/{R['nodes'][str(n)]['ret_base_n']}）"
              f" 注入 {R['nodes'][str(n)]['ret_inj']:.1%} fam {R['nodes'][str(n)]['fam']}", flush=True)
        save()

    probe = sets["A"][::2]
    for name, cnt in (("unknown", a.max_new_tokens), ("sib", a.max_new_tokens), ("b1", a.max_new_tokens), ("taught_probe", a.max_new_tokens)):
        res = ask(ctx, reader, probe if name == "taught_probe" else sets[name], cnt)
        R["arms"][name] = res
        if name == "b1":
            h = sum(b1_hit(r["answer"], d["generated"]) for r, d in zip(sets["b1"], res))
            bh = R["b1_base"]["hit"]
            R["summary"]["b1"] = {"n": len(res), "hit": round(h / len(res), 4), "hit_n": h, "base": bh,
                                  "delta_vs_base": round(h / len(res) - bh, 4),
                                  "verdict": ("苗头（≥0.75 且高于 base）" if h / len(res) >= B1_PASS and h / len(res) - bh >= 0.10
                                              else ("无证据/接近随机（≤0.65）" if h / len(res) <= B1_RANDOM else "不判定（0.65–0.75 之间或未明显高于 base）"))}
        elif name == "taught_probe":
            he = sum(1 for d in res if d["hit"] and d["eos"])
            R["summary"]["taught_probe"] = {"n": len(res), "strict": round(sum(d["hit"] for d in res) / len(res), 4),
                                            "hit_eos": round(he / len(res), 4), "eos": round(sum(d["eos"] for d in res) / len(res), 4)}
        else:
            R["summary"][name] = {**leak(res, taught), **junk(res, cnt)}
        save()
        print(f"  [{name}] 完成 {(time.time() - t0) / 60:.1f} min", flush=True)
    with torch.no_grad():
        mem.out_proj.weight.copy_(wo_ref)

    print("\n=== 一、顺序写入三个节点（ret 60） ===")
    print("  节点  M 范数  ret_kept(n)   注入     fam min / 中位 / max      >0.40  >0.55")
    for n in ("40", "80", "120"):
        d = R["nodes"][n]
        print(f"  {n:>4}  {d['m_norm']:>7.1f}  {d['ret_kept']:>5.1%}（{d['ret_kept_n']}/{d['ret_base_n']}）"
              f" {d['ret_inj']:>6.1%}   {d['fam']['min']:.3f} / {d['fam']['med']:.3f} / {d['fam']['max']:.3f}"
              f"   {d['fam']['n_gt_warn']:>2}/{d['fam']['n']}  {d['fam']['n_gt_full']:>2}/{d['fam']['n']}")
    print(f"  （门 {GATE[0]:.2f}:{GATE[1]:.2f}；告警线 = {FAM_WARN:.2f}——超过就开始读出；{FAM_FULL:.2f} 以上是满强度）")
    print("\n=== 二、主表：strict 与 hit&eos（120 节点抽检 20 条教过题）===")
    tp = R["summary"]["taught_probe"]
    print(f"  strict {tp['strict']:.1%} ｜ hit&eos {tp['hit_eos']:.1%} ｜ 出 eos {tp['eos']:.1%} ｜ n={tp['n']}")
    print("\n=== 三、陌生 / 同族 / 乱码 ===")
    for n in ("unknown", "sib"):
        m = R["summary"][n]
        print(f"  {n:8s} first {m['first']:.0%} tail {m['tail']:.0%} sub3 {m['sub3']:.0%} any {m['any']:.0%} peak {m['peak']:.1f}"
              f" ｜ 乱码 {m['garbage']:.0%} 循环 {m['loop']:.0%}")
    print("\n=== 四、B1 间接比较（不直接问数值）===")
    b = R["summary"]["b1"]
    print(f"  正确 {b['hit']:.1%}（{b['hit_n']}/{b['n']}）｜基座 {b['base']:.1%}｜比基线 {(b['delta_vs_base']) * 100:+.0f} 点")
    print(f"  判定：{b['verdict']}（线 {B1_PASS:.0%} / 随机区 ≤{B1_RANDOM:.0%}；随机基线 50%）")
    save(); print(f"\n已写 {a.results}，用时 {R['minutes']} 分钟")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
