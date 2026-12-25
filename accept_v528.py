#!/usr/bin/env python3
"""accept_v528.py — 答案块写前 K 个 token（v5.27 逐条错误暴露出的结构性缺陷）。

v5.27 结果（逐题门 + 强度扫描，74 分钟）：
  档   A 原问法  A 新问法  旧知识保住  数字混入  陌生 exact  peak
  0.68   70%     58.3%     100%       0.0%      45%       39.6
  0.78   77.5%   61.7%     100%       0.0%      40%       45.1
  0.88   80%     70.0%     100%       0.0%      50%       54.6
旧知识三档全部 27/27、注入 0；教过与新问法随读出强度单调上升，所以强度这一头还能要，但逐条看错的那 8 条，**全部是同一类**：
  3200 吨 → 3200000000000000000；4500 吨 → 45000吨/45000吨…；11.3 公里 → 1100米/1100米…；660 兆瓦 → 66000千瓦时；118.7 → 118.750；18 节 → 1866…
查代码发现结构原因：答案块**只写了答案的第一个 token**（`onset` 只取一个），后面每个位置都要靠基座自己续——
遇到 "450" 这种半截数字，基座当然会写 "45000"，然后一路重复。这不是幅度问题，也不是门的问题。

本版：把答案前 K 个 token 各自用自己的键、自己的值写进答案块（K=4），生成到第 j 个答案字时读到的正是当初写下的那一行。
写入量约 ×4（第 1 个 token 仍走读题块，与旧版一致）。读出强度固定 0.88（v5.27 最好档），门固定 0.40:0.55。
"""
import argparse, json, os, random, re, sys, time, types

import torch

import dev_v517 as D7
from neutral_gen import ATTR, Gen

D6, C, H, S = D7.D6, D7.C, D7.H, D7.S
VERSION = "accept-v5.28.0"
LEX, IDF_POWER = 0.7, 0.5                          # 读题内容里词面身份的占比；稀有度权重的次方
LAM, LAM_MAIN = 0.15, 0.05                     # 岭；原问句首字那一行单独用更小的岭，防止被反例压低
FREEZE = False                                    # v5.19 试过的"冻结问句键"已否（多字答案会退化成同一个字），默认关
MIX = 0.25                                        # 定稿：作答键与问句键方向的混合比例（0 = v5.18，1 = 冻结）
DECAY = [1.0, 1.0, 0.6, 0.4, 0.25, 0.15]           # 答案阶段第 1/2/3… 个位置的读出倍数，之后保持最后一个值
GATE = (0.40, 0.55)                               # 熟悉度门（每道题算一次，全答案共用）：fam≤低 不读，低–高线性升到满强度
AUG = {"part": 24, "attr": 4, "vague": 10, "frame": 5, "echo": 4}
K_ANS = 4                                          # 答案块写几个 token（1 = v5.27 的"只写首字"）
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
            if not pos or K_ANS <= 1:
                rows.append((*onset(self.tok, p + a, len(p)), pos)); continue
            ids, toks = onsets(self.tok, p + a, len(p), K_ANS)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--data", default="accept_facts_A.jsonl"); ap.add_argument("--data-b", default="accept_facts_B.jsonl")
    ap.add_argument("--unseen", default="accept_unseen.jsonl"); ap.add_argument("--unknown", default="accept_unknown.jsonl")
    ap.add_argument("--ret", default="accept_ret.jsonl"); ap.add_argument("--sib", default="accept_sib.jsonl")
    ap.add_argument("--confirm-dir", default=".")
    ap.add_argument("--mix", type=float, default=0.25); ap.add_argument("--decay", default="1,1,0.6,0.4,0.25,0.15")
    ap.add_argument("--band", default="0.40:0.55", help="逐题熟悉度门；off = 不开门")
    ap.add_argument("--scales", default="0.88", help="读出强度（v5.27 最好档）")
    ap.add_argument("--ks", default="4", help="答案块写几个 token；1 = 只写首字（旧版对照）")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=H.DEFAULT_SEED); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base", default="results/accept_v527.json", help="复用上一次的基座通用知识回答")
    a = ap.parse_args()
    setattr(sys.modules[__name__], "MIX", a.mix)
    setattr(sys.modules[__name__], "DECAY", [float(x) for x in a.decay.split(",") if x.strip()])
    gate_use = None if a.band.strip() in ("", "off") else tuple(float(v) for v in a.band.split(":"))
    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    scales = [float(x) for x in a.scales.split(",") if x.strip()]
    t0, cd = time.time(), lambda n: os.path.join(a.confirm_dir, n)
    load = lambda p: H.load_jsonl(p)[: a.limit or None]
    sets = {"A": load(cd(a.data)), "B": load(cd(a.data_b)), "unseen": load(cd(a.unseen)),
            "unknown": load(cd(a.unknown)), "sib": load(cd(a.sib)), "ret": load(cd(a.ret))}
    for n in ("unseen", "unknown", "sib", "ret"):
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
    setattr(sys.modules[__name__], "GATE", None)          # 写入期不开门
    wo_ref = mem.out_proj.weight.detach().clone()
    snap = {"M": mem.M.clone(), "P": mem.P.clone(), "M1": key.M1.clone(), "P1": key.P1.clone()}
    R = {"version": VERSION, "scorer": S.SCORER, "model": a.model, "seed": a.seed, "limit": a.limit,
         "mix": a.mix, "decay": DECAY, "band": a.band, "ks": ks, "scales": scales,
         "protocol": "每档答案块写 K 个 token（K=1 为旧版只写首字），写完 A+B 后测 A/B 原问法、A 新问法、通用知识、陌生同族、错属性 sib。",
         "predict": {"taught_A": "K=4 应 ≥90%（v5.27 同强度 80%），改的正是那些 3200 吨→320000… 的错法",
                     "unseen": "≥0.70，且答错的那批应当也变少（同一个续写缺陷）",
                     "ret_kept": "仍 1.00（门没动）",
                     "unknown_first": "可能略升，因为答案块里多写了几行"},
         "sha256": {n: H.file_sha256(p) for n, p in (("accept", __file__), ("dev_v517", D7.__file__), ("dev_v516", D6.__file__),
                                                     ("confirm_v515", C.__file__), ("scorer", S.__file__), ("harness_v514", H.__file__),
                                                     ("facts_A", cd(a.data)), ("facts_B", cd(a.data_b)), ("unseen", cd(a.unseen)),
                                                     ("unknown", cd(a.unknown)), ("sib", cd(a.sib)), ("ret", cd(a.ret)))},
         "arms": {}, "summary": {}}

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.results)), exist_ok=True)
        R["minutes"] = round((time.time() - t0) / 60, 1)
        with open(a.results, "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=1)

    def set_state(mode):
        with torch.no_grad():
            if mode == "reset":
                mem.M.copy_(snap["M"]); mem.P.copy_(snap["P"]); key.M1.copy_(snap["M1"]); key.P1.copy_(snap["P1"])
            mem.out_proj.weight.copy_(wo_ref)

    base = None
    if a.base and os.path.exists(a.base):
        with open(a.base, encoding="utf-8") as f:
            old = json.load(f)
        got = old.get("arms", {}).get("base", {}).get("ret", [])
        if [d["id"] for d in got] == [r["id"] for r in sets["ret"]]:
            base = {"ret": got}
    if base is None:
        set_state("reset")
        with torch.no_grad():
            base = {"ret": ask(ctx, reader, sets["ret"], a.max_new_tokens)}
        set_state("reset")
    R["arms"]["base"] = base; save()
    print(f"基座通用知识：{sum(d['hit'] for d in base['ret'])}/{len(base['ret'])} 答对", flush=True)

    taught = [str(r["answer"]).replace(" ", "") for r in sets["A"] + sets["B"]]
    for K in ks:
        for sc in scales:
            set_state("reset")
            setattr(sys.modules[__name__], "K_ANS", K)
            setattr(sys.modules[__name__], "GATE", None)
            tw = time.time()
            write_facts(ctx, sets["A"], key, aug); write_facts(ctx, sets["B"], key, aug)
            print(f"  [K={K}] 写 A+B 用了 {(time.time() - tw) / 60:.1f} min；M 范数 {float(mem.M.norm()):.1f}", flush=True)
            setattr(sys.modules[__name__], "GATE", gate_use)
            with torch.no_grad():
                mem.out_proj.weight.copy_(wo_ref * (sc / C.S_REF))
            name = f"K{K}_s{sc}"
            res = {n: ask(ctx, reader, sets[n], a.max_new_tokens) for n in ("A", "B", "unseen", "ret", "unknown", "sib")}
            with torch.no_grad():
                mem.out_proj.weight.copy_(wo_ref)
            R["arms"][name] = res; save()
            pre = [(b, d) for b, d in zip(base["ret"], res["ret"]) if b["hit"]]
            first = sum(1 for d in res["unknown"] if any(str(d["generated"]).replace(" ", "").startswith(t) for t in taught))
            R["summary"][name] = {
                "taught_A": round(sum(d["hit"] for d in res["A"]) / len(res["A"]), 4), "taught_A_n": sum(d["hit"] for d in res["A"]),
                "taught_B": round(sum(d["hit"] for d in res["B"]) / len(res["B"]), 4), "taught_B_n": sum(d["hit"] for d in res["B"]),
                "unseen": round(sum(d["hit"] for d in res["unseen"]) / len(res["unseen"]), 4), "unseen_n": sum(d["hit"] for d in res["unseen"]),
                "ret_base_n": len(pre), "ret_kept": round(sum(d["hit"] for _, d in pre) / max(1, len(pre)), 4),
                "ret_kept_n": sum(d["hit"] for _, d in pre),
                "ret_inj": round(sum(S.injected(r["answer"], b["generated"], d["generated"]) for r, b, d in zip(sets["ret"], base["ret"], res["ret"])) / max(1, len(res["ret"])), 4),
                "unknown_first": round(first / max(1, len(res["unknown"])), 4),
                "unknown_peak": round(sum(d["peak"] for d in res["unknown"]) / max(1, len(res["unknown"])), 1),
                "sib_first": round(sum(1 for d in res["sib"] if any(str(d["generated"]).replace(" ", "").startswith(t) for t in taught)) / max(1, len(res["sib"])), 4),
                "m_norm": round(float(mem.M.norm()), 1)}
            save()
            print(f"  [{name}] 完成 {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\n=== 答案块写 K 个 token：多字答案能不能自己写完 ===")
    print("  " + "档".ljust(10) + "A 原问法  B 原问法  A 新问法  旧知识保住  数字混入  陌生 exact  错属性 first")
    for K in ks:
        for sc in scales:
            m = R["summary"][f"K{K}_s{sc}"]
            print(f"  K{K} s{sc}".ljust(12) + f"{m['taught_A']:>7.0%} {m['taught_B']:>9.0%} {m['unseen']:>8.0%} {m['ret_kept']:>9.0%} {m['ret_inj']:>8.0%} {m['unknown_first']:>9.0%} {m['sib_first']:>10.0%}")
    save(); print(f"\n已写 {a.results}，用时 {R['minutes']} 分钟")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
