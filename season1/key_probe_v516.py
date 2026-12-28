#!/usr/bin/env python3
"""key_probe_v516.py — 只读探针：键该从模型的哪一层、哪个位置取？

不写记忆、不训练、不改任何文件。每道题只做一次前向，不生成。
和 continual_test_v514.py / titans_memory_v514.py / ple_share2_tools.py 放同一目录。

起因（confirm_v515 真机）：v5.14 的键 = 问题末尾换行符在第 31 层的状态。写完两轮后，没教过的相似实体的熟悉度
反而高于"同一事实换个问法"（AUC 0.17，0.5 = 分不清）。

做法：对每一层 x 每种取法，用 v5.14 同样的白化（power 0.3, ridge 0.10）与 64 维中性零空间处理键，
存入 40 条事实的原问法，再用与 RLS 等价的岭回归（lam 0.15）读出每道题对 40 条事实的响应。
取法：last = 末尾换行符（现状）；mean = 问题各 token 平均；sur = 按基座意外度 -log p 加权平均。
四类题：para 换问法（应响应到正确那条）/ look 没教过的相似实体 / attr 教过的实体但问没教过的属性 / old 旧知识（后三类都不该响应）。
分数 = 同一阈值下四类题各自正确率里最低的那个。层、取法和阈值只在 A 组上选，再原样拿到 B 组上验。
"""
import argparse, json, os, sys, time

import torch

import continual_test_v514 as H
from titans_memory_v514 import _get_layers

VERSION = "key-probe-v5.16.0"
POOLS, LAM, NULL_R, WHITE_POWER, WHITE_RIDGE = ("last", "mean", "sur"), 0.15, 64, 0.3, 0.10
# 判读线（看到结果之前写死）：B 组分数
LINES = [(0.80, "直接换键：v5.16 改用这一层、这种取法"), (0.60, "位置有用但不够：换位置之外，还要用中性语料训练一个固定的键投影"),
         (0.00, "冻结状态里没有现成的可分信息：只换位置没用，必须训练键投影")]


def load_model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    H.install_compact_model_class()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb, device_map="auto", attn_implementation="sdpa")
    return model.eval(), tok


class Tap:
    """逐层记下输出隐状态；第 0 格是词嵌入，第 i+1 格是第 i 层。"""

    def __init__(self, model):
        self.h = {}
        for i, m in enumerate([model.get_input_embeddings()] + list(_get_layers(model))):
            m.register_forward_hook(lambda _m, _i, out, i=i: self.h.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))

    @torch.inference_mode()
    def run(self, model, tok, text):
        self.h.clear()
        ids = tok(text, return_tensors="pt").to(model.device)
        logits = model(**ids).logits[0].float()
        n = ids["input_ids"].shape[1]
        hs = []
        for i in sorted(self.h):
            x = self.h[i]
            x = x[0] if x.dim() == 3 else x
            if x.shape[0] != n:
                raise RuntimeError(f"第 {i - 1} 层只给出 {x.shape[0]}/{n} 个 token，无法比较各层")
            hs.append(x.float().cpu())
        sur = -torch.log_softmax(logits[:-1], -1).gather(1, ids["input_ids"][0, 1:, None].to(logits.device))[:, 0].cpu()
        return torch.stack(hs), torch.cat([sur.new_zeros(1), sur])          # [层, token, d], [token]


def pooled(h, sur, bos):
    """问题正文 = 去掉 <bos> 和末尾换行符。返回 [取法, 层, d]。"""
    body = slice(1 if bos else 0, h.shape[1] - 1)
    w = sur[body].clamp_min(1e-3)
    return torch.stack([h[:, -1], h[:, body].mean(1), (h[:, body] * w[None, :, None]).sum(1) / w.sum()])


def collect(model, tok, groups):
    tap, t0 = Tap(model), time.time()
    bos = tok("a")["input_ids"][0] == tok.bos_token_id
    bg_plain = [tap.run(model, tok, t)[0][:, 1:] for t in H.load_key_white_texts("")[0]]
    chat = [tap.run(model, tok, H.build_prompt(tok, q)) for q in H.DEFAULT_NEUTRAL_QA_CORPUS]
    out = {"plain": torch.cat(bg_plain, 1), "chat": torch.cat([h[:, 1:] for h, _ in chat], 1),
           "neutral": torch.stack([pooled(h, s, bos) for h, s in chat])}
    for g, qs in groups.items():
        out[g] = torch.stack([pooled(*tap.run(model, tok, H.build_prompt(tok, q)), bos) for q in qs])    # [题, 取法, 层, d]
    n = len(bg_plain) + len(chat) + sum(map(len, groups.values()))
    print(f"前向 {n} 次，{time.time() - t0:.0f} 秒；共 {out['plain'].shape[0] - 1} 层", flush=True)
    return out


def layer_space(X, layer, dev):
    """这一层的白化 + 零空间投影，全部只用中性语料。"""
    plain, chat = X["plain"][layer].to(dev).float(), X["chat"][layer].to(dev).float()
    mu = plain.mean(0)
    _, s, vh = torch.linalg.svd(plain - mu, full_matrices=False)
    var = s * s / max(1, len(plain) - 1)
    lam = max(1e-6, WHITE_RIDGE * float(var.sum()) / plain.shape[1])
    c = (var + lam) ** -WHITE_POWER - lam ** -WHITE_POWER
    white = lambda z: lam ** -WHITE_POWER * z + (z @ vh.t() * c) @ vh
    unit = lambda z: z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    _, _, u = torch.linalg.svd(unit(white(torch.cat([plain, chat]) - mu)), full_matrices=False)
    u = u[:NULL_R]
    drop = lambda k: k - (k @ u.t()) @ u
    return lambda z, center: drop(unit(white(z.to(dev).float() - (mu if center is None else center.to(dev).float()))))


def respond(kt, ks):
    """RLS 闭式等价：对 40 条事实的 one-hot 响应。"""
    return kt @ ks.t() @ torch.linalg.inv(ks @ ks.t() + LAM * torch.eye(len(ks), device=ks.device))


def auc(p, n):
    return float(((p[:, None] > n[None]).float() + 0.5 * (p[:, None] == n[None]).float()).mean())


def judge(Y, gold, neg, th):
    ok = (Y.argmax(1) == gold)
    r = {"para": float((ok & (Y.max(1).values >= th)).float().mean()), **{k: float((v < th).float().mean()) for k, v in neg.items()}}
    return min(r.values()), r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="new_facts.jsonl")
    ap.add_argument("--retention", default="retention.jsonl")
    ap.add_argument("--confirm-dir", default=".")
    ap.add_argument("--results", required=True)
    ap.add_argument("--from-cache", action="store_true", help="复用上次存下的 .pt，不再加载模型")
    a = ap.parse_args()
    cd = lambda n: H.load_jsonl(os.path.join(a.confirm_dir, n))
    facts, dev = H.load_jsonl(a.data) + cd("confirm_facts_B.jsonl"), cd("probe_dev.jsonl")
    old = [r["question"] for r in H.load_jsonl(a.retention) + cd("confirm_ret60.jsonl")]
    row = {r["id"]: i for i, r in enumerate(facts)}
    pick = lambda kind: [r for r in dev if r["kind"] == kind]
    groups = {"store": [r["question"] for r in facts], **{k: [r["question"] for r in pick(k)] for k in ("para", "look", "attr")}, "old": old}
    cache = os.path.splitext(a.results)[0] + ".pt"
    os.makedirs(os.path.dirname(os.path.abspath(a.results)), exist_ok=True)
    if a.from_cache:
        X = torch.load(cache)
    else:
        print(f"加载基座 {a.model}（4-bit）……", flush=True)
        X = {k: v.bfloat16() if k in ("plain", "chat") else v for k, v in collect(*load_model(a.model), groups).items()}
        if not all(torch.isfinite(v).all() for v in X.values()):
            raise RuntimeError("隐状态里有 NaN/Inf，请把这行报错发回")
        torch.save(X, cache)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gold = torch.tensor([row[r["fact_id"]] for r in pick("para")], device=device)
    part = {k: torch.tensor([r["set"] == "A" for r in pick(k)], device=device) for k in ("para", "look", "attr")}
    part["old"] = torch.arange(len(old), device=device) % 2 == 0
    n_layer, table = X["plain"].shape[0], []
    for L in range(n_layer):
        space = layer_space(X, L, device)
        for p, pool in enumerate(POOLS):
            center = None if pool == "last" else X["neutral"][:, p, L].float().mean(0)
            K = {g: space(X[g][:, p, L], center) for g in groups}
            Y = {g: respond(K[g], K["store"]) for g in groups}
            top = {g: Y[g].max(1).values for g in ("look", "attr", "old")}
            hit = Y["para"].gather(1, gold[:, None])[:, 0]
            half = lambda s: (Y["para"][part["para"] == s], gold[part["para"] == s], {g: top[g][part[g] == s] for g in top})
            ths = torch.cat([hit, *top.values()]).unique()
            best, th = max((judge(*half(True), float(t))[0], float(t)) for t in ths)
            sb, db = judge(*half(False), th)
            table.append({"layer": L - 1, "pool": pool, "th": round(th, 4), "score_A": round(best, 3), "score_B": round(sb, 3),
                          "detail_A": {k: round(v, 3) for k, v in judge(*half(True), th)[1].items()}, "detail_B": {k: round(v, 3) for k, v in db.items()},
                          "top1": round(float((Y["para"].argmax(1) == gold).float().mean()), 3),
                          "auc": {g: round(auc(hit, top[g]), 3) for g in top},
                          "mean_resp": {"para": round(float(hit.mean()), 3), **{g: round(float(v.mean()), 3) for g, v in top.items()}}})
    now = next(t for t in table if t["layer"] == n_layer - 1 - 4 and t["pool"] == "last")
    ranked = sorted(table, key=lambda t: (-t["score_A"], -t["auc"]["look"]))
    win = ranked[0]
    verdict = next(msg for line, msg in LINES if win["score_B"] >= line)
    show = lambda tag, t: print(f"{tag} 第{t['layer']:>2}层 {t['pool']:4s} | A {t['score_A']:.0%} B {t['score_B']:.0%} | 换问法找对 {t['top1']:.0%} | "
                                f"AUC 对陌生 {t['auc']['look']:.2f} 对错属性 {t['auc']['attr']:.2f} 对旧题 {t['auc']['old']:.2f}")
    print("\n=== 键位置探针（AUC：1 = 完全分开，0.5 = 分不清，<0.5 = 反了） ===")
    show("现状 ", now)
    for i, t in enumerate(ranked[:8]):
        show(f"第{i + 1}名", t)
    print("\n各取法里对陌生实体分得最开的一层：")
    for pool in POOLS:
        show("     ", max((t for t in table if t["pool"] == pool), key=lambda t: t["auc"]["look"]))
    print(f"\n判读（B 组 {win['score_B']:.0%}）：{verdict}")
    with open(a.results, "w", encoding="utf-8") as f:
        json.dump({"version": VERSION, "model": a.model, "sha256": {n: H.file_sha256(p) for n, p in (("probe", __file__), ("harness_v514", H.__file__), ("dev", os.path.join(a.confirm_dir, "probe_dev.jsonl")))},
                   "n": {g: len(q) for g, q in groups.items()}, "lines": LINES, "current": now, "winner": win, "verdict": verdict, "table": table}, f, ensure_ascii=False, indent=1)
    print(f"已写 {a.results}（发我这个）；{cache} 是本地缓存（约 0.4 GB），不用发，看完可删")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
