# -*- coding: utf-8 -*-
"""Season 4 Exp04 (offline): top-k re-ranking + abstention calibration.

Uses the cached pooled features (s4_exp02_extract_features.py output)
and a trained addresser checkpoint.  No GPU/model needed.

Part A - re-ranker: the addresser retrieves top-K candidates; a small
MLP (trained on train-split candidates only) re-scores each
(query, fact) pair from pooled-feature interactions
[query*fact, |query-fact|] (standardized).  Reports val/test R@1
before vs after re-ranking, by query type.  Production integration
(would require storing pooled fact vectors in slots) happens only if
this shows a clear gain.

Part B - abstention: grid-search (tau, delta) for StreamMemory.decide
on VAL (positives = exact/paraphrase/partial_name, negatives =
unknown_negative), then report the chosen operating point on TEST
alongside (0,0) and the best delta-only point.  Sibling-negatives are
excluded here for the same reason as in the trainer (in static splits
their forbidden fact is in memory).

Part C - abstention on reranker softmax prob + logit margin.
Part D - abstention on the absolute top rerank logit (match quality;
softmax prob only measures candidate competition).  Both choose the
operating point on VAL and report it on TEST.

Sibling handling (v4/v5, NOT adopted): Part A reports the sibling-leak
rate (sibling_negative queries whose top-1 is the confusable sibling
fact) before vs after re-ranking.  An optional hinge term
(--sibling-weight, default 0.0 = off) pushes the confusable candidate's
logit below the best other candidate (confusable AND forbidden masked
out of best-other).  Tried at weights 1 and 3 (v4: forbidden not masked;
v5: masked): stream leak stayed 12-13/171 while exact/paraphrase each
lost ~1-3 points, so the default is OFF and production re-ranking is
positives-only CE (identical to the pre-v4 re-ranker at the same seed).
Root cause of the failure: mean-pooled pair features barely encode the
suffix mismatch that distinguishes the confusable sibling, so pushing
its logit down mostly damages entity-overlap evidence.

Examples:
    python s4_exp04_rerank_abstain.py
    python s4_exp04_rerank_abstain.py --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --epochs 40
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s4_exp02_train_addresser import _load_jsonl, choose_tau_delta, sibling_sets


def _load_split(data, split, pool):
    qtypes = [str(x) for x in data[f"{split}_query_type"]]
    nq = len(qtypes)

    def _idx_arr(key):
        if f"{split}_{key}" in data:
            return data[f"{split}_{key}"].astype("int64")
        return np.full(nq, -1, dtype=np.int64)  # old caches without the array

    return {
        "facts": data[f"{split}_fact_{pool}"].astype("float32"),
        "queries": data[f"{split}_query_{pool}"].astype("float32"),
        "gold": data[f"{split}_query_gold_idx"].astype("int64"),
        "forb": _idx_arr("query_forbidden_idx"),
        "conf": _idx_arr("query_confusable_idx"),
        "qtypes": qtypes,
        "fact_ids": [str(x) for x in data[f"{split}_fact_ids"]],
    }


def _topk_candidates(fact_keys, query_keys, gold, k):
    import numpy as np
    sims = query_keys @ fact_keys.T
    order = np.argsort(-sims, axis=1)[:, :k]
    return sims, order


def _pair_features(q_std, f_std):
    import numpy as np
    prod = q_std * f_std
    diff = np.abs(q_std - f_std)
    return np.concatenate([prod, diff], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join("results_s4", "exp02_features_aug.npz"))
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts_aug.jsonl"))
    ap.add_argument("--addresser-ckpt", default=os.path.join("results_s4", "exp02_addr_aug_dense.pt"))
    ap.add_argument("--pool", choices=["mean", "last"], default="mean")
    ap.add_argument("--topk-cand", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-queries", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sibling-weight", type=float, default=0.0,
                    help="weight of the sibling-hinge loss on sibling_negative "
                         "train queries; tried at 1/3 in v4/v5 (leak unchanged, "
                         "accuracy down) -- default 0 = positives-only training")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--out-metrics", default=os.path.join("results_s4", "exp04_rerank_abstain_metrics.json"))
    ap.add_argument("--out-reranker", default=os.path.join("results_s4", "exp04_reranker.pt"))
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from s4_addresser import RerankerMLP, _load_checkpoint_file, build_projection

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = np.load(args.features, allow_pickle=False)
    payload = _load_checkpoint_file(args.addresser_ckpt)
    config = payload["config"]
    proj = build_projection(config)
    proj.load_state_dict(payload["state_dict"])
    proj.eval()
    feat_mean = np.array(config["feat_mean"], dtype=np.float32)
    feat_std = np.array(config["feat_std"], dtype=np.float32)

    all_facts = _load_jsonl(args.facts)
    facts_by_slot = {f["slot_id"]: f for f in all_facts}

    splits = {}
    for split in ("train", "val", "test"):
        if f"{split}_fact_ids" not in data:
            continue
        s = _load_split(data, split, args.pool)
        with torch.no_grad():
            s["fact_keys"] = proj(torch.tensor(s["facts"])).numpy()
            s["query_keys"] = proj(torch.tensor(s["queries"])).numpy()
        s["fact_std"] = (s["facts"] - feat_mean) / np.where(feat_std == 0, 1.0, feat_std)
        s["query_std"] = (s["queries"] - feat_mean) / np.where(feat_std == 0, 1.0, feat_std)
        s["sib_sets"] = sibling_sets([facts_by_slot[x] for x in s["fact_ids"]])
        sims, order = _topk_candidates(s["fact_keys"], s["query_keys"], s["gold"], args.topk_cand)
        s["cand_sims"], s["cand_order"] = sims, order
        splits[split] = s

    if "train" not in splits or "val" not in splits:
        raise SystemExit("features must contain train and val splits")

    def base_r1(split):
        s = splits[split]
        full_order = np.argsort(-(s["query_keys"] @ s["fact_keys"].T), axis=1)
        out = {}
        for qt in ("exact", "paraphrase", "partial_name"):
            sel = [i for i in range(len(s["qtypes"])) if s["qtypes"][i] == qt and s["gold"][i] >= 0]
            out[qt] = float(np.mean([full_order[i][0] == s["gold"][i] for i in sel])) if sel else 0.0
        return out

    # ---------- Part A: re-ranker ----------
    tr = splits["train"]
    pos_q = [i for i in range(len(tr["qtypes"]))
             if tr["gold"][i] >= 0 and tr["qtypes"][i] in ("exact", "paraphrase", "partial_name")
             and tr["gold"][i] in set(tr["cand_order"][i].tolist())]
    print(f"[rerank] train queries with gold in top-{args.topk_cand}: {len(pos_q)}")

    # sibling-negative train queries whose confusable fact is in the
    # candidate set: hinge pushes its logit below the best other
    # candidate (the production pick must not be the confusable sibling).
    sib_q = []  # (query idx, confusable pos, forbidden pos or -1)
    for i in range(len(tr["qtypes"])):
        if tr["qtypes"][i] != "sibling_negative" or tr["conf"][i] < 0:
            continue
        cand = tr["cand_order"][i].tolist()
        if tr["conf"][i] in cand:
            fpos = cand.index(tr["forb"][i]) if tr["forb"][i] in cand else -1
            sib_q.append((i, cand.index(tr["conf"][i]), fpos))
    print(f"[rerank] train sibling_negative queries with confusable in top-{args.topk_cand}: "
          f"{len(sib_q)} (sibling_weight={args.sibling_weight})")

    # pair-feature standardization stats over train candidates (streaming)
    dim2 = tr["fact_std"].shape[1] * 2
    cnt = 0
    ssum = np.zeros(dim2, dtype=np.float64)
    ssq = np.zeros(dim2, dtype=np.float64)
    for qi in pos_q:
        pf = _pair_features(tr["query_std"][qi][None, :].repeat(args.topk_cand, axis=0),
                            tr["fact_std"][tr["cand_order"][qi]])
        ssum += pf.sum(axis=0)
        ssq += (pf.astype(np.float64) ** 2).sum(axis=0)
        cnt += len(pf)
    pf_mean = (ssum / max(1, cnt)).astype(np.float32)
    pf_std = np.sqrt(np.maximum(ssq / max(1, cnt) - pf_mean.astype(np.float64) ** 2, 0)).astype(np.float32)
    pf_std = np.where(pf_std == 0, 1.0, pf_std)

    model = RerankerMLP(dim2, args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    pf_mean_t = torch.tensor(pf_mean)
    pf_std_t = torch.tensor(pf_std)

    def pair_batch(split, qidxs):
        s = splits[split]
        feats, targets = [], []
        for qi in qidxs:
            cand = s["cand_order"][qi]
            pf = _pair_features(s["query_std"][qi][None, :].repeat(len(cand), axis=0),
                                s["fact_std"][cand])
            feats.append(pf)
            targets.append(int(np.where(cand == s["gold"][qi])[0][0]) if s["gold"][qi] in cand else -1)
        x = torch.tensor(np.stack(feats), dtype=torch.float32)
        x = (x - pf_mean_t) / pf_std_t.clamp_min(1e-6)
        return x, torch.tensor(targets)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = pos_q[:]
        random.shuffle(perm)
        tot = 0.0
        for b0 in range(0, len(perm), args.batch_queries):
            batch = perm[b0:b0 + args.batch_queries]
            x, tgt = pair_batch("train", batch)
            logits = model(x)
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(batch)
        sib_tot = 0.0
        if args.sibling_weight > 0 and sib_q:
            sperm = sib_q[:]
            random.shuffle(sperm)
            for b0 in range(0, len(sperm), args.batch_queries):
                chunk = sperm[b0:b0 + args.batch_queries]
                x, _ = pair_batch("train", [c[0] for c in chunk])
                logits = model(x)
                cpos = torch.tensor([c[1] for c in chunk])
                conf_logit = logits[torch.arange(len(chunk)), cpos]
                masked = logits.clone()
                masked[torch.arange(len(chunk)), cpos] = -1e9
                # Exclude the forbidden fact too: in static splits it sits
                # in the candidate pool and is the trivial best-other, but
                # in the stream it is absent (not yet written) -- the
                # confusable must lose to stranger facts, not just to it.
                for j, (_, _, fpos) in enumerate(chunk):
                    if fpos >= 0:
                        masked[j, fpos] = -1e9
                best_other = masked.max(dim=1).values
                loss_sib = F.softplus(conf_logit - best_other).mean()
                opt.zero_grad()
                (args.sibling_weight * loss_sib).backward()
                opt.step()
                sib_tot += float(loss_sib) * len(chunk)
        if epoch == 1 or epoch % 10 == 0:
            print(f"[rerank epoch {epoch}] loss={tot / max(1, len(pos_q)):.4f} "
                  f"sib_loss={sib_tot / max(1, len(sib_q)):.4f} dt={time.time() - t0:.1f}s", flush=True)

    def reranked_r1(split):
        s = splits[split]
        model.eval()
        out = {}
        with torch.no_grad():
            for qt in ("exact", "paraphrase", "partial_name"):
                sel = [i for i in range(len(s["qtypes"])) if s["qtypes"][i] == qt and s["gold"][i] >= 0]
                if not sel:
                    out[qt] = 0.0
                    continue
                hits = 0
                for b0 in range(0, len(sel), 256):
                    batch = sel[b0:b0 + 256]
                    x, _ = pair_batch(split, batch)
                    picked = s["cand_order"][batch][np.arange(len(batch)), torch.argmax(model(x), dim=1).numpy()]
                    hits += int(np.sum(picked == s["gold"][batch]))
                out[qt] = hits / len(sel)
        return out

    def sibling_leak(split):
        """Fraction of sibling_negative queries whose top-1 is the
        confusable sibling fact, before vs after re-ranking."""
        s = splits[split]
        idxs = [i for i in range(len(s["qtypes"]))
                if s["qtypes"][i] == "sibling_negative" and s["conf"][i] >= 0]
        if not idxs:
            return {"n": 0, "base": None, "reranked": None}
        with torch.no_grad():
            sims = s["query_keys"] @ s["fact_keys"].T
            base_hits = float(np.mean([int(np.argmax(sims[i])) == s["conf"][i] for i in idxs]))
            model.eval()
            hits = 0
            for b0 in range(0, len(idxs), 256):
                batch = idxs[b0:b0 + 256]
                x, _ = pair_batch(split, batch)
                picked = s["cand_order"][batch][np.arange(len(batch)), torch.argmax(model(x), dim=1).numpy()]
                hits += int(np.sum(picked == s["conf"][batch]))
            rr_hits = hits / len(idxs)
        return {"n": len(idxs), "base": base_hits, "reranked": rr_hits}

    rerank_res = {}
    print("\n===== re-ranker (addresser top-K -> MLP) =====")
    for split in ("val", "test"):
        if split not in splits:
            continue
        b = base_r1(split)
        rr = reranked_r1(split)
        lk = sibling_leak(split)
        rerank_res[split] = {"base": b, "reranked": rr, "sibling_leak": lk}
        print(f"--- {split} ---")
        for qt in ("exact", "paraphrase", "partial_name"):
            print(f"  {qt:13s} addresser R@1={b[qt]:.3f} -> reranked R@1={rr[qt]:.3f}")
        if lk["n"]:
            print(f"  {'sibling_leak':13s} n={lk['n']} addresser={lk['base']:.3f} -> reranked={lk['reranked']:.3f}")

    # ---------- Part B: abstention calibration ----------
    def operating_point(split, tau, delta):
        s = splits[split]
        sims = s["query_keys"] @ s["fact_keys"].T
        order = np.argsort(-sims, axis=1)
        pos = [i for i in range(len(s["qtypes"])) if s["gold"][i] >= 0 and s["qtypes"][i] in ("exact", "paraphrase", "partial_name")]
        neg = [i for i in range(len(s["qtypes"])) if s["qtypes"][i] == "unknown_negative"]

        def acc(i):
            top = order[i][0]
            second = sims[i][order[i][1]] if sims.shape[1] > 1 else 0.0
            return sims[i][top] >= tau and (sims[i][top] - second) >= delta, top

        corr = wrong = 0
        for i in pos:
            a, top = acc(i)
            if a and top == s["gold"][i]:
                corr += 1
            elif a:
                wrong += 1
        neg_acc = sum(1 for i in neg if acc(i)[0])
        return {"correct_accept": corr / max(1, len(pos)), "wrong_accept_pos": wrong / max(1, len(pos)),
                "neg_accept": neg_acc / max(1, len(neg))}

    vs = splits["val"]
    vs_sims = vs["query_keys"] @ vs["fact_keys"].T
    vs_order = np.argsort(-vs_sims, axis=1)
    tau_star, delta_star, tau_info = choose_tau_delta(
        vs_sims, vs_order, vs["gold"], vs["qtypes"])
    # delta-only best on val (tau=0 forced via grid restricted here manually)
    best_delta_only = None
    for delta in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15):
        op = operating_point("val", 0.0, delta)
        j = op["correct_accept"] - op["wrong_accept_pos"] - op["neg_accept"]
        if best_delta_only is None or j > best_delta_only[0]:
            best_delta_only = (j, delta, op)

    abstain = {
        "val_chosen_tau_delta": {"tau": tau_star, "delta": delta_star, "val_J": tau_info.get("J")},
        "delta_only_val": {"delta": best_delta_only[1], "val_J": best_delta_only[0]},
        "test_at_0_0": operating_point("test", 0.0, 0.0) if "test" in splits else None,
        "test_at_val_tau_delta": operating_point("test", tau_star, delta_star) if "test" in splits else None,
        "test_at_delta_only": operating_point("test", 0.0, best_delta_only[1]) if "test" in splits else None,
    }
    print("\n===== abstention (test operating points) =====")
    for k, v in abstain.items():
        if isinstance(v, dict) and "correct_accept" in v:
            print(f"  {k:22s} correct={v['correct_accept']:.3f} wrong_pos={v['wrong_accept_pos']:.3f} neg_accept={v['neg_accept']:.3f}")
    print(f"  val-chosen tau={tau_star:.4f} delta={delta_star}; delta-only delta={best_delta_only[1]}")

    # ---------- Part C: abstention on reranker confidence ----------
    def decision_rows(split):
        s = splits[split]
        model.eval()
        idxs = [i for i in range(len(s["qtypes"]))
                if (s["gold"][i] >= 0 and s["qtypes"][i] in ("exact", "paraphrase", "partial_name"))
                or s["qtypes"][i] == "unknown_negative"]
        rows = []
        with torch.no_grad():
            for b0 in range(0, len(idxs), 256):
                batch = idxs[b0:b0 + 256]
                x, _ = pair_batch(split, batch)
                logits = model(x).numpy()
                z = logits - logits.max(axis=1, keepdims=True)
                probs = np.exp(z)
                probs /= probs.sum(axis=1, keepdims=True)
                for j, qi in enumerate(batch):
                    cand = s["cand_order"][qi]
                    pick = int(np.argmax(logits[j]))
                    srt = np.sort(logits[j])[::-1]
                    rows.append({
                        "kind": "neg" if s["gold"][qi] < 0 else "pos",
                        "correct": bool(cand[pick] == s["gold"][qi]),
                        "prob": float(probs[j][pick]),
                        "logit": float(srt[0]),
                        "margin": float(srt[0] - srt[1]) if len(srt) > 1 else 0.0,
                    })
        return rows

    def op_from_rows(rows, p_tau, delta):
        pos = [r for r in rows if r["kind"] == "pos"]
        neg = [r for r in rows if r["kind"] == "neg"]
        corr = sum(1 for r in pos if r["correct"] and r["prob"] >= p_tau and r["margin"] >= delta)
        wrong = sum(1 for r in pos if not r["correct"] and r["prob"] >= p_tau and r["margin"] >= delta)
        nacc = sum(1 for r in neg if r["prob"] >= p_tau and r["margin"] >= delta)
        return {"correct_accept": corr / max(1, len(pos)), "wrong_accept_pos": wrong / max(1, len(pos)),
                "neg_accept": nacc / max(1, len(neg))}

    val_rows = decision_rows("val")
    all_probs = np.array([r["prob"] for r in val_rows])
    best_c = None
    for p_tau in sorted(set(np.percentile(all_probs, np.arange(0, 101, 5)).tolist())):
        for delta_c in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            op = op_from_rows(val_rows, float(p_tau), delta_c)
            j = op["correct_accept"] - op["wrong_accept_pos"] - op["neg_accept"]
            if best_c is None or j > best_c[0]:
                best_c = (j, float(p_tau), delta_c, op)
    abstain_reranker = {"val_chosen": {"p_tau": best_c[1], "delta_logit": best_c[2], "val_J": best_c[0]},
                        "val_at_chosen": best_c[3]}
    print(f"\n===== reranker-confidence abstention =====\n  val-chosen p_tau={best_c[1]:.3f} delta_logit={best_c[2]} J={best_c[0]:.3f}")
    if "test" in splits:
        test_rows = decision_rows("test")
        abstain_reranker["test_at_0"] = op_from_rows(test_rows, 0.0, 0.0)
        abstain_reranker["test_at_val_chosen"] = op_from_rows(test_rows, best_c[1], best_c[2])
        for k in ("test_at_0", "test_at_val_chosen"):
            v = abstain_reranker[k]
            print(f"  {k:20s} correct={v['correct_accept']:.3f} wrong_pos={v['wrong_accept_pos']:.3f} neg_accept={v['neg_accept']:.3f}")
    abstain["reranker_confidence"] = abstain_reranker

    # ---------- Part D: abstention on absolute top-logit ----------
    # Softmax prob over candidates measures candidate competition, not
    # query-fact match: an unknown query can still produce prob ~1 for
    # its best lookalike.  The absolute top logit is the match-quality
    # signal; test whether a VAL-chosen logit threshold transfers.
    def op_from_logit(rows, logit_tau):
        pos = [r for r in rows if r["kind"] == "pos"]
        neg = [r for r in rows if r["kind"] == "neg"]
        corr = sum(1 for r in pos if r["correct"] and r["logit"] >= logit_tau)
        wrong = sum(1 for r in pos if not r["correct"] and r["logit"] >= logit_tau)
        nacc = sum(1 for r in neg if r["logit"] >= logit_tau)
        return {"correct_accept": corr / max(1, len(pos)),
                "wrong_accept_pos": wrong / max(1, len(pos)),
                "neg_accept": nacc / max(1, len(neg))}

    def logit_stats(rows, label):
        out = {}
        for name, sel in (("pos_correct", [r["logit"] for r in rows if r["kind"] == "pos" and r["correct"]]),
                          ("pos_wrong", [r["logit"] for r in rows if r["kind"] == "pos" and not r["correct"]]),
                          ("neg", [r["logit"] for r in rows if r["kind"] == "neg"])):
            if sel:
                a = np.array(sel)
                out[name] = {"n": len(sel), "p10": float(np.percentile(a, 10)),
                             "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}
        print(f"  top-logit[{label}] " + "  ".join(
            f"{k}: med={v['median']:.1f} p10={v['p10']:.1f} p90={v['p90']:.1f}" for k, v in out.items()))
        return out

    def best_logit_tau(rows):
        cand = sorted(set(np.percentile([r["logit"] for r in rows],
                                        np.arange(0, 101, 5)).tolist()))
        best = None
        for lt in cand:
            op = op_from_logit(rows, float(lt))
            j = op["correct_accept"] - op["wrong_accept_pos"] - op["neg_accept"]
            if best is None or j > best[0]:
                best = (j, float(lt), op)
        return best

    val_logits_str = logit_stats(val_rows, "val")
    best_d = best_logit_tau(val_rows)
    abstain_logit = {"val_chosen": {"logit_tau": best_d[1], "val_J": best_d[0]},
                     "val_at_chosen": best_d[2], "val_logit_stats": val_logits_str}
    print(f"\n===== logit-threshold abstention =====\n  val-chosen logit_tau={best_d[1]:.2f} J={best_d[0]:.3f}")
    if "test" in splits:
        test_rows_d = decision_rows("test")
        abstain_logit["test_logit_stats"] = logit_stats(test_rows_d, "test")
        abstain_logit["test_at_accept_all"] = op_from_logit(test_rows_d, -1e18)
        abstain_logit["test_at_val_chosen"] = op_from_logit(test_rows_d, best_d[1])
        # diagnostic ceiling only: threshold chosen on test itself (not usable)
        bb = best_logit_tau(test_rows_d)
        abstain_logit["test_oracle_best_DIAGNOSTIC"] = {"logit_tau": bb[1], "J": bb[0], "op": bb[2]}
        for k in ("test_at_accept_all", "test_at_val_chosen"):
            v = abstain_logit[k]
            print(f"  {k:24s} correct={v['correct_accept']:.3f} wrong_pos={v['wrong_accept_pos']:.3f} neg_accept={v['neg_accept']:.3f}")
        v = abstain_logit["test_oracle_best_DIAGNOSTIC"]
        print(f"  test-oracle-best (diagnostic) tau={v['logit_tau']:.2f} J={v['J']:.3f} "
              f"correct={v['op']['correct_accept']:.3f} neg={v['op']['neg_accept']:.3f}")
    abstain["logit_threshold"] = abstain_logit

    # save reranker checkpoint for production use (StreamMemory --reranker)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_reranker)), exist_ok=True)
    torch.save({
        "config": {"in_dim": int(dim2), "hidden": args.hidden, "dropout": 0.2,
                   "pf_mean": [float(v) for v in pf_mean], "pf_std": [float(v) for v in pf_std],
                   "feat_mean": [float(v) for v in feat_mean], "feat_std": [float(v) for v in feat_std],
                   "pool": args.pool, "topk_cand": args.topk_cand},
        "state_dict": model.state_dict(),
        "metrics": {"rerank": rerank_res, "abstention": abstain},
    }, args.out_reranker)
    print(f"[saved] {args.out_reranker}")

    metrics = {"rerank": rerank_res, "abstention": abstain,
               "addresser_ckpt": args.addresser_ckpt, "topk_cand": args.topk_cand,
               "rerank_epochs": args.epochs, "sibling_weight": args.sibling_weight,
               "elapsed_sec": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_metrics)), exist_ok=True)
    with open(args.out_metrics, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out_metrics}")


if __name__ == "__main__":
    main()
