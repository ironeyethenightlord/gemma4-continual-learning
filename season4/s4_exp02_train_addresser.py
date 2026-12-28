# -*- coding: utf-8 -*-
"""Season 4 Exp02 step 2: train the learned addresser offline.

Reads the frozen-feature cache from s4_exp02_extract_features.py and
trains SparseProjection (Linear -> ReLU -> TopK -> L2) with InfoNCE:
positives are gold facts, candidates are in-batch facts plus hard
negatives (same-family/same-attr sibling, same-entity/wrong-attr).

Several sparsity levels are trained (requested --topk, out_dim//2, and
0 = no TopK masking, i.e. a plain learned dense projection) and the
global winner is picked on VAL only.  Sparsity is a hypothesis, not
an assumption: if the dense projection wins on val, that is the
reported result.

Model selection (pre-registered): among epochs whose VAL sibling
confusion <= 5%, pick the one maximizing mean VAL Recall@1 over
exact+paraphrase; if none qualifies, pick the lowest-confusion epoch
(tie: higher Recall@1).  Test split is touched only for final reporting.

Baselines reported side by side on val/test: dense cosine on raw
mean-pooled features (the Exp06 MeanPoolAddresser behaviour) and
mean-centered cosine.  The learned addresser must beat BOTH before it
is allowed anywhere near the stream runner.

tau/delta for StreamMemory.decide are chosen on VAL (positives =
exact/paraphrase/partial_name, negatives = unknown_negative;
sibling_negative rows are NOT used: in static splits their forbidden
fact is in memory, so abstain is not the correct label there).

Examples:
    python s4_exp02_train_addresser.py
    python s4_exp02_train_addresser.py --pool last --topk 32 --epochs 120
"""

import argparse
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _l2norm(x):
    import numpy as np
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.where(n == 0, 1.0, n)
    return x / n


def sibling_sets(split_facts):
    """fact idx -> set of same-family/same-attr/different-entity idxs."""
    out = []
    for i, f in enumerate(split_facts):
        s = {j for j, g in enumerate(split_facts)
             if j != i and g.get("family_id") == f.get("family_id")
             and g.get("attr") == f.get("attr") and g.get("entity") != f.get("entity")}
        out.append(s)
    return out


def evaluate(fact_keys, query_keys, gold_idx, qtypes, sib_sets):
    """Recall@1/5/10 by query type + sibling confusion. Pure numpy."""
    import numpy as np
    sims = query_keys @ fact_keys.T
    order = np.argsort(-sims, axis=1)
    res = {}
    for qt in ("exact", "paraphrase", "partial_name"):
        sel = [i for i in range(len(qtypes)) if qtypes[i] == qt and gold_idx[i] >= 0]
        if not sel:
            res[qt] = {"n": 0, "r1": 0.0, "r5": 0.0, "r10": 0.0}
            continue
        r1 = r5 = r10 = 0
        for i in sel:
            rank = int(np.where(order[i] == gold_idx[i])[0][0]) + 1
            r1 += rank == 1
            r5 += rank <= 5
            r10 += rank <= 10
        res[qt] = {"n": len(sel), "r1": r1 / len(sel), "r5": r5 / len(sel), "r10": r10 / len(sel)}
    conf_n = conf_k = 0
    conf_by_type = {}
    for i in range(len(qtypes)):
        if gold_idx[i] < 0 or qtypes[i] not in ("exact", "paraphrase", "partial_name"):
            continue
        sibs = sib_sets[gold_idx[i]] if gold_idx[i] < len(sib_sets) else set()
        if sibs:
            hit = int(order[i][0]) in sibs
            conf_n += 1
            conf_k += hit
            d = conf_by_type.setdefault(qtypes[i], {"n": 0, "k": 0})
            d["n"] += 1
            d["k"] += hit
    res["sibling_confusion"] = (conf_k / conf_n) if conf_n else 0.0
    res["sibling_confusion_n"] = conf_n
    res["sibling_confusion_by_type"] = {
        t: {"rate": (d["k"] / d["n"] if d["n"] else 0.0), "n": d["n"]}
        for t, d in conf_by_type.items()}
    res["mean_r1_exact_para"] = float(np.mean([
        res[t]["r1"] for t in ("exact", "paraphrase") if res[t]["n"] > 0])) if (
        res["exact"]["n"] or res["paraphrase"]["n"]) else 0.0
    return res, sims, order


def choose_tau_delta(sims, order, gold_idx, qtypes):
    """Grid-search (tau, delta) on VAL positives + unknown negatives."""
    import numpy as np
    pos = [i for i in range(len(qtypes)) if gold_idx[i] >= 0 and qtypes[i] in ("exact", "paraphrase", "partial_name")]
    neg = [i for i in range(len(qtypes)) if qtypes[i] == "unknown_negative"]
    if not pos or not neg:
        return 0.0, 0.0, {}
    tops = np.array([sims[i][order[i][0]] for i in pos + neg])
    margins = {i: float(sims[i][order[i][0]] - sims[i][order[i][1]]) if sims.shape[1] > 1 else 1.0
               for i in pos + neg}
    cand_tau = sorted(set(np.percentile(tops, np.arange(0, 101, 2)).tolist()))
    best = None
    for tau in cand_tau:
        for delta in (0.0, 0.01, 0.03, 0.05, 0.1):
            corr = wrong = 0
            for i in pos:
                if sims[i][order[i][0]] >= tau and margins[i] >= delta:
                    if order[i][0] == gold_idx[i]:
                        corr += 1
                    else:
                        wrong += 1
            neg_acc = sum(1 for i in neg
                          if sims[i][order[i][0]] >= tau and margins[i] >= delta)
            j = corr / len(pos) - wrong / len(pos) - neg_acc / len(neg)
            if best is None or j > best[0]:
                best = (j, tau, delta, {"correct_accept": corr / len(pos),
                                         "wrong_accept_pos": wrong / len(pos),
                                         "neg_accept": neg_acc / len(neg)})
    return float(best[1]), float(best[2]), {"J": float(best[0]), **best[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join("results_s4", "exp02_features.npz"))
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts.jsonl"))
    ap.add_argument("--pool", choices=["mean", "last"], default="mean")
    ap.add_argument("--out-dim", type=int, default=256)
    ap.add_argument("--topk", type=int, default=32,
                    help="first sparsity candidate; also tried span: out_dim//2 and 0 (dense)")
    ap.add_argument("--topk-list", default="",
                    help="comma-separated sparsity candidates to train (overrides --topk span), e.g. 0")
    ap.add_argument("--select-topk", type=int, default=-1,
                    help="force final selection to this trained topk's best epoch (-1 = val key)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hard-mode", choices=["family", "sibling1"], default="family",
                    help="family: all same-family facts are candidates per query (v2); "
                         "sibling1: one random sibling (v1)")
    ap.add_argument("--report-all-test", action="store_true",
                    help="diagnostic only: also report TEST metrics for every sparsity "
                         "config (selection still uses VAL only)")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--out-ckpt", default=os.path.join("results_s4", "exp02_addresser_best.pt"))
    ap.add_argument("--out-metrics", default=os.path.join("results_s4", "exp02_train_metrics.json"))
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    from s4_addresser import SparseProjection

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = np.load(args.features, allow_pickle=False)
    all_facts = _load_jsonl(args.facts)
    facts_by_slot = {f["slot_id"]: f for f in all_facts}

    splits = {}
    for split in ("train", "val", "test"):
        if f"{split}_fact_ids" not in data:
            continue
        fact_ids = [str(x) for x in data[f"{split}_fact_ids"]]
        split_facts = [facts_by_slot[s] for s in fact_ids]
        splits[split] = {
            "facts": np.array(data[f"{split}_fact_{args.pool}"], dtype=np.float32),
            "queries": np.array(data[f"{split}_query_{args.pool}"], dtype=np.float32),
            "gold": np.array(data[f"{split}_query_gold_idx"]),
            "qtypes": [str(x) for x in data[f"{split}_query_type"]],
            "split_facts": split_facts,
            "sib_sets": sibling_sets(split_facts),
        }
    if "train" not in splits or "val" not in splits:
        raise SystemExit("features file must contain train and val splits")
    in_dim = splits["train"]["facts"].shape[1]

    tr_all = np.concatenate([splits["train"]["facts"], splits["train"]["queries"]], axis=0)
    feat_mean = tr_all.mean(axis=0)
    feat_std = tr_all.std(axis=0)
    feat_std = np.where(feat_std == 0, 1.0, feat_std)

    def dense_keys(split, centered):
        fk = splits[split]["facts"].copy()
        qk = splits[split]["queries"].copy()
        if centered:
            fk = fk - feat_mean
            qk = qk - feat_mean
        return _l2norm(fk), _l2norm(qk)

    baselines = {}
    for name, centered in (("dense_meanpool", False), ("centered_cosine", True)):
        baselines[name] = {}
        for split in ("val", "test"):
            if split not in splits:
                continue
            fk, qk = dense_keys(split, centered)
            res, _, _ = evaluate(fk, qk, splits[split]["gold"], splits[split]["qtypes"], splits[split]["sib_sets"])
            baselines[name][split] = res

    tr = splits["train"]
    family_members = {}
    for j, g in enumerate(tr["split_facts"]):
        family_members.setdefault(g.get("family_id"), []).append(j)
    wrong_attr = {}
    for j, g in enumerate(tr["split_facts"]):
        for k, h in enumerate(tr["split_facts"]):
            if h.get("entity") == g.get("entity") and h.get("attr") != g.get("attr"):
                wrong_attr[j] = k
                break

    fact_x = torch.tensor(tr["facts"], dtype=torch.float32)
    pos_queries = [i for i in range(len(tr["qtypes"]))
                   if tr["gold"][i] >= 0 and tr["qtypes"][i] in ("exact", "paraphrase", "partial_name")]
    query_x = torch.tensor(tr["queries"][pos_queries], dtype=torch.float32)
    golds = [int(tr["gold"][i]) for i in pos_queries]

    def project(model, split):
        model.eval()
        with torch.no_grad():
            fk = model(torch.tensor(splits[split]["facts"], dtype=torch.float32)).numpy()
            qk = model(torch.tensor(splits[split]["queries"], dtype=torch.float32)).numpy()
        model.train()
        return fk, qk

    def selection_key(vm):
        if vm["sibling_confusion"] <= 0.05:
            return (1, vm["mean_r1_exact_para"], -vm["sibling_confusion"])
        return (0, -vm["sibling_confusion"], vm["mean_r1_exact_para"])

    def train_one(topk):
        torch.manual_seed(args.seed)
        model = SparseProjection(in_dim, args.out_dim, topk,
                                 feat_mean.tolist(), feat_std.tolist(), bias=False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best = None
        t0 = time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = list(range(len(pos_queries)))
            random.shuffle(perm)
            total_loss = 0.0
            for b0 in range(0, len(perm), args.batch_size):
                batch = perm[b0:b0 + args.batch_size]
                cand, seen = [], set()

                def _add(idx):
                    if idx is not None and idx >= 0 and idx not in seen:
                        seen.add(idx)
                        cand.append(idx)

                for qi in batch:
                    g = golds[qi]
                    _add(g)
                    if args.hard_mode == "family":
                        for j in family_members.get(tr["split_facts"][g].get("family_id"), []):
                            _add(j)
                    else:
                        sibs = tr["sib_sets"][g]
                        if sibs:
                            _add(random.choice(sorted(sibs)))
                    if g in wrong_attr:
                        _add(wrong_attr[g])
                cand_pos = {c: p for p, c in enumerate(cand)}
                q_proj = model(query_x[batch])
                c_proj = model(fact_x[torch.tensor(cand)])
                logits = (q_proj @ c_proj.T) / args.temperature
                targets = torch.tensor([cand_pos[golds[qi]] for qi in batch])
                loss = F.cross_entropy(logits, targets)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss) * len(batch)
            fk, qk = project(model, "val")
            vm, _, _ = evaluate(fk, qk, splits["val"]["gold"], splits["val"]["qtypes"], splits["val"]["sib_sets"])
            key = selection_key(vm)
            if best is None or key > best[0]:
                best = (key, epoch, copy.deepcopy(model.state_dict()), vm)
            if epoch == 1 or epoch % 20 == 0:
                print(f"[topk={topk} epoch {epoch}] loss={total_loss / max(1, len(pos_queries)):.4f} "
                      f"val R1-exact={vm['exact']['r1']:.3f} R1-para={vm['paraphrase']['r1']:.3f} "
                      f"sib_conf={vm['sibling_confusion']:.3f} dt={time.time() - t0:.1f}s", flush=True)
        return best

    if args.topk_list:
        cand_topks = [int(x) for x in args.topk_list.split(",") if x.strip() != ""]
    else:
        cand_topks = []
        for t in (args.topk, max(1, args.out_dim // 2), 0):
            if t not in cand_topks:
                cand_topks.append(t)

    per_config = {}
    config_states = {}
    config_best = {}
    global_best = None  # (key, topk, epoch, state_dict, val_metrics)
    t_start = time.time()
    for topk in cand_topks:
        key, epoch, state, vm = train_one(topk)
        per_config[str(topk)] = {"best_epoch": epoch, "val": vm}
        config_states[topk] = state
        config_best[topk] = (key, topk, epoch, state, vm)
        print(f"[config topk={topk}] best_epoch={epoch} val_mean_R1={vm['mean_r1_exact_para']:.3f} "
              f"sib_conf={vm['sibling_confusion']:.3f}", flush=True)
        if global_best is None or key > global_best[0]:
            global_best = (key, topk, epoch, state, vm)

    if args.select_topk >= 0:
        if args.select_topk not in config_best:
            raise SystemExit(f"--select-topk {args.select_topk} was not trained (candidates: {cand_topks})")
        print(f"[select] forced topk={args.select_topk} by --select-topk "
              f"(val key alone would have chosen topk={global_best[1]})")
        global_best = config_best[args.select_topk]
    _, sel_topk, best_epoch, best_state, _ = global_best
    model = SparseProjection(in_dim, args.out_dim, sel_topk,
                             feat_mean.tolist(), feat_std.tolist(), bias=False)
    model.load_state_dict(best_state)

    learned = {}
    for split in ("val", "test"):
        if split not in splits:
            continue
        fk, qk = project(model, split)
        res, sims, order = evaluate(fk, qk, splits[split]["gold"], splits[split]["qtypes"], splits[split]["sib_sets"])
        learned[split] = res

    fk, qk = project(model, "val")
    _, sims, order = evaluate(fk, qk, splits["val"]["gold"], splits["val"]["qtypes"], splits["val"]["sib_sets"])
    tau, delta, tau_info = choose_tau_delta(sims, order, splits["val"]["gold"], splits["val"]["qtypes"])

    config = {"in_dim": int(in_dim), "out_dim": args.out_dim, "topk": int(sel_topk), "bias": False,
              "pool": args.pool,
              "feat_mean": [float(v) for v in feat_mean], "feat_std": [float(v) for v in feat_std]}

    def _fmt(name, res):
        parts = []
        for qt in ("exact", "paraphrase", "partial_name"):
            r = res.get(qt, {})
            parts.append(f"{qt}:R1={r.get('r1', 0):.3f}/R5={r.get('r5', 0):.3f}(n={r.get('n', 0)})")
        return f"{name:18s} " + " ".join(parts) + f" sib_conf={res.get('sibling_confusion', 0):.3f}"

    per_config_test = {}
    if args.report_all_test and "test" in splits:
        print("[diagnostic] per-config TEST metrics (selection above used VAL only):")
        for topk in cand_topks:
            m_topk = SparseProjection(in_dim, args.out_dim, topk,
                                      feat_mean.tolist(), feat_std.tolist(), bias=False)
            m_topk.load_state_dict(config_states[topk])
            fk_t, qk_t = project(m_topk, "test")
            res_t, _, _ = evaluate(fk_t, qk_t, splits["test"]["gold"], splits["test"]["qtypes"],
                                   splits["test"]["sib_sets"])
            per_config_test[str(topk)] = res_t
            print(f"  topk={topk:<4d} test exact:R1={res_t['exact']['r1']:.3f} "
                  f"para:R1={res_t['paraphrase']['r1']:.3f} partial:R1={res_t['partial_name']['r1']:.3f} "
                  f"sib_conf={res_t['sibling_confusion']:.3f} "
                  f"by_type={ {t: round(v['rate'], 3) for t, v in res_t['sibling_confusion_by_type'].items()} }")

    print("\n===== Exp02 addresser comparison =====")
    for split in ("val", "test"):
        if split not in splits:
            continue
        print(f"--- {split} (n_facts={len(splits[split]['facts'])}) ---")
        for name in ("dense_meanpool", "centered_cosine"):
            if split in baselines.get(name, {}):
                print(" " + _fmt(name, baselines[name][split]))
        print(" " + _fmt("learned_sparse", learned[split]))
    print(f"[selected] topk={sel_topk} best_epoch={best_epoch} tau={tau:.4f} delta={delta} tau_info={tau_info}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    torch.save({"config": config, "state_dict": best_state,
                "metrics": {"baselines": baselines, "learned": learned,
                            "per_config_val": per_config, "per_config_test": per_config_test,
                            "best_epoch": best_epoch,
                            "selected_topk": sel_topk, "tau_info": tau_info},
                "tau": tau, "delta": delta}, args.out_ckpt)
    metrics = {"config_pool": args.pool, "out_dim": args.out_dim, "selected_topk": int(sel_topk),
               "per_config_val": per_config,
               "epochs": args.epochs, "best_epoch": best_epoch, "tau": tau, "delta": delta,
               "tau_info": tau_info, "baselines": baselines, "learned": learned,
               "per_config_test": per_config_test, "hard_mode": args.hard_mode,
               "weight_decay": args.weight_decay,
               "elapsed_sec": round(time.time() - t_start, 1)}
    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out_ckpt}\n[saved] {args.out_metrics}")


if __name__ == "__main__":
    main()
