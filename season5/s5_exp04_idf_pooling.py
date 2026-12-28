# -*- coding: utf-8 -*-
"""Season 5b Exp04: IDF-weighted pooling as a pre-MaxSim control.

WHY THIS BEFORE LATE INTERACTION
--------------------------------
S5a established two facts that point the same way:
  - removing the value span leaves R@1 unchanged (0.2934 -> 0.2934), i.e. that
    part of the pooled vector carries no ranking signal;
  - removing the same number of RANDOM tokens costs 9.1pp, i.e. the frozen
    projection is tightly calibrated to an equal-weight mean over exactly the
    tokens it saw.

And your S5a offline analysis found the top-1 error mode is not the same core
entity but a shared high-frequency SUFFIX (新站 / 扩建): R@1 0.204 / 0.254 vs
0.333 / 0.332 / 0.361 for 二号 / 二期 / none. Those tokens are shared by hundreds
of entities, so an equal-weight mean spends real vector budget on them.

The addresser structurally cannot fix this.  Its key is
    W . (1/T) sum_t h_t  =  (1/T) sum_t W h_t
i.e. the projection is applied AFTER the average, so W is shared by every token
and cannot down-weight a token by identity.  A token-identity weighting is
strictly more expressive.  IDF is the cheapest such weighting.

ARMS
----
  base    stored key                                        (control)
  vm      plain mean over non-value rows                    (S5a reference, known neutral)
  idf     IDF-weighted mean, all rows                       (weighting control)
  vmidf   IDF-weighted mean over non-value rows             (treatment)
  idfrand IDF weights PERMUTED across rows, same multiset   (negative control)

`idfrand` is the control that matters: if permuted weights gain as much as IDF
weights, the effect is "some non-uniform weighting", not "frequency information".

HONEST EXPECTATION, WRITTEN BEFORE THE RUN
------------------------------------------
The frozen projection is calibrated to an equal-weight mean.  rm lost 9.1pp for
departing from it.  So `idf` and `vmidf` may well LOSE points here for the same
reason, and that would NOT falsify the idea -- it would only show that a frozen
head cannot absorb the change.  The real test of IDF is Exp02-retrain:
re-extract features with `_pool` also returning the IDF-weighted vector, then
  python s4_exp02_train_addresser.py --features <npz> --facts <aug facts> --pool idf
That is documented in S5b_PREREG.md §4 and is the follow-up if this control
shows either a gain or a clean distribution-shift penalty.

IDF SOURCE
----------
`--idf-source stream` (default) computes document frequency over the 980 facts
currently in memory.  That is available at write time and uses no query and no
label, so it leaks nothing about the evaluation.  Do NOT use `train` here: the
新站 / 扩建 suffixes are test-only, unseen in train, so train-IDF would assign
them the maximum weight and do the opposite of what is intended.

USAGE
-----
  python s5_exp04_idf_pooling.py \
      --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt \
      --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt \
      --out results_s5/idf_1060.npz

  python s5_exp02_compare_rekey.py --rekey results_s5/idf_1060.npz --prereg idf \
      --match-cells type,age,attr --dump-per-query --out results_s5/compare_idf.json
"""

import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s5_exp01_rekey_value_masked import (          # noqa: E402
    _fact_text, _l2, _cos, _load_jsonl, _resolve, _value_row_mask,
)


# ---------------------------------------------------------------------------
def build_idf(tok, sentences, floor=1.0):
    """Smooth IDF over token ids: log((N+1)/(df+1)) + floor.

    Always positive, so it can be used directly as a weight.  Tokens that never
    appear (e.g. a suffix absent from the corpus) get the maximum weight -- which
    is why the corpus choice matters (see module docstring).
    """
    df = {}
    for s in sentences:
        ids = tok(_fact_text(s), add_special_tokens=False)["input_ids"]
        for tid in set(ids):
            df[tid] = df.get(tid, 0) + 1
    N = max(1, len(sentences))
    idf = {tid: math.log((N + 1.0) / (c + 1.0)) + floor for tid, c in df.items()}
    return idf, df, N


def idf_weight(tid, idf, default):
    return idf.get(int(tid), default)


def weighted_pool(arr, idx, w):
    """Weighted mean of arr[idx] with per-row weights w (aligned to idx)."""
    ws = np.asarray(w, dtype=np.float64)
    tot = ws.sum()
    if tot <= 0:
        return arr[idx].mean(axis=0)
    return (arr[idx] * (ws / tot)[:, None]).sum(axis=0)


def make_projector(addresser):
    """Mirror SparseProjection.forward so we can feed a 1-D pooled vector.

    Mirrors: standardize -> Linear -> ReLU -> TopK sparsify -> L2 normalize.
    A replication gate below checks it against encode_from_hidden on real
    hidden states; if they disagree, weighted pooling is not trustworthy.
    """
    import torch
    import torch.nn.functional as F

    m = addresser.model

    def proj(vec):
        with torch.no_grad():
            x = torch.tensor([list(map(float, vec))], dtype=torch.float32)
            x = (x - m.feat_mean) / m.feat_std.clamp_min(1e-6)
            h = torch.relu(m.linear(x))
            if 0 < m.topk < m.out_dim:
                kth = torch.topk(h, k=m.topk, dim=-1).values[:, -1:]
                h = torch.where(h >= kth, h, torch.zeros_like(h))
            return F.normalize(h, p=2, dim=-1, eps=1e-8)[0].tolist()

    return proj


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stream", default="")
    ap.add_argument("--facts", default="")
    ap.add_argument("--addresser", choices=["learned"], default="learned")
    ap.add_argument("--addresser-ckpt", default="results_s4/exp02_addr_aug_dense.pt")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--mode", choices=["kv", "text"], default="kv")
    ap.add_argument("--idf-source", choices=["stream", "train", "all"], default="stream")
    ap.add_argument("--out", default="results_s5/idf.npz")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--replication-min", type=float, default=0.99999,
                    help="median cos(projector(mean_pool), encode_from_hidden) required")
    args = ap.parse_args()

    stream_path = _resolve(args.stream, ["s4_stream_v2.jsonl",
                                        os.path.join("season4", "data", "s4_stream_v2.jsonl")], "stream")
    stream = _load_jsonl(stream_path)

    write_by_step, update_by_target = {}, {}
    for ev in stream:
        if ev.get("op") == "write":
            write_by_step[ev["step"]] = ev["fact_sentence"]
        elif ev.get("op") == "update" and ev.get("target_step") is not None:
            update_by_target[ev["target_step"]] = ev["fact_sentence"]

    # ---- model ------------------------------------------------------------
    from s4_stream_memory import StreamMemory, make_gemma_stream_memory, _mean_pool_list  # noqa: E402
    from s4_addresser import load_learned_addresser  # noqa: E402

    addresser = load_learned_addresser(args.addresser_ckpt)
    if addresser.config.get("pool", "mean") != "mean":
        print("[ABORT] addresser config pool=%r; weighted pooling assumes 'mean'"
              % addresser.config.get("pool"))
        return 1

    memory, model, tok, _stop = make_gemma_stream_memory(args.model_dir, addresser, mode=args.mode)
    encoder = memory.fact_encoder
    memory, written_end, _meta = StreamMemory.load_checkpoint(
        args.checkpoint, encoder, encoder, addresser, dequantize_fn=memory.dequantize_fn)
    targets = [s for s in memory.slots if s.active and s.key]
    if args.limit:
        targets = targets[: args.limit]
    print("[checkpoint] %s next_offset=%s active_slots=%d -> rekeying %d"
          % (args.checkpoint, written_end, memory.stats()["active_slots"], len(targets)))

    # ---- corpus / IDF -----------------------------------------------------
    def sentence_for(step):
        return update_by_target.get(step) or write_by_step.get(step)

    if args.idf_source == "stream":
        corpus = [sentence_for(s.created_step) for s in targets]
        corpus = [c for c in corpus if c]
    elif args.idf_source == "train":
        facts_path = _resolve(args.facts, ["s4_facts.jsonl",
                                          os.path.join("season4", "data", "s4_facts.jsonl")], "facts")
        corpus = [f["sentence"] for f in _load_jsonl(facts_path) if f.get("split") == "train"]
    else:
        facts_path = _resolve(args.facts, ["s4_facts_v2.jsonl", "s4_facts.jsonl",
                                          os.path.join("season4", "data", "s4_facts_v2.jsonl")], "facts")
        corpus = [f["sentence"] for f in _load_jsonl(facts_path) if f.get("sentence")]

    idf, df, N = build_idf(tok, corpus)
    default_w = math.log((N + 1.0) / 1.0) + 1.0
    print("[idf] corpus=%s  documents=%d  distinct tokens=%d  unseen-token weight=%.3f"
          % (args.idf_source, N, len(idf), default_w))

    # show the mechanism: which tokens get the least / most weight
    cnt = {}
    for s in corpus:
        for tid in tok(_fact_text(s), add_special_tokens=False)["input_ids"]:
            cnt[tid] = cnt.get(tid, 0) + 1
    def _show(ids, n=12):
        out = []
        for tid in ids[:n]:
            piece = tok.decode([tid])
            out.append("%s(%.2f,df=%d)" % (piece.replace("\n", "\\n"), idf.get(tid, default_w), cnt[tid]))
        return " ".join(out)

    # idf is a monotone DECREASING function of df, so "lowest weight" means the
    # MOST frequent tokens.  The first version sorted both lists by df ascending
    # and printed the identical line twice under two different labels.
    low_w = sorted(cnt, key=lambda t: (-cnt[t], t))     # most frequent -> lowest idf
    high_w = sorted(cnt, key=lambda t: (cnt[t], t))     # rarest        -> highest idf
    print("[idf] lowest-weight  (most frequent): %s" % _show(low_w))
    print("[idf] highest-weight (rarest)      : %s" % _show(high_w))
    assert low_w[0] != high_w[0], "lowest/highest weight lists are identical"

    # ---- replication gate -------------------------------------------------
    proj = make_projector(addresser)
    s0 = targets[0]
    h0 = encoder.encode_fact(sentence_for(s0.created_step)).hidden
    a0 = h0.detach().cpu().float().numpy()
    via_hidden = [float(v) for v in addresser.encode_from_hidden(h0)]
    via_pool = proj(a0.mean(axis=0))
    rep = _cos(via_hidden, via_pool)
    print("\n[replication] cos(projector(mean_pool), encode_from_hidden) = %.8f" % rep)
    if rep < args.replication_min:
        print("[ABORT] the replicated projection does not match encode_from_hidden.")
        print("        Weighted pooling would be built on a wrong forward path.")
        return 1
    print("[replication] OK -- weighted pooling is faithful to the production key")
    del h0, a0

    # ---- main loop --------------------------------------------------------
    rng = random.Random(args.seed)
    rec = {k: [] for k in ("slot_id", "created_step", "is_updated", "n_val_tok", "keep_ratio",
                           "cos_base_recomputed", "cos_base_vm", "cos_base_idf",
                           "cos_base_vmidf", "cos_base_idfrand",
                           "key_base", "key_vm", "key_idf", "key_vmidf", "key_idfrand",
                           "pooled_base", "pooled_vm", "pooled_idf", "pooled_vmidf", "pooled_idfrand")}
    shares = {"value": [], "nonvalue": []}

    for n, slot in enumerate(targets, 1):
        sent = sentence_for(slot.created_step)
        if not sent:
            continue
        enc = encoder.encode_fact(sent)
        hidden = enc.hidden
        arr = hidden.detach().cpu().float().numpy() if hasattr(hidden, "detach") else np.asarray(hidden)
        T, D = arr.shape

        ids = tok(_fact_text(sent), add_special_tokens=False)["input_ids"]
        if len(ids) != T:
            raise RuntimeError("token len %d != hidden rows %d for slot %s"
                               % (len(ids), T, slot.slot_id))
        vmask, _how = _value_row_mask(tok, _fact_text(sent), T)

        w_idf = np.array([idf_weight(t, idf, default_w) for t in ids], dtype=np.float64)
        w_perm = w_idf.copy()
        rng.shuffle(w_perm)                       # same multiset, random positions

        all_rows = list(range(T))
        keep_vm = [i for i in range(T) if not vmask[i]]

        key_base_re = _l2(proj(arr.mean(axis=0)))
        key_vm = _l2(proj(arr[keep_vm].mean(axis=0)))
        key_idf = _l2(proj(weighted_pool(arr, all_rows, w_idf)))
        key_vmidf = _l2(proj(weighted_pool(arr, keep_vm, [w_idf[i] for i in keep_vm])))
        key_idfrand = _l2(proj(weighted_pool(arr, all_rows, w_perm)))

        for name, key in (("vm", key_vm), ("idf", key_idf),
                          ("vmidf", key_vmidf), ("idfrand", key_idfrand)):
            rec["cos_base_%s" % name].append(_cos(key_base_re, key))

        rec["slot_id"].append(int(slot.slot_id))
        rec["created_step"].append(int(slot.created_step) if slot.created_step is not None else -1)
        rec["is_updated"].append(bool(slot.created_step in update_by_target))
        rec["n_val_tok"].append(int(vmask.sum()))
        rec["keep_ratio"].append(float(len(keep_vm)) / T)
        rec["cos_base_recomputed"].append(_cos(key_base_re, slot.key))
        rec["key_base"].append(key_base_re)
        rec["key_vm"].append(key_vm)
        rec["key_idf"].append(key_idf)
        rec["key_vmidf"].append(key_vmidf)
        rec["key_idfrand"].append(key_idfrand)
        rec["pooled_base"].append(slot.pooled if slot.pooled is not None else arr.mean(axis=0).tolist())
        rec["pooled_vm"].append(arr[keep_vm].mean(axis=0).tolist())
        rec["pooled_idf"].append(weighted_pool(arr, all_rows, w_idf).tolist())
        rec["pooled_vmidf"].append(weighted_pool(arr, keep_vm, [w_idf[i] for i in keep_vm]).tolist())
        rec["pooled_idfrand"].append(weighted_pool(arr, all_rows, w_perm).tolist())

        if vmask.any():
            shares["value"].append(float(w_idf[vmask].sum() / max(w_idf.sum(), 1e-9)))
        shares["nonvalue"].append(float(w_idf[~vmask].sum() / max(w_idf.sum(), 1e-9)))

        del hidden, arr
        if n % 100 == 0 or n == len(targets):
            print("  [idf-rekey] %d/%d" % (n, len(targets)), flush=True)

    cons = np.array(rec["cos_base_recomputed"], dtype=np.float32)
    print("\n[consistency] cos(recomputed mean key, stored key): median=%.7f min=%.7f n=%d"
          % (float(np.median(cons)), float(np.min(cons)), len(cons)))
    if float(np.median(cons)) < 0.9995:
        print("[ABORT] sentence recovery / text construction mismatch")
        return 1

    print("\n[geometry] how far each arm moves the key (1 - cos vs the mean key)")
    for name in ("vm", "idf", "vmidf", "idfrand"):
        c = 1.0 - np.array(rec["cos_base_%s" % name], dtype=np.float32)
        print("  %-8s median=%.4f  p10=%.4f  p90=%.4f" % (name, np.median(c), np.percentile(c, 10), np.percentile(c, 90)))
    print("  (S5a reference: vm 0.0968 and rm 0.0900 moved the key by the same amount,")
    print("   yet only rm lost points -- magnitude of movement says nothing about harm)")

    mass_idf = None
    if shares["value"]:
        mass_idf = float(np.mean(shares["value"]))
        # Under an equal-weight mean every token contributes 1/T of the vector,
        # so the value tokens' share is exactly the fraction of tokens they
        # occupy, i.e. 1 - keep_ratio.  The first version compared against
        # keep_ratio itself (the share of the NON-value tokens), which is wrong.
        mass_mean = 1.0 - float(np.mean(rec["keep_ratio"]))
        print("\n[idf mass] value tokens' share of the pooling weight")
        print("           IDF-weighted : %.3f" % mass_idf)
        print("           mean-pool    : %.3f   (= 1 - mean keep_ratio %.3f)"
              % (mass_mean, float(np.mean(rec["keep_ratio"]))))
        print("           -> IDF %s the value tokens by %+.1f pp (S5a showed they are ranking-neutral)"
              % ("up-weights" if mass_idf > mass_mean else "down-weights",
                 100.0 * (mass_idf - mass_mean)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        slot_id=np.array(rec["slot_id"], dtype=np.int64),
        created_step=np.array(rec["created_step"], dtype=np.int64),
        is_updated=np.array(rec["is_updated"], dtype=bool),
        n_val_tok=np.array(rec["n_val_tok"], dtype=np.int32),
        keep_ratio=np.array(rec["keep_ratio"], dtype=np.float32),
        cos_base_recomputed=cons,
        key_base=np.array(rec["key_base"], dtype=np.float32),
        key_vm=np.array(rec["key_vm"], dtype=np.float32),
        key_idf=np.array(rec["key_idf"], dtype=np.float32),
        key_vmidf=np.array(rec["key_vmidf"], dtype=np.float32),
        key_idfrand=np.array(rec["key_idfrand"], dtype=np.float32),
        pooled_base=np.array(rec["pooled_base"], dtype=np.float32),
        pooled_vm=np.array(rec["pooled_vm"], dtype=np.float32),
        pooled_idf=np.array(rec["pooled_idf"], dtype=np.float32),
        pooled_vmidf=np.array(rec["pooled_vmidf"], dtype=np.float32),
        pooled_idfrand=np.array(rec["pooled_idfrand"], dtype=np.float32),
        written_end=np.array([int(written_end) if written_end is not None else -1]),
    )
    report = {
        "checkpoint": args.checkpoint, "idf_source": args.idf_source,
        "corpus_docs": int(N), "distinct_tokens": len(idf),
        "n_slots": len(rec["slot_id"]), "n_updated": int(np.sum(rec["is_updated"])),
        "consistency_median": float(np.median(cons)),
        "replication_cos": float(rep),
        "movement": {name: float(np.median(1.0 - np.array(rec["cos_base_%s" % name])))
                     for name in ("vm", "idf", "vmidf", "idfrand")},
        "idf_mass_on_value_tokens": mass_idf,
        "meanpool_mass_on_value_tokens": (1.0 - float(np.mean(rec["keep_ratio"]))) if shares["value"] else None,
        "mean_keep_ratio": float(np.mean(rec["keep_ratio"])),
    }
    with open(os.path.splitext(args.out)[0] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n[saved] %s" % args.out)
    print("[saved] %s_report.json" % os.path.splitext(args.out)[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
