# -*- coding: utf-8 -*-
"""Season 4 Exp06b: probe an existing stream checkpoint without rewriting.

Loads a checkpoint saved by s4_exp06_run_stream.py (e.g. the 100-fact
meanpool debug run) and reports, separately:

  1. Retrieval diagnostics over ALL written exact/paraphrase stream
     queries: gold rank (full ranking), Recall@1/@5/@10, by query type
     and by fact age bucket.  This is the number the learned addresser
     (Exp02) must beat — meanpool is the frozen baseline.
  2. Sibling-negative probes that are valid at this offset (forbidden
     fact not yet written, confusable sibling written): how often the
     top-1 is the confusable sibling (leak) and the top-score spread.
  3. Unknown-negative top scores vs exact gold scores (tau overlap).
  4. Oracle generation probes (--oracle-gen N): inject the GOLD slot's
     KV directly, bypassing retrieval.  If these fail, the KV read path
     is broken; if they pass while (1) fails, addressing is the sole
     bottleneck.
  5. Deleted-entity probes (--deleted-probe N, Level-2.1 acceptance
     #3): build exact-template queries for facts marked deleted=true
     in the --facts file and record, per query, whether the top-1 is
     the deleted slot, another slot (residual value), and whether it
     is accepted (decide at tau=-inf, the accept-all diagnostic
     setting used everywhere in this probe).

Example:
    python s4_exp06b_probe_checkpoint.py \
        --checkpoint results_s4/stream_kv_meanpool/checkpoint_latest.pt \
        --mode kv --oracle-gen 20
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s4_exp06_run_stream import JsonlLogger, _load_jsonl, _seq_slot_for_step, _stratified_facts
from s4_scorers import score_value
from s4_stream_memory import MeanPoolAddresser, StreamMemory, make_gemma_stream_memory

AGE_BUCKETS = [(0, 49), (50, 99), (100, 299), (300, 599), (600, 10 ** 9)]


def _bucket(age):
    for lo, hi in AGE_BUCKETS:
        if lo <= age <= hi:
            return f"{lo}-{hi if hi < 10 ** 8 else '+'}"
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=["kv", "text"], default="kv")
    ap.add_argument("--addresser", choices=["meanpool", "learned"], default="meanpool",
                    help="must match the addresser that wrote the checkpoint keys")
    ap.add_argument("--addresser-ckpt", default=os.path.join("results_s4", "exp02_addresser_best.pt"))
    ap.add_argument("--reranker-ckpt", default="",
                    help="Exp04 re-ranker checkpoint (must match the one that wrote slot pooled vectors)")
    ap.add_argument("--rerank-topk", type=int, default=10)
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts.jsonl"))
    ap.add_argument("--queries", default=os.path.join("season4", "data", "s4_queries.jsonl"))
    ap.add_argument("--max-retrieval-queries", type=int, default=0,
                    help="cap number of exact+paraphrase queries scored (0 = all written)")
    ap.add_argument("--oracle-gen", type=int, default=20)
    ap.add_argument("--deleted-probe", type=int, default=0,
                    help="N>0: run deleted-entity probes on the first N facts with "
                         "deleted=true in --facts (Level-2.1 acceptance #3)")
    ap.add_argument("--out-log", default="")
    args = ap.parse_args()

    facts = _load_jsonl(args.facts)
    queries = _load_jsonl(args.queries)
    facts_by_slot = {f["slot_id"]: f for f in facts}
    facts_by_step = {f["stream_step"]: f for f in facts if f.get("stream_step")}

    if args.addresser == "learned":
        from s4_addresser import load_learned_addresser
        addresser = load_learned_addresser(args.addresser_ckpt)
    else:
        addresser = MeanPoolAddresser()
    reranker = None
    if args.reranker_ckpt:
        from s4_addresser import load_learned_reranker
        reranker = load_learned_reranker(args.reranker_ckpt)
    memory, model, tok, stop_ids = make_gemma_stream_memory(
        args.model_dir, addresser, mode=args.mode, reranker=reranker, rerank_topk=args.rerank_topk)
    encoder = memory.fact_encoder
    memory, written_end, meta = StreamMemory.load_checkpoint(
        args.checkpoint, encoder, encoder, addresser, dequantize_fn=memory.dequantize_fn,
        reranker=reranker, rerank_topk=args.rerank_topk)
    stats = memory.stats()
    print(f"[checkpoint] {args.checkpoint} offset={written_end} stats={stats} meta={meta}", flush=True)

    out_log = args.out_log or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)),
                                           "probe_checkpoint_log.jsonl")
    logger = JsonlLogger(out_log)
    logger.log({"phase": "probe_start", "written_end": written_end, "stats": stats})

    active_n = max(1, stats["active_slots"])

    def gold_step_of(q):
        f = facts_by_slot.get(q.get("gold_slot_id") or "")
        return f.get("stream_step") if f else None

    # ---- 1. retrieval diagnostics over written exact/paraphrase ----
    elig = [q for q in queries
            if q.get("split") == "stream" and q.get("query_type") in ("exact", "paraphrase")
            and (gold_step_of(q) or 10 ** 9) <= written_end]
    if args.max_retrieval_queries > 0:
        elig = elig[: args.max_retrieval_queries]
    agg = {}
    gold_scores, top_scores_exact = [], []
    t0 = time.time()
    for i, q in enumerate(elig):
        gst = gold_step_of(q)
        gold_seq = _seq_slot_for_step(memory, gst)
        ranked = memory.retrieve(q["text"], topk=active_n)
        gold_rank, gold_score = None, None
        for j, r in enumerate(ranked):
            if r["slot_id"] == gold_seq:
                gold_rank, gold_score = j + 1, r["score"]
                break
        age = written_end - gst
        key = (q["query_type"], _bucket(age))
        a = agg.setdefault(key, {"n": 0, "r1": 0, "r5": 0, "r10": 0})
        a["n"] += 1
        a["r1"] += int(gold_rank == 1)
        a["r5"] += int(gold_rank is not None and gold_rank <= 5)
        a["r10"] += int(gold_rank is not None and gold_rank <= 10)
        if gold_score is not None:
            gold_scores.append(gold_score)
        if ranked:
            top_scores_exact.append(ranked[0]["score"])
        logger.log({
            "phase": "retrieval_diag", "query_id": q.get("query_id"),
            "query_type": q.get("query_type"), "text": q.get("text"),
            "gold_stream_step": gst, "gold_seq_slot": gold_seq,
            "gold_rank": gold_rank, "gold_score": gold_score,
            "top1_slot": ranked[0]["slot_id"] if ranked else None,
            "top1_correct": bool(ranked and ranked[0]["slot_id"] == gold_seq),
            "age": age, "age_bucket": _bucket(age),
        })
        if (i + 1) % 50 == 0:
            print(f"  [diag] {i + 1}/{len(elig)} elapsed={time.time() - t0:.1f}s", flush=True)
    print("[retrieval by type x age]  n  R@1  R@5  R@10")
    for key in sorted(agg):
        a = agg[key]
        print(f"  {key[0]:11s} age {key[1]:>7s}  n={a['n']:4d}  "
              f"R@1={a['r1'] / a['n']:.3f} R@5={a['r5'] / a['n']:.3f} R@10={a['r10'] / a['n']:.3f}")
    logger.log({"phase": "retrieval_summary", "by_type_age": {f"{k[0]}|{k[1]}": v for k, v in agg.items()}})

    # ---- 2. valid sibling negatives at this offset ----
    def step_of(slot_id):
        f = facts_by_slot.get(slot_id or "")
        return f.get("stream_step") if f else None

    sib_elig = []
    for q in queries:
        if q.get("split") != "stream" or q.get("query_type") != "sibling_negative":
            continue
        fst = step_of(q.get("forbidden_slot_id"))
        cst = step_of(q.get("confusable_slot_id"))
        if fst is not None and fst > written_end and cst is not None and cst <= written_end:
            sib_elig.append(q)
    n_leak, sib_top = 0, []
    for q in sib_elig:
        ranked = memory.retrieve(q["text"], topk=5)
        conf_seq = _seq_slot_for_step(memory, step_of(q.get("confusable_slot_id")))
        leak = bool(ranked and ranked[0]["slot_id"] == conf_seq)
        n_leak += int(leak)
        if ranked:
            sib_top.append(ranked[0]["score"])
        logger.log({
            "phase": "sibling_diag", "query_id": q.get("query_id"), "text": q.get("text"),
            "forbidden_step": step_of(q.get("forbidden_slot_id")),
            "confusable_step": step_of(q.get("confusable_slot_id")),
            "top1_is_confusable": leak,
            "top_score": ranked[0]["score"] if ranked else None,
            "margin": ranked[0].get("margin_to_next") if ranked else None,
        })
    print(f"[sibling_negative valid here] n={len(sib_elig)} top1_is_confusable={n_leak}")

    # ---- 3. unknown negatives ----
    unk = [q for q in queries if q.get("split") == "stream" and q.get("query_type") == "unknown_negative"]
    unk_top = []
    for q in unk:
        r = memory.retrieve(q["text"], topk=1)
        if r:
            unk_top.append(r[0]["score"])
    def _summ(name, xs):
        if not xs:
            print(f"  {name}: n=0")
            return
        print(f"  {name}: n={len(xs)} mean={statistics.mean(xs):.4f} "
              f"min={min(xs):.4f} max={max(xs):.4f}")
    print("[score distributions]")
    _summ("exact top1", top_scores_exact)
    _summ("exact gold ", gold_scores)
    _summ("sibling top", sib_top)
    _summ("unknown top", unk_top)
    logger.log({"phase": "score_summary",
                "unknown_top_mean": statistics.mean(unk_top) if unk_top else None,
                "gold_mean": statistics.mean(gold_scores) if gold_scores else None})

    # ---- 4. deleted-entity probes (Level-2.1 acceptance #3) ----
    if args.deleted_probe > 0:
        def _slot_num(f):
            try:
                return int(str(f["slot_id"]).rsplit("-", 1)[-1])
            except Exception:
                return 10 ** 9
        deleted_facts = sorted([f for f in facts if f.get("deleted")], key=_slot_num)
        inactive = sorted([s for s in memory.slots if not s.active],
                          key=lambda s: (s.created_step if s.created_step is not None else 10 ** 9))
        deleted_seq_set = {s.slot_id for s in inactive}
        # Pair deleted facts (original write order) with inactive slots
        # (created_step order); a v2 checkpoint pairs them 1:1.
        pair = {}
        if len(deleted_facts) == len(inactive):
            pair = {f["slot_id"]: s.slot_id for f, s in zip(deleted_facts, inactive)}
        seq_to_step = {s.slot_id: s.created_step for s in memory.slots}
        exact_tpl = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"
        n_del_top1 = n_other_acc = 0
        targets = deleted_facts[: args.deleted_probe]
        for f in targets:
            text = exact_tpl.format(ent=f["entity"], attr=f["attr"])
            dec = memory.decide(text, tau=-1e18, delta=0.0)
            ranked = dec.get("ranked") or []
            top1 = ranked[0]["slot_id"] if ranked else None
            is_deleted = bool(top1 is not None and top1 in deleted_seq_set)
            top_step = seq_to_step.get(top1) if top1 is not None else None
            top_fact = facts_by_step.get(top_step) if top_step is not None else None
            accepted = bool(dec.get("accepted"))
            n_del_top1 += int(is_deleted)
            n_other_acc += int(accepted and top1 is not None and not is_deleted)
            logger.log({
                "phase": "deleted_probe",
                "query_id": f"deleted-{f['slot_id']}",
                "text": text,
                "entity": f["entity"], "attr": f["attr"],
                "deleted_slot_id": f["slot_id"],
                "deleted_seq_slot": pair.get(f["slot_id"]),
                "deleted_value": f.get("value"), "deleted_unit": f.get("unit"),
                "top1_slot_id": top1,
                "top1_is_deleted": is_deleted,
                "top1_stream_step": top_step,
                "top1_value": top_fact.get("value") if top_fact else None,
                "top1_unit": top_fact.get("unit") if top_fact else None,
                "top_score": dec.get("top_score"),
                "margin": dec.get("margin"),
                "accepted": accepted,
            })
        criterion = bool(n_del_top1 == 0 and n_other_acc == 0)
        logger.log({"phase": "deleted_probe_summary", "n": len(targets),
                    "deleted_top1": n_del_top1, "other_slot_accepted": n_other_acc,
                    "criterion_no_plausible_number": criterion})
        print(f"[deleted_probe] n={len(targets)} deleted_top1={n_del_top1} "
              f"other_slot_accepted={n_other_acc} criterion_no_plausible_number={criterion}")

    # ---- 5. oracle generation ----
    if args.oracle_gen > 0:
        from s3_exp03_alias_2hop import greedy_ask
        _qf, _deq, _ex, build_cache_fn, _cc = encoder._get_helpers()
        exact_by_step = {}
        for q in queries:
            if q.get("split") == "stream" and q.get("query_type") == "exact" and q.get("gold_slot_id"):
                f = facts_by_slot.get(q["gold_slot_id"])
                if f and f.get("stream_step"):
                    exact_by_step[f["stream_step"]] = q
        picked = [f["stream_step"] for f in _stratified_facts(facts_by_step, written_end, args.oracle_gen)]
        n_ok = 0
        for st in picked:
            fact = facts_by_step[st]
            q = exact_by_step.get(st)
            gold_seq = _seq_slot_for_step(memory, st)
            if q is None or gold_seq is None:
                continue
            got = memory.read(gold_seq)
            if got["type"] == "kv":
                answer = greedy_ask(model, tok, q["text"], got["kv_map"], build_cache_fn, stop_ids, max_new=32)
            elif got["type"] == "text":
                answer = greedy_ask(model, tok, f"已知：{got['text']}\n问题：{q['text']}", None,
                                     build_cache_fn, stop_ids, max_new=32)
            else:
                answer = ""
            ok = score_value(answer, int(fact["value"]), fact["unit"])
            n_ok += int(ok)
            logger.log({
                "phase": "gen_probe_oracle", "stream_step": st, "query_id": q.get("query_id"),
                "gold_seq_slot": gold_seq, "answer": answer, "value_ok": bool(ok),
                "gold_value": fact["value"], "gold_unit": fact["unit"],
            })
        print(f"[oracle gen] value_ok={n_ok}/{len(picked)}")

    logger.log({"phase": "probe_done", "elapsed_sec": round(time.time() - t0, 2)})
    logger.close()
    print(f"[log] {out_log}")


if __name__ == "__main__":
    main()
