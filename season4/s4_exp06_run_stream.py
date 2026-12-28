# -*- coding: utf-8 -*-
"""Season 4 Exp06 (Level-2.0 debug runner): run a write-only fact stream.

Examples (run from the repository root on the 6 GB laptop):
    python s4_exp06_run_stream.py --max-facts 100 --mode kv --addresser meanpool
    python s4_exp06_run_stream.py --resume results_s4/stream_kv_meanpool/checkpoint_latest.pt --max-facts 500 --mode kv
    python s4_exp06_run_stream.py --max-facts 100 --mode text --gen-final-probes 20

Notes:
  - Supports write events, plus Level-2.1 update/delete events from
    s4_stream_v2.jsonl (update/delete carry target_step = write step).
  - The only addresser implemented so far is the frozen mean-pool baseline.
    The learned sparse addresser (Exp02) will plug in behind the same
    --addresser argument once it exists; do not report meanpool runs as
    learned-addresser results.
  - Retrieval probes run at every block end; generation probes (optional)
    run once at the end on a stratified subset.
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s4_scorers import score_value
from s4_stream_memory import MeanPoolAddresser, StreamMemory, make_gemma_stream_memory


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class JsonlLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def log(self, row):
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _seq_slot_for_step(memory, step):
    """Sequential slot id (StreamMemory addressing) for a stream step."""
    for s in memory.slots:
        if s.created_step == step:
            return s.slot_id
    return None


def _select_probes(queries, facts_by_slot, written_steps_end, per_type=5):
    """Deterministic retrieval probes.  Returns [(group, query), ...], deduped.

    v2 fixes (2026-12-27, after the first 100-fact run):
      - recent/oldest exact probes are disjoint (they overlapped at
        offset 50 and the same queries were logged twice);
      - sibling_negative is valid only while its forbidden fact has NOT
        been written yet and a same-family/same-attr confusable sibling
        HAS been written (the v1 selector used <=, i.e. exactly wrong);
      - duplicate query_ids/texts are never emitted twice.
    """
    def step_of_slot(slot_id):
        fact = facts_by_slot.get(slot_id or "")
        return fact.get("stream_step") if fact else None

    # (family, attr) -> sorted stream steps, for the confusable fallback
    fam_attr_steps = {}
    for f in facts_by_slot.values():
        if f.get("stream_step"):
            fam_attr_steps.setdefault((f.get("family_id"), f.get("attr")), []).append(
                (f["stream_step"], f["entity"]))

    def confusable_written(q):
        cst = step_of_slot(q.get("confusable_slot_id"))
        if cst is not None:
            return cst <= written_steps_end
        forb = facts_by_slot.get(q.get("forbidden_slot_id") or "")
        if not forb:
            return False
        return any(st <= written_steps_end and ent != forb["entity"]
                   for st, ent in fam_attr_steps.get((forb.get("family_id"), forb.get("attr")), []))

    exact_eligible, para_eligible = [], []
    sibling, unknown = [], []
    seen_ids, seen_sib_texts = set(), set()
    for q in queries:
        if q.get("split") != "stream":
            continue
        if q["query_type"] == "exact":
            gst = step_of_slot(q.get("gold_slot_id"))
            if gst is not None and gst <= written_steps_end:
                exact_eligible.append((gst, q))
        elif q["query_type"] == "paraphrase":
            gst = step_of_slot(q.get("gold_slot_id"))
            if gst is not None and gst <= written_steps_end:
                para_eligible.append((gst, q))
        elif q["query_type"] == "sibling_negative":
            fst = step_of_slot(q.get("forbidden_slot_id"))
            if (fst is not None and fst > written_steps_end
                    and confusable_written(q) and len(sibling) < per_type
                    and q["text"] not in seen_sib_texts):
                seen_sib_texts.add(q["text"])
                sibling.append(q)
        elif q["query_type"] == "unknown_negative" and len(unknown) < per_type:
            unknown.append(q)

    exact_eligible.sort(key=lambda t: (t[0], t[1].get("query_id") or ""))
    para_eligible.sort(key=lambda t: (t[0], t[1].get("query_id") or ""))
    picked = []

    def take(group, q):
        qid = q.get("query_id")
        if qid not in seen_ids:
            seen_ids.add(qid)
            picked.append((group, q))

    for _gst, q in exact_eligible[:per_type]:
        take("exact_oldest", q)
    for _gst, q in list(reversed(exact_eligible))[:per_type]:
        take("exact_recent", q)
    for _gst, q in list(reversed(para_eligible))[:per_type]:
        take("paraphrase_recent", q)
    for q in sibling:
        take("sibling_negative", q)
    for q in unknown:
        take("unknown_negative", q)
    return picked


def _stratified_facts(facts_by_step, written_end, n):
    steps = [s for s in sorted(facts_by_step) if s <= written_end]
    if n <= 0 or not steps:
        return []
    if n >= len(steps):
        return [facts_by_step[s] for s in steps]
    picked = []
    for i in range(n):
        idx = int(round(i * (len(steps) - 1) / max(1, n - 1)))
        picked.append(facts_by_step[steps[idx]])
    # de-duplicate while preserving order
    seen, out = set(), []
    for f in picked:
        if f["slot_id"] not in seen:
            seen.add(f["slot_id"])
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default=os.path.join("season4", "data", "s4_stream.jsonl"))
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts.jsonl"))
    ap.add_argument("--queries", default=os.path.join("season4", "data", "s4_queries.jsonl"))
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--mode", choices=["kv", "text"], default="kv")
    ap.add_argument("--addresser", choices=["meanpool", "learned"], default="meanpool",
                    help="meanpool = frozen dense baseline; learned = Exp02 sparse checkpoint")
    ap.add_argument("--addresser-ckpt", default=os.path.join("results_s4", "exp02_addresser_best.pt"),
                    help="learned addresser checkpoint (required when --addresser learned)")
    ap.add_argument("--reranker-ckpt", default="",
                    help="Exp04 re-ranker checkpoint; when set, top-K addresser candidates "
                         "are re-scored (slots then also store pooled vectors)")
    ap.add_argument("--rerank-topk", type=int, default=10)
    ap.add_argument("--max-facts", type=int, default=100, help="run the stream up to this many steps (total, not delta)")
    ap.add_argument("--block-size", type=int, default=50)
    ap.add_argument("--tau", type=float, default=None,
                    help="accept threshold; default: checkpoint tau for learned, 0.0 for meanpool")
    ap.add_argument("--delta", type=float, default=None,
                    help="margin threshold; default: checkpoint delta for learned, 0.0 for meanpool")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--resume", default="", help="checkpoint path to resume from")
    ap.add_argument("--gen-final-probes", type=int, default=0,
                    help="number of stratified generation probes at the end (retrieval-gated)")
    ap.add_argument("--gen-oracle-probes", type=int, default=0,
                    help="number of stratified generation probes injecting the GOLD slot "
                         "directly, bypassing retrieval (isolates KV readability)")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join("results_s4", f"stream_{args.mode}_{args.addresser}")
    os.makedirs(out_dir, exist_ok=True)
    logger = JsonlLogger(os.path.join(out_dir, "run_log.jsonl"))

    events = _load_jsonl(args.stream)
    facts = _load_jsonl(args.facts)
    queries = _load_jsonl(args.queries)
    facts_by_slot = {f["slot_id"]: f for f in facts}
    facts_by_step = {f["stream_step"]: f for f in facts if f.get("stream_step")}

    if args.addresser == "learned":
        from s4_addresser import load_learned_addresser
        addresser = load_learned_addresser(args.addresser_ckpt)
        if args.tau is None:
            if args.reranker_ckpt:
                # retrieve() scores are reranker logits, not cosines: the
                # addresser-checkpoint tau is on the wrong scale.
                args.tau = -1e18
            else:
                args.tau = float(addresser.tau) if addresser.tau is not None else 0.0
        if args.delta is None:
            args.delta = float(addresser.delta or 0.0)
        print(f"[addresser] learned from {args.addresser_ckpt} tau={args.tau} delta={args.delta} "
              f"metrics={addresser.metrics.get('learned', {}).get('test', {})}", flush=True)
    else:
        addresser = MeanPoolAddresser()
        if args.tau is None:
            args.tau = 0.0
        if args.delta is None:
            args.delta = 0.0
        print(f"[addresser] meanpool baseline tau={args.tau} delta={args.delta}", flush=True)
    reranker = None
    if args.reranker_ckpt:
        from s4_addresser import load_learned_reranker
        reranker = load_learned_reranker(args.reranker_ckpt)
        print(f"[reranker] loaded {args.reranker_ckpt} topk_cand={reranker.topk_cand} "
              f"pool={reranker.config.get('pool')}", flush=True)
    memory, model, tok, stop_ids = make_gemma_stream_memory(
        args.model_dir, addresser, mode=args.mode, reranker=reranker, rerank_topk=args.rerank_topk)
    encoder = memory.fact_encoder

    start = 0
    if args.resume:
        loaded, start, _meta = StreamMemory.load_checkpoint(
            args.resume, encoder, encoder, addresser, dequantize_fn=memory.dequantize_fn,
            reranker=reranker, rerank_topk=args.rerank_topk)
        if _meta.get("addresser") and _meta.get("addresser") != args.addresser:
            raise SystemExit(
                f"checkpoint was written with addresser={_meta.get('addresser')!r} but "
                f"--addresser {args.addresser!r} was requested; slot keys are not comparable "
                "across addressers. Start a fresh --out-dir instead of resuming.")
        if (_meta.get("reranker_ckpt") or "") != (args.reranker_ckpt or ""):
            raise SystemExit(
                f"checkpoint reranker={_meta.get('reranker_ckpt')!r} but --reranker-ckpt "
                f"{args.reranker_ckpt!r} was requested; pooled slots/re-ranking would not "
                "line up. Start a fresh --out-dir instead of resuming.")
        if _meta.get("stream_sha256") and _meta.get("stream_sha256") != _sha256_file(args.stream):
            raise SystemExit(
                "checkpoint was written from a different stream file (sha256 mismatch); "
                "event offsets would not line up. Start a fresh --out-dir instead of resuming.")
        memory = loaded
        print(f"[resume] from {args.resume} at offset {start} | active={memory.stats()['active_slots']}", flush=True)

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None

    from s3_exp03_alias_2hop import greedy_ask
    _qf, _deq, _ex, build_cache_fn, _concat = encoder._get_helpers()

    target_end = min(len(events), args.max_facts)
    if target_end < start:
        raise SystemExit(f"--max-facts {args.max_facts} is behind resumed offset {start}")

    t_start = time.time()
    block = start // max(1, args.block_size)
    idx = start
    while idx < target_end:
        block_end = min(target_end, (block + 1) * args.block_size)
        for j in range(idx, block_end):
            ev = events[j]
            op = ev.get("op")
            t0 = time.time()
            if op == "write":
                slot_id = memory.write(ev["fact_sentence"], step=ev.get("step"))
                logger.log({
                    "phase": "write", "step": ev.get("step"), "slot_id": slot_id,
                    "dt_sec": round(time.time() - t0, 4),
                    "active_slots": memory.stats()["active_slots"],
                    "value_bytes": memory.stats()["value_bytes"],
                })
            elif op == "update":
                seq_slot = _seq_slot_for_step(memory, ev.get("target_step"))
                if seq_slot is None:
                    raise SystemExit(f"update at step {ev.get('step')} targets unwritten step {ev.get('target_step')}")
                version = memory.update(seq_slot, ev["fact_sentence"], step=ev.get("step"))
                logger.log({
                    "phase": "update", "step": ev.get("step"), "target_step": ev.get("target_step"),
                    "slot_id": seq_slot, "version": version,
                    "dt_sec": round(time.time() - t0, 4),
                    "active_slots": memory.stats()["active_slots"],
                    "value_bytes": memory.stats()["value_bytes"],
                })
            elif op == "delete":
                seq_slot = _seq_slot_for_step(memory, ev.get("target_step"))
                if seq_slot is None:
                    raise SystemExit(f"delete at step {ev.get('step')} targets unwritten step {ev.get('target_step')}")
                ok = memory.delete(seq_slot)
                logger.log({
                    "phase": "delete", "step": ev.get("step"), "target_step": ev.get("target_step"),
                    "slot_id": seq_slot, "deleted": bool(ok),
                    "dt_sec": round(time.time() - t0, 4),
                    "active_slots": memory.stats()["active_slots"],
                    "value_bytes": memory.stats()["value_bytes"],
                })
            else:
                raise SystemExit(f"unsupported op {op!r} at step {ev.get('step')}")
        idx = block_end
        stats = memory.stats()
        ckpt = os.path.join(out_dir, "checkpoint_latest.pt")
        memory.save_checkpoint(ckpt, next_offset=idx, metadata={
            "addresser": args.addresser,
            "addresser_ckpt": args.addresser_ckpt if args.addresser == "learned" else "",
            "reranker_ckpt": args.reranker_ckpt or "",
            "mode": args.mode,
            "model_dir": args.model_dir, "stream_sha256": _sha256_file(args.stream),
            "tau": args.tau, "delta": args.delta,
        })
        if idx % 200 == 0:
            memory.save_checkpoint(os.path.join(out_dir, f"checkpoint_step{idx:04d}.pt"),
                                   next_offset=idx, metadata={"addresser": args.addresser, "mode": args.mode})
        logger.log({"phase": "checkpoint", "block": block, "offset": idx, "stats": stats, "checkpoint": ckpt})

        probes = _select_probes(queries, facts_by_slot, written_steps_end=idx)
        n_acc = 0
        n_top1 = 0
        for group, q in probes:
            ranked = memory.retrieve(q["text"], topk=10)
            top = ranked[0] if ranked else {}
            top_score = top.get("score")
            margin = top.get("margin_to_next", 0.0) if ranked else 0.0
            accepted = bool(ranked) and top_score >= args.tau and margin >= args.delta
            n_acc += int(accepted)

            def _step_of(slot_id):
                f = facts_by_slot.get(slot_id or "")
                return f.get("stream_step") if f else None

            gold_step = _step_of(q.get("gold_slot_id"))
            gold_seq = _seq_slot_for_step(memory, gold_step) if gold_step else None
            forb_seq = None
            fst = _step_of(q.get("forbidden_slot_id"))
            if fst:
                forb_seq = _seq_slot_for_step(memory, fst)
            gold_rank = None
            if gold_seq is not None:
                for i, r in enumerate(ranked):
                    if r["slot_id"] == gold_seq:
                        gold_rank = i + 1
                        break
            top1_correct = bool(gold_seq is not None and ranked and ranked[0]["slot_id"] == gold_seq)
            n_top1 += int(top1_correct)
            logger.log({
                "phase": "retrieval_probe", "block": block, "offset": idx,
                "probe_group": group,
                "query_id": q.get("query_id"), "query_type": q.get("query_type"),
                "text": q.get("text"), "accepted": accepted,
                "slot_id": top.get("slot_id") if accepted else None,
                "top1_slot_id": top.get("slot_id"), "top1_correct": top1_correct,
                "gold_stream_step": gold_step, "gold_seq_slot": gold_seq,
                "gold_rank_top10": gold_rank,
                "forbidden_seq_slot": forb_seq,
                "top1_is_forbidden": bool(ranked and forb_seq is not None and ranked[0]["slot_id"] == forb_seq),
                "top_score": top_score, "margin": margin,
                "ranked_top3": ranked[:3],
            })
        print(f"[block {block}] written={idx} active={stats['active_slots']} "
              f"value_bytes={stats['value_bytes']} probes {len(probes)} "
              f"top1_correct={n_top1} accepted={n_acc} "
              f"elapsed={time.time() - t_start:.1f}s", flush=True)
        block += 1

    # ---- optional final generation probes (stratified by stream age) ----
    if args.gen_final_probes > 0:
        exact_by_step = {}
        for q in queries:
            if q.get("split") == "stream" and q.get("query_type") == "exact" and q.get("gold_slot_id"):
                f = facts_by_slot.get(q["gold_slot_id"])
                if f and f.get("stream_step"):
                    exact_by_step[f["stream_step"]] = q
        picked_steps = [f["stream_step"] for f in _stratified_facts(facts_by_step, idx, args.gen_final_probes)]
        n_ok = 0
        for st in picked_steps:
            fact = facts_by_step[st]
            q = exact_by_step.get(st)
            if q is None:
                continue
            dec = memory.decide(q["text"], tau=args.tau, delta=args.delta)
            answer = ""
            if dec["accepted"]:
                got = memory.read(dec["slot_id"])
                if got["type"] == "kv":
                    answer = greedy_ask(model, tok, q["text"], got["kv_map"], build_cache_fn, stop_ids, max_new=32)
                elif got["type"] == "text":
                    answer = greedy_ask(model, tok, f"已知：{got['text']}\n问题：{q['text']}", None, build_cache_fn, stop_ids, max_new=32)
            ok = score_value(answer, int(fact["value"]), fact["unit"])
            n_ok += int(ok)
            gold_seq = _seq_slot_for_step(memory, st)
            logger.log({
                "phase": "gen_probe_final", "stream_step": st, "query_id": q.get("query_id"),
                "accepted": dec["accepted"], "slot_id": dec.get("slot_id"),
                "gold_seq_slot": gold_seq,
                "retrieved_correct": bool(dec.get("slot_id") == gold_seq and gold_seq is not None),
                "answer": answer, "value_ok": bool(ok), "gold_value": fact["value"], "gold_unit": fact["unit"],
            })
        print(f"[gen probes] value_ok={n_ok}/{len(picked_steps)}", flush=True)

    # ---- optional oracle generation probes (gold slot injected directly) ----
    if args.gen_oracle_probes > 0:
        exact_by_step = {}
        for q in queries:
            if q.get("split") == "stream" and q.get("query_type") == "exact" and q.get("gold_slot_id"):
                f = facts_by_slot.get(q["gold_slot_id"])
                if f and f.get("stream_step"):
                    exact_by_step[f["stream_step"]] = q
        picked_steps = [f["stream_step"] for f in _stratified_facts(facts_by_step, idx, args.gen_oracle_probes)]
        n_ok = 0
        for st in picked_steps:
            fact = facts_by_step[st]
            q = exact_by_step.get(st)
            gold_seq = _seq_slot_for_step(memory, st)
            if q is None or gold_seq is None:
                continue
            got = memory.read(gold_seq)
            if got["type"] == "kv":
                answer = greedy_ask(model, tok, q["text"], got["kv_map"], build_cache_fn, stop_ids, max_new=32)
            elif got["type"] == "text":
                answer = greedy_ask(model, tok, f"已知：{got['text']}\n问题：{q['text']}", None, build_cache_fn, stop_ids, max_new=32)
            else:
                answer = ""
            ok = score_value(answer, int(fact["value"]), fact["unit"])
            n_ok += int(ok)
            logger.log({
                "phase": "gen_probe_oracle", "stream_step": st, "query_id": q.get("query_id"),
                "gold_seq_slot": gold_seq, "answer": answer, "value_ok": bool(ok),
                "gold_value": fact["value"], "gold_unit": fact["unit"],
            })
        print(f"[oracle gen probes] value_ok={n_ok}/{len(picked_steps)}", flush=True)

    peak = None
    if torch is not None:
        try:
            peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        except Exception:
            peak = None
    logger.log({"phase": "done", "offset": idx, "stats": memory.stats(),
                "elapsed_sec": round(time.time() - t_start, 2), "peak_vram_gib": peak})
    logger.close()
    print(f"[done] offset={idx} stats={memory.stats()} elapsed={time.time() - t_start:.1f}s peak_vram_gib={peak}")
    print(f"[log] {os.path.join(out_dir, 'run_log.jsonl')}")


if __name__ == "__main__":
    main()
