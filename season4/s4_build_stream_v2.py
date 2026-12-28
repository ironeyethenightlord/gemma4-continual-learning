# -*- coding: utf-8 -*-
"""Season 4 Level-2.1: build a stream with update/delete events.

Pure-python builder (no model).  Reads the v2 benchmark data written by
s4_exp01_build_benchmark.py and emits:

  season4/data/s4_stream_v2.jsonl   events: write x1000 + update x40 + delete x20
  season4/data/s4_facts_v2.jsonl    evaluator facts: updated values applied,
                                    deleted facts flagged (stream_step=None so
                                    retrieval diagnostics exclude them)
  season4/data/s4_stream_v2_manifest.json

Layout (steps renumbered sequentially 1..1060):
  steps    1..500   original first 500 writes (original stream order)
  steps  501..540   40 updates of already-written facts (new values)
  steps  541..560   20 deletes of already-written facts
  steps  561..600   40 writes of previously unwritten facts
  steps  601..1060  remaining 460 writes (original relative order)

Update/delete events carry target_step = the (renumbered) step at which
the target fact was written.  The runner maps target_step -> sequential
slot via the slot's created_step, exactly like _seq_slot_for_step.

Run: python s4_build_stream_v2.py
"""

import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s4_exp01_build_benchmark import NOUN_SPECS

ATTR_RANGES = {}
for _noun, _specs in NOUN_SPECS:
    for _attr, _unit, _lo, _hi in _specs:
        ATTR_RANGES[(_noun, _attr)] = (_unit, _lo, _hi)
NOUNS = [n for n, _ in NOUN_SPECS]


def _load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build(facts, stream, seed=20261228, n_init=500, n_update=40, n_delete=20, n_mid_writes=40):
    rng = random.Random(seed)
    stream_facts = {f["slot_id"]: f for f in facts if f.get("split") == "stream"}
    ordered = sorted(stream, key=lambda e: e["step"])  # original write events
    init_events = ordered[:n_init]
    rest_events = ordered[n_init:]

    # map original step -> fact (sentences are unique per fact)
    fact_by_orig_step = {}
    slot_by_sentence = {f["sentence"]: f for f in stream_facts.values()}
    for ev in ordered:
        fact_by_orig_step[ev["step"]] = slot_by_sentence[ev["fact_sentence"]]

    init_steps = [ev["step"] for ev in init_events]
    rng.shuffle(init_steps)
    update_steps = sorted(init_steps[:n_update])
    delete_steps = sorted(init_steps[n_update:n_update + n_delete])

    events = []
    step_of_orig = {}

    def emit_write(orig_ev):
        step = len(events) + 1
        step_of_orig[orig_ev["step"]] = step
        events.append({
            "step": step, "block": (step - 1) // 50, "op": "write",
            "message": f"记住：{orig_ev['fact_sentence']}",
            "fact_sentence": orig_ev["fact_sentence"],
        })

    for ev in init_events:
        emit_write(ev)

    updated_facts = {}  # slot_id -> new fact dict (value/sentence changed)
    for orig_step in update_steps:
        f = fact_by_orig_step[orig_step]
        noun = next(n for n in NOUNS if n in f["entity"])
        unit, lo, hi = ATTR_RANGES[(noun, f["attr"])]
        while True:
            val = rng.randint(lo, hi)
            if val != f["value"]:
                break
        new_fact = dict(f)
        new_fact["value"] = val
        new_fact["unit"] = unit
        new_fact["sentence"] = f"{f['entity']}的{f['attr']}为{val}{unit}。"
        updated_facts[f["slot_id"]] = new_fact
        step = len(events) + 1
        events.append({
            "step": step, "block": (step - 1) // 50, "op": "update",
            "target_step": step_of_orig[orig_step],
            "message": f"更新：{new_fact['sentence']}",
            "fact_sentence": new_fact["sentence"],
        })

    deleted_slots = set()
    for orig_step in delete_steps:
        f = fact_by_orig_step[orig_step]
        deleted_slots.add(f["slot_id"])
        step = len(events) + 1
        events.append({
            "step": step, "block": (step - 1) // 50, "op": "delete",
            "target_step": step_of_orig[orig_step],
            "message": f"删除：{f['entity']}的{f['attr']}（已遗忘）",
            "fact_sentence": None,
        })

    for ev in rest_events[:n_mid_writes]:
        emit_write(ev)
    for ev in rest_events[n_mid_writes:]:
        emit_write(ev)

    # evaluator facts v2.  IMPORTANT: stream_step must be renumbered to the
    # new event numbering (step_of_orig), otherwise evaluator lookups by
    # created_step find the wrong slot for every fact after the ops block
    # (original step s>500 sits at event s+60).  Fixed 2026-12-27 after the
    # first 2.1 run exposed oracle misses at steps 570/600.
    facts_v2 = []
    for f in facts:
        nf = dict(f)
        if nf["slot_id"] in updated_facts:
            nf.update(updated_facts[nf["slot_id"]])
            nf["updated"] = True
        if nf.get("stream_step") is not None:
            nf["stream_step"] = step_of_orig[nf["stream_step"]]
        if nf["slot_id"] in deleted_slots:
            nf["deleted"] = True
            nf["stream_step"] = None  # excluded from retrieval diagnostics
        facts_v2.append(nf)

    manifest = {
        "seed": seed, "n_init_writes": n_init, "n_update": n_update,
        "n_delete": n_delete, "n_mid_writes": n_mid_writes,
        "total_writes": sum(1 for e in events if e["op"] == "write"),
        "total_events": len(events),
        "update_target_steps": [e["target_step"] for e in events if e["op"] == "update"],
        "delete_target_steps": [e["target_step"] for e in events if e["op"] == "delete"],
        "deleted_slot_ids": sorted(deleted_slots),
        "updated_slot_ids": sorted(updated_facts),
    }
    return events, facts_v2, manifest


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts.jsonl"))
    ap.add_argument("--stream", default=os.path.join("season4", "data", "s4_stream.jsonl"))
    ap.add_argument("--out-stream", default=os.path.join("season4", "data", "s4_stream_v2.jsonl"))
    ap.add_argument("--out-facts", default=os.path.join("season4", "data", "s4_facts_v2.jsonl"))
    ap.add_argument("--out-manifest", default=os.path.join("season4", "data", "s4_stream_v2_manifest.json"))
    args = ap.parse_args()

    facts = _load_jsonl(args.facts)
    stream = _load_jsonl(args.stream)
    events, facts_v2, manifest = build(facts, stream)

    for path, rows in ((args.out_stream, events), (args.out_facts, facts_v2)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest["stream_sha256"] = _sha256_file(args.out_stream)
    manifest["facts_sha256"] = _sha256_file(args.out_facts)
    with open(args.out_manifest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out_stream} events={len(events)}")
    print(f"[saved] {args.out_facts} facts={len(facts_v2)}")
    print(f"[saved] {args.out_manifest}")
    print(json.dumps({k: manifest[k] for k in ("total_writes", "n_update", "n_delete", "total_events")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
