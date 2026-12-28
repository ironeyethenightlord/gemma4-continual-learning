# -*- coding: utf-8 -*-
"""Season 5 Exp01: value-masked re-keying of an existing stream checkpoint.

HYPOTHESIS (H1)
---------------
The addresser key is a mean-pool of the whole fact sentence, so the *value*
tokens ("121公顷") dominate it.  Consequences:

  (a) SIBLING LEAK  -- two siblings differ by 1-2 suffix chars; averaging
      drowns them under the shared value/template mass.
  (b) UPDATED-FACT LOSS (-15.9pp) -- updating a value rewrites the key of the
      SAME entity, i.e. post-write key drift.  The entity never moved; the key
      did.

FIX UNDER TEST
--------------
Recompute every slot key from a *value-masked* pool: drop the tokens covering
the numeric value span, then mean-pool the rest.  Nothing is retrained, no
stream is re-run, key dimension and byte cost are unchanged.

    key_vm = L2( addresser( hidden[rows not in value span] ) )

NEGATIVE CONTROL (this is the part that makes the result mean something)
-----------------------------------------------------------------------
    key_rm = same number of tokens dropped, chosen at random

If random-dropping helps as much as value-dropping, the effect is "averaging
fewer tokens", not "removing the value".  Gate G3 in Exp02 fails on that.

BUILT-IN MECHANISM CHECK (runs before any retrieval number)
-----------------------------------------------------------
For each of the 40 updated slots we hold BOTH sentences (v1 from the write
event, v2 from the update event).  So we can measure key drift directly:

    drift = 1 - cos( key(sentence_v1), key(sentence_v2) )

Prediction: drift_vm << drift_base.  If so, the mechanism is confirmed even if
the end-to-end retrieval delta is noisy.  If not, H1 is wrong -- stop.

SAFETY GATE (must pass or the run aborts)
-----------------------------------------
Recomputing an UNMASKED key from the recovered sentence must reproduce the key
already stored in the checkpoint (cos >= 0.9995).  This simultaneously verifies
  - the '<bos>' + '\\n' text construction matches the write path,
  - sentence recovery per slot is correct, including update events.
A wrong recovered sentence (e.g. ignoring target_step) shows up here as a low
cosine, not as a mysterious downstream result.

USAGE
-----
  python s5_exp01_rekey_value_masked.py \
      --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt \
      --addresser learned \
      --addresser-ckpt results_s4/exp02_addr_aug_dense.pt \
      --out results_s5/rekey_1060.npz

Smoke test (first 30 slots only):
      ... --limit 30 --out results_s5/rekey_smoke.npz
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s5_exp00_audit_value_mask import find_value_spans  # noqa: E402


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _resolve(explicit, candidates, what):
    if explicit and os.path.exists(explicit):
        return explicit
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("cannot locate %s; tried %s" % (what, [explicit] + candidates))


def _l2(vec):
    n = math.sqrt(sum(v * v for v in vec)) or 1e-8
    return [v / n for v in vec]


def _cos(a, b):
    if a is None or b is None:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def _fact_text(sentence):
    """MUST mirror GemmaFactEncoder.encode_fact exactly."""
    text = (sentence or "").strip()
    if not text.startswith("<bos>"):
        text = "<bos>" + text
    if not text.endswith("\n"):
        text += "\n"
    return text


def _value_row_mask(tok, text, n_rows, drop_unit=True):
    """Boolean array: True for rows covering a numeric value span.

    Uses fast-tokenizer offset mapping (exact).  Falls back to a per-token
    digit heuristic only if offsets are unavailable, and says so loudly.

    drop_unit=False is a sensitivity ablation: mask only the digits, keep the
    unit.  The unit is shared by every fact with the same attribute, so it is
    not entity-discriminative -- but dropping it also drops a shared signal.
    """
    spans = find_value_spans(text)
    if not drop_unit:
        trimmed = []
        for (s0, e0, txt) in spans:
            digits = ""
            for ch in txt:
                if ch.isdigit() or ch == ".":
                    digits += ch
                else:
                    break
            trimmed.append((s0, s0 + len(digits), digits))
        spans = trimmed
    mask = np.zeros(n_rows, dtype=bool)
    if not spans:
        return mask, "no_value_span"

    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        if offsets and isinstance(offsets[0], (list, tuple)):
            if len(offsets) != n_rows:
                raise ValueError("offset_len %d != hidden_rows %d" % (len(offsets), n_rows))
            for i, (s, e) in enumerate(offsets):
                if e <= s:            # special / zero-width token
                    continue
                for (vs, ve, _t) in spans:
                    if s < ve and vs < e:
                        mask[i] = True
                        break
            return mask, "offsets"
    except Exception as exc:          # noqa: BLE001
        print("  [warn] offset mapping unavailable (%s); using digit-token fallback" % exc)

    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != n_rows:
        raise ValueError("token_len %d != hidden_rows %d" % (len(ids), n_rows))
    for i, tid in enumerate(ids):
        piece = tok.decode([tid])
        if any(ch.isdigit() and ch.isascii() for ch in piece):
            mask[i] = True
    return mask, "digit_token_fallback"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stream", default="",
                    help="stream manifest jsonl (default: s4_stream_v2.jsonl)")
    ap.add_argument("--facts", default="",
                    help="facts jsonl used only as a sanity cross-check")
    ap.add_argument("--addresser", choices=["learned", "meanpool"], default="learned")
    ap.add_argument("--addresser-ckpt", default="results_s4/exp02_addr_aug_dense.pt")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--mode", choices=["kv", "text"], default="kv",
                    help="must match the checkpoint; only affects KV decoding, not keys")
    ap.add_argument("--out", default="results_s5/rekey.npz")
    ap.add_argument("--limit", type=int, default=0, help="only first N active slots (smoke)")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--min-keep-ratio", type=float, default=0.5,
                    help="if value masking would keep fewer rows than this, fall back to base")
    ap.add_argument("--consistency-min", type=float, default=0.9995,
                    help="median cos(recomputed_unmasked_key, stored_key) required to proceed")
    ap.add_argument("--no-drop-unit", action="store_true",
                    help="sensitivity ablation: mask digits only, keep the unit token")
    ap.add_argument("--min-mechanism-n", type=int, default=20,
                    help="minimum number of updated slots before the drift verdict may "
                         "say CONFIRMED. Below this it reports INSUFFICIENT_N instead.")
    ap.add_argument("--allow-inconsistent", action="store_true")
    args = ap.parse_args()

    stream_path = _resolve(args.stream, [
        "s4_stream_v2.jsonl", os.path.join("season4", "data", "s4_stream_v2.jsonl"),
        "s4_stream.jsonl", os.path.join("season4", "data", "s4_stream.jsonl"),
    ], "stream manifest")
    stream = _load_jsonl(stream_path)

    # ---- step -> sentence maps, including update events -------------------
    write_by_step, update_by_target = {}, {}
    for ev in stream:
        st, op = ev.get("step"), ev.get("op")
        if op == "write":
            write_by_step[st] = ev["fact_sentence"]
        elif op == "update" and ev.get("target_step") is not None:
            update_by_target[ev["target_step"]] = ev["fact_sentence"]  # last wins

    print("[manifest] %s  writes=%d updates=%d" % (stream_path, len(write_by_step), len(update_by_target)))

    # ---- model + memory --------------------------------------------------
    from s4_stream_memory import StreamMemory, make_gemma_stream_memory  # noqa: E402
    from s4_stream_memory import _mean_pool_list  # noqa: E402

    if args.addresser == "learned":
        from s4_addresser import load_learned_addresser
        addresser = load_learned_addresser(args.addresser_ckpt)
    else:
        from s4_stream_memory import MeanPoolAddresser
        addresser = MeanPoolAddresser()

    memory, model, tok, _stop = make_gemma_stream_memory(args.model_dir, addresser, mode=args.mode)
    encoder = memory.fact_encoder
    memory, written_end, meta = StreamMemory.load_checkpoint(
        args.checkpoint, encoder, encoder, addresser,
        dequantize_fn=memory.dequantize_fn)
    print("[checkpoint] %s  next_offset=%s  slots=%d  active=%d"
          % (args.checkpoint, written_end, len(memory.slots), memory.stats()["active_slots"]))

    targets = [s for s in memory.slots if s.active and s.key]
    if args.limit:
        targets = targets[: args.limit]

    # ---- main loop -------------------------------------------------------
    rng = random.Random(args.seed)
    rec = {k: [] for k in (
        "slot_id", "created_step", "is_updated", "n_val_tok", "keep_ratio",
        "cos_base_recomputed", "mode_used",
        "key_stored", "key_base", "key_vm", "key_rm",
        "pooled_base", "pooled_vm", "pooled_rm")}
    drift_rows = []          # (slot_id, drift_base, drift_vm) for updated slots
    missing_sentence, fallbacks = [], []
    t0 = time.time()

    for n, slot in enumerate(targets, 1):
        step = slot.created_step
        sent_v2 = update_by_target.get(step) or write_by_step.get(step)
        if not sent_v2:
            missing_sentence.append((slot.slot_id, step))
            continue

        enc = encoder.encode_fact(sent_v2)
        hidden = enc.hidden
        del enc
        arr = hidden.detach().cpu().float().numpy() if hasattr(hidden, "detach") else np.asarray(hidden)
        T, D = arr.shape

        text = _fact_text(sent_v2)
        vmask, how = _value_row_mask(tok, text, T, drop_unit=not args.no_drop_unit)

        keep_all = list(range(T))
        keep_vm = [i for i in range(T) if not vmask[i]]

        # eligible pool for BOTH arms: everything except the BOS row and the
        # trailing newline row.  The value mask never hits those by construction,
        # so restricting the random arm to the same pool keeps the drop count and
        # the pool identical -- only "which tokens" differs.  That is the control.
        eligible = list(range(1, max(1, T - 1)))
        k_drop = len([i for i in eligible if vmask[i]])

        # guarded fallback: never keep fewer than min-keep-ratio rows
        if len(keep_vm) < max(3, int(args.min_keep_ratio * T)):
            fallbacks.append((slot.slot_id, len(keep_vm), T))
            keep_vm = keep_all
            k_drop = 0            # keep the control matched to the (unmasked) arm

        drop_rm = set(rng.sample(eligible, min(k_drop, len(eligible)))) if k_drop else set()
        keep_rm = [i for i in range(T) if i not in drop_rm]
        if len(keep_rm) < 3:                     # degenerate: keep the control usable
            keep_rm = keep_all

        def _key(rows):
            return _l2([float(v) for v in addresser.encode_from_hidden(hidden[rows])])

        def _pooled(rows):
            return [float(v) for v in _mean_pool_list(hidden[rows])]

        key_base_re = _key(keep_all)
        key_vm = _key(keep_vm)
        key_rm = _key(keep_rm)

        rec["slot_id"].append(int(slot.slot_id))
        rec["created_step"].append(int(step) if step is not None else -1)
        rec["is_updated"].append(bool(step in update_by_target))
        rec["n_val_tok"].append(int(vmask.sum()))
        rec["keep_ratio"].append(float(len(keep_vm)) / T)
        rec["cos_base_recomputed"].append(_cos(key_base_re, slot.key))
        rec["mode_used"].append(how)
        rec["key_stored"].append([float(v) for v in slot.key])
        rec["key_base"].append(key_base_re)
        rec["key_vm"].append(key_vm)
        rec["key_rm"].append(key_rm)
        rec["pooled_base"].append(slot.pooled if slot.pooled is not None else _pooled(keep_all))
        rec["pooled_vm"].append(_pooled(keep_vm))
        rec["pooled_rm"].append(_pooled(keep_rm))

        # ---- direct mechanism measurement on updated slots ---------------
        if step in update_by_target and step in write_by_step:
            enc1 = encoder.encode_fact(write_by_step[step])
            h1 = enc1.hidden
            a1 = h1.detach().cpu().float().numpy() if hasattr(h1, "detach") else np.asarray(h1)
            t1 = _fact_text(write_by_step[step])
            m1, _ = _value_row_mask(tok, t1, a1.shape[0], drop_unit=not args.no_drop_unit)
            k1_base = _l2([float(v) for v in addresser.encode_from_hidden(h1)])
            k1_vm = _l2([float(v) for v in addresser.encode_from_hidden(h1[[i for i in range(a1.shape[0]) if not m1[i]]])])
            drift_rows.append((int(slot.slot_id),
                               1.0 - _cos(k1_base, key_base_re),
                               1.0 - _cos(k1_vm, key_vm)))
            del enc1, h1, a1

        del hidden, arr
        if n % 50 == 0 or n == len(targets):
            print("  [rekey] %d/%d  elapsed=%.1fs  keep_ratio(avg)=%.3f"
                  % (n, len(targets), time.time() - t0,
                     float(np.mean(rec["keep_ratio"]))), flush=True)

    if not rec["slot_id"]:
        print("[FATAL] nothing rekeyed")
        return 1

    # ---- SAFETY GATE -----------------------------------------------------
    cons = np.array(rec["cos_base_recomputed"], dtype=np.float32)
    med, mn = float(np.median(cons)), float(np.min(cons))
    print("\n[consistency] cos(recomputed unmasked key, stored key): "
          "median=%.6f  min=%.6f  n=%d" % (med, mn, len(cons)))
    worst = np.argsort(cons)[:5]
    for i in worst:
        print("    worst slot=%d step=%d cos=%.6f updated=%s"
              % (rec["slot_id"][i], rec["created_step"][i], cons[i], rec["is_updated"][i]))

    if med < args.consistency_min and not args.allow_inconsistent:
        print("\n[ABORT] median consistency %.6f < %.6f" % (med, args.consistency_min))
        print("        The recomputed key does not reproduce the stored key, so the")
        print("        sentence recovery / text construction differs from the write path.")
        print("        Fix that before trusting any downstream number.")
        return 1

    # ---- mechanism summary ----------------------------------------------
    n_mech = len(drift_rows)
    rel_mech = None
    print("\n[mechanism] key drift over the %d updated slots found in this run" % n_mech)
    if n_mech < args.min_mechanism_n:
        print("  [!] n=%d < --min-mechanism-n=%d.  Treat every number below as"
              " SUGGESTIVE and do NOT report it as a confirmation.  Re-run without --limit."
              % (n_mech, args.min_mechanism_n))
    if drift_rows:
        db = [r[1] for r in drift_rows]
        dv = [r[2] for r in drift_rows]
        print("  drift_base  = 1-cos(key(v1), key(v2))   median=%.4f  mean=%.4f" % (np.median(db), np.mean(db)))
        print("  drift_vm    = 1-cos(key(v1), key(v2))   median=%.4f  mean=%.4f" % (np.median(dv), np.mean(dv)))
        rel_mech = 1.0 - (np.median(dv) / (np.median(db) or 1e-9))
        print("  relative drift reduction = %.1f%%" % (100.0 * rel_mech))
        if n_mech < args.min_mechanism_n:
            mech_verdict = ("INSUFFICIENT_N (n=%d < %d) -- suggestive only, NOT a confirmation"
                            % (n_mech, args.min_mechanism_n))
        elif rel_mech > 0.30:
            mech_verdict = "CONFIRMED (drift shrinks %.1f%%)" % (100.0 * rel_mech)
        else:
            mech_verdict = "NOT confirmed (drift ~unchanged) -- report honestly"
        print("  H1 mechanism: %s" % mech_verdict)

    # ---- save ------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        slot_id=np.array(rec["slot_id"], dtype=np.int64),
        created_step=np.array(rec["created_step"], dtype=np.int64),
        is_updated=np.array(rec["is_updated"], dtype=bool),
        n_val_tok=np.array(rec["n_val_tok"], dtype=np.int32),
        keep_ratio=np.array(rec["keep_ratio"], dtype=np.float32),
        cos_base_recomputed=cons,
        key_stored=np.array(rec["key_stored"], dtype=np.float32),
        key_base=np.array(rec["key_base"], dtype=np.float32),
        key_vm=np.array(rec["key_vm"], dtype=np.float32),
        key_rm=np.array(rec["key_rm"], dtype=np.float32),
        pooled_base=np.array(rec["pooled_base"], dtype=np.float32),
        pooled_vm=np.array(rec["pooled_vm"], dtype=np.float32),
        pooled_rm=np.array(rec["pooled_rm"], dtype=np.float32),
        drift_base=np.array([r[1] for r in drift_rows], dtype=np.float32),
        drift_vm=np.array([r[2] for r in drift_rows], dtype=np.float32),
        drift_slot_id=np.array([r[0] for r in drift_rows], dtype=np.int64),
        written_end=np.array([int(written_end) if written_end is not None else -1]),
    )

    report = {
        "checkpoint": args.checkpoint,
        "addresser": args.addresser,
        "addresser_ckpt": args.addresser_ckpt if args.addresser == "learned" else None,
        "stream": stream_path,
        "written_end": int(written_end) if written_end is not None else None,
        "n_slots": len(rec["slot_id"]),
        "n_updated": int(np.sum(rec["is_updated"])),
        "mean_n_val_tok": float(np.mean(rec["n_val_tok"])),
        "mean_keep_ratio": float(np.mean(rec["keep_ratio"])),
        "drop_unit": (not args.no_drop_unit),
        "consistency_median": med,
        "consistency_min": mn,
        "mask_mode_counts": {m: rec["mode_used"].count(m) for m in set(rec["mode_used"])},
        "fallbacks": fallbacks,
        "missing_sentence": missing_sentence,
        "drift_base_median": float(np.median([r[1] for r in drift_rows])) if drift_rows else None,
        "drift_vm_median": float(np.median([r[2] for r in drift_rows])) if drift_rows else None,
        "mechanism_n": n_mech,
        "mechanism_rel_reduction": rel_mech,
        "mechanism_min_n": args.min_mechanism_n,
        "mechanism_verdict": (mech_verdict if drift_rows else "no_updated_slots"),
        "key_dim": int(np.array(rec["key_base"]).shape[1]),
        "pooled_dim": int(np.array(rec["pooled_base"]).shape[1]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.splitext(args.out)[0] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n[saved] %s" % args.out)
    print("[saved] %s_report.json" % os.path.splitext(args.out)[0])
    print("[note] key dim unchanged (%d) -> this fix costs 0 extra bytes." % report["key_dim"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
