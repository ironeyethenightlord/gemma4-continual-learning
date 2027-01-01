#!/usr/bin/env python3
"""B0 exp04 (GPU, lab only): forgetting matrix, procedure P-F1 (D3 default).

Standalone fresh-adapter procedure (does NOT touch the exp02 main adapter):
  - Fresh manual LoRA (q/o x L15..34, r=4, alpha=8, seed 20261229 init).
  - Training items sliced into 10 sequential slices in a pinned order:
    rng = Random(20261229); idx = list(range(N)); rng.shuffle(idx) once;
    slice sizes as even as possible (7002 -> [701,701,700*8]).
  - Each slice: 1 epoch continue-training (AdamW fresh per slice, lr=1e-4,
    wd=0, accum batch 8, clip 1.0) -- s2_exp11 sequential-train pattern.
  - After each slice: evaluate the fixed 600-item subsample
    (results_b0/b0_forgetting600.json from exp01, digest c46c6196...)
    through the C-arm extractor path (LoRA-only; anaphora items take the
    frozen A path exactly as in b0_exp03). Parse-correct = FOUND & slot==gold.
  - Retention gate (A3.4): acc_after_slice10 / acc_A_baseline >= 95.0%,
    baseline = frozen A-arm (s1.resolve verbatim) on the SAME 600 items,
    computed in-script (CPU). Paired-diff CI (post10 - A) per U2:
    RandomState(20261231), B=10000, paired by item order.

Outputs: results_b0/b0_forgetting{suffix}.json (overwrites exp03's
SKIP placeholder when run without suffix).

Usage (lab):
  python b0_exp04_forgetting.py --smoke --out-suffix _smoke
  python b0_exp04_forgetting.py
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

RESULTS_DIR = "results_b0"
SEED = 20261229
SEED_BOOT = 20261231
BOOT_B = 10000
LR = 1e-4
ACCUM = 8


def md5_file(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--tier-facts", default="results_s9/s9_tier_facts.jsonl")
    ap.add_argument("--train-items", default="results_b0/b0_train_items.jsonl")
    ap.add_argument("--forgetting-file", default="results_b0/b0_forgetting600.json")
    ap.add_argument("--build-report", default="results_b0/b0_build_report.json")
    ap.add_argument("--max-slices", type=int, default=10)
    ap.add_argument("--train-cap-per-slice", type=int, default=0,
                    help="smoke only: truncate each slice's training items")
    ap.add_argument("--eval-limit", type=int, default=0,
                    help="smoke only: evaluate first N of the 600 items")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    suffix = args.out_suffix or ("_smoke" if args.smoke else "")
    t_wall = time.time()

    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, args.root)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import s7_exp06_stage1_parser as s1
    import s3_exp03_alias_2hop as s3
    import b0_exp03_arms as e3

    runlog = {"script": "b0_exp04_forgetting.py",
              "script_md5": md5_file(os.path.abspath(__file__)),
              "exp03_md5": md5_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "b0_exp03_arms.py"))
             if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "b0_exp03_arms.py")) else None,
              "smoke": bool(args.smoke), "args": vars(args)}

    # gate evidence (full run requires exp01 all PASS_LAB)
    brep = json.load(open(args.build_report, encoding="utf-8"))
    gate_summary = brep.get("md5_gate_summary", {})
    runlog["exp01_gate_summary"] = gate_summary
    if not args.smoke and gate_summary.get("PASS_LAB", 0) != 14:
        print("STOP: exp01 gate not all PASS_LAB: %s" % gate_summary)
        return 3

    def pth(p):
        return p if os.path.isabs(p) else os.path.join(args.root, p)

    items = e3.load_jsonl(pth(args.train_items))
    fdat = json.load(open(pth(args.forgetting_file), encoding="utf-8"))
    forget_items = list(fdat["items"])
    if args.eval_limit:
        forget_items = forget_items[:args.eval_limit]
    assert fdat.get("digest") == "c46c6196b7c1e038ec4f17468ba47b40", \
        "forgetting digest mismatch: %s" % fdat.get("digest")
    print("train items=%d forget items=%d (digest ok)" % (len(items), len(forget_items)), flush=True)

    # registries + frozen L3 + A baseline on the 600 (CPU)
    model_l3 = e3.train_frozen_model(s1, np, pth(args.facts))
    tier_rows = e3.load_jsonl(pth(args.tier_facts))
    regs = {t: s1.Registry([r for r in tier_rows if r["tier"] == t]) for t in e3.TIERS}

    def a_correct(rec):
        r = s1.resolve(rec["text"], rec.get("context_text"),
                       regs[rec["tier"]], model_l3, e3.TAU, e3.DELTA)
        return bool(r["state"] == "FOUND" and r.get("pred_slot_id") == rec["gold_slot_id"])

    base_vec = [1 if a_correct(r) else 0 for r in forget_items]
    base_acc = sum(base_vec) / len(base_vec) if base_vec else None
    print("A baseline on 600: %d/%d = %.4f" % (sum(base_vec), len(base_vec), base_acc), flush=True)

    # GPU model + fresh LoRA
    import torch
    import torch.nn.functional as F
    torch.manual_seed(SEED)
    tok, gmodel = s3.load_e2b_ple_cpu(args.model_dir)
    tt_checks, end_id = e3.turn_token_checks(tok)
    runlog["turn_token_checks"] = tt_checks
    assert all(tt_checks.values()), (
        "turn-token gates failed (Amendment B0-C): %s"
        % {k: v for k, v in tt_checks.items() if not v})
    for p in gmodel.parameters():
        p.requires_grad_(False)
    attached = e3.attach_lora(gmodel)
    params = []
    for li, pname in attached:
        mod = getattr(gmodel.model.layers[li].self_attn, pname)
        params += [mod.A, mod.B]
    try:
        gmodel.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        try:
            gmodel.model.gradient_checkpointing = True
        except Exception:
            pass
    try:
        gmodel.enable_input_require_grads()
    except Exception:
        pass
    stops = s3.get_stop_ids(tok)

    def encode_item(item):
        p_ids = e3.encode_text(tok, e3.prompt_v2(item["text"]))
        a_ids = e3.encode_text(
            tok, "mention=%s\tattr=%s" % (item["mention"], item["attr"])) + [end_id]
        full = torch.tensor([p_ids + a_ids], device="cuda:0")
        return full, len(p_ids), len(a_ids)

    encoded = [encode_item(it) for it in items]

    def eval_vec(items):
        """C-arm parse-correct vector over items, batched extraction
        (e3.gen_extractor_batch; anaphora items take frozen A path)."""
        staged = []   # (rec, reg, a_tuple_or_None, result_or_None)
        pending = []  # (staged_idx, text)
        for rec in items:
            reg = regs[rec["tier"]]
            a_tuple = s1.extract(rec["text"], rec.get("context_text"), reg)
            if a_tuple[2] == "anaphora":
                r = e3.resolve_tail(s1, np, a_tuple[0], a_tuple[1], a_tuple[3],
                                    reg, model_l3)
                staged.append((rec, reg, a_tuple, r))
            else:
                staged.append((rec, reg, a_tuple, None))
                pending.append((len(staged) - 1, rec["text"]))
        if pending:
            try:
                batch_res = e3.gen_extractor_batch(
                    tok, gmodel, stops, [t for _, t in pending])
                parsed_list = [p for p, _info in batch_res]
            except Exception as exc:
                print("[eval_vec] batched generation failed (%s: %s); "
                      "falling back to single-item generation"
                      % (type(exc).__name__, exc), flush=True)
                parsed_list = [e3.gen_extractor_single(
                    tok, gmodel, stops, t)[0] for _, t in pending]
            for (si, _t), parsed in zip(pending, parsed_list):
                rec, reg, a_tuple, _r = staged[si]
                r, _src = e3.apply_parsed(s1, np, "C", rec, reg, model_l3,
                                          a_tuple, parsed)
                staged[si] = (rec, reg, a_tuple, r)
        return [1 if (r["state"] == "FOUND" and
                      r.get("pred_slot_id") == rec["gold_slot_id"]) else 0
                for (rec, _reg, _a, r) in staged]

    # pinned slice order
    rng = random.Random(SEED)
    order = list(range(len(items)))
    rng.shuffle(order)
    n = len(order)
    base_sz, rem = divmod(n, 10)
    sizes = [base_sz + 1 if i < rem else base_sz for i in range(10)]
    slices = []
    off = 0
    for sz in sizes:
        slices.append(order[off:off + sz])
        off += sz
    runlog["slice_sizes"] = sizes

    per_slice = []
    last_vec = None
    gmodel.train()
    for si, sidx in enumerate(slices[:args.max_slices]):
        if args.train_cap_per_slice:
            sidx = sidx[:args.train_cap_per_slice]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        opt.zero_grad(set_to_none=True)
        loss_sum, steps = 0.0, 0
        for step, ii in enumerate(sidx):
            full, p_len, a_len = encoded[ii]
            h = gmodel.model(input_ids=full, use_cache=False)
            logits = gmodel.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                   tgt.reshape(-1))
            (loss / ACCUM).backward()
            loss_sum += float(loss.item()); steps += 1
            if (step + 1) % ACCUM == 0 or step == len(sidx) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
        gmodel.eval()
        vec = eval_vec(forget_items)
        last_vec = vec
        acc = sum(vec) / len(vec) if vec else None
        per_slice.append({"slice": si + 1, "n_train": len(sidx),
                          "avg_loss": round(loss_sum / max(steps, 1), 4),
                          "forget_correct": sum(vec), "forget_n": len(vec),
                          "forget_acc": acc})
        print("[slice %d/%d] loss=%.4f 600-acc=%.4f (%d/%d) elapsed=%.1fmin"
              % (si + 1, len(slices), per_slice[-1]["avg_loss"], acc,
                 sum(vec), len(vec), (time.time() - t_wall) / 60.0), flush=True)
        gmodel.train()
        del opt
    gmodel.eval()

    # deltaW of the forgetting adapter (informational)
    num = den = 0.0
    for li, pname in attached:
        mod = getattr(gmodel.model.layers[li].self_attn, pname)
        with torch.no_grad():
            dw = (mod.B.float() @ mod.A.float()) * mod.scale
            w = mod.base.weight.detach().float()
            num += float((dw * dw).sum().item()); den += float((w * w).sum().item())
    rel_dw = math.sqrt(num / den) if den > 0 else None

    result = {
        "procedure": "P-F1 (design memo Sec.5, D3 default)",
        "smoke": bool(args.smoke),
        "slices_run": len(per_slice),
        "per_slice": per_slice,
        "baseline_A": {"correct": sum(base_vec), "n": len(base_vec),
                       "acc": base_acc},
        "forgetting_digest": fdat.get("digest"),
        "adapter_deltaw_rel_norm": rel_dw,
        "runlog": runlog,
        "wall_minutes": round((time.time() - t_wall) / 60.0, 2),
    }
    if len(per_slice) == 10 and not args.smoke and last_vec is not None and base_acc:
        post_acc = sum(last_vec) / len(last_vec)
        retention = post_acc / base_acc
        bv = np.array(base_vec, dtype=float); pv = np.array(last_vec, dtype=float)
        rngb = np.random.RandomState(SEED_BOOT)
        idx = rngb.randint(0, len(bv), size=(BOOT_B, len(bv)))
        boot = (pv[idx].mean(axis=1) - bv[idx].mean(axis=1)) * 100.0
        result["post10_acc"] = post_acc
        result["retention_ratio"] = retention
        result["retention_pass_ge_95pct"] = bool(retention >= 0.95)
        result["paired_diff_pp"] = float((pv.mean() - bv.mean()) * 100.0)
        result["paired_diff_ci95_pp"] = [float(np.percentile(boot, 2.5)),
                                         float(np.percentile(boot, 97.5))]
        result["item_ids_order"] = [r["item_id"] for r in forget_items]
        result["post10_correct_vec"] = last_vec
        result["baseline_correct_vec"] = base_vec
    else:
        result["retention_ratio"] = None
        result["note"] = "retention computed only on the full 10-slice run"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "b0_forgetting%s.json" % suffix)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1, default=str)
    print("[done] %s retention=%s wall=%.1fmin"
          % (out_path, result.get("retention_ratio"), result["wall_minutes"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
