#!/usr/bin/env python3
"""B0 exp02 (GPU, lab only): LoRA extractor training for arm B/C.

UNFROZEN DRAFT until its MD5 is written into FREEZE_LOG with
B0_IMPLEMENTATION_DESIGN.md (user sign-off on design pins D1-D6).
Do not run the full training before that freeze.

What this pins (A3 + lab precedents, see design memo Sec.4):
  - Task: SFT  text -> "mention={mention}\\tattr={attr}" + <turn|>,
    prompt = prompt_v2(text) (Amendment B0-C pinned official Gemma 4
    chat-template string), completion-only loss. Epoch 1/2 intermediate
    adapters are also saved (read-only record; training unchanged).
  - Data: results_b0/b0_train_items.jsonl from b0_exp01_build_data.py
    (7002 items expected; --limit-items is smoke-only and marks outputs).
  - LoRA: MANUAL implementation copied/adapted from the lab-proven
    s2_exp11_lora_consolidate.py pattern (peft is NOT used: the s3 PLE
    cpu/cuda hooks + manual modules are the proven path on this machine).
    r=4, alpha=8.0 (s2 precedent; A3 pins r only), layers 15..34,
    modules q_proj/k_proj/v_proj/o_proj (A3.14.2).
  - Optim: AdamW lr=1e-4 wd=0.0 constant, no schedule, no val early stop;
    effective batch 8 via gradient accumulation over single sequences
    (s2 per-item loop pattern, no padding); 3 epochs (A3.7).
    Grad clip 1.0 (s2 precedent). Gradient checkpointing on (s2 precedent).
  - Seeds: torch.manual_seed(20261229) before attach (A init);
    random.Random(20261229) shuffles item order at each epoch start.
  - dW gate: rel = ||dW||_F / ||W||_F over all targeted base weights,
    dW = (alpha/r) * B@A. Written to b0_deltaw.json; rel > 0.02 prints
    STOP_DELTAW and exits 5 (adapter still saved for inspection, arms
    script must refuse to run on a stopped adapter).

Usage (lab):
  python b0_exp02_train_lora.py --probe
  python b0_exp02_train_lora.py --limit-items 64 --out-prefix results_b0/lora_smoke
  python b0_exp02_train_lora.py
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

SEED = 20261229
LORA_R = 4
LORA_ALPHA = 8.0
LORA_LAYERS = (15, 34)                      # inclusive, A3.14.2
LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
EPOCHS = 3
LR = 1e-4
ACCUM = 8
DELTAW_MAX = 0.02
RESULTS_DIR = "results_b0"


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prompt_v2(query_text):
    """Amendment B0-C: official Gemma 4 chat-template string, pinned
    literally. Encodes (production path below) to
    [2, 105, ..., 106, 107, 105, ...] -- real Gemma 4 turn tokens."""
    return "<bos><|turn>user\n%s<turn|>\n<|turn>model\n" % query_text


def encode_text(tok, text):
    """Production tokenize path: explicit add_special_tokens=False (the
    literal string already carries <bos>; never let tokenizer add one)."""
    return tok(text, add_special_tokens=False)["input_ids"]


def turn_token_checks(tok):
    """Fail-closed Gemma 4 turn-token gates (Amendment B0-C S2.3).
    Every encoding assertion goes through encode_text (production path).
    Returns (checks dict, end_id)."""
    end_id = tok.convert_tokens_to_ids("<turn|>")
    unk_id = tok.unk_token_id
    pad_id = tok.pad_token_id
    checks = {}
    checks["end_id_is_106"] = (end_id == 106)
    checks["end_id_not_unk"] = (unk_id is None or end_id != unk_id)
    checks["end_id_not_pad"] = (pad_id is None or end_id != pad_id)
    checks["turn_start_single_105"] = encode_text(tok, "<|turn>") == [105]
    checks["turn_end_single_106"] = encode_text(tok, "<turn|>") == [106]
    checks["eos_single_1"] = encode_text(tok, "<eos>") == [1]
    checks["prompt_test_pinned"] = (
        encode_text(tok, prompt_v2("test")) ==
        [2, 105, 2364, 107, 2181, 106, 107, 105, 4368, 107])
    tmpl_fn = getattr(tok, "apply_chat_template", None)

    def _tmpl_ids(q):
        if tmpl_fn is None:
            return None
        s = tmpl_fn([{"role": "user", "content": q}], tokenize=False,
                    add_generation_prompt=True)
        return encode_text(tok, s)

    checks["prompt_matches_template_test"] = (
        _tmpl_ids("test") == encode_text(tok, prompt_v2("test")))
    zh_sample = "桑梨风电场二号的风机数量是多少？\n请回答数值和单位"
    checks["prompt_matches_template_zh_newline"] = (
        _tmpl_ids(zh_sample) == encode_text(tok, prompt_v2(zh_sample)))
    return checks, end_id


def target_str(item):
    return "mention=%s\tattr=%s" % (item["mention"], item["attr"])


# --------------------------------------------------------------------------
# Manual LoRA, adapted from lab s2_exp11_lora_consolidate.py (LoRALinear /
# attach_lora), extended from q/o to q/k/v/o per A3.14.2.
# --------------------------------------------------------------------------
def make_lora_classes():
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base, r=4, alpha=8.0):
            super().__init__()
            self.base = base
            self.scale = alpha / r
            self.A = nn.Parameter(torch.empty(r, base.in_features, device="cuda", dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda", dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            for p in self.base.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            y = self.base(x)
            delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
            return y + delta.to(y.dtype)

    return LoRALinear


def attach_lora(model, layers=LORA_LAYERS, modules=LORA_MODULES, r=LORA_R, alpha=LORA_ALPHA):
    LoRALinear = make_lora_classes()
    lo, hi = layers
    params, attached, names = [], [], []
    for li in range(lo, hi + 1):
        attn = model.model.layers[li].self_attn
        for pname in modules:
            if hasattr(attn, pname):
                w = LoRALinear(getattr(attn, pname), r=r, alpha=alpha)
                setattr(attn, pname, w)
                params += [w.A, w.B]
                attached.append((li, pname))
                names.append("model.layers.%d.self_attn.%s" % (li, pname))
    return params, attached, names, LoRALinear


def deltaw_stats(attached_pairs):
    """attached_pairs: list of (name, LoRALinear). Frobenius rel norm."""
    import torch
    num = 0.0
    den = 0.0
    per = {}
    for name, mod in attached_pairs:
        with torch.no_grad():
            dw = (mod.B.float() @ mod.A.float()) * mod.scale
            w = mod.base.weight.detach().float()
            n_i = float((dw * dw).sum().item())
            d_i = float((w * w).sum().item())
        num += n_i
        den += d_i
        per[name] = {"rel": math.sqrt(n_i / d_i) if d_i > 0 else None,
                     "dw_fro": math.sqrt(n_i), "w_fro": math.sqrt(d_i)}
    rel = math.sqrt(num / den) if den > 0 else None
    return rel, per


def encode_item(tok, item, end_id):
    p_ids = encode_text(tok, prompt_v2(item["text"]))
    a_ids = encode_text(tok, target_str(item)) + [end_id]
    return p_ids, a_ids


def parse_target(s):
    """Mirror of the eval-side parser (b0_exp03). Keep in sync by eye."""
    s = (s or "").strip().splitlines()[0] if (s or "").strip() else ""
    if "\t" not in s:
        return None
    left, _, right = s.partition("\t")
    if not left.startswith("mention=") or not right.startswith("attr="):
        return None
    mention = left[len("mention="):].strip()
    attr = right[len("attr="):].strip()
    if not mention or not attr:
        return None
    return mention, attr


def run_probe(args):
    import torch  # noqa: F401  (env check only)
    from transformers import AutoTokenizer
    items = load_jsonl(args.train_items)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tt_checks, end_id = turn_token_checks(tok)
    checks = dict(tt_checks)
    checks["n_items_gt_0"] = len(items) > 0
    bad = 0
    max_total = 0
    for it in items:
        p_ids, a_ids = encode_item(tok, it, end_id)
        max_total = max(max_total, len(p_ids) + len(a_ids))
        decoded = tok.decode(a_ids[:-1], skip_special_tokens=True)
        if parse_target(decoded) != (it["mention"], it["attr"]):
            bad += 1
    checks["all_targets_roundtrip"] = bad == 0
    checks["sources_present"] = all(k in items[0] for k in
                                    ("source", "text", "mention", "attr")) if items else False
    rep = {"checks": checks, "n_items": len(items), "target_roundtrip_bad": bad,
           "max_seq_len": max_total, "end_id": end_id,
           "prompt_example": prompt_v2(items[0]["text"]) if items else None,
           "target_example": target_str(items[0]) if items else None,
           "probe_verdict": "PROBE_PASS" if all(checks.values()) else "PROBE_FAIL"}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0 if rep["probe_verdict"] == "PROBE_PASS" else 3


def run_train(args):
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import torch.nn.functional as F
    import s3_exp03_alias_2hop as s3

    torch.manual_seed(SEED)
    items = load_jsonl(args.train_items)
    if args.limit_items:
        items = items[:args.limit_items]
    tok, model = s3.load_e2b_ple_cpu(args.model_dir)
    tt_checks, end_id = turn_token_checks(tok)
    assert all(tt_checks.values()), (
        "turn-token gates failed (Amendment B0-C): %s"
        % {k: v for k, v in tt_checks.items() if not v})

    for p in model.parameters():
        p.requires_grad_(False)
    params, attached, names, _ = attach_lora(model)
    # ARCHITECTURE FACT (lab diagnostic 2026-12-31): Gemma4TextAttention
    # local/KV-sharing layers expose ONLY q_proj/o_proj; k_proj/v_proj
    # exist only on global layers (e.g. L0). All of L15..34 are local,
    # so A3.14.2 "q/k/v/o" adapts to 'every projection that exists in
    # L15..34' = q/o x 20 = 40 (same reason s2_exp11 attaches q/o only).
    # The attached set is pinned exactly; any other pattern stops.
    expected = {(li, p) for li in range(LORA_LAYERS[0], LORA_LAYERS[1] + 1)
                for p in ("q_proj", "o_proj")}
    if set(attached) != expected:
        print("[lora] ARCH_MISMATCH attached=%s" % (sorted(attached),), flush=True)
        raise SystemExit("architecture mismatch: expected q/o on L%d..%d only "
                         "(40 modules); stopping -- see design memo deviation note"
                         % (LORA_LAYERS[0], LORA_LAYERS[1]))
    n_params = sum(p.numel() for p in params)
    print("[lora] attached %d modules L%d..%d r=%d alpha=%.1f params=%.3fM"
          % (len(attached), LORA_LAYERS[0], LORA_LAYERS[1], LORA_R, LORA_ALPHA, n_params / 1e6), flush=True)

    # gradient checkpointing: proper API first, s2 attribute fallback second
    ckpt_mode = "none"
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ckpt_mode = "api_use_reentrant_false"
    except Exception as exc:
        print("[ckpt] API failed (%s); falling back to attribute (s2 style)" % exc, flush=True)
        try:
            model.model.gradient_checkpointing = True
            ckpt_mode = "attribute_s2_style"
        except Exception as exc2:
            print("[ckpt] attribute fallback failed (%s); continuing without" % exc2, flush=True)
    try:
        model.enable_input_require_grads()
    except Exception:
        pass

    encoded = []
    for it in items:
        p_ids, a_ids = encode_item(tok, it, end_id)
        full = torch.tensor([p_ids + a_ids], device="cuda:0")
        encoded.append((full, len(p_ids), len(a_ids)))

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rng = random.Random(SEED)
    order = list(range(len(encoded)))
    loss_hist = []
    intermediate_adapters = []
    t_start = time.time()
    model.train()
    for ep in range(1, EPOCHS + 1):
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_loss, steps = 0.0, 0
        for step, idx in enumerate(order):
            full, p_len, a_len = encoded[idx]
            h = model.model(input_ids=full, use_cache=False)
            logits = model.lm_head(h.last_hidden_state[:, p_len - 1:p_len - 1 + a_len, :])
            tgt = full[:, p_len:p_len + a_len]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
            (loss / ACCUM).backward()
            ep_loss += float(loss.item())
            steps += 1
            if (step + 1) % ACCUM == 0 or step == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (step + 1) % 400 == 0:
                print("  ep%d %d/%d loss~%.4f elapsed=%.1fmin"
                      % (ep, step + 1, len(order), ep_loss / max(steps, 1),
                         (time.time() - t_start) / 60.0), flush=True)
        avg = ep_loss / max(steps, 1)
        loss_hist.append(round(avg, 4))
        print("[lora ep %d/%d] avg_loss=%.4f elapsed=%.1fmin"
              % (ep, EPOCHS, avg, (time.time() - t_start) / 60.0), flush=True)
        if ep < EPOCHS:
            # Amendment B0-C guardrail: read-only ep1/ep2 snapshots.
            # Saving only; no effect on training state or RNG sequence.
            ep_path = args.out_prefix + "_adapter_ep%d.pt" % ep
            os.makedirs(os.path.dirname(os.path.abspath(ep_path)),
                        exist_ok=True)
            ep_state = {}
            for li2, pname2 in attached:
                mod2 = getattr(model.model.layers[li2].self_attn, pname2)
                nm2 = "model.layers.%d.self_attn.%s" % (li2, pname2)
                ep_state[nm2 + ".A"] = mod2.A.detach().cpu()
                ep_state[nm2 + ".B"] = mod2.B.detach().cpu()
            torch.save(ep_state, ep_path)
            intermediate_adapters.append(ep_path)
            print("[adapter ep%d saved] %s" % (ep, ep_path), flush=True)
    model.eval()

    attached_pairs = []
    for li, pname in attached:
        mod = getattr(model.model.layers[li].self_attn, pname)
        attached_pairs.append(("model.layers.%d.self_attn.%s" % (li, pname), mod))
    rel, per = deltaw_stats(attached_pairs)
    stop = bool(rel is not None and rel > DELTAW_MAX)
    print("[deltaW] rel_norm=%.6f stop=%s" % (rel if rel is not None else -1, stop), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    adapter_path = args.out_prefix + "_adapter.pt"
    state = {}
    for name, mod in attached_pairs:
        state[name + ".A"] = mod.A.detach().cpu()
        state[name + ".B"] = mod.B.detach().cpu()
    torch.save(state, adapter_path)

    deltaw = {"rel_norm": rel, "max_allowed": DELTAW_MAX, "stop": stop,
              "per_module": per, "n_modules": len(attached_pairs),
              "r": LORA_R, "alpha": LORA_ALPHA, "layers": list(LORA_LAYERS)}
    dw_path = os.path.join(RESULTS_DIR, "b0_deltaw.json") if not args.limit_items else args.out_prefix + "_deltaw.json"
    with open(dw_path, "w", encoding="utf-8") as fh:
        json.dump(deltaw, fh, ensure_ascii=False, indent=1)

    s3_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3_exp03_alias_2hop.py")
    if not os.path.isfile(s3_path):
        s3_path = os.path.join(os.getcwd(), "s3_exp03_alias_2hop.py")
    cfg = {
        "script": "b0_exp02_train_lora.py",
        "script_md5": md5_file(os.path.abspath(__file__)),
        "s3_helper_md5": md5_file(s3_path) if os.path.isfile(s3_path) else None,
        "train_items": args.train_items,
        "train_items_md5": md5_file(args.train_items) if os.path.isfile(args.train_items) else None,
        "model_dir": args.model_dir,
        "seed": SEED, "epochs": EPOCHS, "lr": LR, "accum_batch": ACCUM,
        "weight_decay": 0.0, "grad_clip": 1.0, "ckpt_mode": ckpt_mode,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "layers": list(LORA_LAYERS),
                 "modules": list(LORA_MODULES), "module_names": names,
                 "n_params": int(n_params), "implementation": "manual (s2_exp11 precedent)"},
        "n_items": len(items), "smoke": bool(args.limit_items),
        "loss_history_avg": loss_hist,
        "deltaw_rel_norm": rel, "deltaw_stop": stop,
        "adapter_path": adapter_path,
        "intermediate_adapters": intermediate_adapters,
        "minutes": round((time.time() - t_start) / 60.0, 2),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 1024 ** 3),
        "torch": torch.__version__,
    }
    try:
        import transformers
        cfg["transformers"] = transformers.__version__
    except Exception:
        pass
    cfg_path = args.out_prefix + "_config.json"
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=1)
    print("[done] adapter=%s config=%s deltaw=%s" % (adapter_path, cfg_path, dw_path), flush=True)
    if stop:
        print("STOP_DELTAW: rel_norm > 0.02 -- arms must NOT run on this adapter")
        return 5
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--train-items", default=os.path.join(RESULTS_DIR, "b0_train_items.jsonl"))
    ap.add_argument("--out-prefix", default=os.path.join(RESULTS_DIR, "lora_adapter"))
    ap.add_argument("--limit-items", type=int, default=0, help="smoke only")
    ap.add_argument("--probe", action="store_true", help="tokenizer/parse checks only, no training")
    args = ap.parse_args()
    return run_probe(args) if args.probe else run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
