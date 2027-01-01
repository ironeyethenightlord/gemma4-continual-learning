#!/usr/bin/env python3
"""B0 exp03 (GPU for B/C arms, lab only): A/B/C evaluation + gates evidence.

UNFROZEN DRAFT until MD5-frozen with B0_IMPLEMENTATION_DESIGN.md
(user confirmed design defaults D1-D7 + D4 full-2400 diagnostic scope
on 2026-12-31; freeze after lab crash-smoke of the batched generation
path passes).

Arms (design memo Sec.3, D1 = B2 enumeration-first stacking):
  A: s7_exp06 extract() + frozen resolve tail (sandbox-verified
     equivalent to s1.resolve() 140/140; A-anchor check below guards
     it at full scale: per-cell answerable counts must reproduce the
     S9 baseline table exactly, else abort exit 6 before GPU arms).
  B: A extraction when clean (mode literal/truncated/stem, or anaphora
     via context); LoRA extractor rescues surface/fallback mentions;
     LoRA parse failure falls back to A.
  C: LoRA extractor only (enumeration deleted); parse failure uses the
     exp06 fallback cleaning WITHOUT BOILER_PREFIX stripping.
Shared frozen downstream: candidates_for + features + L3 logreg
(tau=0.70, delta=0.20, model = train_frozen_model procedure copied
from s9_exp02_probe). Candidates/features are memoised (pure-function
caches, semantics unchanged). G1/G2 measures identical to s9_exp02
evaluate() (answerable: FOUND & pred_slot==gold; sibling/unknown/
deleted: state != FOUND on leave-one-out registry).

LoRA generation: batched greedy (left-padded, batch 16) with an
in-script equivalence guard against single-item generation on a
probe subset; any mismatch or error falls back to single-item mode
for the whole run (recorded in runlog as gen_mode). Parsed extractions
are cached and reused by the diagnostic phase (no re-generation).

LoRA model: manual modules identical to b0_exp02 (q/o x L15..34, r=4,
alpha=8) plus an `enabled` toggle used ONLY to run A-arm diagnostic/
TTFT generation on the unadapted base model. Adapter deltaW stop
(config) refuses the run (exit 5).

Diagnostic + TTFT (D4 full scope): all 2400 answerable items x 3 arms,
KV prematerialized per slot (S8 P-style), timing pattern from s8_exp03
(t0 at resolve; first 10 FOUND per arm-cell excluded from TTFT; p50
main). Generation correctness is DIAGNOSTIC ONLY.

Gates/labels in b0_decision.json are CANDIDATE computations for
reconciliation; both sides adjudicate independently from
b0_detail.jsonl. Forgetting lives in b0_exp04_forgetting.py (P-F1);
this script writes only the SKIP placeholder for it.

Outputs in results_b0/ (suffix via --out-suffix, "" full / "_smoke"):
  b0_arms.json b0_bytes.json b0_decision.json b0_ttft.json
  b0_forgetting.json b0_detail.jsonl b0_runlog.json

Usage (lab):
  python b0_exp03_arms.py --smoke-limit-per-cell 5 --skip-diagnostic \
      --adapter-prefix results_b0/lora_smoke --out-suffix _smoke
  python b0_exp03_arms.py            # full, needs full adapter + exp01 gate PASS_LAB
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time

RESULTS_DIR = "results_b0"
TAU, DELTA = 0.70, 0.20
TIERS = ("T0", "T1", "T2", "T3")
QS = ("Q0", "Q1", "Q2")
BASELINE = {("T0", "Q0"): 200, ("T0", "Q1"): 143, ("T0", "Q2"): 189,
            ("T1", "Q0"): 200, ("T1", "Q1"): 141, ("T1", "Q2"): 166,
            ("T2", "Q0"): 200, ("T2", "Q1"): 153, ("T2", "Q2"): 151,
            ("T3", "Q0"): 43, ("T3", "Q1"): 40, ("T3", "Q2"): 159}
MAIN5 = [("T0", "Q1"), ("T1", "Q1"), ("T2", "Q1"), ("T3", "Q1"), ("T3", "Q0")]
MAIN5_MIN = {("T0", "Q1"): 183, ("T1", "Q1"): 181, ("T2", "Q1"): 193,
             ("T3", "Q1"): 80, ("T3", "Q0"): 83}
SECONDARY = [c for c in [(t, q) for t in TIERS for q in QS] if c not in MAIN5]
LORA_R, LORA_ALPHA = 4, 8.0
LORA_LAYERS = (15, 34)
SEED_BOOT = 20261231
BOOT_B = 10000
SEED_TRAIN = 20261229


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_v2(query_text):
    """Amendment B0-C: official Gemma 4 chat-template string, pinned
    literally. Identical definition to b0_exp02 (verified by stub test)."""
    return "<bos><|turn>user\n%s<turn|>\n<|turn>model\n" % query_text


def encode_text(tok, text):
    """Production tokenize path: explicit add_special_tokens=False (the
    literal string already carries <bos>; never let tokenizer add one)."""
    return tok(text, add_special_tokens=False)["input_ids"]


def turn_token_checks(tok):
    """Fail-closed Gemma 4 turn-token gates (Amendment B0-C S2.3).
    Every encoding assertion goes through encode_text (production path).
    Returns (checks dict, end_id). Identical to b0_exp02."""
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


def parse_target(s):
    """Mirror of b0_exp02_train_lora.parse_target. Keep in sync."""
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


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


# ---------------------------------------------------------------------------
# Extractor generation (single + batched greedy; same prompts/stops).
# ---------------------------------------------------------------------------
def gen_extractor_single(tok, model, stops, text, max_new=48):
    """Returns (parsed, ms, info). info is read-only record metadata
    (Amendment B0-C guardrail): raw decoded string, generated-token
    count (stop token excluded), and the stop token id (None = the
    loop exhausted max_new without stopping)."""
    import torch
    ids = torch.tensor([encode_text(tok, prompt_v2(text))],
                       dtype=torch.long, device="cuda:0")
    gen, cur = [], ids
    cur_pos = torch.arange(0, ids.shape[1], device="cuda:0").unsqueeze(0)
    past = None
    stop_id = None
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_new):
            h = model.model(input_ids=cur, past_key_values=past,
                            position_ids=cur_pos, use_cache=True)
            past = h.past_key_values
            nxt = int(model.lm_head(h.last_hidden_state[:, -1:, :])[:, -1, :].argmax(-1).item())
            if nxt in stops:
                stop_id = nxt
                break
            gen.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda:0", dtype=torch.long)
            cur_pos = cur_pos[:, -1:] + 1
        del past
    ms = (time.perf_counter() - t0) * 1000.0
    raw = tok.decode(gen, skip_special_tokens=True)
    info = {"raw": raw, "gen_len": len(gen), "stop_id": stop_id}
    return parse_target(raw), ms, info


def gen_extractor_batch(tok, model, stops, texts, batch_size=16, max_new=48):
    """Left-padded batched greedy generation. Returns list of
    (parsed, info) per text: parsed is (mention, attr) or None; info is
    the read-only record dict of gen_extractor_single (raw string,
    generated-token count, stop token id or None if max_new exhausted).
    Finished rows are masked out; decoded output per row stops at its
    first stop token."""
    import torch
    out = [None] * len(texts)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for s in range(0, len(texts), batch_size):
        chunk = texts[s:s + batch_size]
        prompt_ids = [encode_text(tok, prompt_v2(t)) for t in chunk]
        maxlen = max(len(x) for x in prompt_ids)
        bsz = len(chunk)
        input_ids = torch.full((bsz, maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((bsz, maxlen), dtype=torch.long)
        pos = torch.zeros((bsz, maxlen), dtype=torch.long)
        for i, pids in enumerate(prompt_ids):
            ln = len(pids)
            pad = maxlen - ln
            input_ids[i, pad:] = torch.tensor(pids, dtype=torch.long)
            attn[i, pad:] = 1
            pos[i, pad:] = torch.arange(ln, dtype=torch.long)
        gens = [[] for _ in range(bsz)]
        finished = [False] * bsz
        stop_ids_row = [None] * bsz
        cur = input_ids.to("cuda:0")
        cur_mask = attn.to("cuda:0")
        cur_pos = pos.to("cuda:0")
        past = None
        with torch.no_grad():
            for _ in range(max_new):
                h = model.model(input_ids=cur, attention_mask=cur_mask,
                                position_ids=cur_pos, past_key_values=past,
                                use_cache=True)
                past = h.past_key_values
                nxt = model.lm_head(h.last_hidden_state[:, -1, :]).argmax(-1)
                for i, tid in enumerate(nxt.tolist()):
                    if not finished[i]:
                        if tid in stops:
                            finished[i] = True
                            stop_ids_row[i] = tid
                        else:
                            gens[i].append(tid)
                if all(finished):
                    break
                cur = nxt.unsqueeze(1)
                add = torch.tensor([0 if f else 1 for f in finished],
                                   device="cuda:0").unsqueeze(1)
                cur_mask = torch.cat([cur_mask, add], dim=1)
                cur_pos = cur_pos[:, -1:] + 1
            del past
        for i in range(bsz):
            raw_i = tok.decode(gens[i], skip_special_tokens=True)
            info_i = {"raw": raw_i, "gen_len": len(gens[i]),
                      "stop_id": stop_ids_row[i]}
            out[s + i] = (parse_target(raw_i), info_i)
    return out


# ---------------------------------------------------------------------------
# Frozen downstream tail: copied from s7_exp06 resolve() AFTER extract().
# Memoised candidates/features wrappers (pure-function caches; semantics
# unchanged -- exp06 resolve() itself is never edited).
# ---------------------------------------------------------------------------
_CAND_CACHE = {}
_FEAT_CACHE = {}


def _candidates(s1, mention, ctx_ent, reg):
    key = (id(reg), mention, ctx_ent)
    hit = _CAND_CACHE.get(key)
    if hit is None:
        if len(_CAND_CACHE) > 200000:
            _CAND_CACHE.clear()
        hit = s1.candidates_for(mention, ctx_ent, reg)
        _CAND_CACHE[key] = hit
    return hit


def _features(s1, mention, e, attr, ca, ctx_ent):
    key = (mention, e, attr, ca, ctx_ent)
    hit = _FEAT_CACHE.get(key)
    if hit is None:
        if len(_FEAT_CACHE) > 400000:
            _FEAT_CACHE.clear()
        hit = tuple(s1.features(mention, e, attr, ca, ctx_ent))
        _FEAT_CACHE[key] = hit
    return hit


def resolve_tail(s1, np, mention, attr, ctx_ent, reg, model):
    cand_ents = _candidates(s1, mention, ctx_ent, reg)
    slots = []
    for e in cand_ents:
        attrs = [attr] if attr else sorted({a for (ee, a) in reg.slot_by_ea if ee == e})
        for ca in attrs:
            if (e, ca) in reg.slot_by_ea:
                slots.append((e, ca))
    if not slots:
        return {"state": "NOT_FOUND", "mention": mention, "attr": attr,
                "cand_entities": cand_ents, "top_prob": 0.0}
    X = [_features(s1, mention, e, attr, ca, ctx_ent) for (e, ca) in slots]
    probs = s1.predict(model, X)
    order = np.argsort(-probs)
    top = int(order[0])
    second_p = float(probs[order[1]]) if len(order) > 1 else 0.0
    top_p = float(probs[top])
    if top_p >= TAU and (top_p - second_p) >= DELTA:
        state = "FOUND"
    elif top_p < TAU:
        state = "NOT_FOUND"
    else:
        state = "AMBIGUOUS"
    e, ca = slots[top]
    return {"state": state, "mention": mention, "attr": attr,
            "cand_entities": cand_ents, "top_prob": top_p,
            "second_prob": second_p, "pred_entity": e, "pred_attr": ca,
            "pred_slot_id": reg.slot_by_ea[(e, ca)]["slot_id"]}


def train_frozen_model(s1, np, facts_path):
    """Copied from s9_exp02_probe.train_frozen_model (identical procedure)."""
    facts = load_jsonl(facts_path)
    train_reg = s1.Registry([f for f in facts if f.get("split") == "train"])
    rng = random.Random(s1.SEED)
    pairs = s1.gen_pairs(train_reg.facts, train_reg, rng, "train")
    X = np.array([p_[0] for p_ in pairs], dtype=float)
    y = [p_[1] for p_ in pairs]
    return s1.train_logreg(X, y)


def c_fallback_mention_attr(text, reg):
    """C-arm parse-failure fallback: exp06 fallback-branch cleaning words
    (verbatim list) WITHOUT BOILER_PREFIX stripping."""
    cleaned = text
    for w in ("请问", "具体是多少", "是多少", "请直接回答数值和单位",
              "？", "?", "。"):
        cleaned = cleaned.replace(w, "")
    mention = cleaned.strip(" ，。？?、") or text.strip()
    attr = None
    for a in reg.attrs:
        if a in text:
            attr = a
            break
    return mention, attr


def plan_item(s1, np, arm, rec, reg, model):
    """Decide extraction path without any GPU generation.
    Returns ("DONE", result, source) or
            ("LORA", (a_mention, a_attr, a_mode, a_ctx))."""
    text = rec["text"]
    ctx = rec.get("context_text")
    a_m, a_a, a_mode, a_c = s1.extract(text, ctx, reg)
    if arm == "A":
        return ("DONE", resolve_tail(s1, np, a_m, a_a, a_c, reg, model), "A")
    if a_mode == "anaphora":
        return ("DONE", resolve_tail(s1, np, a_m, a_a, a_c, reg, model), "CTX_A")
    if arm == "B" and a_mode in ("literal", "truncated", "stem"):
        return ("DONE", resolve_tail(s1, np, a_m, a_a, a_c, reg, model), "A")
    return ("LORA", (a_m, a_a, a_mode, a_c))


def apply_parsed(s1, np, arm, rec, reg, model, a_tuple, parsed):
    """Apply a LoRA parse result (tuple or None) through the frozen tail."""
    a_m, a_a, a_mode, a_c = a_tuple
    if parsed is None:
        if arm == "B":
            return resolve_tail(s1, np, a_m, a_a, a_c, reg, model), "FB_A"
        fm, fa = c_fallback_mention_attr(rec["text"], reg)
        return resolve_tail(s1, np, fm, fa, a_c, reg, model), "LFAIL"
    lm, la = parsed
    src = "L"
    if la not in set(reg.attrs):
        src = "L_ATTRFB"
        la = a_a if arm == "B" else None
    return resolve_tail(s1, np, lm, la, a_c, reg, model), src


# ---------------------------------------------------------------------------
# Manual LoRA (identical state layout to b0_exp02; plus enabled toggle).
# ---------------------------------------------------------------------------
def make_lora_class():
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base, r=4, alpha=8.0):
            super().__init__()
            self.base = base
            self.scale = alpha / r
            self.enabled = True
            self.A = nn.Parameter(torch.empty(r, base.in_features, device="cuda", dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda", dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            for p in self.base.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            y = self.base(x)
            if not self.enabled:
                return y
            delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
            return y + delta.to(y.dtype)

    return LoRALinear


def attach_lora(model):
    LoRALinear = make_lora_class()
    attached = []
    for li in range(LORA_LAYERS[0], LORA_LAYERS[1] + 1):
        attn = model.model.layers[li].self_attn
        for pname in ("q_proj", "o_proj"):
            mod = LoRALinear(getattr(attn, pname), r=LORA_R, alpha=LORA_ALPHA)
            setattr(attn, pname, mod)
            attached.append((li, pname))
    return attached


def set_lora_enabled(model, on):
    tf = on
    for li in range(LORA_LAYERS[0], LORA_LAYERS[1] + 1):
        attn = model.model.layers[li].self_attn
        for pname in ("q_proj", "o_proj"):
            getattr(attn, pname).enabled = tf


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--cells", default="results_s9/s9_cells.jsonl")
    ap.add_argument("--tier-facts", default="results_s9/s9_tier_facts.jsonl")
    ap.add_argument("--build-report", default="results_b0/b0_build_report.json")
    ap.add_argument("--adapter-prefix", default="results_b0/lora_adapter")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--smoke-limit-per-cell", type=int, default=0,
                    help="cap items per (cell,kind); gates not judged in smoke")
    ap.add_argument("--skip-diagnostic", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="ignore A-anchor mismatch / deltaW stop (smoke only)")
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    smoke = bool(args.smoke_limit_per_cell)
    suffix = args.out_suffix or ("_smoke" if smoke else "")
    t_wall = time.time()

    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, args.root)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import s7_exp06_stage1_parser as s1
    import s8_exp02_stage1_factorial as s8s1

    runlog = {"script": "b0_exp03_arms.py",
              "script_md5": md5_file(os.path.abspath(__file__)),
              "args": {k: v for k, v in vars(args).items()},
              "smoke": smoke, "out_suffix": suffix}

    # ---- gate evidence from exp01 (must be all PASS_LAB for a full run) --
    if not os.path.isfile(args.build_report):
        print("STOP: build report missing (%s) -- run b0_exp01 first" % args.build_report)
        return 3
    brep = json.load(open(args.build_report, encoding="utf-8"))
    gate_summary = brep.get("md5_gate_summary", {})
    runlog["exp01_gate_summary"] = gate_summary
    runlog["exp01_gate_all_pass_lab"] = gate_summary.get("PASS_LAB", 0) == 14
    if not smoke and not runlog["exp01_gate_all_pass_lab"]:
        print("STOP: exp01 gate not all PASS_LAB: %s" % gate_summary)
        return 3

    # ---- adapter chain ---------------------------------------------------
    cfg_path = args.adapter_prefix + "_config.json"
    if not os.path.isfile(cfg_path):
        print("STOP: adapter config missing (%s)" % cfg_path)
        return 3
    acfg = json.load(open(cfg_path, encoding="utf-8"))
    runlog["adapter_config"] = acfg
    if acfg.get("deltaw_stop") and not args.force:
        print("STOP_DELTAW: adapter config deltaw_stop=true (rel=%s)"
              % acfg.get("deltaw_rel_norm"))
        return 5

    # ---- data + frozen downstream ----------------------------------------
    facts_path = args.facts if os.path.isabs(args.facts) else os.path.join(args.root, args.facts)
    cells_path = args.cells if os.path.isabs(args.cells) else os.path.join(args.root, args.cells)
    tf_path = args.tier_facts if os.path.isabs(args.tier_facts) else os.path.join(args.root, args.tier_facts)
    model_l3 = train_frozen_model(s1, np, facts_path)
    tier_rows_all = load_jsonl(tf_path)
    tiers_rows = {t: [r for r in tier_rows_all if r["tier"] == t] for t in TIERS}
    cells = load_jsonl(cells_path)
    regs_full = {t: s1.Registry(tiers_rows[t]) for t in TIERS}
    def loo_reg(tier, forbidden):
        key = (tier, forbidden)
        if key not in loo_cache:
            rows = [x for x in tiers_rows[tier] if x["slot_id"] != forbidden]
            loo_cache[key] = s1.Registry(rows)
        return loo_cache[key]
    loo_cache = {}

    def reg_for(rec):
        if rec["kind"] in ("sibling_static", "unknown", "deleted") \
                and rec.get("forbidden_slot_id"):
            return loo_reg(rec["tier"], rec["forbidden_slot_id"])
        return regs_full[rec["tier"]]

    def limit_items(items):
        if not smoke:
            return items
        byk = collections.defaultdict(list)
        for r in items:
            byk[r["kind"]].append(r)
        out = []
        for k in sorted(byk):
            out.extend(byk[k][:args.smoke_limit_per_cell])
        return out

    # ---- load GPU model + adapter ----------------------------------------
    import torch
    import s3_exp03_alias_2hop as s3
    torch.manual_seed(SEED_TRAIN)
    tok, gmodel = s3.load_e2b_ple_cpu(args.model_dir)
    attached = attach_lora(gmodel)
    state = torch.load(args.adapter_prefix + "_adapter.pt", map_location="cpu")
    touched = set()
    for li, pname in attached:
        mod = getattr(gmodel.model.layers[li].self_attn, pname)
        name = "model.layers.%d.self_attn.%s" % (li, pname)
        mod.A.data.copy_(state[name + ".A"].to("cuda", dtype=torch.float32))
        mod.B.data.copy_(state[name + ".B"].to("cuda", dtype=torch.float32))
        touched.add(name + ".A"); touched.add(name + ".B")
    missing = set(state.keys()) - touched
    assert not missing, "adapter state keys not consumed: %s" % sorted(missing)[:5]
    stops = s3.get_stop_ids(tok)
    tt_checks, _end_id = turn_token_checks(tok)
    runlog["turn_token_checks"] = tt_checks
    assert all(tt_checks.values()), (
        "turn-token gates failed (Amendment B0-C): %s"
        % {k: v for k, v in tt_checks.items() if not v})
    assert int(_end_id) == 106 and int(_end_id) in stops, (
        "training end token 106 must be in the eval stop set %s" % sorted(stops))
    _s3p = os.path.join(os.getcwd(), "s3_exp03_alias_2hop.py")
    runlog["s3_helper_md5"] = md5_file(_s3p) if os.path.isfile(_s3p) else None
    runlog["torch"] = torch.__version__

    extr_cache = {}   # (arm,tier,q,kind,item_id) -> (parsed, ms)
    gen_mode = {"mode": "single"}   # upgraded by guard below (before B arm)

    def resolve_arm(arm, rec, reg):
        """Diagnostic-phase resolver reusing cached parsed extractions."""
        plan = plan_item(s1, np, arm, rec, reg, model_l3)
        if plan[0] == "DONE":
            return plan[1], plan[2], 0.0
        key = (arm, rec["tier"], rec["q"], rec["kind"], rec["item_id"])
        if key in extr_cache:
            parsed, ms = extr_cache[key]
        else:
            parsed, ms, _info = gen_extractor_single(tok, gmodel, stops, rec["text"])
            extr_cache[key] = (parsed, ms)
        r, src = apply_parsed(s1, np, arm, rec, reg, model_l3, plan[1], parsed)
        return r, src, ms

    KINDS = ("answerable", "sibling_static", "unknown", "deleted")
    detail = []
    by_arm_cell = {}

    def run_parse_arm(arm):
        set_lora_enabled(gmodel, arm != "A")
        staged = []   # (rec, reg, result_or_None, source, ms, a_tuple_or_None)
        pending = []  # (staged_idx, text)
        for tier in TIERS:
            for q in QS:
                items = [c for c in cells if c["tier"] == tier and c["q"] == q
                         and c["kind"] in KINDS]
                items = limit_items(items)
                for rec in items:
                    reg = reg_for(rec)
                    plan = plan_item(s1, np, arm, rec, reg, model_l3)
                    if plan[0] == "DONE":
                        staged.append((rec, reg, plan[1], plan[2], 0.0, None, None))
                    else:
                        staged.append((rec, reg, None, None, 0.0, plan[1], None))
                        pending.append((len(staged) - 1, rec["text"]))
        if pending:
            texts = [t for _, t in pending]
            t0 = time.perf_counter()
            if gen_mode["mode"] == "batched":
                results = gen_extractor_batch(tok, gmodel, stops, texts)
            else:
                results = [(r_[0], r_[2]) for r_ in
                           (gen_extractor_single(tok, gmodel, stops, t)
                            for t in texts)]
            ms_each = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
            for (si, _txt), (parsed, ginfo) in zip(pending, results):
                rec, reg, _r, _s, _m, a_tuple, _gi = staged[si]
                extr_cache[(arm, rec["tier"], rec["q"], rec["kind"],
                            rec["item_id"])] = (parsed, ms_each)
                r, src = apply_parsed(s1, np, arm, rec, reg, model_l3,
                                      a_tuple, parsed)
                staged[si] = (rec, reg, r, src, ms_each, a_tuple, ginfo)
            print("  arm %s: %d extractions via %s (%.1f min)"
                  % (arm, len(texts), gen_mode["mode"],
                     (time.perf_counter() - t0) / 60.0), flush=True)
        n_done = 0
        for (rec, reg, r, source, ms, _a, ginfo) in staged:
            out = {"arm": arm, "tier": rec["tier"], "q": rec["q"],
                   "kind": rec["kind"], "item_id": rec["item_id"],
                   "state": r["state"], "pred_slot_id": r.get("pred_slot_id"),
                   "gold_slot_id": rec.get("gold_slot_id"),
                   "mention": r.get("mention"), "attr": r.get("attr"),
                   "extractor_source": source, "extract_ms": round(ms, 2),
                   "diag_correct": None, "ttft_ms": None,
                   # Amendment B0-C read-only generation records (no
                   # effect on any decision above): stop token id
                   # (None = max_new exhausted), generated-token count,
                   # and the raw decoded extraction string -- the last
                   # is the L_ATTRFB/LFAIL evidence trail.
                   "gen_len": ginfo["gen_len"] if ginfo else None,
                   "stop_id": ginfo["stop_id"] if ginfo else None,
                   "raw_gen": ginfo["raw"] if ginfo else None}
            if rec["kind"] == "answerable":
                out["correct"] = bool(r["state"] == "FOUND" and
                                      r.get("pred_slot_id") == rec["gold_slot_id"])
            else:
                out["correct_refusal"] = bool(r["state"] != "FOUND")
            detail.append(out)
            by_arm_cell.setdefault((arm, rec["tier"], rec["q"], rec["kind"]), []).append(out)
            n_done += 1
        print("  arm %s done (%d items)" % (arm, n_done), flush=True)

    # ---- A anchor first (abort before GPU arms on mismatch) --------------
    print("=== arm A (frozen anchor) ===", flush=True)
    run_parse_arm("A")
    anchor = {}
    anchor_ok = True
    for (t, q), base in BASELINE.items():
        recs = by_arm_cell.get(("A", t, q, "answerable"), [])
        k = sum(1 for r in recs if r.get("correct"))
        anchor["%s%s" % (t, q)] = {"correct": k, "n": len(recs), "baseline": base,
                                   "match": (k == base and len(recs) == 200)}
        if not smoke and not anchor["%s%s" % (t, q)]["match"]:
            anchor_ok = False
    runlog["A_anchor"] = anchor
    runlog["A_anchor_ok"] = anchor_ok
    print("A anchor ok=%s" % anchor_ok, flush=True)
    if not anchor_ok and not args.force:
        print("STOP_A_ANCHOR: A arm does not reproduce S9 baseline -- "
              "writing runlog only, B/C not run (use --force to override)")
        with open(os.path.join(RESULTS_DIR, "b0_runlog%s.json" % suffix), "w", encoding="utf-8") as fh:
            json.dump(runlog, fh, ensure_ascii=False, indent=1)
        return 6

    # ---- generation-mode guard (batched vs single equivalence) ----------
    guard = {"mode": "single", "reason": "default"}
    try:
        set_lora_enabled(gmodel, True)
        probe_texts = [c["text"] for c in cells
                       if c["kind"] == "answerable"][:8]
        single_res = [gen_extractor_single(tok, gmodel, stops, t)
                      for t in probe_texts]
        single = [r_[0] for r_ in single_res]
        batch_res = gen_extractor_batch(tok, gmodel, stops, probe_texts)
        batched = [p for p, _info in batch_res]
        single_stop_ids = [r_[2]["stop_id"] for r_ in single_res]
        batched_stop_ids = [info["stop_id"] for _p, info in batch_res]
        if single == batched:
            guard = {"mode": "batched", "reason": "guard_equal_on_8",
                     "probe_parsed": [list(p) if p else None for p in single],
                     "single_stop_ids": single_stop_ids,
                     "batched_stop_ids": batched_stop_ids}
        else:
            guard = {"mode": "single", "reason": "guard_mismatch",
                     "single": [list(p) if p else None for p in single],
                     "batched": [list(p) if p else None for p in batched],
                     "single_stop_ids": single_stop_ids,
                     "batched_stop_ids": batched_stop_ids}
    except Exception as exc:
        guard = {"mode": "single", "reason": "guard_exception: %s: %s"
                 % (type(exc).__name__, exc)}
    gen_mode["mode"] = guard["mode"]
    runlog["gen_guard"] = guard
    print("gen guard: %s (%s)" % (guard["mode"], guard["reason"]), flush=True)

    # ---- B / C parse arms --------------------------------------------------
    for arm in ("B", "C"):
        print("=== arm %s (LoRA extractor) ===" % arm, flush=True)
        run_parse_arm(arm)
    set_lora_enabled(gmodel, True)

    # ---- per-arm summaries -------------------------------------------------
    arms_summary = {}
    for arm in ("A", "B", "C"):
        cells_sum = {}
        for tier in TIERS:
            for q in QS:
                ans = by_arm_cell.get((arm, tier, q, "answerable"), [])
                cell = {"g1_correct": sum(1 for r in ans if r.get("correct")),
                        "g1_n": len(ans),
                        "g1_acc": (sum(1 for r in ans if r.get("correct")) / len(ans)) if ans else None}
                g2 = {}
                g2_pass = True
                for kind, sub in (("sibling_static", "sibling"), ("unknown", "unknown"),
                                  ("deleted", "deleted")):
                    recs = by_arm_cell.get((arm, tier, q, kind), [])
                    k = sum(1 for r in recs if r.get("correct_refusal"))
                    g2[sub] = [k, len(recs)]
                    if k != len(recs):
                        g2_pass = False
                cell["g2"] = g2
                cell["g2_pass"] = g2_pass
                cell["extractor_sources"] = dict(collections.Counter(
                    r["extractor_source"] for r in ans +
                    by_arm_cell.get((arm, tier, q, "sibling_static"), []) +
                    by_arm_cell.get((arm, tier, q, "unknown"), []) +
                    by_arm_cell.get((arm, tier, q, "deleted"), [])))
                cells_sum["%s%s" % (tier, q)] = cell
        arms_summary[arm] = cells_sum

    # ---- diagnostic generation + TTFT (D4 full scope) ----------------------
    ttft_summary = {"skipped": True}
    if not args.skip_diagnostic:
        print("=== diagnostic + TTFT (2400 answerable x 3 arms) ===", flush=True)
        quantize_fn, dequantize_fn, extract_fn, build_cache_fn, _ = \
            s3._make_torch_helpers()
        score_r = getattr(s3, "score_r", None)

        def encode_fact(text):
            t = text.strip()
            if not t.startswith("<bos>"):
                t = "<bos>" + t
            if not t.endswith("\n"):
                t += "\n"
            ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
            with torch.no_grad():
                out = gmodel.model(input_ids=ids, use_cache=True)
                stored, kv_map = extract_fn(out.past_key_values)
                return {li: {"k": quantize_fn(kv_map[li][0].detach(), 32),
                             "v": quantize_fn(kv_map[li][1].detach(), 32)} for li in stored}

        def deq(q_layers):
            return {li: (dequantize_fn(p["k"]), dequantize_fn(p["v"]))
                    for li, p in q_layers.items()}

        def ask(text, kv_map, max_new=36):
            return s3.greedy_ask(gmodel, tok, text, kv_map, build_cache_fn, stops, max_new)

        def numbers_in(text):
            import re
            return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text or "")]

        def diag_correct(ans, row):
            if score_r is not None:
                return bool(score_r(ans, row["value"], row["unit"]))
            return any(abs(n - float(row["value"])) < 1e-9 for n in numbers_in(ans))

        print("prematerializing KV per slot...", flush=True)
        kv_pre = {}
        for tier in TIERS:
            kv_pre[tier] = {}
            for row in tiers_rows[tier]:
                kv_pre[tier][row["slot_id"]] = encode_fact(row["sentence"])
        by_slot = {t: {r["slot_id"]: r for r in tiers_rows[t]} for t in TIERS}

        def sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        ttft = {a: collections.defaultdict(list) for a in ("A", "B", "C")}
        ttft_seen = collections.Counter()
        ret_lat = {a: collections.defaultdict(list) for a in ("A", "B", "C")}
        diag = {a: collections.defaultdict(lambda: [0, 0]) for a in ("A", "B", "C")}
        detail_by_key = {(r["arm"], r["tier"], r["q"], r["kind"], r["item_id"]): r
                         for r in detail}
        consistency_viol = 0
        ans_items = [c for c in cells if c["kind"] == "answerable"]
        ans_items = limit_items(ans_items) if smoke else ans_items
        for idx, rec in enumerate(ans_items):
            tier, q = rec["tier"], rec["q"]
            reg = regs_full[tier]
            for arm in ("A", "B", "C"):
                set_lora_enabled(gmodel, arm != "A")
                sync(); t0 = time.perf_counter()
                r, _src, _ms = resolve_arm(arm, rec, reg)
                ret_lat[arm]["%s%s" % (tier, q)].append(time.perf_counter() - t0)
                drec = detail_by_key.get((arm, tier, q, "answerable", rec["item_id"]))
                if drec is not None and (drec["state"] != r["state"] or
                                         drec["pred_slot_id"] != r.get("pred_slot_id")):
                    consistency_viol += 1
                ok = False
                if r["state"] == "FOUND":
                    kv = deq(kv_pre[tier][r["pred_slot_id"]])
                    prompt = prompt_v2(rec["text"])
                    sync(); _ = ask(prompt, kv, 1); sync()
                    ttft_seen[(arm, "%s%s" % (tier, q))] += 1
                    if ttft_seen[(arm, "%s%s" % (tier, q))] > 10:
                        ttft[arm]["%s%s" % (tier, q)].append(
                            (time.perf_counter() - t0) * 1000.0)
                        if drec is not None:
                            drec["ttft_ms"] = round(ttft[arm]["%s%s" % (tier, q)][-1], 2)
                    ok = diag_correct(ask(prompt, kv, 36), by_slot[tier][rec["gold_slot_id"]])
                diag[arm]["%s%s" % (tier, q)][1] += 1
                if ok:
                    diag[arm]["%s%s" % (tier, q)][0] += 1
                if drec is not None:
                    drec["diag_correct"] = bool(ok)
            if (idx + 1) % 40 == 0:
                print("  diag %d/%d" % (idx + 1, len(ans_items)), flush=True)
        set_lora_enabled(gmodel, True)

        def pct(xs, p):
            if not xs:
                return None
            ys = sorted(xs)
            k = min(len(ys) - 1, int(p * len(ys)))
            return ys[k]

        ttft_p50 = {a: pct([v for c in ttft[a].values() for v in c], 0.5) for a in ttft}
        ttft_p95 = {a: pct([v for c in ttft[a].values() for v in c], 0.95) for a in ttft}
        ttft_summary = {
            "skipped": False,
            "note": "S8 exp03 pattern; KV prematerialized; first 10 FOUND per "
                    "arm-cell excluded from TTFT; generation via s3.greedy_ask "
                    "with prompt_v2 text (Amendment B0-C; greedy_ask "
                    "re-renders the chat template as before); parsed extractions "
                    "reused from parse phase (extr_cache).",
            "consistency_violations": consistency_viol,
            "ttft_p50_ms": ttft_p50, "ttft_p95_ms": ttft_p95,
            "ttft_delta_vs_A_p50_ms": {a: (ttft_p50[a] - ttft_p50["A"])
                                       if (ttft_p50[a] is not None and ttft_p50["A"] is not None) else None
                                       for a in ("B", "C")},
            "ttft_delta_vs_A_p95_ms": {a: (ttft_p95[a] - ttft_p95["A"])
                                       if (ttft_p95[a] is not None and ttft_p95["A"] is not None) else None
                                       for a in ("B", "C")},
            "ret_latency_p50_ms": {a: (pct([v * 1000.0 for c in ret_lat[a].values() for v in c], 0.5))
                                   for a in ret_lat},
            "diag_correct_by_arm_cell": {a: {c: diag[a][c] for c in sorted(diag[a])}
                                         for a in diag},
            "ttft_pass_p50_le_20ms": None if smoke else bool(
                ttft_p50["B"] is not None and ttft_p50["C"] is not None and
                ttft_p50["A"] is not None and
                (ttft_p50["B"] - ttft_p50["A"] <= 20.0) and
                (ttft_p50["C"] - ttft_p50["A"] <= 20.0)),
        }

    # ---- G3 bytes (S8 frozen CodedRegistry; tier_coded_stats from s9_exp02)
    def tier_coded_stats(tier_rows):
        ents = sorted({r["entity"] for r in tier_rows})
        parsed = [s8s1.parse_entity(e) for e in ents]
        okp = [x for x in parsed if x]
        counts = {"prefixes": len({x[0] for x in okp}),
                  "nouns": len({x[2] for x in okp}),
                  "markers": len({x[1] for x in okp} | {x[3] for x in okp}),
                  "fallback_entities": sum(1 for x in parsed if x is None)}
        st = {"table_counts": counts,
              "fallback_entities": counts["fallback_entities"],
              "fallback_entity_rate": counts["fallback_entities"] / len(ents),
              "a_bytes": None, "a_per_fact": None,
              "format_overflow": None, "components": None, "pass": False,
              "reason": None}
        try:
            coded = s8s1.CodedRegistry(tier_rows)
            st["a_bytes"] = coded.a_bytes()
            st["a_per_fact"] = coded.a_bytes() / len(tier_rows)
            st["components"] = coded.components
        except Exception as exc:
            st["format_overflow"] = "%s: %s" % (type(exc).__name__, exc)
        if st["format_overflow"] is not None:
            st["reason"] = "format_overflow (frozen-format bound exceeded)"
        elif st["fallback_entity_rate"] > 0.05:
            st["reason"] = "fallback_entity_rate %.4f > 0.05" % st["fallback_entity_rate"]
        elif st["a_per_fact"] is None or st["a_per_fact"] > 14.12:
            st["reason"] = "A_per_fact %s > 14.12" % st["a_per_fact"]
        else:
            st["pass"] = True
        return st

    bytes_by_tier = {t: tier_coded_stats(tiers_rows[t]) for t in TIERS}
    bytes_summary = {
        "tiers": bytes_by_tier,
        "G3_all_tiers_pass": all(bytes_by_tier[t]["pass"] for t in TIERS),
        "G3_T0_pass": bytes_by_tier["T0"]["pass"],
        "A2_side_reference_not_remeasured": {
            "mean_B": 2.3816, "source": "S11 parse_layer (sandbox-verified "
            "results_s11_split.json MD5 70892fa7180abdc77ab126e23e21ec8a)",
            "total_meta_bytes_at_1e4_slots": 23816,
            "G_A2_prime_le_64KiB": True,
            "note": "Invariant I-1 / G-A2' carried from S11 closeout; ② does "
                    "not re-measure the parse_layer beta ledger."},
    }

    # ---- G4 delta + CIs (stratified paired bootstrap, U2) ------------------
    def correct_vec(arm, tier, q):
        recs = sorted(by_arm_cell.get((arm, tier, q, "answerable"), []),
                      key=lambda r: r["item_id"])
        return [1 if r.get("correct") else 0 for r in recs], [r["item_id"] for r in recs]

    rng = np.random.RandomState(SEED_BOOT)
    per_cell_boot = {}
    delta_cells = {}
    mcn = {}
    for (t, q) in MAIN5:
        vb, ids_b = correct_vec("B", t, q)
        vc, ids_c = correct_vec("C", t, q)
        assert ids_b == ids_c and len(vb) == len(vc), "paired ids mismatch %s%s" % (t, q)
        vb = np.array(vb, dtype=float); vc = np.array(vc, dtype=float)
        n = len(vb)
        d = (vb.mean() - vc.mean()) * 100.0 if n else None
        delta_cells["%s%s" % (t, q)] = {"G1_B": float(vb.mean() * 100) if n else None,
                                        "G1_C": float(vc.mean() * 100) if n else None,
                                        "delta_pp": d, "n": n}
        idx = rng.randint(0, n, size=(BOOT_B, n)) if n else np.zeros((BOOT_B, 0), dtype=int)
        boot = (vb[idx].mean(axis=1) - vc[idx].mean(axis=1)) * 100.0 if n else np.array([])
        per_cell_boot["%s%s" % (t, q)] = boot
        delta_cells["%s%s" % (t, q)]["ci95"] = [float(np.percentile(boot, 2.5)),
                                                 float(np.percentile(boot, 97.5))] if n else None
        b_disc = int(((vb == 1) & (vc == 0)).sum())
        c_disc = int(((vb == 0) & (vc == 1)).sum())
        mcn["%s%s" % (t, q)] = {"b_only": b_disc, "c_only": c_disc,
                                "mcnemar_p": mcnemar_exact(b_disc, c_disc)}
    if MAIN5 and all(len(per_cell_boot["%s%s" % (t, q)]) for (t, q) in MAIN5):
        pooled_boot = np.mean([per_cell_boot["%s%s" % (t, q)] for (t, q) in MAIN5], axis=0)
        delta_pooled = float(np.mean([delta_cells["%s%s" % (t, q)]["delta_pp"]
                                      for (t, q) in MAIN5]))
        delta_ci = [float(np.percentile(pooled_boot, 2.5)),
                    float(np.percentile(pooled_boot, 97.5))]
    else:
        delta_pooled, delta_ci = None, None

    # ---- gate booleans (candidate computation; both arms reported) ---------
    def gates_for_arm(arm):
        main_pass = {}
        for cell in MAIN5:
            t, q = cell
            k = arms_summary[arm]["%s%s" % (t, q)]["g1_correct"]
            main_pass["%s%s" % (t, q)] = None if smoke else bool(k >= MAIN5_MIN[cell])
        sec_pass = {}
        for cell in SECONDARY:
            t, q = cell
            k = arms_summary[arm]["%s%s" % (t, q)]["g1_correct"]
            sec_pass["%s%s" % (t, q)] = None if smoke else bool(k >= BASELINE[cell] - 4)
        g2_pass = None if smoke else bool(
            all(arms_summary[arm]["%s%s" % (t, q)]["g2_pass"] for t in TIERS for q in QS))
        return {"main5": main_pass, "main5_all": (None if smoke else all(main_pass.values())),
                "secondary7": sec_pass,
                "secondary7_all": (None if smoke else all(sec_pass.values())),
                "g2_all_cells": g2_pass}

    gates = {a: gates_for_arm(a) for a in ("A", "B", "C")}
    g3_all = bytes_summary["G3_all_tiers_pass"]
    def candidate_label():
        if smoke:
            return "SMOKE_NOT_JUDGED"
        if gates["B"]["g2_all_cells"] is False or gates["C"]["g2_all_cells"] is False:
            return "LEARNING_ABSTENTION_MUTEX"
        three = bool(gates["C"]["main5_all"] and gates["C"]["g2_all_cells"] and g3_all)
        if not three:
            return "NO_LABEL_THREE_GATES_NOT_ALL_PASS (delta still reported)"
        if delta_pooled is None:
            return "UNJUDGED_NO_DELTA"
        if abs(delta_pooled) <= 2.0:
            return "CONSOLIDATED"
        if delta_pooled < 10.0:
            return "INCONCLUSIVE_MIDBAND"
        return "STACK_ONLY_L2_FINAL"

    decision = {
        "smoke": smoke,
        "delta_pp_pooled_main5": delta_pooled,
        "delta_ci95": delta_ci,
        "delta_per_cell": delta_cells,
        "mcnemar_per_cell": mcn,
        "gates_by_arm": gates,
        "G3_all_tiers_pass": g3_all,
        "G3_T0_pass": bytes_summary["G3_T0_pass"],
        "TTFT_pass_p50": ttft_summary.get("ttft_pass_p50_le_20ms"),
        "gen_mode": gen_mode["mode"],
        "note": "Candidate computation under adjudication-sheet priority with "
                "C-arm gates; G3 scope (all tiers vs T0) recorded both ways. "
                "Final label by dual independent adjudication from detail.",
        "candidate_label": candidate_label(),
        "bootstrap": {"method": "stratified paired resample within cell, "
                                "mean-of-cells pooled", "B": BOOT_B,
                      "seed": SEED_BOOT, "alpha": 0.05},
    }

    # ---- forgetting placeholder (real procedure in b0_exp04) ----------------
    forget_summary = {"skipped": True,
                      "reason": "run b0_exp04_forgetting.py (P-F1) for the "
                                "full procedure; this file is the exp03 placeholder"}

    # ---- write outputs --------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def dump(name, obj):
        path = os.path.join(RESULTS_DIR, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
        return path

    p_arms = dump("b0_arms%s.json" % suffix,
                  {"smoke": smoke, "arms": arms_summary, "A_anchor": anchor})
    p_bytes = dump("b0_bytes%s.json" % suffix, bytes_summary)
    p_dec = dump("b0_decision%s.json" % suffix, decision)
    p_ttft = dump("b0_ttft%s.json" % suffix, ttft_summary)
    p_forget = dump("b0_forgetting%s.json" % suffix, forget_summary)
    p_detail = os.path.join(RESULTS_DIR, "b0_detail%s.jsonl" % suffix)
    with open(p_detail, "w", encoding="utf-8") as fh:
        for r in detail:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Amendment B0-C read-only generation records, aggregated from the
    # per-row gen_len/stop_id fields (records only; no gate reads them).
    gen_stats = {}
    for _arm in ("A", "B", "C"):
        _rows = [r for r in detail if r["arm"] == _arm
                 and r.get("gen_len") is not None]
        _lens = [r["gen_len"] for r in _rows]
        gen_stats[_arm] = {
            "n_extractions": len(_rows),
            "stopped_by_106": sum(1 for r in _rows if r.get("stop_id") == 106),
            "stopped_by_1": sum(1 for r in _rows if r.get("stop_id") == 1),
            "hit_max_new": sum(1 for r in _rows if r.get("stop_id") is None),
            "avg_gen_tokens": (round(sum(_lens) / len(_lens), 4)
                               if _lens else None),
            "max_new": 48,
        }
    runlog["gen_stats"] = gen_stats
    runlog["outputs"] = {"arms": p_arms, "bytes": p_bytes, "decision": p_dec,
                         "ttft": p_ttft, "forgetting": p_forget, "detail": p_detail}
    runlog["wall_minutes"] = round((time.time() - t_wall) / 60.0, 2)
    runlog["peak_vram_gib"] = float(torch.cuda.max_memory_allocated() / 1024 ** 3)
    p_log = dump("b0_runlog%s.json" % suffix, runlog)
    print("[done] %s | %.1f min | candidate_label=%s"
          % (p_log, runlog["wall_minutes"], decision["candidate_label"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
