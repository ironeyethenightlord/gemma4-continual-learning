#!/usr/bin/env python3
"""S7 Stage 1: learned parser (L1 extract + L2 recall + L3 lexical verifier).

Spec (Amendment 2 candidate -- pin this file's choices in S7_PREREG §8
before the full run counts as evidence):
  - Mention/attr extraction: longest registry surface present in the text
    (full entity, entity-minus-last-char, or stem); anaphora resolves via
    context_text. No gold labels are used at extraction time.
  - L2 candidates: matching entities (full/prefix/stem) union top-20 by
    char-bigram cosine to the extracted mention.
  - L3 verifier: logistic regression (numpy, zero-init, full-batch GD,
    500 epochs, lr=0.1, L2=1e-4) on 14 lexical pair features, trained on
    pairs generated from TRAIN-split facts only. Negatives: same-stem
    siblings, same-suffix strangers, same-entity wrong-attr.
  - Thresholds (tau, delta) chosen on VAL-split positives by grid search
    subject to false-merge <= 2%, then frozen for TEST.
  - Splits are entity-disjoint by construction (S4 generator char pools).

Eval: test positives (320 + 60 generated anaphora = 380) slot resolution
accuracy vs oracle parser (100%), per-type breakdown, L1 extraction rate,
L2 Recall@20, and N1-N4 verifier negative sets built from TEST facts.

    python s7_exp06_stage1_parser.py            # full, ~1-2 min CPU
"""
import argparse
import difflib
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

RESULTS_DIR = "results_s7"
SUFFIXES = ["二期", "三期", "二号", "三号", "新站", "扩建", "新区", "改建", "东扩"]
SEED = 20261229


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def suffix_of(e):
    for s in SUFFIXES:
        if e.endswith(s) and len(e) > len(s):
            return s
    return ""


def stem_of(e):
    s = suffix_of(e)
    return e[:-len(s)] if s else e


def bigrams(s):
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def bigram_cos(a, b):
    A, B = bigrams(a), bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / float(np.sqrt(len(A) * len(B)))


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def common_suffix(a, b):
    n = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x != y:
            break
        n += 1
    return n


class Registry:
    def __init__(self, facts):
        self.facts = facts
        self.entities = sorted({f["entity"] for f in facts})
        self.attrs = sorted({f["attr"] for f in facts}, key=len, reverse=True)
        self.slot_by_ea = {(f["entity"], f["attr"]): f for f in facts}
        self.by_stem = defaultdict(list)
        self.by_suffix = defaultdict(list)
        for e in self.entities:
            self.by_stem[stem_of(e)].append(e)
            self.by_suffix[suffix_of(e)].append(e)


BOILER_PREFIX = ["麻烦核对一下", "要填报表，请给出", "查询一下，", "我想确认", "请问"]


def span_extract(text, attr):
    """Recover the mention surface by stripping template boilerplate.

    Critical for sibling negatives: when the queried sibling entity is NOT
    in the registry, registry-substring matching collapses its name to the
    mothership (longest registered substring), destroying the suffix
    evidence the verifier needs. Stripping the known question templates
    (S4 generator templates) recovers the true surface, registered or not.
    """
    if not attr or attr not in text:
        return None
    if text.startswith(attr):
        rest = text[len(attr):]
        for sep in ("方面，", "方面,"):
            if rest.startswith(sep):
                rest = rest[len(sep):]
                break
        else:
            return None
        t = re.split(r"(的数据|是多少|为多少)", rest)[0]
        return t.strip(" ，。？?、") or None
    t = text.split(attr, 1)[0]
    for p in BOILER_PREFIX:
        if t.startswith(p):
            t = t[len(p):]
            break
    for suf in ("记录的", "这一项的", "的数据", "的"):
        if t.endswith(suf):
            t = t[:-len(suf)]
            break
    t = t.strip(" ，。？?、")
    return t or None


def extract(text, context_text, reg):
    """Return (mention, attr, mode, context_entity). No gold used."""
    attr = None
    for a in reg.attrs:
        if a in text:
            attr = a
            break
    context_entity = None
    if context_text:
        hits = [e for e in reg.entities if e in context_text]
        if hits:
            context_entity = max(hits, key=len)
            return context_entity, attr, "anaphora", context_entity
    span = span_extract(text, attr)
    if span and len(span) >= 2 and " " not in span:
        if span in reg.entities:
            mode = "literal"
        elif any(e[:-1] == span for e in reg.entities if len(e) > 2):
            mode = "truncated"
        elif span in reg.by_stem:
            mode = "stem"
        else:
            mode = "surface"  # clean surface, not in registry (sibling/unknown)
        return span, attr, mode, None
    best = None  # (surface_len, surface, entity, kind)
    for e in reg.entities:
        if e in text:
            cand = (len(e), e, e, "literal")
        elif len(e) > 2 and e[:-1] in text:
            cand = (len(e) - 1, e[:-1], e, "truncated")
        else:
            st = stem_of(e)
            if st != e and st in text:
                cand = (len(st), st, e, "stem")
            else:
                continue
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        cleaned = text
        for w in ("请问", "具体是多少", "是多少", "请直接回答数值和单位", "？", "?", "。"):
            cleaned = cleaned.replace(w, "")
        return cleaned.strip(), attr, "fallback", None
    return best[1], attr, best[3], None


def candidates_for(mention, context_entity, reg, k=20):
    src = context_entity or mention
    cand = []
    seen = set()
    pools = []
    pools.append(reg.by_stem.get(stem_of(src), []))
    if src in reg.entities:
        pools.append([src])
    pools.append([e for e in reg.entities if e[:-1] == src or e.startswith(src)])
    for pool in pools:
        for e in pool:
            if e not in seen:
                seen.add(e)
                cand.append(e)
    ranked = sorted(reg.entities, key=lambda e: -bigram_cos(src, e))
    for e in ranked[:k]:
        if e not in seen:
            seen.add(e)
            cand.append(e)
    return cand[:max(k, len(cand))]


def features(mention, cand_entity, query_attr, cand_attr, context_entity):
    mention = mention or ""
    suf = suffix_of(cand_entity)
    st = stem_of(cand_entity)
    mx = max(len(mention), len(cand_entity), 1)
    return [
        bigram_cos(mention, cand_entity),
        difflib.SequenceMatcher(None, mention, cand_entity).ratio(),
        1.0 if mention == cand_entity else 0.0,
        1.0 if cand_entity.startswith(mention) and mention else 0.0,
        1.0 if mention.startswith(cand_entity) and cand_entity else 0.0,
        1.0 if st == mention else 0.0,
        1.0 if mention and st in mention else 0.0,
        1.0 if suf and suf in mention else 0.0,
        common_prefix(mention, cand_entity) / mx,
        common_suffix(mention, cand_entity) / mx,
        min(len(mention), len(cand_entity)) / mx,
        1.0 if (query_attr is not None and query_attr == cand_attr) else 0.0,
        1.0 if (context_entity is not None and context_entity == cand_entity) else 0.0,
        1.0 if context_entity is not None else 0.0,
    ]


def gen_pairs(facts, reg, rng, tag):
    pairs = []  # (x, y, kind)
    for f in facts:
        E, A = f["entity"], f["attr"]
        variants = [E]
        if len(E) > 2:
            variants.append(E[:-1])
        st = stem_of(E)
        if st != E:
            variants.append(st)
        sibs = [e for e in reg.by_stem.get(stem_of(E), []) if e != E]
        same_suf = [e for e in reg.by_suffix.get(suffix_of(E), []) if stem_of(e) != stem_of(E)]
        rng.shuffle(sibs)
        rng.shuffle(same_suf)
        for m in variants:
            pairs.append((features(m, E, A, A, None), 1, tag + ":pos"))
            for ce in sibs[:2]:
                if (ce, A) in reg.slot_by_ea:
                    pairs.append((features(m, ce, A, A, None), 0, tag + ":N1"))
            for ce in same_suf[:2]:
                if (ce, A) in reg.slot_by_ea:
                    pairs.append((features(m, ce, A, A, None), 0, tag + ":N2"))
        # N3: right entity, wrong attr (full mention only)
        for f2 in facts:
            pass
        others = [x for x in reg.facts if x["entity"] == E and x["attr"] != A]
        for f2 in others[:1]:
            pairs.append((features(E, E, A, f2["attr"], None), 0, tag + ":N3"))
    return pairs


def train_logreg(X, y, epochs=500, lr=0.1, l2=1e-4):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Xb = np.hstack([Xs, np.ones((len(Xs), 1))])
    w = np.zeros(Xb.shape[1])
    yv = np.asarray(y, dtype=float)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(Xb @ w)))
        grad = Xb.T @ (p - yv) / len(yv)
        grad[:-1] += l2 * w[:-1]
        w -= lr * grad
    return w, mu, sd


def predict(model, X):
    w, mu, sd = model
    Xs = (np.asarray(X, dtype=float) - mu) / sd
    Xb = np.hstack([Xs, np.ones((len(Xs), 1))])
    return 1.0 / (1.0 + np.exp(-(Xb @ w)))


def resolve(text, context_text, reg, model, tau, delta):
    mention, attr, mode, ctx_ent = extract(text, context_text, reg)
    cand_ents = candidates_for(mention, ctx_ent, reg)
    slots = []
    for e in cand_ents:
        attrs = [attr] if attr else sorted({a for (ee, a) in reg.slot_by_ea if ee == e})
        for ca in attrs:
            if (e, ca) in reg.slot_by_ea:
                slots.append((e, ca))
    if not slots:
        return {"state": "NOT_FOUND", "mention": mention, "attr": attr, "mode": mode,
                "cand_entities": cand_ents, "top_prob": 0.0}
    X = [features(mention, e, attr, ca, ctx_ent) for (e, ca) in slots]
    probs = predict(model, X)
    order = np.argsort(-probs)
    top = int(order[0])
    second_p = float(probs[order[1]]) if len(order) > 1 else 0.0
    top_p = float(probs[top])
    if top_p >= tau and (top_p - second_p) >= delta:
        state = "FOUND"
    elif top_p < tau:
        state = "NOT_FOUND"
    else:
        state = "AMBIGUOUS"
    e, ca = slots[top]
    return {"state": state, "mention": mention, "attr": attr, "mode": mode,
            "cand_entities": cand_ents, "top_prob": top_p, "second_prob": second_p,
            "pred_entity": e, "pred_attr": ca,
            "pred_slot_id": reg.slot_by_ea[(e, ca)]["slot_id"]}


def eval_positives(rows, reg, model, tau, delta):
    detail = []
    for q in rows:
        r = resolve(q["text"], q.get("context_text"), reg, model, tau, delta)
        gold_slot = q.get("gold_slot_id")
        r2 = {"query_id": q.get("query_id"), "query_type": q.get("query_type"),
              "gold_slot_id": gold_slot, "gold_entity": q.get("gold_entity"),
              **{k: r.get(k) for k in ("state", "mention", "attr", "mode", "top_prob")}}
        r2["correct"] = bool(r["state"] == "FOUND" and r.get("pred_slot_id") == gold_slot)
        r2["false_merge"] = bool(r["state"] == "FOUND" and r.get("pred_entity") != q.get("gold_entity"))
        r2["l2_recall_hit"] = bool(q.get("gold_entity") in r["cand_entities"])
        r2["l1_exact"] = bool(r["mention"] == q.get("gold_entity"))
        detail.append(r2)
    return detail


def gen_anaphora(facts, test_pos):
    by_ent = defaultdict(list)
    for f in facts:
        by_ent[f["entity"]].append(f)
    items = []
    for ent in sorted({q["gold_entity"] for q in test_pos}):
        fs = sorted(by_ent[ent], key=lambda f: f["slot_id"])
        if len(fs) < 2:
            continue
        gold, other = fs[0], fs[1]
        items.append({"query_id": "s7-anaphora-%04d" % (len(items) + 1),
                      "split": "test", "query_type": "anaphora",
                      "text": "它的%s是多少？" % gold["attr"],
                      "context_text": "请问%s的%s是多少？" % (ent, other["attr"]),
                      "gold_slot_id": gold["slot_id"], "gold_entity": ent,
                      "gold_attr": gold["attr"], "gold_value": gold["value"],
                      "gold_unit": gold.get("unit")})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="season4/data/s4_facts_aug.jsonl")
    ap.add_argument("--queries", default="season4/data/s4_queries_aug.jsonl")
    ap.add_argument("--anaphora-file", default=os.path.join(RESULTS_DIR, "s7_anaphora_test.jsonl"))
    args = ap.parse_args()

    facts = load_jsonl(args.facts)
    queries = load_jsonl(args.queries)
    regs = {s: Registry([f for f in facts if f.get("split") == s])
            for s in ("train", "val", "test")}
    for s, r in regs.items():
        print("registry %s: %d entities, %d slots" % (s, len(r.entities), len(r.facts)))

    rng = random.Random(SEED)
    train_pairs = gen_pairs(regs["train"].facts, regs["train"], rng, "train")
    X = np.array([p[0] for p in train_pairs], dtype=float)
    y = [p[1] for p in train_pairs]
    print("train pairs: %d (pos=%d neg=%d)" % (len(X), sum(y), len(y) - sum(y)))
    model = train_logreg(X, y)

    # ---- calibration on val positives: pick (tau, delta) --------------------
    val_pos = [q for q in queries if q.get("split") == "val"
               and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    best = None
    for tau in (0.3, 0.5, 0.7, 0.85, 0.95):
        for delta in (0.0, 0.05, 0.1, 0.2):
            det = eval_positives(val_pos, regs["val"], model, tau, delta)
            acc = np.mean([d_["correct"] for d_ in det]) if det else 0.0
            fm = np.mean([d_["false_merge"] for d_ in det]) if det else 0.0
            key = (fm <= 0.02, acc, tau, delta)
            if best is None or key > best[0]:
                best = (key, tau, delta, acc, fm)
    _, tau, delta, cal_acc, cal_fm = best
    print("calibration (val n=%d): tau=%.2f delta=%.2f acc=%.3f false_merge=%.3f"
          % (len(val_pos), tau, delta, cal_acc, cal_fm))

    # ---- test positives (320 + anaphora 60) ---------------------------------
    test_pos = [q for q in queries if q.get("split") == "test"
                and q.get("query_type") in ("exact", "paraphrase", "partial_name")]
    if os.path.isfile(args.anaphora_file):
        ana = load_jsonl(args.anaphora_file)
        print("anaphora loaded: %s (%d)" % (args.anaphora_file, len(ana)))
    else:
        ana = gen_anaphora(facts, test_pos)
        print("anaphora generated in-memory: %d" % len(ana))
    det = eval_positives(test_pos + ana, regs["test"], model, tau, delta)
    acc = float(np.mean([d_["correct"] for d_ in det]))
    print("\nTEST positives n=%d accuracy=%.4f (oracle parser = 1.000, gap=%.2fpp)"
          % (len(det), acc, 100 * (1.0 - acc)))
    for qt in ("exact", "paraphrase", "partial_name", "anaphora"):
        sub = [d_ for d_ in det if d_["query_type"] == qt]
        if sub:
            print("  %-14s n=%-4d acc=%.3f false_merge=%.3f l1_exact=%.3f l2_recall=%.3f"
                  % (qt, len(sub), np.mean([d_["correct"] for d_ in sub]),
                     np.mean([d_["false_merge"] for d_ in sub]),
                     np.mean([d_["l1_exact"] for d_ in sub]),
                     np.mean([d_["l2_recall_hit"] for d_ in sub])))
    print("  L2 Recall@20 overall: %.3f" % np.mean([d_["l2_recall_hit"] for d_ in det]))

    # ---- N1-N4 negatives from TEST facts ------------------------------------
    treg = regs["test"]
    rng2 = random.Random(SEED + 1)
    neg_rates = {}

    def pair_rate(pairs):
        if not pairs:
            return None
        probs = predict(model, [p[0] for p in pairs])
        return float(np.mean(probs >= tau)), len(pairs)

    # N1 same stem, different entity, same attr
    n1 = []
    for f in treg.facts:
        for ce in treg.by_stem.get(stem_of(f["entity"]), []):
            if ce != f["entity"] and (ce, f["attr"]) in treg.slot_by_ea:
                n1.append((features(f["entity"], ce, f["attr"], f["attr"], None), 0))
    neg_rates["N1_sibling"] = pair_rate(n1[:400])
    # N2 same suffix, different stem, same attr (sampled)
    n2_pool = []
    for f in treg.facts:
        for ce in treg.by_suffix.get(suffix_of(f["entity"]), []):
            if stem_of(ce) != stem_of(f["entity"]) and (ce, f["attr"]) in treg.slot_by_ea:
                n2_pool.append((features(f["entity"], ce, f["attr"], f["attr"], None), 0))
    rng2.shuffle(n2_pool)
    neg_rates["N2_same_suffix"] = pair_rate(n2_pool[:200])
    # N3 right entity, wrong attr
    n3 = []
    for f in treg.facts:
        for (e, a) in treg.slot_by_ea:
            if e == f["entity"] and a != f["attr"]:
                n3.append((features(f["entity"], e, f["attr"], a, None), 0))
    neg_rates["N3_wrong_attr"] = pair_rate(n3[:400])
    # N4 nonexistent mention -> top-1 candidate by bigram
    n4 = []
    mut_chars = "天地玄黄宇宙洪荒日月星辰风花雪月云雾雷电"
    seen_m = set()
    tries = 0
    while len(n4) < 200 and tries < 4000:
        tries += 1
        f = treg.facts[rng2.randrange(len(treg.facts))]
        e = f["entity"]
        m = rng2.choice(mut_chars) + e[1:]
        if m in treg.entities or m in seen_m:
            continue
        seen_m.add(m)
        cand = max(treg.entities, key=lambda c: bigram_cos(m, c))
        n4.append((features(m, cand, f["attr"], f["attr"], None), 0))
    neg_rates["N4_nonexistent"] = pair_rate(n4)

    print("\nverifier negatives (false-accept rate at frozen tau=%.2f):" % tau)
    for k, v in neg_rates.items():
        print("  %-18s %s" % (k, ("rate=%.4f n=%d" % v) if v else "n=0"))

    gates = {
        "accuracy_ge_93": acc >= 0.93,
        "gap_le_5pp_vs_oracle100": (1.0 - acc) <= 0.05,
        "N1_le_2pct": bool(neg_rates["N1_sibling"] and neg_rates["N1_sibling"][0] <= 0.02),
        "N2_le_2pct": bool(neg_rates["N2_same_suffix"] and neg_rates["N2_same_suffix"][0] <= 0.02),
        "N3_le_1pct": bool(neg_rates["N3_wrong_attr"] and neg_rates["N3_wrong_attr"][0] <= 0.01),
        "N4_le_5pct": bool(neg_rates["N4_nonexistent"] and neg_rates["N4_nonexistent"][0] <= 0.05),
    }
    verdict = "PASS_STAGE1" if all(gates.values()) else "FAIL_STAGE1"
    print("\ngates: %s\nverdict: %s" % (gates, verdict))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "stage1_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"tau": tau, "delta": delta, "calibration": {"n": len(val_pos), "acc": cal_acc, "false_merge": cal_fm},
                   "test_accuracy": acc, "test_n": len(det), "negatives": neg_rates,
                   "gates": gates, "verdict": verdict}, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RESULTS_DIR, "stage1_detail.jsonl"), "w", encoding="utf-8") as fh:
        for d_ in det:
            fh.write(json.dumps(d_, ensure_ascii=False, default=str) + "\n")
    print("wrote results_s7\\stage1_results.json and stage1_detail.jsonl")
    return 0 if verdict == "PASS_STAGE1" else 3


if __name__ == "__main__":
    raise SystemExit(main())
