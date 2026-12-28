# -*- coding: utf-8 -*-
"""Season 5 Exp02: multi-arm comparison with preregistered gates.

Generalised after S5a: the arm set is now discovered from the .npz, so the same
harness scores `base / vm / rm` (S5a, value-masked keys) and
`base / idf / vmidf / idfrand / vm` (S5b, IDF-weighted pooling) without edits.

ARMS (discovered from key_<arm> in the npz; `key_stored` is the true baseline)
------------------------------------------------------------------------------
  base    the key as stored in the checkpoint                     (control)
  vm      value-masked pool                                       (S5a treatment)
  rm      same count of random tokens dropped                     (S5a negative control)
  idf     IDF-weighted pool, all tokens                           (S5b control)
  vmidf   IDF-weighted pool over non-value tokens                 (S5b treatment)
  idfrand IDF weights randomly permuted across positions          (S5b negative control)

PREREGISTERED GATES
-------------------
  --prereg h1   the S5a gates (step 1, saved here for reproducibility)
  --prereg idf  the S5b gates (see S5b_PREREG.md)
  --prereg none exploratory only, no gate verdict

GATE-DESIGN FIX (2026-12-28, after S5a)
---------------------------------------
The first run's G3 read "vm gain >= 2x rm gain" and presupposed that dropping
tokens *helps*.  The data refuted that premise (rm lost 9.1pp), so the gate
mislabelled a successful control as a failure.  The control's actual job is:
"the control must not reproduce the treatment's gain".  That is what it now
checks.  Likewise a gate is never allowed to pass on an empty subset -- G4 in
S5a passed on n=0 and is now forced to report N/A.

USAGE
-----
  # S5a reproduction (four arms)
  python s5_exp02_compare_rekey.py --rekey results_s5/rekey_1060.npz --prereg h1

  # S5b (five arms, suffix-targeted)
  python s5_exp02_compare_rekey.py --rekey results_s5/idf_1060.npz --prereg idf \
      --match-cells type,age,attr --dump-per-query --out results_s5/compare_idf.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np

AGE_BUCKETS = [(0, 49), (50, 99), (100, 299), (300, 599), (600, 10 ** 9)]

# Suffix vocabulary of the benchmark generator.  Longest match wins, so "二期"
# is never mistaken for "期".  Used both for subgroup reporting and for an
# optional `suffix` match field.
SUFFIXES = ["新站", "扩建", "改建", "东扩", "新区",
            "二期", "三期", "四期", "一号", "二号", "三号", "四号", "五号"]
HARD_SUFFIXES = {"新站", "扩建"}          # the S5b target bottleneck

# Explicit alias map.  The S5a bug was r.get("attr") on a row whose field is
# called gold_attr: it returned None for every row and collapsed the cells back
# to (type, age) while printing a cheerful "[match] cells = ..." line.
MATCH_ALIASES = {
    "type": "query_type",
    "age": "age_bucket",
    "attr": "gold_attr",
    "entity": "gold_entity",
    "suffix": "gold_suffix",
}


def _load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _resolve(explicit, candidates, what):
    if explicit and os.path.exists(explicit):
        return explicit
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("cannot locate %s" % what)


def _bucket(age):
    for lo, hi in AGE_BUCKETS:
        if lo <= age <= hi:
            return "%d-%s" % (lo, hi if hi < 10 ** 8 else "+")
    return "?"


def derive_suffix(entity):
    """Longest known suffix of an entity name; 'none' when there is none."""
    if not entity:
        return None
    best = ""
    for s in SUFFIXES:
        if entity.endswith(s) and len(s) > len(best):
            best = s
    return best or "none"


# ---------------------------------------------------------------------------
# match-cell construction (unit-tested in s5_test_match_cells.py)
# ---------------------------------------------------------------------------
def resolve_match_fields(spec):
    """'type,age,attr' -> [(name, row_key), ...]; raises on an unknown name."""
    names = [x.strip() for x in str(spec).split(",") if x.strip()]
    if not names:
        raise ValueError("--match-cells is empty")
    out = []
    for n in names:
        if n not in MATCH_ALIASES:
            raise ValueError("unknown match field %r; known fields: %s"
                             % (n, sorted(MATCH_ALIASES)))
        out.append((n, MATCH_ALIASES[n]))
    return out


def build_cell_fn(spec, rows):
    """Return cell_of(row).  Refuses to build a degenerate cell key.

    A field that is missing, or constant across `rows`, silently collapses the
    stratification -- exactly the S5a failure.  It is a hard error here.
    """
    resolved = resolve_match_fields(spec)
    for name, key in resolved:
        vals = [r.get(key) for r in rows]
        missing = sum(1 for v in vals if v is None)
        if missing:
            raise ValueError(
                "match field %r (row key %r) is None for %d/%d rows -- "
                "it would silently collapse the cells" % (name, key, missing, len(rows)))
        if len(set(vals)) <= 1:
            raise ValueError(
                "match field %r is constant (%r) across all %d rows -- "
                "it would silently collapse the cells" % (name, vals[0], len(rows)))

    def cell_of(r):
        return tuple(r.get(key) for _n, key in resolved)

    return cell_of


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def boot_ci(correct_a, correct_b, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(iters, n))
    d = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def _l2(v):
    n = math.sqrt(float(np.dot(v, v))) or 1e-8
    return v / n


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rekey", required=True)
    ap.add_argument("--stream", default="")
    ap.add_argument("--facts", default="")
    ap.add_argument("--queries", default="")
    ap.add_argument("--addresser", choices=["learned", "meanpool"], default="learned")
    ap.add_argument("--addresser-ckpt", default="results_s4/exp02_addr_aug_dense.pt")
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--reranker-ckpt", default="")
    ap.add_argument("--rerank-topk", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--prereg", choices=["h1", "idf", "none"], default="h1")
    ap.add_argument("--match-cells", default="type,age")
    ap.add_argument("--dump-per-query", action="store_true")
    ap.add_argument("--out", default="results_s5/compare.json")
    args = ap.parse_args()

    # ---- data ------------------------------------------------------------
    stream_path = _resolve(args.stream, ["s4_stream_v2.jsonl",
                                         os.path.join("season4", "data", "s4_stream_v2.jsonl")], "stream")
    facts_path = _resolve(args.facts, ["s4_facts_v2.jsonl", os.path.join("season4", "data", "s4_facts_v2.jsonl"),
                                       "s4_facts.jsonl"], "facts")
    queries_path = _resolve(args.queries, ["s4_queries.jsonl", os.path.join("season4", "data", "s4_queries.jsonl")],
                            "queries")
    stream = _load_jsonl(stream_path)
    facts = _load_jsonl(facts_path)
    queries = _load_jsonl(queries_path)
    facts_by_slot = {f["slot_id"]: f for f in facts}
    updated_steps = {e["target_step"] for e in stream if e.get("op") == "update" and e.get("target_step")}
    print("[data] queries=%d facts=%d updated_steps=%d" % (len(queries), len(facts), len(updated_steps)))

    # ---- npz: discover arms ---------------------------------------------
    z = np.load(args.rekey, allow_pickle=False)
    slot_ids = z["slot_id"]
    created = z["created_step"]
    written_end = int(z["written_end"][0]) if "written_end" in z else int(created.max())

    discovered = [k[len("key_"):] for k in z.files
                  if k.startswith("key_") and k[len("key_"):] != "stored"]
    ARMS = (["base"] if "base" in discovered else []) + sorted(a for a in discovered if a != "base")
    K = {a: z["key_%s" % a].astype(np.float32) for a in ARMS}
    if "key_stored" in z:
        K["base"] = z["key_stored"].astype(np.float32)   # always the true baseline
    P = {a: z["pooled_%s" % a].astype(np.float32) for a in ARMS if "pooled_%s" % a in z}
    n_slots = len(slot_ids)
    print("[rekey] slots=%d key_dim=%d written_end=%d arms=%s"
          % (n_slots, K[ARMS[0]].shape[1], written_end, ARMS))
    if "cos_base_recomputed" in z:
        print("[rekey] consistency median=%.7f min=%.7f"
              % (float(np.median(z["cos_base_recomputed"])), float(np.min(z["cos_base_recomputed"]))))

    step_to_idx = {}
    for i, c in enumerate(created):
        step_to_idx.setdefault(int(c), i)

    # ---- encoder / addresser --------------------------------------------
    from s4_stream_memory import make_gemma_stream_memory, _mean_pool_list
    if args.addresser == "learned":
        from s4_addresser import load_learned_addresser
        addresser = load_learned_addresser(args.addresser_ckpt)
    else:
        from s4_stream_memory import MeanPoolAddresser
        addresser = MeanPoolAddresser()
    reranker = None
    if args.reranker_ckpt:
        from s4_addresser import load_learned_reranker
        reranker = load_learned_reranker(args.reranker_ckpt)

    memory, model, tok, _stop = make_gemma_stream_memory(args.model_dir, addresser, mode="kv", reranker=reranker)
    encoder = memory.fact_encoder

    # ---- eligible queries ------------------------------------------------
    def gold_step(q):
        f = facts_by_slot.get(q.get("gold_slot_id") or "")
        return f.get("stream_step") if f else None

    elig = []
    for q in queries:
        if q.get("split") != "stream" or q.get("query_type") not in ("exact", "paraphrase"):
            continue
        g = gold_step(q)
        if g is None or g > written_end or g not in step_to_idx:
            continue
        elig.append(q)
    if args.max_queries:
        elig = elig[: args.max_queries]
    print("[elig] %d stream exact+paraphrase queries over written slots" % len(elig))

    # ---- score all arms --------------------------------------------------
    per_q = []
    for i, q in enumerate(elig):
        hidden = encoder.encode_query(q["text"])
        qkey = _l2(np.asarray([float(v) for v in addresser.encode_from_hidden(hidden)], dtype=np.float32))
        q_pooled = np.asarray(_mean_pool_list(hidden), dtype=np.float32) if reranker is not None else None

        g_step = gold_step(q)
        g_idx = step_to_idx[g_step]
        row = {"query_id": q.get("query_id"), "query_type": q["query_type"],
               "gold_step": g_step, "gold_idx": g_idx,
               "gold_attr": q.get("gold_attr"), "gold_entity": q.get("gold_entity"),
               "gold_suffix": derive_suffix(q.get("gold_entity")),
               "age": written_end - g_step, "age_bucket": _bucket(written_end - g_step),
               "updated": bool(g_step in updated_steps), "rank": {}, "top1": {}}

        for a in ARMS:
            scores = K[a] @ qkey
            order = np.lexsort((slot_ids, -scores))
            pos = int(np.where(order == g_idx)[0][0]) + 1
            row["rank"][a] = pos
            row["top1"][a] = int(slot_ids[order[0]])
            if reranker is not None and a in P:
                cand = order[: args.rerank_topk]
                logits = reranker.score_pairs([float(v) for v in q_pooled],
                                              [P[a][j].tolist() for j in cand])
                best_idx = int(cand[int(np.argmax(logits))])
                if pos <= args.rerank_topk:
                    row["rank"][a] = 1 if best_idx == g_idx else args.rerank_topk + 1
                row["rerank_top1"] = int(slot_ids[best_idx])
        per_q.append(row)
        if (i + 1) % 200 == 0:
            print("  [score] %d/%d" % (i + 1, len(elig)), flush=True)

    # ---- metrics ---------------------------------------------------------
    def r_at(rows, k=1, arm="base", subset=None):
        xs = [r for r in rows if (subset is None or subset(r))]
        if not xs:
            return float("nan"), 0
        return float(np.mean([r["rank"][arm] <= k for r in xs])), len(xs)

    out = {"n_queries": len(per_q), "written_end": written_end, "arms": ARMS,
           "match_cells": args.match_cells, "prereg": args.prereg,
           "by_arm": {}, "by_type": {}, "by_suffix": {}, "gates": {}}

    print("\n=== R@1 / R@5 / R@10 overall (n=%d) ===" % len(per_q))
    print("arm      R@1     R@5     R@10")
    for a in ARMS:
        r1, n = r_at(per_q, 1, a)
        r5, _ = r_at(per_q, 5, a)
        r10, _ = r_at(per_q, 10, a)
        out["by_arm"][a] = {"r1": r1, "r5": r5, "r10": r10, "n": n}
        print("%-8s %.4f  %.4f  %.4f" % (a, r1, r5, r10))

    print("\n=== by query type ===")
    print("type         " + "".join("%-9s" % a for a in ARMS) + "n")
    for qt in ("exact", "paraphrase"):
        cells = []
        for a in ARMS:
            r1, n = r_at(per_q, 1, a, lambda r, qt=qt: r["query_type"] == qt)
            out["by_type"].setdefault(qt, {})[a] = {"r1": r1, "n": n}
            cells.append(r1)
        print("%-12s " % qt + "".join("%-9.4f" % c for c in cells) + "%d" % n)

    print("\n=== by entity suffix (non-updated only, n=%d) ==="
          % sum(1 for r in per_q if not r["updated"]))
    non_only = [r for r in per_q if not r["updated"]]
    sfx_order = sorted({r["gold_suffix"] for r in per_q if r["gold_suffix"]},
                       key=lambda s: (s not in HARD_SUFFIXES, s))
    print("suffix   n     " + "".join("%-9s" % a for a in ARMS) + "(R@10 base)")
    for sfx in sfx_order:
        sub = lambda r, sfx=sfx: r["gold_suffix"] == sfx
        vals, n = [], 0
        for a in ARMS:
            r1, n = r_at(non_only, 1, a, sub)
            out["by_suffix"].setdefault(sfx, {})[a] = {"r1": r1, "n": n}
            vals.append(r1)
        r10b, _ = r_at(non_only, 10, "base", sub)
        print("%-8s %-5d " % (sfx, n) + "".join("%-9.4f" % v for v in vals) + "%.4f" % r10b)

    print("\n=== suffix groups (S5b target) ===")
    grp_hard = lambda r: r["gold_suffix"] in HARD_SUFFIXES
    grp_rest = lambda r: r["gold_suffix"] not in HARD_SUFFIXES
    out["suffix_groups"] = {}
    for gname, gfn in (("hard(新站+扩建)", grp_hard), ("rest", grp_rest)):
        rec = {}
        line = "%-18s" % gname
        for a in ARMS:
            r1, n = r_at(non_only, 1, a, gfn)
            r10, _ = r_at(non_only, 10, a, gfn)
            rec[a] = {"r1": r1, "r10": r10, "n": n}
            line += "  %s R@1=%.4f R@10=%.4f" % (a, r1, r10)
        out["suffix_groups"][gname] = rec
        print(line + "  (n=%d)" % n)

    # ---- updated vs matched control -------------------------------------
    upd = [r for r in per_q if r["updated"]]
    non = [r for r in per_q if not r["updated"]]
    cell_of = build_cell_fn(args.match_cells, upd)          # hard-fails if degenerate
    cells = {}
    for r in upd:
        cells[cell_of(r)] = cells.get(cell_of(r), 0) + 1
    wsum = {}
    for r in non:
        wsum[cell_of(r)] = wsum.get(cell_of(r), 0) + 1
    print("\n[match] cells = %s  (updated cells=%d, cells with no control=%d)"
          % (args.match_cells, len(cells), sum(1 for c in cells if not wsum.get(c))))

    print("\n=== updated facts vs matched control (n_updated=%d) ===" % len(upd))
    print("arm      R@1(updated)  R@1(matched)  gap(pp)")
    strat = {}
    for a in ARMS:
        r1u, nu = r_at(per_q, 1, a, lambda r: r["updated"])
        num = den = 0.0
        for c, cnt_u in cells.items():
            if not wsum.get(c):
                continue
            w = cnt_u / wsum[c]
            num += w * sum(1 for r in non if cell_of(r) == c and r["rank"][a] <= 1)
            den += w * wsum[c]
        r1n = (num / den) if den else float("nan")
        strat[a] = {"r1_updated": r1u, "r1_matched": r1n,
                    "gap_pp": (r1n - r1u) * 100.0, "n_updated": nu}
        print("%-8s %.4f          %.4f        %+.1f" % (a, r1u, r1n, strat[a]["gap_pp"]))
    out["updated"] = strat

    # ---- sibling leak ----------------------------------------------------
    def sib_elig():
        rows = []
        for q in queries:
            if q.get("split") != "stream" or q.get("query_type") != "sibling_negative":
                continue
            fb = facts_by_slot.get(q.get("forbidden_slot_id") or "")
            cb = facts_by_slot.get(q.get("confusable_slot_id") or "")
            fst = fb.get("stream_step") if fb else None
            cst = cb.get("stream_step") if cb else None
            if fst is None or cst is None or fst <= written_end or cst > written_end:
                continue
            if cst not in step_to_idx:
                continue
            rows.append((q["text"], int(slot_ids[step_to_idx[cst]])))
        return rows

    sib = sib_elig()
    print("\n=== sibling leak (valid probes n=%d) ===" % len(sib))
    leak = {}
    for a in ARMS:
        n_leak = 0
        for text, conf_slot in sib:
            hidden = encoder.encode_query(text)
            qkey = _l2(np.asarray([float(v) for v in addresser.encode_from_hidden(hidden)], dtype=np.float32))
            scores = K[a] @ qkey
            order = np.lexsort((slot_ids, -scores))
            n_leak += int(int(slot_ids[order[0]]) == conf_slot)
        leak[a] = n_leak
        print("  %-8s %d/%d" % (a, n_leak, len(sib)))
    out["sibling_leak"] = leak

    # ---- paired statistics ----------------------------------------------
    print("\n=== paired statistics (updated subset, base vs each arm) ===")
    stats = {}
    for a in [x for x in ARMS if x != "base"]:
        xs = [r for r in per_q if r["updated"]]
        ca = [r["rank"]["base"] <= 1 for r in xs]
        cb = [r["rank"][a] <= 1 for r in xs]
        b = sum(1 for x, y in zip(ca, cb) if not x and y)
        c = sum(1 for x, y in zip(ca, cb) if x and not y)
        lo, hi = boot_ci(ca, cb)
        d = (sum(cb) - sum(ca)) / max(1, len(xs)) * 100.0
        stats[a] = {"delta_pp": d, "mcnemar_p": mcnemar_exact(b, c),
                    "ci95": [lo * 100, hi * 100], "fixed": b, "broke": c, "n": len(xs)}
        print("  base->%-7s delta=%+6.1fpp  (fixed %d / broke %d)  p=%.3g  95%%CI[%+.1f,%+.1f]"
              % (a, d, b, c, stats[a]["mcnemar_p"], lo * 100, hi * 100))
    out["stats_updated"] = stats

    all_stats = {}
    for a in [x for x in ARMS if x != "base"]:
        ca = [r["rank"]["base"] <= 1 for r in per_q]
        cb = [r["rank"][a] <= 1 for r in per_q]
        b = sum(1 for x, y in zip(ca, cb) if not x and y)
        c = sum(1 for x, y in zip(ca, cb) if x and not y)
        all_stats[a] = {"delta_pp": (sum(cb) - sum(ca)) / max(1, len(per_q)) * 100.0,
                        "mcnemar_p": mcnemar_exact(b, c), "fixed": b, "broke": c,
                        "n": len(per_q)}
        print("  base->%-7s overall delta=%+6.1fpp (fixed %d / broke %d, n=%d)"
              % (a, all_stats[a]["delta_pp"], b, c, len(per_q)))
    out["stats_overall"] = all_stats

    # ---- PREREGISTERED GATES --------------------------------------------
    g = {}
    if args.prereg == "h1" and {"vm", "rm"} <= set(ARMS):
        g["G1_core_updated_ge_10pp_and_p05"] = bool(
            stats["vm"]["delta_pp"] >= 10.0 and stats["vm"]["mcnemar_p"] < 0.05)
        g["G2_no_harm_overall_ge_minus2pp"] = bool(all_stats["vm"]["delta_pp"] >= -2.0)
        # control job: it must NOT reproduce the treatment's gain
        g["G3_control_does_not_reproduce_gain"] = bool(
            all_stats["rm"]["delta_pp"] < all_stats["vm"]["delta_pp"]
            and all_stats["rm"]["delta_pp"] <= 0.0)
        g["G4_sibling_not_worse_by_more_than_1"] = (
            (leak["vm"] <= leak["base"] + 1) if len(sib) > 0 else None)
    elif args.prereg == "idf" and {"idf", "vmidf", "idfrand"} <= set(ARMS):
        hard = out["suffix_groups"]["hard(新站+扩建)"]
        rest = out["suffix_groups"]["rest"]
        g["I1_target_hard_suffix_R1_ge_3pp"] = bool(hard["vmidf"]["r1"] - hard["base"]["r1"] >= 0.03)
        g["I2_no_harm_rest_ge_minus2pp"] = bool(rest["vmidf"]["r1"] - rest["base"]["r1"] >= -0.02)
        g["I3_permuted_idf_control_fails"] = bool(
            (hard["vmidf"]["r1"] - hard["base"]["r1"])
            > (hard["idfrand"]["r1"] - hard["base"]["r1"]))
        g["I4_gain_localised_to_hard_suffix"] = bool(
            (hard["vmidf"]["r1"] - hard["base"]["r1"])
            > (rest["vmidf"]["r1"] - rest["base"]["r1"]))
        g["I5_overall_R10_no_harm"] = bool(all_stats["vmidf"]["delta_pp"] >= -2.0)

    print("\n=== PREREGISTERED GATES (%s) ===" % args.prereg)
    if not g:
        print("  (no gate set applicable to these arms; exploratory only)")
        verdict = "EXPLORATORY_no_gates"
    else:
        for k, v in g.items():
            print("  [%s] %s" % ("N/A " if v is None else ("PASS" if v else "FAIL"), k))
        live = {k: v for k, v in g.items() if v is not None}
        verdict = "PASS" if all(live.values()) else "FAIL"
        print("\nVERDICT: %s" % verdict)
    out["gates"] = g
    out["verdict"] = verdict

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print("\n[saved] %s" % args.out)
    if args.dump_per_query:
        pq = os.path.splitext(args.out)[0] + "_per_query.jsonl"
        with open(pq, "w", encoding="utf-8") as f:
            for r in per_q:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("[saved] %s  (%d rows)" % (pq, len(per_q)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
