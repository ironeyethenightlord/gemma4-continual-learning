# -*- coding: utf-8 -*-
"""Season 4 Exp02 step 1: cache frozen Gemma pooled features.

For every fact (train/val/test by default) stores mean-pooled and
last-token vectors of the fact encoding; for every query the same for
the query encoding.  Pooling here MUST match production:
GemmaFactEncoder.encode_fact (BOS-prefixed statement) for facts and
encode_query (bare question) for queries, mean over token hidden
states for the addresser input.

Output: results_s4/exp02_features.npz (+ printed sha256).
The trainer (s4_exp02_train_addresser.py) works fully offline from
this cache, so feature extraction happens exactly once.

Examples:
    python s4_exp02_extract_features.py
    python s4_exp02_extract_features.py --splits train,val --max-facts-per-split 60
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --- augmentation constants (must stay disjoint from test surface types) ---
# Mirrors s4_exp01_build_benchmark.NOUN_SPECS / templates.
NOUNS = ["潮汐电站", "光伏园", "数据港", "水库", "跨江桥", "生态林", "饮水厂", "风电场"]
ATTR_RANGES = {
    ("潮汐电站", "年发电量"): ("万千瓦时", 120, 950), ("潮汐电站", "装机容量"): ("兆瓦", 80, 900),
    ("光伏园", "装机容量"): ("兆瓦", 80, 900), ("光伏园", "规划面积"): ("公顷", 35, 190),
    ("数据港", "设计功率"): ("兆瓦", 15, 140), ("数据港", "机房数量"): ("台", 20, 180),
    ("水库", "设计库容"): ("万立方米", 300, 3200), ("水库", "水面面积"): ("公顷", 120, 900),
    ("跨江桥", "主跨长度"): ("米", 220, 1500), ("跨江桥", "桥面宽度"): ("米", 12, 45),
    ("生态林", "规划面积"): ("公顷", 35, 190), ("生态林", "林地海拔"): ("米", 300, 1800),
    ("饮水厂", "日供水量"): ("万吨", 8, 90), ("饮水厂", "储水量"): ("万立方米", 20, 300),
    ("风电场", "风机数量"): ("台", 20, 180), ("风电场", "装机容量"): ("兆瓦", 80, 900),
}
EXACT_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"
# Novel suffixes for augmentation.  Deliberately disjoint from train/val
# (二期/二号) AND from the held-out test suffixes (新站/扩建): the point is
# to teach "suffixes in general are discriminative", not any specific set.
AUG_MID_SUFFIXES = ["三期", "四期"]          # inserted prefix+noun like 二期
AUG_END_SUFFIXES = ["三号", "新区", "改建", "东扩"]  # appended like 二号
TEST_SUFFIXES = {"新站", "扩建"}
# Novel paraphrase templates, disjoint from both the train/val templates
# and the held-out test templates in s4_exp01_build_benchmark.py.
AUG_TEMPLATES = [
    "{ent}的{attr}是多少{unit}？",
    "请确认{ent}的{attr}数值（{unit}）。",
    "麻烦查一下{ent}的{attr}，要带单位。",
    "{ent}的{attr}，麻烦告知。",
    "我需要{ent}的{attr}，请给出数字和单位。",
    "{attr}这一栏，{ent}填的多少{unit}？",
]


def _parse_entity(ent):
    """(prefix2, noun, kind) for generated entity names; kind in base/mid/end."""
    prefix, rest = ent[:2], ent[2:]
    if rest.startswith("二期"):
        return prefix, rest[2:], "mid"
    if rest.endswith("二号"):
        return prefix, rest[:-2], "end"
    return prefix, rest, "base"


def build_augmented_train(facts, queries):
    """Augmented train facts/queries: novel-suffix sibling entities for
    every train family + one novel-template paraphrase per original
    train fact.  Pure python (no model), unit-testable offline."""
    assert not (set(AUG_MID_SUFFIXES + AUG_END_SUFFIXES) & TEST_SUFFIXES)
    rng = random.Random(20261228)
    train_facts = [f for f in facts if f.get("split") == "train"]

    families = {}
    for f in train_facts:
        families.setdefault(f["family_id"], {"entities": {}, "attrs": {}})
        families[f["family_id"]]["attrs"][f["attr"]] = f["unit"]
        families[f["family_id"]]["entities"].setdefault(f["entity"], True)

    aug_facts, aug_queries = [], []

    def _add_query(qtype, text, gold_fact, template_group):
        aug_queries.append({
            "query_id": f"train-AUGQ{len(aug_queries) + 1:05d}",
            "split": "train", "query_type": qtype, "text": text,
            "gold_slot_id": gold_fact["slot_id"] if gold_fact else None,
            "gold_entity": gold_fact["entity"] if gold_fact else None,
            "gold_attr": gold_fact["attr"] if gold_fact else None,
            "gold_value": gold_fact["value"] if gold_fact else None,
            "gold_unit": gold_fact["unit"] if gold_fact else None,
            "forbidden_slot_id": None, "forbidden_value": None,
            "confusable_slot_id": None, "confusable_value": None,
            "template_group": template_group,
            "label_note": "augmentation query (Exp02 v2)",
        })

    aug_entities_all = set()
    fam_parsed = {}
    for fid, fam in families.items():
        base_ent = next((e for e in fam["entities"] if _parse_entity(e)[2] == "base"), None)
        if base_ent is None:
            continue
        prefix, noun, _ = _parse_entity(base_ent)
        if noun not in NOUNS:
            continue
        fam_parsed[fid] = (prefix, noun, fam)
        for m in AUG_MID_SUFFIXES:
            aug_entities_all.add(f"{prefix}{m}{noun}")
        for e_ in AUG_END_SUFFIXES:
            aug_entities_all.add(f"{prefix}{noun}{e_}")

    all_train_entities = {f["entity"] for f in train_facts} | aug_entities_all

    n = 0
    for fid in sorted(fam_parsed):
        prefix, noun, fam = fam_parsed[fid]
        variants = ([f"{prefix}{m}{noun}" for m in AUG_MID_SUFFIXES]
                    + [f"{prefix}{noun}{e_}" for e_ in AUG_END_SUFFIXES])
        for ent in variants:
            for attr, unit0 in sorted(fam["attrs"].items()):
                unit, lo, hi = ATTR_RANGES[(noun, attr)]
                val = rng.randint(lo, hi)
                span = max(10, (hi - lo) // 8)
                thr = val + rng.randint(5, span)
                if rng.random() < 0.5:
                    thr = val - rng.randint(5, span)
                n += 1
                fact = {
                    "slot_id": f"TRAIN-AUG-{n:04d}", "split": "train",
                    "family_id": fid, "entity": ent, "attr": attr,
                    "value": val, "unit": unit, "threshold": max(1, thr),
                    "gold_yesno": "是" if val > thr else "否",
                    "sentence": f"{ent}的{attr}为{val}{unit}。", "stream_step": None,
                }
                aug_facts.append(fact)
                _add_query("exact", EXACT_TEMPLATE.format(ent=ent, attr=attr), fact, "exact")
                tmpl = AUG_TEMPLATES[(n - 1) % len(AUG_TEMPLATES)]
                _add_query("paraphrase", tmpl.format(ent=ent, attr=attr, unit=unit), fact, "aug_only")
                trunc = ent[:-1]
                cands = [e for e in all_train_entities if e.startswith(trunc) or trunc in e]
                if len(cands) == 1 and cands[0] == ent:
                    _add_query("partial_name", EXACT_TEMPLATE.format(ent=trunc, attr=attr), fact, "exact")

    # one novel-template paraphrase per ORIGINAL train fact
    for i, f in enumerate(train_facts):
        tmpl = AUG_TEMPLATES[i % len(AUG_TEMPLATES)]
        _add_query("paraphrase", tmpl.format(ent=f["entity"], attr=f["attr"], unit=f["unit"]),
                   f, "aug_only")

    return aug_facts, aug_queries


def _load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _pool(hidden):
    """(mean_vec, last_vec) as plain lists from tensor or row-lists."""
    if hasattr(hidden, "detach") and hasattr(hidden, "cpu"):
        t = hidden.detach().cpu().float()
        return t.mean(0).tolist(), t[-1].tolist()
    rows = [[float(v) for v in r] for r in hidden]
    dim = len(rows[0])
    mean = [sum(r[i] for r in rows) / len(rows) for i in range(dim)]
    return mean, list(rows[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=os.path.join("season4", "data", "s4_facts.jsonl"))
    ap.add_argument("--queries", default=os.path.join("season4", "data", "s4_queries.jsonl"))
    ap.add_argument("--model-dir", default=r"F:\gemma4_E2B_it_textonly")
    ap.add_argument("--splits", default="train,val,test",
                    help="comma-separated: train,val,test,stream")
    ap.add_argument("--max-facts-per-split", type=int, default=0,
                    help="debug smoke limit (0 = all); queries filtered to kept facts")
    ap.add_argument("--out", default=os.path.join("results_s4", "exp02_features.npz"))
    ap.add_argument("--augment-train", action="store_true",
                    help="add novel-suffix sibling facts + novel-template queries to train "
                         "(Exp02 v2); writes augmented jsonl files for the trainer")
    ap.add_argument("--aug-facts-out", default=os.path.join("season4", "data", "s4_facts_aug.jsonl"))
    ap.add_argument("--aug-queries-out", default=os.path.join("season4", "data", "s4_queries_aug.jsonl"))
    args = ap.parse_args()

    import numpy as np

    from s4_stream_memory import GemmaFactEncoder
    from s3_exp03_alias_2hop import load_e2b_ple_cpu

    facts = _load_jsonl(args.facts)
    queries = _load_jsonl(args.queries)
    if args.augment_train:
        aug_facts, aug_queries = build_augmented_train(facts, queries)
        facts = facts + aug_facts
        queries = queries + aug_queries
        for path, rows in ((args.aug_facts_out, facts), (args.aug_queries_out, queries)):
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[augment] +{len(aug_facts)} train facts, +{len(aug_queries)} train queries; "
              f"wrote {args.aug_facts_out} / {args.aug_queries_out}", flush=True)
    facts_by_slot = {f["slot_id"]: f for f in facts}

    tok, model = load_e2b_ple_cpu(args.model_dir)
    encoder = GemmaFactEncoder(model, tok)

    arrays = {}
    meta = {"model_dir": args.model_dir, "splits": {}, "augment_train": bool(args.augment_train)}
    if args.augment_train:
        meta["aug_mid_suffixes"] = AUG_MID_SUFFIXES
        meta["aug_end_suffixes"] = AUG_END_SUFFIXES
        meta["aug_templates"] = AUG_TEMPLATES
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        split_facts = [f for f in facts if f.get("split") == split]
        if args.max_facts_per_split > 0:
            split_facts = split_facts[: args.max_facts_per_split]
        fact_index = {f["slot_id"]: i for i, f in enumerate(split_facts)}
        keep_slots = set(fact_index)

        split_queries = []
        for q in queries:
            if q.get("split") != split:
                continue
            gold = q.get("gold_slot_id")
            forb = q.get("forbidden_slot_id")
            conf = q.get("confusable_slot_id")
            if args.max_facts_per_split > 0:
                if gold is not None and gold not in keep_slots:
                    continue
                if forb is not None and forb not in keep_slots:
                    continue
                if conf is not None and conf not in keep_slots:
                    continue
            split_queries.append(q)

        t0 = time.time()
        fact_mean, fact_last = [], []
        for i, f in enumerate(split_facts):
            enc = encoder.encode_fact(f["sentence"])
            m, l = _pool(enc.hidden)
            fact_mean.append(m)
            fact_last.append(l)
            if (i + 1) % 100 == 0:
                print(f"[{split} facts] {i + 1}/{len(split_facts)} "
                      f"elapsed={time.time() - t0:.1f}s", flush=True)
        query_mean, query_last = [], []
        for i, q in enumerate(split_queries):
            m, l = _pool(encoder.encode_query(q["text"]))
            query_mean.append(m)
            query_last.append(l)
            if (i + 1) % 200 == 0:
                print(f"[{split} queries] {i + 1}/{len(split_queries)} "
                      f"elapsed={time.time() - t0:.1f}s", flush=True)

        def _idx(slot_id):
            return fact_index.get(slot_id, -1) if slot_id else -1

        arrays[f"{split}_fact_ids"] = np.array([f["slot_id"] for f in split_facts])
        arrays[f"{split}_fact_mean"] = np.array(fact_mean, dtype=np.float32)
        arrays[f"{split}_fact_last"] = np.array(fact_last, dtype=np.float32)
        arrays[f"{split}_query_ids"] = np.array([q["query_id"] for q in split_queries])
        arrays[f"{split}_query_mean"] = np.array(query_mean, dtype=np.float32)
        arrays[f"{split}_query_last"] = np.array(query_last, dtype=np.float32)
        arrays[f"{split}_query_type"] = np.array([q["query_type"] for q in split_queries])
        arrays[f"{split}_query_gold_idx"] = np.array([_idx(q.get("gold_slot_id")) for q in split_queries], dtype=np.int64)
        arrays[f"{split}_query_forbidden_idx"] = np.array([_idx(q.get("forbidden_slot_id")) for q in split_queries], dtype=np.int64)
        arrays[f"{split}_query_confusable_idx"] = np.array([_idx(q.get("confusable_slot_id")) for q in split_queries], dtype=np.int64)
        meta["splits"][split] = {"facts": len(split_facts), "queries": len(split_queries),
                                 "dim": len(fact_mean[0]) if fact_mean else 0}
        print(f"[{split}] facts={len(split_facts)} queries={len(split_queries)} "
              f"dim={len(fact_mean[0]) if fact_mean else 0} dt={time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    meta["sha256"] = sha
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out} sha256={sha[:16]}... meta={meta_path}")


if __name__ == "__main__":
    main()
