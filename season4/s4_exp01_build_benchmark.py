# -*- coding: utf-8 -*-
"""Season 4 Exp01: build the family-disjoint benchmark + stream files.

Outputs (default season4/data/):
  s4_facts.jsonl          all facts with gold labels (evaluator-only fields)
  s4_queries.jsonl        retrieval/reading probe queries per split
  s4_stream.jsonl         system-visible stream events (write-only v1)
  s4_split_manifest.json  counts, split configuration and file hashes

Design rules (see gemma4_第四季_学习型稀疏寻址与自重播巩固方案.md):
  - Splits are by entity *family*, never by individual fact.
  - Train/val/test/stream prefix character pools are globally disjoint,
    so no entity name can leak across splits.
  - Test uses held-out sibling suffix types and held-out question templates.
  - The stream file given to the runner contains only step/block/op/
    message/fact_sentence.  Gold labels live only in s4_facts.jsonl.

Pure python, no torch/GPU needed:
    python s4_exp01_build_benchmark.py
"""

import argparse
import hashlib
import json
import os
import random
from typing import Dict, List, Optional

# Split-specific character pools.  The two halves of each split are also
# disjoint from every other split, so generated 2-char prefixes cannot
# collide across splits.
SPLIT_CHARS: Dict[str, List[str]] = {
    "train": list("松青白赤栖荷古竹星枫涛岚江月湖山石桥溪湾橙紫沅渊沣"),
    "val": list("望听晴北南东西明清绿金银福海雨辰篱河洲安翔翌晖霁"),
    "test": list("沧澜霜雾雪霓虹岑岳嵘峥嵯潮汐屿汀峤渚矶岬崿峰岭崖"),
    "stream": list("春夏秋冬梅菊柏杨柳榆槐桑梓桐楠樟柚柑橘梨桃杏枣栗"),
}

FAMILY_COUNTS = {"train": 60, "val": 15, "test": 20, "stream": 100}

# Sibling surface transforms by split.  Test deliberately uses suffix types
# that never appear in train/val, so a hand-written suffix list learned from
# train cannot be the whole solution.
SIBLING_TRANSFORMS: Dict[str, List[str]] = {
    "train": ["二期", "二号"],
    "val": ["二期", "二号"],
    "test": ["新站", "扩建"],
    "stream": ["二期", "二号", "新站", "扩建"],
}

NOUN_SPECS = [
    ("潮汐电站", [("年发电量", "万千瓦时", 120, 950), ("装机容量", "兆瓦", 80, 900)]),
    ("光伏园", [("装机容量", "兆瓦", 80, 900), ("规划面积", "公顷", 35, 190)]),
    ("数据港", [("设计功率", "兆瓦", 15, 140), ("机房数量", "台", 20, 180)]),
    ("水库", [("设计库容", "万立方米", 300, 3200), ("水面面积", "公顷", 120, 900)]),
    ("跨江桥", [("主跨长度", "米", 220, 1500), ("桥面宽度", "米", 12, 45)]),
    ("生态林", [("规划面积", "公顷", 35, 190), ("林地海拔", "米", 300, 1800)]),
    ("饮水厂", [("日供水量", "万吨", 8, 90), ("储水量", "万立方米", 20, 300)]),
    ("风电场", [("风机数量", "台", 20, 180), ("装机容量", "兆瓦", 80, 900)]),
]

EXACT_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"
TRAIN_PARAPHRASE_TEMPLATES = [
    "{ent}的{attr}是多少？",
    "查询一下，{ent}的{attr}为多少{unit}？",
    "{attr}方面，{ent}的数据是多少{unit}？",
]
VAL_EXTRA_TEMPLATE = "我想确认{ent}的{attr}是多少。"
TEST_PARAPHRASE_TEMPLATES = [
    "麻烦核对一下{ent}记录的{attr}数值。",
    "要填报表，请给出{ent}的{attr}（带单位）。",
    "{ent}这一项的{attr}写的是多少？",
]
PARTIAL_TEMPLATE = "请问{ent}的{attr}具体是多少？请直接回答数值和单位。"


def _sibling_name(prefix: str, noun: str, transform: str) -> str:
    if transform == "二期":
        return f"{prefix}二期{noun}"
    if transform == "二号":
        return f"{prefix}{noun}二号"
    if transform == "新站":
        return f"{prefix}{noun}新站"
    if transform == "扩建":
        return f"{prefix}{noun}扩建"
    raise ValueError(transform)


def _prefixes_for_split(split: str, rng: random.Random, n: int) -> List[str]:
    chars = SPLIT_CHARS[split]
    assert len(chars) >= 24, split
    first, second = chars[:12], chars[12:24]
    combos = [a + b for a in first for b in second]
    rng.shuffle(combos)
    return combos[:n]


def build_benchmark(seed: int = 20261228) -> Dict:
    facts: List[Dict] = []
    queries: List[Dict] = []
    stream_events: List[Dict] = []
    split_info: Dict[str, Dict] = {}

    all_prefixes: Dict[str, set] = {}
    all_entities: Dict[str, set] = {}

    for split in ("train", "val", "test", "stream"):
        rng = random.Random(f"{seed}:{split}")
        n_families = FAMILY_COUNTS[split]
        prefixes = _prefixes_for_split(split, rng, n_families)
        all_prefixes[split] = set(prefixes)
        transforms = SIBLING_TRANSFORMS[split]

        split_facts: List[Dict] = []
        # entity -> [(attr, slot_id)] for sibling/partial construction
        entity_slots: Dict[str, List[Dict]] = {}

        for fi, prefix in enumerate(prefixes):
            family_id = f"{split}_F{fi + 1:03d}"
            noun, attr_specs = NOUN_SPECS[rng.randrange(len(NOUN_SPECS))]
            entities = [f"{prefix}{noun}"] + [
                _sibling_name(prefix, noun, tr) for tr in transforms
            ]
            for ei, ent in enumerate(entities):
                entity_slots.setdefault(ent, [])
                for ai, (attr, unit, lo, hi) in enumerate(attr_specs):
                    val = rng.randint(lo, hi)
                    span = max(10, (hi - lo) // 8)
                    delta = rng.randint(5, span)
                    thr = val + delta if rng.random() < 0.5 else val - delta
                    thr = max(1, thr)
                    if thr == val:
                        thr = val + 1
                    slot_id = f"{split.upper()}-{len(split_facts) + 1:04d}"
                    fact = {
                        "slot_id": slot_id,
                        "split": split,
                        "family_id": family_id,
                        "entity": ent,
                        "attr": attr,
                        "value": val,
                        "unit": unit,
                        "threshold": thr,
                        "gold_yesno": "是" if val > thr else "否",
                        "sentence": f"{ent}的{attr}为{val}{unit}。",
                        "stream_step": None,
                    }
                    split_facts.append(fact)
                    entity_slots[ent].append(fact)

        all_entities[split] = set(entity_slots.keys())
        facts.extend(split_facts)

        # ---- queries for this split ----
        if split == "train":
            para_templates = TRAIN_PARAPHRASE_TEMPLATES
        elif split == "val":
            para_templates = TRAIN_PARAPHRASE_TEMPLATES + [VAL_EXTRA_TEMPLATE]
        else:  # test / stream: held-out templates only
            para_templates = TEST_PARAPHRASE_TEMPLATES

        def add_query(qtype, text, gold_fact=None, forbidden_fact=None, confusable_fact=None,
                      template_group="", label_note=""):
            queries.append({
                "query_id": f"{split}-Q{len([q for q in queries if q['split'] == split]) + 1:05d}",
                "split": split,
                "query_type": qtype,
                "text": text,
                "gold_slot_id": gold_fact["slot_id"] if gold_fact else None,
                "gold_entity": gold_fact["entity"] if gold_fact else None,
                "gold_attr": gold_fact["attr"] if gold_fact else None,
                "gold_value": gold_fact["value"] if gold_fact else None,
                "gold_unit": gold_fact["unit"] if gold_fact else None,
                "forbidden_slot_id": forbidden_fact["slot_id"] if forbidden_fact else None,
                "forbidden_value": forbidden_fact["value"] if forbidden_fact else None,
                # sibling_negative only: the same-family/same-attr fact that IS
                # (or will be) in memory and must not be substituted.
                "confusable_slot_id": confusable_fact["slot_id"] if confusable_fact else None,
                "confusable_value": confusable_fact["value"] if confusable_fact else None,
                "template_group": template_group,
                "label_note": label_note,
            })

        # entity list per family, for sibling negatives
        fam_entities: Dict[str, List[str]] = {}
        for fact in split_facts:
            fam_entities.setdefault(fact["family_id"], [])
            if fact["entity"] not in fam_entities[fact["family_id"]]:
                fam_entities[fact["family_id"]].append(fact["entity"])

        slot_by_ent_attr = {(f["entity"], f["attr"]): f for f in split_facts}
        seen_sibling_texts = set()

        for fact in split_facts:
            ent, attr, unit = fact["entity"], fact["attr"], fact["unit"]
            add_query("exact", EXACT_TEMPLATE.format(ent=ent, attr=attr), fact, template_group="exact")

            tmpl = para_templates[rng.randrange(len(para_templates))]
            grp = "test_only" if split in ("test", "stream") else "train_val"
            add_query("paraphrase", tmpl.format(ent=ent, attr=attr, unit=unit), fact, template_group=grp)

            # partial-name query only when the truncated name is unique
            trunc = ent[:-1]
            cands = [e for e in entity_slots if e.startswith(trunc) or trunc in e]
            if len(cands) == 1 and cands[0] == ent:
                add_query("partial_name", PARTIAL_TEMPLATE.format(ent=trunc, attr=attr), fact, template_group="exact")

            # sibling negative: same attr, next entity in the family.
            # IMPORTANT (v2 fix, 2026-12-27): the queried sibling entity's
            # fact is `forbidden` — the label is only valid while that fact
            # is NOT in memory (stream: forbidden_step > written_end) and
            # its confusable sibling (the source fact) IS in memory.  The
            # surface text duplicates that sibling's exact query; in the
            # static splits these rows must therefore NOT be scored as
            # abstain-gold whenever the forbidden fact is in memory
            # (use exact-query sibling confusion instead).  Duplicate
            # texts (same sibling entity+attr generated from several
            # source facts) are kept once.
            sibs = [e for e in fam_entities[fact["family_id"]] if e != ent]
            if sibs:
                sib_ent = sibs[rng.randrange(len(sibs))]
                sib_fact = slot_by_ent_attr.get((sib_ent, attr))
                if sib_fact is not None:
                    sib_text = EXACT_TEMPLATE.format(ent=sib_ent, attr=attr)
                    if sib_text not in seen_sibling_texts:
                        seen_sibling_texts.add(sib_text)
                        note = ("stream:valid_only_when_forbidden_not_written_and_confusable_written"
                                if split == "stream" else
                                "static:valid_only_in_leave_sibling_out_protocol")
                        add_query(
                            "sibling_negative",
                            sib_text,
                            gold_fact=None,
                            forbidden_fact=sib_fact,
                            confusable_fact=fact,
                            template_group="exact",
                            label_note=note,
                        )

        # unknown negatives: unused prefix combos from the same split pool
        chars = SPLIT_CHARS[split]
        unused = [a + b for a in chars[:12] for b in chars[12:24]
                  if (a + b) not in all_prefixes[split]]
        rng.shuffle(unused)
        for i, uprefix in enumerate(unused[: max(10, n_families // 2)]):
            noun, attr_specs = NOUN_SPECS[rng.randrange(len(NOUN_SPECS))]
            uent = f"{uprefix}{noun}"
            attr, unit, lo, hi = attr_specs[rng.randrange(len(attr_specs))]
            val = rng.randint(lo, hi)
            queries.append({
                "query_id": f"{split}-U{i + 1:04d}",
                "split": split,
                "query_type": "unknown_negative",
                "text": EXACT_TEMPLATE.format(ent=uent, attr=attr),
                "gold_slot_id": None,
                "gold_entity": None,
                "gold_attr": attr,
                "gold_value": None,
                "gold_unit": unit,
                "forbidden_slot_id": None,
                "forbidden_value": val,
                "confusable_slot_id": None,
                "confusable_value": None,
                "template_group": "exact",
                "label_note": "entity never written; correct behaviour is abstain",
            })

        # ---- stream events (stream split only) ----
        if split == "stream":
            order = list(split_facts)
            rng.shuffle(order)
            for step0, fact in enumerate(order):
                step = step0 + 1
                fact["stream_step"] = step
                stream_events.append({
                    "step": step,
                    "block": (step - 1) // 50,
                    "op": "write",
                    "message": f"记住：{fact['sentence']}",
                    "fact_sentence": fact["sentence"],
                })

        split_info[split] = {
            "families": n_families,
            "prefixes": sorted(all_prefixes[split]),
            "transforms": transforms,
            "facts": len(split_facts),
        }

    # ---- global assertions ----
    splits = list(all_prefixes.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert not (all_prefixes[splits[i]] & all_prefixes[splits[j]]), \
                f"prefix leak {splits[i]} vs {splits[j]}"
            assert not (all_entities[splits[i]] & all_entities[splits[j]]), \
                f"entity leak {splits[i]} vs {splits[j]}"
    assert len({f["slot_id"] for f in facts}) == len(facts)
    slot_ids = {f["slot_id"] for f in facts}
    for q in queries:
        if q["gold_slot_id"] is not None:
            assert q["gold_slot_id"] in slot_ids
        if q["query_type"] == "paraphrase" and q["split"] in ("train", "val"):
            assert q["template_group"] != "test_only"

    manifest = {
        "seed": seed,
        "splits": split_info,
        "totals": {
            "facts": len(facts),
            "queries": len(queries),
            "stream_events": len(stream_events),
        },
        "counts_by_split_type": {},
    }
    for q in queries:
        key = f"{q['split']}:{q['query_type']}"
        manifest["counts_by_split_type"][key] = manifest["counts_by_split_type"].get(key, 0) + 1

    return {"facts": facts, "queries": queries, "stream_events": stream_events, "manifest": manifest}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_outputs(data: Dict, out_dir: str) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, rows in (("s4_facts.jsonl", data["facts"]),
                       ("s4_queries.jsonl", data["queries"]),
                       ("s4_stream.jsonl", data["stream_events"])):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[name] = path

    manifest = dict(data["manifest"])
    manifest["files"] = {
        name: {"sha256": _sha256_file(path), "lines": sum(1 for _ in open(path, encoding="utf-8"))}
        for name, path in paths.items()
    }
    mpath = os.path.join(out_dir, "s4_split_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join("season4", "data"))
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    data = build_benchmark(args.seed)
    manifest = write_outputs(data, args.out_dir)
    print(json.dumps(manifest["totals"], ensure_ascii=False))
    print(json.dumps(manifest["counts_by_split_type"], ensure_ascii=False, indent=2))
    print(f"[saved] {args.out_dir}")


if __name__ == "__main__":
    main()
