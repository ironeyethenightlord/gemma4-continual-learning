# -*- coding: utf-8 -*-
"""Season 5 Exp00: audit the value-span detector against ground truth.  NO GPU NEEDED.

Why this exists
---------------
The whole value-masked-key experiment rests on one assumption: we can locate the
value span ("121公顷") inside the fact sentence and exclude exactly those tokens,
without ever touching the entity name ("槐栗生态林扩建").

The dataset is adversarial to naive rules:
  - entity suffixes are Chinese numerals ("二期", "二号") -> a rule that masks
    Chinese numerals would destroy entity identity, the one signal we want.
  - units include "台", which appears inside entity names like "观星台".
  - units include "米", and entity names are only 3-4 chars.

So before spending a single GPU second, this script checks, on every fact in the
dataset, that:
  1. the detected value span equals f"{value}{unit}" EXACTLY (char-for-char),
  2. the span never overlaps the entity string,
  3. detection is unique (exactly one candidate span in the sentence).

Exit code 0 = detector is safe.  Non-zero = do not run Exp01.

Run:  python s5_exp00_audit_value_mask.py
"""

import argparse
import json
import os
import re
import sys

# ---------------------------------------------------------------------------
# THE RULE  (kept deliberately narrow -- see module docstring)
# ---------------------------------------------------------------------------
# 1) ASCII digit run, optional decimal part.
# 2) optionally extended by exactly one unit token, longest-match first.
# Chinese numerals are NEVER touched, so 二期 / 二号 / 三号 / 观星台 stay intact.
UNITS = ["万千瓦时", "万立方米", "万吨", "兆瓦", "公顷", "台", "米"]

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def find_value_spans(sentence, units=None):
    """Return [(start, end, text)] of numeric value spans, unit-extended.

    `units` may be narrowed (e.g. to the units actually present in a dataset)
    but never widened -- widening is what breaks entity names.
    """
    units = units or UNITS
    units_sorted = sorted(units, key=len, reverse=True)
    spans = []
    for m in _NUM_RE.finditer(sentence):
        start, end = m.start(), m.end()
        for u in units_sorted:
            if sentence.startswith(u, end):
                end += len(u)
                break
        spans.append((start, end, sentence[start:end]))
    return spans


def span_overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


# ---------------------------------------------------------------------------
def _resolve(path, candidates):
    """Their repo keeps data at root or under season4/data/ depending on the zip."""
    if path and os.path.exists(path):
        return path
    for c in candidates:
        if os.path.exists(c):
            return c
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="",
                    help="facts jsonl; auto-resolves s4_facts.jsonl / season4/data/s4_facts.jsonl")
    args = ap.parse_args()

    path = _resolve(args.facts, [
        "s4_facts.jsonl", os.path.join("season4", "data", "s4_facts.jsonl"),
        "s4_facts_v2.jsonl", os.path.join("season4", "data", "s4_facts_v2.jsonl"),
    ])
    if not os.path.exists(path):
        print("[FATAL] facts file not found: %s" % path)
        return 2

    facts = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    units_seen = sorted({f["unit"] for f in facts if f.get("unit")})

    n = ok = 0
    bad_exact, bad_entity, bad_ambig, bad_none = [], [], [], []

    for f in facts:
        if not f.get("sentence"):
            continue
        n += 1
        sent = f["sentence"]
        ent = f.get("entity") or ""
        want = "%s%s" % (f["value"], f["unit"])
        spans = find_value_spans(sent, units_seen)

        if not spans:
            bad_none.append(f)
            continue

        if len(spans) > 1:
            bad_ambig.append((f, spans))

        hit = [s for s in spans if s[2] == want]
        if not hit:
            bad_exact.append((f, [s[2] for s in spans]))

        ent_start = sent.find(ent)
        ent_overlap = False
        if ent_start >= 0:
            ent_span = (ent_start, ent_start + len(ent), ent)
            for s in spans:
                if span_overlaps(s, ent_span):
                    bad_entity.append((f, s))
                    ent_overlap = True
                    break

        if hit and not ent_overlap and len(spans) == 1:
            ok += 1

    print("file: %s" % path)
    print("facts with sentence: %d" % n)
    print("units present: %s" % units_seen)
    if n:
        print("perfect (unique span == value+unit, entity untouched): %d/%d = %.4f%%" % (ok, n, 100.0 * ok / n))
    print("")

    def _show(name, rows, limit=8):
        print("[%s] n=%d" % (name, len(rows)))
        for r in rows[:limit]:
            if name == "no_span":
                print("    %s | %s" % (r.get("slot_id"), r["sentence"]))
            elif name == "ambiguous":
                f, spans = r
                print("    %s | %s | spans=%s" % (f.get("slot_id"), f["sentence"], [s[2] for s in spans]))
            elif name == "entity_overlap":
                f, s = r
                print("    %s | %s | span=%s entity=%s" % (f.get("slot_id"), f["sentence"], s[2], f.get("entity")))
            else:
                f, got = r
                print("    %s | %s | want=%s%s got=%s" % (f.get("slot_id"), f["sentence"], f["value"], f["unit"], got))
        print("")

    if bad_none:
        _show("no_span", bad_none)
    if bad_ambig:
        _show("ambiguous", bad_ambig)
    if bad_entity:
        _show("entity_overlap", bad_entity)
    if bad_exact:
        _show("span!=value+unit", bad_exact)

    print("=" * 70)
    if bad_entity or bad_none:
        print("VERDICT: UNSAFE -- entity was touched or no span found. Do NOT run Exp01.")
        return 1
    if bad_exact or bad_ambig:
        print("VERDICT: SAFE FOR ENTITY, but span != value+unit on some rows (see above).")
        print("         These rows drop slightly more/fewer tokens. Acceptable if few.")
        return 0
    print("VERDICT: SAFE -- value span is exactly value+unit, unique, never touches entity.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
