#!/usr/bin/env python3
"""S7 P0 -- can this corpus even be read as (entity, attribute, value)?

The prereg (S7_PREREG.md 1/P0) refuses to start S7 without this answer, and this
script refuses to guess the answer. It discovers what the files actually contain,
prints every candidate reading it can find, and then STOPS and asks for an explicit
`--accept` before it counts a single fact as a triple.

No file is written unless --accept is given.

    python s7_exp00_schema_audit.py                       # discover only
    python s7_exp00_schema_audit.py --accept fields:entity,attribute,value
    python s7_exp00_schema_audit.py --accept template:2,5,7
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

RESULTS_DIR = "results_s7"

# candidate field names, printed as CANDIDATES and never picked automatically.
# Exact-name priority first; generic substring hints second. ID-like fields
# (slot_id, family_id, ...) are deliberately NOT entity candidates: on the real
# s4_facts_aug.jsonl they otherwise outrank "entity" and produce a false PASS.
ENTITY_PRIORITY = ("entity", "entity_name", "subject", "canonical_entity", "canonical", "name", "title")
ATTR_PRIORITY = ("attr", "attribute", "predicate", "relation", "property")
VALUE_PRIORITY = ("value", "val", "object", "answer", "content")
ENTITY_HINTS = ("entity", "subject", "head", "name", "title", "canonical")
ATTR_HINTS = ("attribute", "attr", "predicate", "relation", "property", "field", "kind")
VALUE_HINTS = ("value", "object", "content", "data", "answer", "number", "num")


def rank_field_candidates(prof, priority, hints):
    """Exact field names first, then substring hints; ID-like names last."""
    keys = list(prof.keys())
    exact = [p for p in priority if p in prof]
    rest = [k for k in keys
            if k not in exact and any(h in k.lower() for h in hints)]
    rest.sort(key=lambda k: (1 if re.search(r"(^|_)id$|slot", k.lower()) else 0, k))
    return exact + rest


def count_jsonl(path):
    """Stream-count rows (no cap) and grab the first row's keys."""
    n = 0
    keys = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            if not keys:
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        keys = sorted(row.keys())
                except Exception:
                    pass
    return n, keys


def die(msg, code=3):
    print("\n" + "!" * 96)
    print(msg)
    print("!" * 96)
    return code


def find_file(cands, flag):
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def load_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print("  line %d is not JSON (%s) -- skipped" % (i + 1, e))
            if limit and len(rows) >= limit:
                break
    return rows


def show_field_profile(rows, title):
    print("\n%s  (%d rows)" % (title, len(rows)))
    keys = Counter()
    for r in rows:
        if isinstance(r, dict):
            keys.update(r.keys())
    if not keys:
        print("  not a list of JSON objects -- cannot audit")
        return {}
    n = len(rows)
    print("  %-16s %-7s %-9s %-7s %s" % ("field", "present", "distinct", "type", "sample"))
    prof = {}
    for k, cnt in keys.most_common():
        vals = [r.get(k) for r in rows if isinstance(r, dict) and k in r]
        types = Counter(type(v).__name__ for v in vals)
        distinct = len({str(v) for v in vals})
        sample = repr(vals[0])[:60] if vals else ""
        print("  %-16s %-7s %-9s %-7s %s"
              % (k, "%d/%d" % (cnt, n), distinct, types.most_common(1)[0][0], sample))
        prof[k] = {"present": cnt, "distinct": distinct,
                   "types": dict(types), "sample": vals[0] if vals else None}
    return prof


def text_field_candidates(rows, prof):
    """String fields, longest average first. Printed, never auto-picked."""
    out = []
    for k, p in prof.items():
        if p["types"].get("str", 0) < 0.99 * p["present"]:
            continue
        vals = [r[k] for r in rows if isinstance(r, dict) and isinstance(r.get(k), str)]
        if not vals:
            continue
        avg = sum(len(v) for v in vals) / len(vals)
        out.append((k, avg, len({v for v in vals}) / len(vals)))
    out.sort(key=lambda t: -t[1])
    return out


def column_profile(sentences, cap=4000):
    """Whitespace columns, if the text is template-aligned at all."""
    toks = [s.split() for s in sentences[:cap]]
    lens = Counter(len(t) for t in toks)
    if len(lens) == 1:
        L = lens.most_common(1)[0][0]
        toks = [t for t in toks if len(t) == L]
    else:
        L = lens.most_common(1)[0][0]
        keep = [t for t in toks if len(t) == L]
        toks = keep
    if not toks:
        return None
    cols = []
    n = len(toks)
    for j in range(L):
        vals = Counter(t[j] for t in toks)
        cols.append({"col": j, "n": n, "distinct": len(vals),
                     "top": vals.most_common(3),
                     "literal": len(vals) == 1})
    numeric = []
    for j in range(L):
        if cols[j]["literal"]:
            continue          # "is", "." never count as numeric evidence
        vals = [t[j] for t in toks]
        if sum(1 for v in vals if re.fullmatch(r"[-\d.,%]+", v)) >= 0.9 * n:
            numeric.append(j)
    return {"n_tokens": L, "n_used": n, "cols": cols, "numeric_cols": numeric}


def print_columns(cp):
    print("  %-4s %-8s %-9s %-5s %s" % ("col", "distinct", "distinct%", "fixed", "top values"))
    for c in cp["cols"]:
        print("  %-4d %-8d %-9.1f %-5s %s"
              % (c["col"], c["distinct"], 100.0 * c["distinct"] / c["n"],
                 "yes" if c["literal"] else "", c["top"]))
    if cp["numeric_cols"]:
        print("  numeric columns (>=90%% numeric-looking): %s" % cp["numeric_cols"])


def accept_fields(rows, spec):
    parts = dict(x.split("=", 1) for x in spec.split(",")) if "=" in spec else {}
    if parts:
        fe, fa, fv = parts["entity"], parts["attribute"], parts["value"]
    else:
        fe, fa, fv = spec.split(",")
    triples = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        if fe in r and fa in r and fv in r:
            triples.append((str(r[fe]), str(r[fa]), str(r[fv]), r))
    return triples, {"entity": fe, "attribute": fa, "value": fv}


def accept_template(rows, text_key, cols):
    ce, ca, cv = [int(x) for x in cols.split(",")]
    triples = []
    for r in rows:
        if not isinstance(r, dict) or text_key not in r:
            continue
        t = str(r[text_key]).split()
        if len(t) <= max(ce, ca, cv):
            continue
        triples.append((t[ce], t[ca], t[cv], r))
    return triples, {"text_field": text_key, "entity_col": ce,
                     "attribute_col": ca, "value_col": cv}


def cluster_stats(triples):
    """Sibling pressure: same attribute, near-identical entity surface."""
    ents = {t[0] for t in triples}
    attr_of = defaultdict(set)
    for e, a, v, _ in triples:
        attr_of[a].add(e)
    clusters = defaultdict(list)
    for e in ents:
        stem = e[:-2] if len(e) > 2 else e
        clusters[stem].append(e)
    multi = {k: v for k, v in clusters.items() if len(v) > 1}
    sib_attr = 0
    for a, es in attr_of.items():
        stems = defaultdict(list)
        for e in es:
            stems[e[:-2] if len(e) > 2 else e].append(e)
        if any(len(v) > 1 for v in stems.values()):
            sib_attr += 1
    return {
        "n_entities": len(ents),
        "n_clusters_sharing_stem": len(multi),
        "largest_clusters": sorted(((k, len(v)) for k, v in multi.items()),
                                   key=lambda t: -t[1])[:5],
        "n_attributes": len(attr_of),
        "n_attributes_with_siblings": sib_attr,
        "examples": [v for _, v in sorted(multi.items(), key=lambda t: -len(t[1]))[:3]],
    }


S4_COUNTS = {171: "sibling candidates (S4)", 60: "unknown-entity candidates",
             20: "deleted-slot candidates", 251: "all unanswerable (S4 total)"}


def inventory_unanswerable(paths):
    """Row counts only. Whether a file IS the set is the user's call, not ours."""
    print("\n" + "-" * 96)
    print("[Q] UNANSWERABLE-SET INVENTORY  (counts and keys only -- identity unconfirmed)")
    print("-" * 96)
    print("  %-38s %-8s %-9s %s" % ("file", "rows", "match", "keys"))
    found = []
    for p in paths:
        if not os.path.isfile(p):
            print("  %-38s %-8s %-9s %s" % (p, "-", "-", "absent on this disk"))
            continue
        nrows, keys = count_jsonl(p)
        hit = S4_COUNTS.get(nrows, "")
        print("  %-38s %-8d %-9s %s" % (p, nrows, hit or "", ",".join(keys)[:60]))
        if hit:
            found.append((p, nrows, hit))
    if found:
        print("\n  cardinality matches (still needs your confirmation):")
        for p, n, h in found:
            print("    %s : %d rows ~ %s" % (p, n, h))
    else:
        print("\n  no file matches 171/60/20/251 rows. The Stage 3 denominator (S7_PREREG 2)")
        print("  cannot be assembled from these files -- say which files hold the sets.")
    return found


def scan_dir(d):
    print("\n" + "-" * 96)
    print("[S] JSONL INVENTORY  %s" % d)
    print("-" * 96)
    if not os.path.isdir(d):
        print("  directory absent: %s" % d)
        return
    names = sorted(f for f in os.listdir(d) if f.endswith(".jsonl"))
    if not names:
        print("  no *.jsonl in %s" % d)
        return
    print("  %-26s %-8s %s" % ("file", "rows", "first-line keys"))
    for f in names:
        p = os.path.join(d, f)
        nrows, keys = count_jsonl(p)
        print("  %-26s %-8d %s" % (f, nrows, ",".join(keys)[:64]))
    print("\n  use --facts <file> to audit one of these.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=None)
    ap.add_argument("--queries", default=None)
    ap.add_argument("--accept", default=None,
                    help="fields:entity,attribute,value  or  template:2,5,7")
    ap.add_argument("--text-field", default=None,
                    help="which string field holds the sentence (for template mode)")
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "s7_schema_audit.json"))
    ap.add_argument("--scan-dir", default="season4/data",
                    help="profile every *.jsonl here, so no file has to be guessed")
    ap.add_argument("--unanswerable", default=None,
                    help="comma-separated paths; if omitted, the root-level accept_*/blind_* "
                         "files are inventoried and reported, never assumed to be the "
                         "171/60/20 sets")
    args = ap.parse_args()

    scan_dir(args.scan_dir)
    un_paths = (args.unanswerable.split(",") if args.unanswerable else
                ["accept_sib.jsonl", "accept_unknown.jsonl", "accept_unseen.jsonl",
                 "accept_ret.jsonl", "blind_sib.jsonl", "blind_sib2.jsonl",
                 "accept_facts_A.jsonl", "accept_facts_B.jsonl", "new_facts.jsonl"])
    inventory_unanswerable(un_paths)

    facts_path = args.facts or find_file([
        "season4/data/s4_facts_aug.jsonl",
        "season4/data/s4_facts_v2.jsonl",
        "season4/data/s4_facts.jsonl",
        "s4_facts_aug.jsonl",
    ], "--facts")
    if not facts_path:
        return die("no facts file found; pass --facts <path>.\n"
                   "  I will not guess the layout: every path I tried was absent.")
    print("=" * 96)
    print("S7 P0 SCHEMA AUDIT   %s" % facts_path)
    print("=" * 96)

    if not os.path.isfile(facts_path):
        return die("facts file not found: %s\n  I will not guess the layout." % facts_path)
    rows = load_jsonl(facts_path, args.max_lines or None)
    if not rows:
        return die("%s parsed to 0 rows" % facts_path)
    print("\nfirst line, verbatim (truncated to 300 chars):")
    with open(facts_path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= 2:
                break
            print("  %s" % line.rstrip()[:300])

    prof = show_field_profile(rows, "[FACTS] field profile")

    tf = text_field_candidates(rows, prof)
    print("\n  string fields by mean length: %s"
          % [(k, round(a, 1)) for k, a, _ in tf[:6]])

    # ------------------------------------------------ candidate readings
    print("\n" + "-" * 96)
    print("CANDIDATE READINGS  (nothing below is chosen for you)")
    print("-" * 96)
    field_hits = {}
    for role, priority, hints in (("entity", ENTITY_PRIORITY, ENTITY_HINTS),
                                  ("attribute", ATTR_PRIORITY, ATTR_HINTS),
                                  ("value", VALUE_PRIORITY, VALUE_HINTS)):
        field_hits[role] = rank_field_candidates(prof, priority, hints)
        print("  %-10s candidate fields: %s" % (role, field_hits[role] or "(none)"))

    if args.queries:
        if os.path.isfile(args.queries):
            qrows = load_jsonl(args.queries)
            show_field_profile(qrows, "[QUERIES] field profile (%s)" % args.queries)
        else:
            print("\n  --queries file absent: %s" % args.queries)

    text_key = args.text_field or (tf[0][0] if tf else None)
    cp = None
    tmpl_ok = False
    if text_key:
        sents = [r[text_key] for r in rows
                 if isinstance(r, dict) and isinstance(r.get(text_key), str)]
        print("\n  text field under inspection: %r  (%d rows)" % (text_key, len(sents)))
        cp = column_profile(sents)
        if cp:
            aligned_pct = 100.0 * cp["n_used"] / max(1, len(sents))
            print("  whitespace template: %d tokens per line, %d/%d lines aligned (%.1f%%)"
                  % (cp["n_tokens"], cp["n_used"], len(sents), aligned_pct))
            print_columns(cp)
            # Template mode is only meaningful for genuinely whitespace-tokenized
            # text. Chinese fact sentences have no spaces (1 token/line): suppress
            # the suggestion there instead of inviting template:0,0,0 nonsense.
            tmpl_ok = (cp["n_tokens"] >= 3 and aligned_pct >= 95.0
                       and len([c for c in cp["cols"] if not c["literal"]]) >= 2)
            if tmpl_ok:
                tmpl = []
                for c in cp["cols"]:
                    tmpl.append(c["top"][0][0] if c["literal"] else "<C%d>" % c["col"])
                print("\n  reconstructed template: %s" % " ".join(tmpl))
            else:
                print("\n  template mode NOT applicable to this text field "
                      "(not whitespace-tokenized / not aligned) -- use fields mode")
        else:
            print("  no whitespace-aligned template (lines differ in token count)")

    # ------------------------------------------------ accept or stop
    if not args.accept:
        print("\n" + "-" * 96)
        print("NOTHING WAS COUNTED. Pick one reading and re-run with --accept:")
        print("-" * 96)
        if field_hits["entity"] and field_hits["attribute"] and field_hits["value"]:
            print("  --accept fields:%s,%s,%s"
                  % (field_hits["entity"][0], field_hits["attribute"][0],
                     field_hits["value"][0]))
        if cp and tmpl_ok:
            var = [c["col"] for c in cp["cols"] if not c["literal"]]
            print("  --accept template:<entity_col>,<attribute_col>,<value_col>")
            print("    variable columns are %s; numeric ones are %s"
                  % (var, cp["numeric_cols"]))
        print("\n  then this script computes triple coverage and sibling pressure.")
        return 0

    # ------------------------------------------------ count
    if args.accept.startswith("fields:"):
        triples, src = accept_fields(rows, args.accept[len("fields:"):])
    elif args.accept.startswith("template:"):
        if not text_key:
            return die("template mode needs --text-field")
        triples, src = accept_template(rows, text_key, args.accept[len("template:"):])
    else:
        return die("--accept must start with fields: or template:")

    print("\n" + "=" * 96)
    print("ACCEPTED READING: %s" % json.dumps(src, ensure_ascii=False))
    print("=" * 96)
    coverage = 100.0 * len(triples) / len(rows)
    warn = []
    if triples:
        a_uniq = len({t[1] for t in triples})
        e_uniq = len({t[0] for t in triples})
        if a_uniq == 1:
            warn.append("the accepted attribute column has a single distinct value")
        if e_uniq < 10:
            warn.append("only %d distinct entities: is this really the entity column?" % e_uniq)
        if len(triples) >= 20 and e_uniq > 0.9 * len(triples):
            warn.append("entity column is near-unique per row (%d/%d distinct): "
                        "this looks like a row ID (e.g. slot_id), not an entity name"
                        % (e_uniq, len(triples)))
        if a_uniq > 0.8 * len(triples):
            warn.append("attribute column is nearly unique per row: it may be the value")
        v_num = sum(1 for t in triples if re.fullmatch(r"[-\d.,%]+", t[2].strip()))
        if v_num < 0.5 * len(triples) and len({t[2] for t in triples}) > 0.9 * len(triples):
            warn.append("value column is near-unique free text: the roles may be rotated")
        if warn:
            print("\n  !! PLAUSIBILITY WARNINGS (the count below may be meaningless)")
            for w in warn:
                print("     - " + w)
    print("  triple_coverage = %d/%d = %.2f%%   (P0 gate: >= 95%%)"
          % (len(triples), len(rows), coverage))
    if triples:
        ents = {t[0] for t in triples}
        attrs = Counter(t[1] for t in triples)
        vals = [t[2] for t in triples]
        numeric = sum(1 for v in vals if re.fullmatch(r"[-\d.,%]+", v.strip()))
        print("  distinct entities    : %d" % len(ents))
        print("  distinct attributes  : %d   %s"
              % (len(attrs), attrs.most_common(5)))
        print("  numeric values       : %d/%d = %.1f%%"
              % (numeric, len(vals), 100.0 * numeric / len(vals)))
        ct = Counter((t[0], t[1]) for t in triples)
        dup = {k: v for k, v in ct.items() if v > 1}
        print("  duplicate (entity, attribute) keys: %d  (an update needs these,"
              " a bug also looks like this)" % len(dup))
        cs = cluster_stats(triples)
        print("  entity clusters sharing a stem: %d  largest: %s"
              % (cs["n_clusters_sharing_stem"], cs["largest_clusters"]))
        print("  attributes with sibling entities present: %d/%d"
              % (cs["n_attributes_with_siblings"], cs["n_attributes"]))
        print("  examples: %s" % (cs["examples"][:2],))
        src.update({"n_triples": len(triples), "coverage_pct": round(coverage, 2),
                    "cluster": cs})

    if coverage < 95.0:
        verdict = "P0_FAIL"
        note = "  (coverage below 95%: do not start S7)"
    elif triples and warn:
        # mechanically complete but semantically suspicious: a name is not a fact
        verdict = "P0_SUSPECT"
        note = ("  (100% coverage with rotated roles is not a pass: fix the reading "
                "or the corpus, then re-run)")
    else:
        verdict = "P0_PASS"
        note = ""
    print("\n  VERDICT: %s%s" % (verdict, note))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"facts_path": facts_path, "n_rows": len(rows),
                   "field_profile": {k: v for k, v in prof.items()},
                   "string_fields": [{"field": k, "mean_len": round(a, 1)}
                                     for k, a, _ in tf[:8]],
                   "candidate_fields": field_hits,
                   "template": ({k: cp[k] for k in ("n_tokens", "n_used", "numeric_cols")}
                                if cp else None),
                   "accepted": src, "verdict": verdict},
                  f, ensure_ascii=False, indent=1, default=str)
    print("  wrote %s" % args.out)
    return 0 if verdict == "P0_PASS" else 3


if __name__ == "__main__":
    sys.exit(main())
