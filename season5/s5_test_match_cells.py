# -*- coding: utf-8 -*-
"""Unit tests for the --match-cells machinery.  No GPU, no torch, no model.

Regression target: in S5a, `--match-cells type,age,attr` printed a happy
"[match] cells = [...]" line and then produced numbers identical to
`type,age` to four decimals, because the row field is `gold_attr` while the
code read `r.get("attr")` -> None for every row -> the cell key degenerated.

These tests pin that bug shut:
  - the alias map is what it claims to be,
  - a None / constant field is a hard error, not a warning,
  - the cell count actually grows when attr is added,
  - the two cell keys are not equal for a realistic row set.

Run:  python s5_test_match_cells.py
"""

import sys

from s5_exp02_compare_rekey import (
    MATCH_ALIASES, build_cell_fn, derive_suffix, resolve_match_fields,
    mcnemar_exact, boot_ci,
)

FAILS = []


def check(name, cond, detail=""):
    print("  [%s] %s%s" % ("ok" if cond else "FAIL", name, ("  <- " + detail) if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
        return False
    except Exception:
        return True


def make_rows():
    """12 updated-query-shaped rows spanning 3 query types x 2 ages x 3 attrs."""
    rows = []
    qts = ["exact", "paraphrase"]
    ages = ["300-599", "600-+"]
    attrs = ["规划面积", "海拔高度", "装机容量"]
    for i in range(12):
        rows.append({
            "query_type": qts[i % 2],
            "age_bucket": ages[(i // 2) % 2],
            "gold_attr": attrs[i % 3],
            "gold_entity": ["槐栗生态林扩建", "青岚观星台二期", "白鹭生态林"][i % 3],
            "gold_step": 1 + i,
            "updated": True,
        })
    return rows


def main():
    print("(1) alias map")
    check("attr -> gold_attr", MATCH_ALIASES.get("attr") == "gold_attr")
    check("type -> query_type", MATCH_ALIASES.get("type") == "query_type")
    check("age -> age_bucket", MATCH_ALIASES.get("age") == "age_bucket")
    check("suffix -> gold_suffix", MATCH_ALIASES.get("suffix") == "gold_suffix")

    print("\n(2) resolve_match_fields")
    check("parses three fields", [n for n, _ in resolve_match_fields("type,age,attr")] == ["type", "age", "attr"])
    check("rejects unknown field", raises(resolve_match_fields, "type,attrr"))
    check("rejects empty", raises(resolve_match_fields, " , "))

    print("\n(3) derive_suffix")
    check("扩建", derive_suffix("槐栗生态林扩建") == "扩建")
    check("二期", derive_suffix("青岚观星台二期") == "二期")
    check("新站", derive_suffix("柳梨数据港新站") == "新站")
    check("none", derive_suffix("白鹭生态林") == "none")
    check("longest match wins", derive_suffix("某地新区") == "新区")
    check("empty entity -> None", derive_suffix("") is None)

    print("\n(4) cell key actually changes when attr is added")
    rows = make_rows()
    c_ta = build_cell_fn("type,age", rows)
    c_taa = build_cell_fn("type,age,attr", rows)
    n_ta = len({c_ta(r) for r in rows})
    n_taa = len({c_taa(r) for r in rows})
    check("type,age gives 2*2=4 cells", n_ta == 4, "got %d" % n_ta)
    check("type,age,attr gives more cells", n_taa > n_ta, "%d vs %d" % (n_taa, n_ta))
    check("the two keys differ for a row", c_ta(rows[0]) != c_taa(rows[0]))
    check("attr is inside the richer key", rows[0]["gold_attr"] in c_taa(rows[0]))

    print("\n(5) THE S5a BUG: a row set without gold_attr must not pass silently")
    broken = [{k: v for k, v in r.items() if k != "gold_attr"} for r in rows]
    check("raises when the field is absent", raises(build_cell_fn, "type,age,attr", broken))
    # even if the caller passes the wrong alias name it must raise, not degrade
    check("raises on an unknown alias", raises(build_cell_fn, "type,age,attribute", rows))

    print("\n(6) constant field is rejected")
    flat = [dict(r, gold_attr="同一个属性") for r in rows]
    check("raises on a constant field", raises(build_cell_fn, "type,age,attr", flat))

    print("\n(7) statistics still sane after the refactor")
    check("mcnemar(10,10)=1", abs(mcnemar_exact(10, 10) - 1.0) < 1e-9)
    check("mcnemar(2,20) small", mcnemar_exact(2, 20) < 0.01)
    lo, hi = boot_ci([False] * 80 + [True] * 20, [False] * 70 + [True] * 30, iters=500)
    check("bootstrap CI contains +0.10", lo <= 0.10 <= hi, "[%.3f,%.3f]" % (lo, hi))

    print("\n" + "=" * 60)
    if FAILS:
        print("TESTS: FAIL -> %s" % FAILS)
        return 1
    print("TESTS: PASS (11 assertions groups)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
