# -*- coding: utf-8 -*-
"""Season 4 Exp00 (offline, no GPU): rescore saved Exp12 PREF/B1-miss rows.

Reads s2_exp12_cls_final.json (already in this repo) and writes:
  - PREF: legacy format score (recomputed, should match the saved 'ok')
    next to the Season-4 semantic rubric score;
  - B1 misses: decomposed into value/relation/format/conclusion categories
    as far as the saved JSON allows (it stores misses only, not every row).

Run from the repository root:
    python s4_exp00_rescore_exp12.py
    python s4_exp00_rescore_exp12.py --exp12 s2_exp12_cls_final.json --out results_s4/s4_rescore_exp12.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from s4_scorers import score_b1_decomposed, score_pref_format, score_pref_semantic


def rescore_exp12(data: dict) -> dict:
    out = {"source_keys": sorted(data.keys()), "envs": {}}

    for env_name in ("env1", "env2"):
        env = data.get(env_name)
        if not isinstance(env, dict):
            continue
        env_out = {"summary_saved": env.get("summary")}

        # ---- PREF: format (legacy) vs semantic (Season 4 rubric) ----
        pref_rows = []
        fmt_ok = sem_ok = sem_n = 0
        for row in env.get("pref_all", []):
            fmt = score_pref_format(row.get("txt", ""))
            sem = score_pref_semantic(row.get("txt", ""), row.get("q", ""))
            fmt_ok += int(bool(fmt))
            if sem["ok"] is not None:
                sem_n += 1
                sem_ok += int(bool(sem["ok"]))
            pref_rows.append({
                "q": row.get("q"),
                "txt": row.get("txt"),
                "saved_ok": row.get("ok"),
                "format_ok_recomputed": bool(fmt),
                "format_matches_saved": bool(fmt) == bool(row.get("ok")),
                "semantic": sem,
            })
        env_out["pref_rescored"] = {
            "n": len(pref_rows),
            "format_ok": fmt_ok,
            "semantic_ok": sem_ok,
            "semantic_n": sem_n,
            "rows": pref_rows,
        }

        # ---- B1 misses: decompose what the saved rows allow ----
        miss_rows = []
        for row in env.get("b1_misses", []):
            dec = score_b1_decomposed(
                text=row.get("txt", ""),
                gold=row.get("gold", ""),
                value=None,       # Exp12 JSON does not retain the fact value here
                threshold=None,
                unit="",
            )
            miss_rows.append({
                "id": row.get("id"),
                "gold": row.get("gold"),
                "saved_v": row.get("v"),
                "txt": row.get("txt"),
                "decomposed": dec,
            })
        env_out["b1_misses_decomposed"] = miss_rows
        out["envs"][env_name] = env_out

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp12", default="s2_exp12_cls_final.json")
    ap.add_argument("--out", default=os.path.join("results_s4", "s4_rescore_exp12.json"))
    args = ap.parse_args()

    with open(args.exp12, "r", encoding="utf-8") as f:
        data = json.load(f)

    result = rescore_exp12(data)
    result["input_file"] = args.exp12

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    for env_name, env_out in result["envs"].items():
        p = env_out["pref_rescored"]
        print(f"[{env_name}] PREF format {p['format_ok']}/{p['n']} | "
              f"semantic {p['semantic_ok']}/{p['semantic_n']}")
        cats = {}
        for r in env_out["b1_misses_decomposed"]:
            cats[r["decomposed"]["category"]] = cats.get(r["decomposed"]["category"], 0) + 1
        print(f"[{env_name}] B1 misses by category: {cats}")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
