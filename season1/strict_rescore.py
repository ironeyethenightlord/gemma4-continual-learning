#!/usr/bin/env python3
"""strict_rescore.py — 对 calv*.json 离线重打分（零 GPU，只读，不改原文件）。

为什么需要：原 harness 的 hit = `answer in generated`（子串）。这会把 "2024-01" 算成答对 "24"，
把 "884233433…" 算成答对 "8842"，把正文第三行才出现的答案算成答对；反过来又把 "188米"≠"188 米" 判错。

严格口径 strict-v1（测前 / 测后 / 所有版本用同一把尺）：
  1) 只看第一行有效回答（先去掉空行和单独的 "答" / "答：" 前缀）；
  2) 命中处两侧不得把答案延长成更长的数字/字母串（24 ⊄ 2024，8842 ⊄ 88423，O ⊄ O2）；
  3) 比较前做 NFKC + 小写 + 去空白（"188米" == "188 米"）；
  4) 期望值带小数点时按数值相等放行（440.500 == 440.5）。
数字污染 inj：测后输出里出现、而测前输出和标准答案里都没有的 ≥4 位数字串或 "20xx-xx" 日期。

用法：python strict_rescore.py results\\calv514_*.json      （或直接给目录）
      加 --items 逐题打印；加 --csv out.csv 导出总表。
"""
import argparse, csv, glob, json, os, re, sys, unicodedata

SCORER = "strict-v1"
_LEAD = re.compile(r"^\s*(?:答案?|回答|a(?:nswer)?)\s*[:：]\s*", re.I)
_ONLY_LEAD = re.compile(r"^\s*(?:答案?|回答)\s*[:：]?\s*$")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_INJ = re.compile(r"(?:19|20)\d\d-\d\d|\d{4,}")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s or "")).lower())


def first_answer_line(gen):
    for line in str(gen or "").replace("\r", "").split("\n"):
        if not line.strip() or _ONLY_LEAD.match(line):
            continue
        rest = _LEAD.sub("", line, count=1)
        if rest.strip():
            return rest
    return ""


def _is_an(c):
    return bool(c) and c.isascii() and c.isalnum()


def bounded_find(ans, text):
    """ans、text 均已 norm。返回是否存在边界干净的匹配。"""
    if not ans:
        return False
    i = text.find(ans)
    while i >= 0:
        l = text[i - 1] if i > 0 else ""
        r = text[i + len(ans)] if i + len(ans) < len(text) else ""
        r2 = text[i + len(ans) + 1] if i + len(ans) + 1 < len(text) else ""
        ok = not (_is_an(ans[0]) and _is_an(l)) and not (_is_an(ans[-1]) and _is_an(r))
        if ok and ans[-1].isdigit() and r in ".-" and r2.isdigit():
            ok = False                      # 24-01 / 24.5 不算 24
        if ok and ans[0].isdigit() and l in ".-" and i > 1 and text[i - 2].isdigit():
            ok = False
        if ok:
            return True
        i = text.find(ans, i + 1)
    return False


def strict_hit(expected, gen):
    """expected 允许用 | 写等价答案，如 "7|七"。"""
    if "|" in str(expected):
        return any(strict_hit(e, gen) for e in str(expected).split("|"))
    ans, line = norm(expected), norm(first_answer_line(gen))
    if bounded_find(ans, line):
        return True
    if re.fullmatch(r"\d+\.\d+", ans):
        return any("." in m and float(m) == float(ans) for m in _NUM.findall(line))
    return False


def injected(expected, before, after):
    b, e = norm(before), norm(expected)
    return any(m not in b and m not in e for m in _INJ.findall(norm(after)))


def _ids(rows, key="hit"):
    return [r["id"] for r in rows if r.get(key)]


def score_file(path):
    d = json.load(open(path, encoding="utf-8"))
    if not d.get("retention_details"):
        return None
    out = {"file": os.path.basename(path), "form": d.get("update_form"), "s": (d.get("wo_calib") or {}).get("post_wo_scale")}
    for name, key in (("rec", "recall_details"), ("comp", "completion_details")):
        rows = [r for r in d.get(key) or [] if not r.get("skipped")]
        for r in rows:
            r["strict"] = strict_hit(r["expected"], r["generated"])
        out[name + "_old"], out[name] = len(_ids(rows)), len(_ids(rows, "strict"))
        out[name + "_false_hit"] = [r["id"] for r in rows if r["hit"] and not r["strict"]]
        out[name + "_false_miss"] = [r["id"] for r in rows if r["strict"] and not r["hit"]]
        out[name + "_n"] = len(rows)
    B = {r["id"]: r for r in d["retention_before_details"]}
    A = d["retention_details"]
    for r in A:
        b = B[r["id"]]
        r["strict"], b["strict"] = strict_hit(r["expected"], r["generated"]), strict_hit(b["expected"], b["generated"])
        r["inj"] = injected(r["expected"], b["generated"], r["generated"])
    out["ret_n"] = len(A)
    out["ret_old"] = f"{sum(b['hit'] for b in B.values())}->{sum(r['hit'] for r in A)}"
    pre, post = {i for i, b in B.items() if b["strict"]}, {r["id"] for r in A if r["strict"]}
    out["ret_pre"], out["ret_post"] = len(pre), len(post)
    out["kept"], out["lost"], out["gain"] = sorted(pre & post), sorted(pre - post), sorted(post - pre)
    out["ret_false_hit"] = [r["id"] for r in A if r["hit"] and not r["strict"]]
    out["inj"] = [r["id"] for r in A if r["inj"]]
    out["_detail"] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+"); ap.add_argument("--items", action="store_true"); ap.add_argument("--csv")
    a = ap.parse_args()
    files = []
    for p in a.paths:
        files += sorted(glob.glob(os.path.join(p, "calv*.json"))) if os.path.isdir(p) else (sorted(glob.glob(p)) or [p])
    rows = [r for r in map(score_file, files) if r]
    print(f"scorer={SCORER}  runs={len(rows)}")
    print(f"{'file':58s} {'rec 旧→严':>10s} {'comp 旧→严':>11s} {'ret 旧':>7s} {'ret 严':>8s} {'保住':>6s} {'污染':>6s}  lost")
    for r in rows:
        print(f"{r['file'][:58]:58s} {r['rec_old']:>4d}→{r['rec']:<4d} {r['comp_old']:>5d}→{r['comp']:<4d} {r['ret_old']:>8s} "
              f"{r['ret_pre']:>4d}→{r['ret_post']:<3d} {len(r['kept']):>3d}/{r['ret_pre']:<2d} {len(r['inj']):>3d}/{r['ret_n']}  {r['lost']}")
        if a.items:
            for k in ("rec_false_hit", "rec_false_miss", "comp_false_hit", "comp_false_miss", "ret_false_hit", "gain", "inj"):
                print(f"      {k:16s} {r[k]}")
    if a.csv:
        cols = [k for k in rows[0] if not k.startswith("_")]
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
