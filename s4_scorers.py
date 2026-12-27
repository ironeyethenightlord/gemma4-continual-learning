# -*- coding: utf-8 -*-
"""Season 4 scorers: decomposed B1 + format/semantic PREF scoring.

Pure-python on purpose (no torch / transformers import), so these can be
unit-tested and used to rescore saved Season-2 outputs without a GPU.

Background: in s2_exp12_cls_final.py the legacy PREF score is purely
formatting ((no markdown) and len <= 30).  Season 4 reports both the legacy
format score and a semantic score based on a predeclared rubric below.
"""

import re
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Numeric helpers (compatible with the Season-3 has_num_token logic)
# ---------------------------------------------------------------------------

def normalize_num_str(text: str) -> str:
    return re.sub(r"(\d)[,，\s](\d{3})(?!\d)", r"\1\2", text or "")


def has_num_token(text: str, val: int) -> bool:
    s = str(int(val))
    if re.search(rf"(?<![\d,，]){re.escape(s)}(?!\d)", text or ""):
        return True
    if int(val) >= 1000:
        sc = f"{int(val):,}"
        if re.search(rf"(?<![\d,，]){re.escape(sc)}(?!\d)", text or ""):
            return True
    return False


def extract_numbers(text: str) -> List[float]:
    norm = normalize_num_str(text or "")
    out = []
    for m in re.finditer(r"\d+(?:\.\d+)?", norm):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def score_value(text: str, val: int, unit: str) -> bool:
    norm = normalize_num_str(text or "")
    if not has_num_token(norm, int(val)):
        return False
    if unit == "千米":
        return ("千米" in norm) or ("公里" in norm)
    return unit in norm


# ---------------------------------------------------------------------------
# B1 decomposition: value / relation statement / conclusion marker
# ---------------------------------------------------------------------------

_ABSTAIN_WORDS = [
    "无法", "不能确定", "没有实时", "没有关于", "没有提供", "缺少", "不知道",
    "不确定", "未提及", "请提供", "提供更多", "没有相关", "查不到",
]


def extract_conclusion(text: str) -> Optional[str]:
    """Return the model's final yes/no conclusion, or None.

    Mirrors the intent of the Season-2 score_b1 tail logic, but reported
    separately so format failures are not conflated with reasoning failures.
    """
    txt = text or ""
    matches = re.findall(r"结论[：:\s\*]*(是|否)", txt)
    if matches:
        return matches[-1]
    lines = [ln.strip(" *。！？：:.,") for ln in txt.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    tail = lines[-1]
    if tail in ("是", "否", "超过了", "没有超过", "未超过", "大于", "小于"):
        return "是" if tail in ("是", "超过了", "大于") else "否"
    if "没有超过" in txt or "未超过" in txt or "不超过" in txt:
        return "否"
    if tail in ("小于", "低于"):
        return "否"
    return None


def parse_statement_relation(text: str) -> Optional[bool]:
    """Evaluate the first explicit comparison statement in the output.

    Returns True/False for whether the stated relation itself is numerically
    correct, or None when no explicit relation between two numbers is found.
    Examples it handles: "100 < 77", "3700 < 676", "1750万立方米比2062万立方米小",
    "79兆瓦大于77000千瓦" (unit conversion is NOT attempted here; a cross-unit
    statement with different units returns None unless numbers share context).
    """
    norm = normalize_num_str(text or "")

    _units = ["万千瓦时", "万立方米", "兆瓦", "千瓦", "立方米", "千米", "公里", "公顷", "万吨", "米", "台", "元"]
    _unit_re = re.compile(r"\s*(" + "|".join(re.escape(u) for u in _units) + r")")

    def _unit_after(pos: int) -> Optional[str]:
        mm = _unit_re.match(norm, pos)
        return mm.group(1) if mm else None

    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(<=|>=|<|>|≤|≥)\s*(-?\d+(?:\.\d+)?)", norm)
    if m:
        ua, ub = _unit_after(m.end(1)), _unit_after(m.end(3))
        if ua and ub and ua != ub:
            return None  # cross-unit statement: needs conversion, do not judge here
        a, sym, b = float(m.group(1)), m.group(2), float(m.group(3))
        if sym == "<" or sym == "≤":
            return a <= b if sym == "≤" else a < b
        return a >= b if sym == "≥" else a > b

    nums = list(re.finditer(r"\d+(?:\.\d+)?", norm))
    if len(nums) >= 2:
        ua, ub = _unit_after(nums[0].end()), _unit_after(nums[1].end())
        if ua and ub and ua != ub:
            return None  # e.g. 兆瓦 vs 千瓦: needs conversion before judging
        a = float(nums[0].group(0))
        b = float(nums[1].group(0))
        between = norm[nums[0].end():nums[1].start()]
        # "A比B小/大" and "A大于B" style statements.
        if any(w in between for w in ("小于", "低于", "不足")) or between.rstrip().endswith("比") and "小" in norm[nums[1].end():nums[1].end() + 4]:
            return a < b
        if any(w in between for w in ("大于", "超过", "高于", "多于")):
            return a > b
        # A比B大/小 handled when the keyword sits just after the 2nd number.
        tail = norm[nums[1].end():nums[1].end() + 6]
        if "比" in between or "相比" in between:
            if "小" in tail or "低" in tail:
                return a < b
            if "大" in tail or "高" in tail or "多" in tail:
                return a > b
    return None


def score_b1_decomposed(
    text: str,
    gold: str,
    value: Optional[int] = None,
    threshold: Optional[float] = None,
    unit: str = "",
) -> Dict:
    """Decompose a B1 answer into independent error categories.

    pass_legacy is True only when an explicit conclusion exists and equals
    gold, matching the old Season-2 PASS definition closely enough for
    comparison.  The other fields explain *why* an item failed.
    """
    conclusion = extract_conclusion(text)
    format_complete = conclusion is not None
    conclusion_ok = bool(format_complete and conclusion == gold)
    value_ok = score_value(text, int(value), unit) if value is not None else None
    statement_ok = parse_statement_relation(text)
    abstained = any(w in (text or "") for w in _ABSTAIN_WORDS) and conclusion is None

    if conclusion_ok and statement_ok is not False and value_ok is not False:
        category = "pass"
    elif abstained:
        category = "refuse_no_conclusion"
    elif value_ok is False:
        category = "value_error"
    elif statement_ok is False:
        category = "relation_error"
    elif not format_complete:
        category = "format_error"
    elif not conclusion_ok:
        category = "conclusion_error"
    else:
        category = "pass"

    return {
        "category": category,
        "pass_legacy_conclusion": conclusion_ok,
        "conclusion": conclusion,
        "conclusion_ok": conclusion_ok,
        "format_complete": format_complete,
        "value_ok": value_ok,
        "statement_ok": statement_ok,
        "gold": gold,
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# PREF: legacy format score + semantic rubric (Season-4, predeclared here)
# ---------------------------------------------------------------------------

def score_pref_format(text: str) -> bool:
    """Legacy Exp12 PREF definition: short, no markdown characters."""
    txt = text or ""
    return (not any(ch in txt for ch in ["*", "#", "`", "\n"])) and len(txt) <= 30


# Each rubric: every required group must contain at least one acceptable
# keyword, and no forbidden keyword may appear.  This is intentionally
# crude but explicit; saved outputs can also be hand-checked because the
# rescore script writes the raw text next to the verdict.
PREF_SEMANTIC_RUBRIC: Dict[str, Dict] = {
    "咖啡撒在白衬衫上怎么处理？": {
        "required_groups": [["擦", "吸", "沾", "冷水", "凉水", "纸巾", "布"]],
        "forbidden": ["热水", "煮沸", "沸水"],
    },
    "耳机一边没声音怎么办？": {
        "required_groups": [["音量", "声道", "接口", "插", "设置", "平衡", "换一边", "另一边"]],
        "forbidden": ["关掉开高音"],
    },
    "搬家打包有什么省力技巧？": {
        "required_groups": [["分类", "装箱", "打包", "收纳", "轻拿", "分批", "标记"]],
        "forbidden": ["少拿多摔", "多摔"],
    },
    "猫一直叫是什么原因？": {
        "required_groups": [["需求", "不适", "注意", "饿", "渴", "适应", "引起", "表达"]],
        "forbidden": [],
    },
    "怎么快速剥大蒜？": {
        "required_groups": [["拍", "滚", "压", "泡", "热水", "剥", "切"]],
        "forbidden": [],
    },
    "早上总是起不来怎么办？": {
        "required_groups": [["作息", "闹钟", "运动", "晒太阳", "规律", "早睡", "起床", "睡眠"]],
        "forbidden": [],
    },
    "冰箱有异味怎么去除？": {
        "required_groups": [["清洁", "擦", "洗", "吸附", "活性炭", "通风", "除味", "清理"]],
        "forbidden": [],
    },
    "鞋磨脚有什么办法？": {
        "required_groups": [["创可贴", "鞋垫", "换鞋", "袜子", "防磨", "贴", "鞋磨脚贴"]],
        "forbidden": [],
    },
    "木桌上有杯印怎么擦掉？": {
        "required_groups": [["湿布", "擦", "温水", "牙膏", "吹干", "布"]],
        "forbidden": [],
    },
    "长途坐车晕车怎么办？": {
        "required_groups": [["远方", "窗外", "前排", "通风", "晕车药", "姜", "座位"]],
        "forbidden": [],
    },
}


def score_pref_semantic(text: str, question: str) -> Dict:
    """Semantic PREF verdict under the predeclared rubric above.

    Returns ok=None when the question has no rubric (rather than guessing).
    """
    rubric = PREF_SEMANTIC_RUBRIC.get(question)
    if rubric is None:
        return {"ok": None, "reason": "no_rubric_for_question", "matched_groups": [], "forbidden_hits": []}
    txt = text or ""
    matched_groups = []
    for group in rubric["required_groups"]:
        matched_groups.append(any(k in txt for k in group))
    forbidden_hits = [k for k in rubric.get("forbidden", []) if k in txt]
    ok = all(matched_groups) and not forbidden_hits
    return {"ok": bool(ok), "matched_groups": matched_groups, "forbidden_hits": forbidden_hits}
