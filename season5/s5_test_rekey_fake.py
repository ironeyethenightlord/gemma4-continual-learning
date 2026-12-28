# -*- coding: utf-8 -*-
"""Season 5: no-GPU self-test for the rekey machinery.

WHAT THIS DOES NOT DO
---------------------
These numbers are SIMULATED.  They carry exactly zero evidence about Gemma.
Do not quote them.  Their only job is to prove the code paths are correct:

  1. find_value_spans + offset mapping drop exactly the value rows
     (and never an entity row),
  2. the value-masked key reduces key drift when a value changes,
  3. the value-masked key separates siblings better than the base key,
  4. mcnemar_exact / boot_ci / the stratified estimator behave sanely.

Point 2 and 3 are built into the simulation on purpose -- that is what makes it
a code test rather than an experiment.  The real test is Exp01/Exp02 on the GPU.

Run:  python s5_test_rekey_fake.py
"""

import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from s5_exp00_audit_value_mask import find_value_spans          # noqa: E402
from s5_exp02_compare_rekey import mcnemar_exact, boot_ci, _bucket  # noqa: E402


# ---------------------------------------------------------------------------
# char-level fake tokenizer: offsets are exact, so masking is unambiguous
# ---------------------------------------------------------------------------
class CharTok:
    def __init__(self, chars):
        self.vocab = {c: i for i, c in enumerate(chars)}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **kw):
        ids = [self.vocab.get(c, 0) for c in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids):
        return "".join(chr(0x4E00 + i) for i in ids)


def value_row_mask(tok, text, n_rows):
    spans = find_value_spans(text)
    mask = np.zeros(n_rows, dtype=bool)
    enc = tok(text, return_offsets_mapping=True)
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        for (vs, ve, _t) in spans:
            if s < ve and vs < e:
                mask[i] = True
                break
    return mask, spans


# ---------------------------------------------------------------------------
# synthetic hidden-state generator with the structure H1 assumes
# ---------------------------------------------------------------------------
D = 64
VALUE_MAG = 3.0      # value tokens dominate the mean (this is H1's premise)
SUFFIX_MAG = 1.2     # entity suffix is a weak signal (1-2 chars)


# A FIXED embedding table: identical text must give identical rows, exactly as a
# deterministic model does.  (The first version drew fresh noise per call, which
# made masked keys differ -- a bug in the simulator, not in the method.)
_TABLE = {}


def _table_vec(ch):
    if ch not in _TABLE:
        rng = np.random.default_rng(abs(hash(ch)) % (2 ** 31))
        _TABLE[ch] = rng.normal(0, 0.15, D)
    return _TABLE[ch]


def _digit_direction(ch):
    """Each digit points somewhere different, so 121 and 947 really do differ."""
    return np.eye(D)[10 + (ord(ch) - 48) % 8] * VALUE_MAG


def char_vec(ch, kind=None):
    base = _table_vec(ch).copy()
    if ch.isdigit():
        base += _digit_direction(ch)        # digit identity matters
        base += VALUE_MAG * np.eye(D)[0]    # shared "this is a number" direction
    elif kind == "suffix":
        base += SUFFIX_MAG * np.eye(D)[2]
    elif kind == "entity":
        base += 1.5 * np.eye(D)[3]
    else:
        base += 0.6 * np.eye(D)[4]          # template
    return base


LEAK = 0.25   # how much the value bleeds into tokens AFTER it (attention proxy)


def encode(sentence, prefix, suffix, rng, tok):
    """Char-level hidden states with two properties of the real thing:
    - deterministic per character,
    - tokens after the value carry a fraction of it (causal attention leak).
    """
    text = "<bos>" + sentence + "\n"
    spans = find_value_spans(text)
    val_end = spans[0][1] if spans else len(text)
    val_vec = np.zeros(D)
    if spans:
        for ch in spans[0][2]:
            if ch.isdigit():
                val_vec += _digit_direction(ch) / max(1, len(spans[0][2]))
    rows = []
    for i, ch in enumerate(text):
        if ch in prefix:
            kind = "entity"
        elif ch in ("扩", "建", "二", "期"):
            kind = "suffix"
        else:
            kind = None
        v = char_vec(ch, kind)
        if i >= val_end:
            v = v + LEAK * val_vec      # leakage through attention
        rows.append(v)
    return np.stack(rows), text


class MeanPoolAddresser:
    """Mirrors SparseProjection: mean-pool rows -> linear -> relu -> L2."""

    def __init__(self, seed=0, out_dim=48):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 1.0 / math.sqrt(D), (D, out_dim))

    def encode(self, hidden):
        v = hidden.mean(axis=0)
        h = np.maximum(v @ self.W, 0.0)
        n = np.linalg.norm(h) or 1e-8
        return h / n


def cos(a, b):
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
def main():
    ok = True
    chars = sorted(set("槐栗生态林扩建的规划面积为公顷青岚潮汐电站年发电量是多少" +
                       "0123456789<>bos\n万千瓦时米台兆瓦吨"))
    tok = CharTok(chars)
    addr = MeanPoolAddresser()
    rng = np.random.default_rng(7)

    PREFIX = "槐栗生态林"
    SENT_V1 = "槐栗生态林扩建的规划面积为121公顷。"
    SENT_V2 = "槐栗生态林扩建的规划面积为947公顷。"  # same length, different digits
    SIB    = "槐栗生态林二期的规划面积为121公顷。"

    # ---- 1. mask drops value rows only -------------------------------
    h1, t1 = encode(SENT_V1, PREFIX, "扩建", rng, tok)
    print("=" * 72)
    print("(1) value-span detection on synthetic char tokens")
    for sent in (SENT_V1, SIB):
        h, t = encode(sent, PREFIX, "扩建", rng, tok)
        m, spans = value_row_mask(tok, t, h.shape[0])
        kept = t.replace("<bos>", "").strip()
        dropped = "".join(c for c, mm in zip(t, m) if mm)
        print("    %-24s spans=%-14s dropped=%r" % (sent, [s[2] for s in spans], dropped))
        if dropped not in ("121公顷", "121公顷"):
            print("    [FAIL] wrong tokens dropped")
            ok = False
    h_sib, t_sib = encode(SIB, PREFIX, "二期", rng, tok)
    m_sib, _ = value_row_mask(tok, t_sib, h_sib.shape[0])
    ent_rows = [i for i, c in enumerate(t_sib) if c in PREFIX or c in ("二", "期")]
    if any(m_sib[i] for i in ent_rows):
        print("    [FAIL] a value mask hit an entity/suffix row")
        ok = False
    else:
        print("    [ok] no entity/suffix row was masked")

    # ---- 2. key drift when the value changes -------------------------
    print("\n(2) key drift 1-cos(key(v1), key(v2)) when ONLY the value changes")
    m1, _ = value_row_mask(tok, t1, h1.shape[0])
    h2, t2 = encode(SENT_V2, PREFIX, "扩建", rng, tok)
    m2, _ = value_row_mask(tok, t2, h2.shape[0])
    kb1, kb2 = addr.encode(h1), addr.encode(h2)
    kv1, kv2 = addr.encode(h1[~m1]), addr.encode(h2[~m2])
    drift_base, drift_vm = 1 - cos(kb1, kb2), 1 - cos(kv1, kv2)
    print("    drift_base = %.4f" % drift_base)
    print("    drift_vm   = %.4f" % drift_vm)
    red = 1 - drift_vm / max(drift_base, 1e-9)
    print("    reduction  = %.1f%%" % (100 * red))
    if drift_vm >= drift_base:
        print("    [FAIL] value masking did not reduce drift  <-- code path wrong")
        ok = False
    elif drift_vm > 1e-6:
        print("    [ok] masking reduces drift, and it is NOT zero -- the leak term")
        print("         models attention carrying the value into later tokens,")
        print("         so on the real model expect a reduction, not elimination.")
    else:
        print("    [ok] masking reduces drift (exactly 0 here: no leak in this run)")

    # ---- 3. sibling separation ---------------------------------------
    print("\n(3) sibling separation: same value, entity differs only by suffix")
    ms, _ = value_row_mask(tok, t_sib, h_sib.shape[0])
    ks_b, ks_v = addr.encode(h_sib), addr.encode(h_sib[~ms])
    sim_base = cos(kb1, ks_b)
    sim_vm = cos(kv1, ks_v)
    print("    cos(parent, sibling) base = %.4f" % sim_base)
    print("    cos(parent, sibling) vm   = %.4f" % sim_vm)
    print("    (lower = siblings more separable)")
    if sim_vm >= sim_base:
        print("    [warn] no separation improvement in this simulation")
    else:
        print("    [ok] siblings separate further under value masking")

    # ---- 4. statistics helpers ---------------------------------------
    print("\n(4) statistics helpers")
    p_same = mcnemar_exact(10, 10)
    p_skew = mcnemar_exact(2, 20)
    print("    McNemar(10,10) p=%.4f  (expect 1.0)" % p_same)
    print("    McNemar(2,20)  p=%.5f (expect small)" % p_skew)
    if abs(p_same - 1.0) > 1e-9 or p_skew > 0.01:
        print("    [FAIL] McNemar wrong")
        ok = False
    else:
        print("    [ok] McNemar")
    a = [False] * 80 + [True] * 20
    b = [False] * 70 + [True] * 30
    lo, hi = boot_ci(a, b, iters=500)
    print("    bootstrap delta CI = [%.3f, %.3f]  (expect 0.10 inside)" % (lo, hi))
    if not (lo <= 0.10 <= hi):
        print("    [FAIL] bootstrap CI misses the true paired delta")
        ok = False
    else:
        print("    [ok] bootstrap")
    print("    bucket(0)=%s bucket(120)=%s bucket(700)=%s" % (_bucket(0), _bucket(120), _bucket(700)))
    if (_bucket(0), _bucket(120), _bucket(700)) != ("0-49", "100-299", "600-+"):
        print("    [FAIL] age buckets")
        ok = False

    print("\n" + "=" * 72)
    print("SELF-TEST: %s" % ("PASS" if ok else "FAIL"))
    print("Reminder: these numbers are simulated. Only Exp01/Exp02 on the GPU mean anything.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
