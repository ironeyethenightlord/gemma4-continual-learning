# -*- coding: utf-8 -*-
"""Season 5 Exp03: zero-GPU audit of the rekey artifact.

Why this exists
---------------
Exp02 returned a clean null: overall R@1 delta = +0.0pp (174 fixed / 174 broke).
The first thing to rule out on a null result is "the treatment did nothing".

This script re-derives every claim straight from the .npz, with no model, no GPU,
and no dependency on Exp01/Exp02 code paths:

  1. Did the treatment actually move the keys?      cos(key_base, key_vm)
  2. How much did each slot change, split by updated/not?
  3. Do the drift statistics reproduce from arrays alone?
  4. Sanity: no zero/NaN keys, dims match, keys are unit-norm.

If (1) says the keys barely moved, the null result is vacuous and Exp02 means
nothing.  If the keys moved a lot and retrieval still did not change, the null
is informative -- which is the interesting case.

Run:  python s5_exp03_verify_treatment.py --rekey results_s5/rekey_1060.npz
"""

import argparse
import json
import os
import sys

import numpy as np


def cos_rows(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return np.sum(A * B, axis=1)


def _pct(x, q):
    return float(np.percentile(x, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rekey", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    z = np.load(args.rekey, allow_pickle=False)
    keys = {k: z[k].astype(np.float64) for k in z.files if k.startswith("key_")}
    base = keys.get("key_stored", keys.get("key_base"))
    vm = keys["key_vm"]
    rm = keys.get("key_rm")
    upd = z["is_updated"].astype(bool)
    n, dim = base.shape
    ok = True

    print("=" * 74)
    print("artifact: %s" % args.rekey)
    print("slots=%d  key_dim=%d  updated_slots=%d" % (n, dim, int(upd.sum())))

    # ---- 0. integrity -------------------------------------------------
    for name, K in (("base", base), ("vm", vm), ("rm", rm)):
        if K is None:
            continue
        bad = int(np.sum(~np.isfinite(K).all(axis=1)))
        zero = int(np.sum(np.linalg.norm(K, axis=1) < 1e-6))
        nrm = np.linalg.norm(K, axis=1)
        print("  %-4s  non-finite=%d  zero_norm=%d  ||k|| mean=%.4f min=%.4f"
              % (name, bad, zero, nrm.mean(), nrm.min()))
        if bad or zero:
            ok = False
            print("        [FAIL] degenerate keys -> results are not trustworthy")

    # ---- 1. did the treatment move anything? --------------------------
    print("\n[1] cos(key_base, key_vm) -- how much did the treatment change?")
    c_vm = cos_rows(base, vm)
    print("    all slots   : median=%.5f  p10=%.5f  p90=%.5f  min=%.5f"
          % (np.median(c_vm), _pct(c_vm, 10), _pct(c_vm, 90), c_vm.min()))
    if upd.any():
        print("    updated     : median=%.5f  (n=%d)" % (np.median(c_vm[upd]), int(upd.sum())))
        print("    not updated : median=%.5f  (n=%d)" % (np.median(c_vm[~upd]), int((~upd).sum())))
    if rm is not None:
        c_rm = cos_rows(base, rm)
        print("    base vs rm  : median=%.5f  (same token count dropped, random)"
              % np.median(c_rm))

    moved = 1.0 - float(np.median(c_vm))
    print("\n    median key movement = %.4f  (1 - cos)" % moved)
    if moved < 1e-4:
        print("    [FAIL] the treatment barely changed the keys -> the null result is VACUOUS")
        ok = False
    else:
        print("    [ok] the keys really moved; the null retrieval result is INFORMATIVE")

    # ---- 2. drift reproduction ---------------------------------------
    print("\n[2] drift on updated slots, recomputed from arrays")
    note = ("    NOTE: the authoritative drift numbers come from Exp01, which\n"
            "    re-encodes both sentences (v1 and v2) and can therefore compare\n"
            "    key(v1) vs key(v2).  Those v1 keys are NOT stored in this .npz,\n"
            "    so this script can only verify the internal consistency of the\n"
            "    arrays it does have, not re-derive the drift itself.")
    print(note)
    if "drift_base" in z and "drift_vm" in z:
        db, dv = z["drift_base"].astype(float), z["drift_vm"].astype(float)
        print("    stored drift_base: n=%d median=%.4f mean=%.4f" % (len(db), np.median(db), db.mean()))
        print("    stored drift_vm  : n=%d median=%.4f mean=%.4f" % (len(dv), np.median(dv), dv.mean()))
        rel = 1.0 - (np.median(dv) / max(np.median(db), 1e-9))
        print("    median-based reduction = %.1f%%" % (100 * rel))
        if (dv > db).any():
            print("    [warn] %d/%d updated slots have drift_vm > drift_base"
                  % (int((dv > db).sum()), len(dv)))
        else:
            print("    [ok] drift_vm < drift_base on every updated slot (not just in the median)")

    # ---- 3. keep ratio ------------------------------------------------
    if "keep_ratio" in z:
        kr = z["keep_ratio"].astype(float)
        print("\n[3] keep_ratio: mean=%.4f  min=%.4f  slots below 0.5=%d"
              % (kr.mean(), kr.min(), int((kr < 0.5).sum())))
        if (kr < 0.5).any():
            print("    [warn] those slots fell back to the base key (see report fallbacks)")

    # ---- 4. cos to the stored key ------------------------------------
    if "key_base" in keys and "key_stored" in keys:
        c_cons = cos_rows(keys["key_stored"], keys["key_base"])
        print("\n[4] cos(key_stored, recomputed unmasked): median=%.7f min=%.7f"
              % (np.median(c_cons), c_cons.min()))
        print("    (this is the sentence-recovery + text-construction check)")

    print("\n" + "=" * 74)
    print("AUDIT: %s" % ("PASS" if ok else "FAIL"))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "n_slots": int(n), "key_dim": int(dim), "n_updated": int(upd.sum()),
                "cos_base_vm_median": float(np.median(c_vm)),
                "cos_base_vm_p10": _pct(c_vm, 10), "cos_base_vm_p90": _pct(c_vm, 90),
                "median_key_movement": moved,
                "audit_ok": bool(ok),
            }, f, ensure_ascii=False, indent=2)
        print("[saved] %s" % args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
