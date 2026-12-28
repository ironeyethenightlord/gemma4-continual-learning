# -*- coding: utf-8 -*-
r"""
Season 3 Exp 03b: Isolated Single-Slot Multi-Hop (A/B fix for KV-concat bleed!)
- Reuses exact same seed=20261227, exact same 40 Hop1/Hop2 4-bit KV slots as s3_exp03.
- Single-knob change: NEVER concatenate multiple <bos>-prefixed KV slots!
  Instead, read EACH 4-bit KV slot in isolation (1 slot per forward pass),
  then feed the decoded intermediate evidence to the final answer/compare turn.
- Runtime: ~3-4 min | Peak VRAM: ~4.27 GiB | Zero training / zero backprop.
"""

import json
import os
import re
import time

from s3_exp03_alias_2hop import (
    _make_torch_helpers,
    build_benchmark,
    get_stop_ids,
    greedy_ask,
    literal_gate,
    load_e2b_ple_cpu,
    normalize_num_str,
    score_r,
)


def main():
    import torch

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model_dir = r"F:\gemma4_E2B_it_textonly"
    out_path = r"results\s3_exp03b_isolated_2hop.json"
    os.makedirs("results", exist_ok=True)

    bm = build_benchmark(20261227)
    tok, model = load_e2b_ple_cpu(model_dir)
    stops = get_stop_ids(tok)
    qf, dqf, exf, build_cache_fn, _ = _make_torch_helpers()

    slots = {}
    for c in bm["chains"]:
        for ent, attr, txt in (
            (c["site"], c["rel_attr"], c["hop1_text"]),
            (c["hub"], c["val_attr"], c["hop2_text"]),
        ):
            ids = tok(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
            with torch.no_grad():
                out = model.model(input_ids=ids, use_cache=True)
                stored, kvm = exf(out.past_key_values)
                slots[(ent, attr)] = {li: {"k": qf(kvm[li][0], 32), "v": qf(kvm[li][1], 32)} for li in stored}

    def _deq(q_layers):
        return {li: (dqf(p["k"]), dqf(p["v"])) for li, p in q_layers.items()}

    keys_all = list(slots.keys())
    hop2_keys = [k for k in keys_all if k[1] == "装机容量"]

    def resolve_2hop_isolated(c):
        # Step 1: Isolated Hop1 KV read -> decode bridge hub name
        k1 = literal_gate(f"{c['site']}的{c['rel_attr']}是哪个？", keys_all)
        kv1 = _deq(slots[k1]) if k1 else None
        bridge_txt = greedy_ask(model, tok, f"{c['site']}的{c['rel_attr']}是哪个？", kv1, build_cache_fn, stops, 32)
        del kv1
        # Step 2: Isolated Hop2 KV read (strictly keyed by decoded bridge_txt!)
        k2 = literal_gate(f"{bridge_txt}的{c['val_attr']}是多少？", hop2_keys)
        if k2 is None:
            return {"bridge_ok": False, "hop2_hit": False, "bridge_txt": bridge_txt, "val_txt": "", "hub_key": None}
        kv2 = _deq(slots[k2])
        val_txt = greedy_ask(model, tok, f"{k2[0]}的{c['val_attr']}是多少？", kv2, build_cache_fn, stops, 32)
        del kv2
        return {
            "bridge_ok": c["hub"] in bridge_txt,
            "hop2_hit": True,
            "bridge_txt": bridge_txt,
            "val_txt": val_txt,
            "hub_key": k2[0],
        }

    # --- 2-Hop Isolated QA (20 chains) ---
    auto_rows = []
    cache_resolved = {}
    for c in bm["chains"]:
        r = resolve_2hop_isolated(c)
        cache_resolved[c["id"]] = r
        ok = r["bridge_ok"] and r["hop2_hit"] and score_r(r["val_txt"], c["val"], c["unit"])
        auto_rows.append({"id": c["id"], "ok": ok, **r})

    # --- 2-Hop Isolated Compare (10 pairs: compose single-slot reads -> compare turn!) ---
    cmp_rows = []
    for cp in bm["cmp_pairs"]:
        a, b = cp["a"], cp["b"]
        ra, rb = cache_resolved[a["id"]], cache_resolved[b["id"]]
        prompt = (
            f"已知：\n"
            f"- {a['site']}的主供电站：{ra['hub_key']}，其装机容量：{ra['val_txt']}\n"
            f"- {b['site']}的主供电站：{rb['hub_key']}，其装机容量：{rb['val_txt']}\n"
            f"请比较两者的装机容量，最后一行只写“结论：{a['site']}”或“结论：{b['site']}”。"
        )
        txt = greedy_ask(model, tok, prompt, None, build_cache_fn, stops, 96)
        m_all = re.findall(r"结论\s*[：:]\s*([^\s。，,！!]+)", txt)
        pred = m_all[-1] if m_all else ""
        ok = cp["gold_site"] in pred
        cmp_rows.append({"id": cp["id"], "gold": cp["gold_site"], "pred": pred, "ok": ok, "txt": txt[:180]})

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    minutes = round((time.time() - t0) / 60.0, 2)
    summary = {
        "HOP_BRIDGE_OK": f"{sum(r['bridge_ok'] for r in auto_rows)}/20",
        "HOP_ISOLATED_2HOP": f"{sum(r['ok'] for r in auto_rows)}/20",
        "HOP_ISOLATED_COMPARE": f"{sum(r['ok'] for r in cmp_rows)}/10",
    }
    res = {
        "model": model_dir, "seed": 20261227, "minutes": minutes, "peak_vram_gib": peak_vram,
        "summary": summary, "auto_rows": auto_rows, "cmp_rows": cmp_rows,
    }
    with open(out_path, "w", encoding="utf-8") as fw:
        json.dump(res, fw, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[DONE] Saved {out_path} | {minutes} min | peak_VRAM={peak_vram} GiB")


if __name__ == "__main__":
    main()
