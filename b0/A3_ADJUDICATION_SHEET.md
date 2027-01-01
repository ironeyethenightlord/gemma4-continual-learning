# ② 判决对照表（A3 逐门 · 供两方独立判后对表）

> 依据 `AMENDMENT_A3.md`（MD5 `50f2b3a153ae488ca0f91e7d70cc081f`，已冻结）。
> **本表只是判据与阈值速查，不含任何结果。** 数字回来后两边各自填、各自判，再对表。

---

## 0. 开跑前必须全绿（任一红 → 停跑，不产数）

| # | 校验 | 期望值（实验室口径） |
|---|---|---|
| 1 | `dialogue_decision.py` | `a4956984f11e3ee1591373cb70f0ee34`（LF，源码） |
| 2 | `run_a27_v1.py` | `9397b64fdb22f026d632d1c1c823cbdf`（LF） |
| 3 | `AMENDMENT_A2.7.md` | `e1eeb529722aed01b5943f68a448f83a`（LF） |
| 4 | `AMENDMENT_A2.7_ERRATUM1.md` | `d86f11254aa0d94b89eae5f31217da57`（LF） |
| 5 | `s7_exp06_stage1_parser.py` | `445dc13d6acebdc70c989d990a840417`（LF，= 仓库常量） |
| 6 | `s9_exp00_repro.py` | `3e3a4779cebd4801e945f0c8dd313b34` |
| 7 | `results_s9/s9_g0_raw_results.json` | **`e49f9aeb46e8d74ab3b3f5f5d9eeec1b`**（CRLF） |
| 8 | `results_s7/stage1_results.json`（canonical） | **`e49f9aeb46e8d74ab3b3f5f5d9eeec1b`**（CRLF） |
| 9 | `results_s9/s9_stage_results.json` | **`b75d20a9a6c18fde10a04d159f879e2a`**（CRLF） |
| 10 | `results_s9/s9_cells.jsonl` | `4b2b095fb5225c078004ea5edd30d73c`（CRLF） |
| 11 | `results_s9/s9_tier_facts.jsonl` | `aa11e137bc0b90322801657f9305ef57`（CRLF） |
| 12 | `results_s9/s9_build_summary.json` | `81ff42f73c9058887537be30a6d0ad80`（CRLF） |
| 13 | `season4/data/s4_facts_aug.jsonl` | `03807e7a7f19f7c022c0595fd41fcf5a`（**LF 规范值**） |
| 14 | `season4/data/s4_queries_aug.jsonl` | `63ab6fc0f23f4b8995e2b1d175482ccc`（**LF 规范值**） |

**四停跑条件**：① 任一 MD5 不符；② G0 不逐字节一致；③ `‖ΔW‖/‖W‖ > 2%`；④ G2 任一格 `FOUND` 误接受。
**detail 的 MD5 不参与闸**（A3.2(d)：只作二次核对，报告差异，不停跑）。

---

## 1. 逐门判据

### G0 复现门
`results_s9/s9_g0_raw_results.json`（exp00 产出）与 **S7 canonical `stage1_results.json` 逐字节一致**，
且 CRLF MD5 == `e49f9aeb46e8d74ab3b3f5f5d9eeec1b`。→ **必须过**，否则停跑。

### G1 主门（5 格，未见模板）

| 格 | 基线 | 门槛（≥基线+20pp） | 需答对（/200） | 我方判 |
|---|---|---|---|---|
| T0/Q1 | 143 (71.5%) | ≥ 91.5% | ≥ 183 | |
| T1/Q1 | 141 (70.5%) | ≥ 90.5% | ≥ 181 | |
| T2/Q1 | 153 (76.5%) | ≥ 96.5% | ≥ 193 | |
| T3/Q1 | 40 (20.0%) | ≥ 40.0% | ≥ 80 | |
| T3/Q0 | 43 (21.5%) | ≥ 41.5% | ≥ 83 | |

### G1 副门（其余 7 格，已见模板不可退化）
各格 `G1 ≥ 基线 − 2pp`。基线：T0/Q0 200、T0/Q2 189、T1/Q0 200、T1/Q2 166、T2/Q0 200、T2/Q2 151、T3/Q2 159。

### G2 拒答门
每格 `sibling 50/50 ∧ unknown 25/25 ∧ deleted 25/25`（**0 误接受**），12 格全过。

### G3 字节门
- A 侧：`a_per_fact = CodedRegistry(tier_rows).a_bytes()/len(tier_rows) ≤ 14.12`（S8 冻结实现）
- A2 侧：`mean_B ≤ 4.00` = **不变量 I-1（仅断言，不判）**；判别用 **G-A2′ `total_meta_bytes ≤ 64 KiB @10^4 槽`**
- `format_overflow` 非空 → G3 FAIL with reason（不崩）

### G4 判据格
`Δ = mean_{5 格}[G1_B(c) − G1_C(c)]`（等权，pp），逐格 Δ 与配对 CI 也必报。

| Δ | 标签 |
|---|---|
| `|Δ| ≤ 2pp` | `CONSOLIDATED` |
| `2pp < Δ < 10pp` | **`INCONCLUSIVE_MIDBAND`**（单独报，不下方向性结论） |
| `Δ ≥ 10pp` | `STACK_ONLY_L2_FINAL` |
| G2 任一格误接受 | `LEARNING_ABSTENTION_MUTEX`（**优先级最高**） |

### TTFT
`≤ +20 ms`（沿用 S8）。

### 遗忘矩阵
600 条子样（`work/b0/forgetting_subsample.json`，digest `c46c6196b7c1e038ec4f17468ba47b40`），
**第 10 次提升后 − 提升前**（配对差，U2 bootstrap：α=0.05 双侧、B=10000、种子 `20261231`、按 item_id 配对）**≥ 95.0%**。

### ΔW
`‖ΔW‖/‖W‖ ≤ 2%`（超则停跑）。

---

## 2. 判定优先级（写死，防打架）

1. 任一 MD5 不符 / G0 不一致 → **停跑**（无结论，不填标签）
2. `G2` 任一格误接受 → `LEARNING_ABSTENTION_MUTEX`（最高优先级结局）
3. 三门（G1 主门 ∧ G2 ∧ G3）未全过 → **不得给 `CONSOLIDATED`/`STACK_ONLY`**，按未过门报告
4. 三门全过 → 按 `Δ` 落四档

**对表要求**：两边都须分别写 `G0 / G1(5+7) / G2 / G3 / G4(Δ+CI) / TTFT / 遗忘 / ΔW` 八项，
逐项一致才算对上；不一致就逐项对原始记录，**不得先看对方标签再改自己判**。

---

## 3. 我方会记录的证据字段（对表用）

| 项 | 我方会看 |
|---|---|
| runlog 的 MD5 闸 | 14 项逐条 pass/fail |
| G0 | `s9_g0_raw_results.json` 的 CRLF MD5 + 逐字节 diff 计数 |
| G1 | 每格 `correct/n`、5 格主门是否达标、7 格副门是否退化 |
| G2 | 每格三子集 `k/n` |
| G3 | `a_bytes`/`a_per_fact`/`components`/`format_overflow`；A2 侧 `mean_B`、`total_meta_bytes` |
| G4 | 5 格 `G1_B`/`G1_C`、逐格 Δ、Δ、配对 CI |
| TTFT | p50/p95 delta_ms |
| 遗忘 | 600 条前后正确率、配对差、CI |
| ΔW | `‖ΔW‖/‖W‖` 实测 |

---

## 4. 边界（本表自身）

1. 本表只复述 A3 的判据，**不含结果**；A3 之外不得加判据。
2. `G-A2′` 的 64 KiB @10^4 槽是 A2.7.1 定的；`mean_B ≤ 4.00` 只作不变量，**不作判据**。
3. S9 基线的"正确率"是 **answerable 联合正确率**（`state==FOUND ∧ pred_slot_id==gold_slot_id`）。
4. 所有 β 数字引用须带 ERRATUM2 E2.1 的**双向偏置声明**。
