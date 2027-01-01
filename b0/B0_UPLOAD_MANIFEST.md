# B0_UPLOAD_MANIFEST —— b0/（专项 ② GPU 完整 B0）上传清单

仓库根 `README.md` 替换为含专项 ② 章节的版本（草稿见上传包根目录）。布局如下。

**两轮制，务必分清**：`results_b0/` 是 Amendment B0-C 修正轮的最终证据（Δ=11.7pp）；
`results_b0_defective/` 是首轮冻结运行的隔离产物——其训练结束 token `<end_of_turn>` 在 Gemma 4
词表中回落为 `<unk>`、停机通道结构性错位，Δ=51.6pp **不得引用为证据**，收录仅作事故档案
（见 `B0_ADJUDICATION_SIDE_A.md` §11 erratum 与 `AMENDMENT_B0_C_ADOPTED.md`）。

```
b0/
├── B0_IMPLEMENTATION_DESIGN.md   # 设计备忘 FINAL（D1–D7）  MD5 575c938d…
├── FREEZE_LOG_B0.md              # 冻结记录 + B0-C 修订条目  MD5 abcec5db…
├── AMENDMENT_B0_C_ADOPTED.md     # B0-C 修正案（已采纳，单变量 + §2.4 防呆） MD5 1875bc32…
├── B0_ADJUDICATION_SIDE_A.md     # 缺陷轮次 Side A 判定 + §11 erratum  MD5 7a9ba34b…
├── B0_ADJUDICATION_SIDE_A_B0C.md # B0-C 轮 Side A 判定（八项终判）  MD5 329a57dc…
├── B0_B0C_RECONCILIATION.md      # 双边对表收档记录  MD5 2dacc19f…
├── b0_exp01_build_data.py        # 数据构建（7002 条；14 项 MD5 严格闸） MD5 8a26495c…
├── b0_exp02_train_lora.py        # LoRA 提取器训练（B0-C 版） MD5 cc9bcd6f…
├── b0_exp03_arms.py              # 三臂评测 + TTFT + G3/G4/生成记录（B0-C 版） MD5 c6574bdc…
├── b0_exp04_forgetting.py        # 遗忘 P-F1（B0-C 版） MD5 6a7599e9…
├── test_b0c_stub.py              # B0-C 沙箱符号测试（FakeTokenizer，12/12） MD5 e197152f…
├── results_b0/                   # ★ B0-C 轮最终证据
│   ├── b0_build_report.json      # exp01 构建报告 + 14 项闸表（sandbox LF 版）
│   ├── b0_train_items.jsonl      # 7002 行训练集
│   ├── b0_forgetting600.json     # 遗忘评测集（digest c46c6196…）
│   ├── b0_arms.json              # 逐格 G1/G2 汇总
│   ├── b0_bytes.json             # G3 编码字节逐项（与缺陷轮次逐字相同，编码层与轮次无关，故只在一处收录）
│   ├── b0_decision.json          # Δ=11.7pp [9.6,13.8]、逐格 CI、McNemar、候选标签、gen_mode
│   ├── b0_ttft.json              # TTFT p50/p95 + 诊断正确数
│   ├── b0_runlog.json            # 脚本 MD5 链、turn_token_checks、guard、gen_stats、A 锚点
│   ├── b0_detail.jsonl           # 10800 行逐条（含 gen_len/stop_id/raw_gen 只读记录）
│   ├── b0_forgetting.json        # 逐片保持率 96.20% + 逐项向量 + 配对差 CI
│   ├── lora_adapter_config.json  # 训练配置（ΔW 0.85%、ep1/ep2 中间 adapter 记录在内）
│   └── b0_deltaw.json            # ΔW 逐模块明细
├── results_b0_defective/         # ⚠ 缺陷轮次隔离档案（51.6pp 不得引用，见上）
│   ├── b0_arms.json / b0_decision.json / b0_ttft.json / b0_runlog.json
│   ├── b0_detail.jsonl           # 10800 行（无 gen 记录字段，系当次冻结脚本产物）
│   ├── lora_adapter_config.json  # ΔW 1.31%（缺陷轮次）
│   └── b0_deltaw.json
└── logs/
    ├── tok_check_b0.txt          # tokenizer 探针实测（锁定 <end_of_turn>=unk 根因）
    ├── b0c_exp02_probe.txt / b0c_exp02_smoke.txt / b0c_exp03_smoke.txt /
    │   b0c_exp03_fulladapter_smoke.txt / b0c_exp04_smoke.txt     # B0-C 冒烟 log
    ├── b0c_exp02_full_log.txt    # B0-C exp02 全量（294.6min）
    ├── b0c_exp03_full_log.txt    # B0-C exp03 全量（321.1min，guard batched）
    ├── b0c_exp04_full_log.txt    # B0-C exp04 全量（138.9min，10 片）
    └── b0_exp02_full_log.txt / b0_exp03_full_log.txt / b0_exp04_full_log.txt
                                  # 缺陷轮次 log；exp04 一份为 slice 1/10 停跑记录（40 行）
```

## 上游件（本包内收录副本，保证离线可复现）

| 文件 | MD5 | 说明 |
|---|---|---|
| `AMENDMENT_A3.md` | `50f2b3a1…` | A3 FINAL v3：Δ 定义、标签优先级、四停跑条件（上游冻结） |
| `A3_ADJUDICATION_SHEET.md` | `edd73941…` | 判决对照表：§2.3 程序规则（唯一超 A3 字面条款） |
| `AMENDMENT_A2.7.md` / `AMENDMENT_A2.7_ERRATUM1.md` / `AMENDMENT_A2.7_ERRATUM2.md` | `e1eeb529…` / `d86f1125…` / `a40746ff…` | exp01 严格闸校验对象 |
| `dialogue_decision.py` | `a4956984…` | 上游冻结判定器（② 只引用其口径，不在本包改动） |
| `s3_exp03_alias_2hop.py` | `5a755288…` | 实验室助手：`load_e2b_ple_cpu`（PLE-on-CPU 加载）/ `greedy_ask` / `get_stop_ids`，exp02/03/04 共同 import |

仓库既有件（不重复上传，复现时指向）：`season4/data/s4_facts_aug.jsonl`（事实源）、
`season9/results_s9/s9_cells.jsonl` + `s9_tier_facts.jsonl`（考题与四档注册表）、
`season7/s7_exp06_stage1_parser.py`（冻结解析器 `extract`/`resolve`，exp03/04 import）、
`season9/s9_exp02_probe.py` 的 `train_frozen_model` 过程（exp03 内嵌同过程副本）。

## 复现链（实验室根目录、基座 `F:\gemma4_E2B_it_textonly`，脚本输出到 `results_b0/`）

```powershell
python b0_exp01_build_data.py --strict-lab
python b0_exp02_train_lora.py --probe
python b0_exp02_train_lora.py --limit-items 64 --out-prefix results_b0/lora_smoke
python b0_exp02_train_lora.py
python b0_exp03_arms.py --smoke-limit-per-cell 5 --skip-diagnostic --out-suffix _smoke
python b0_exp03_arms.py
python b0_exp04_forgetting.py --smoke --max-slices 1 --train-cap-per-slice 16 --eval-limit 60 --out-suffix _smoke
python b0_exp04_forgetting.py
```

## 备注

- **行尾与 MD5**：实验室（Windows）产物为 CRLF，与本包 LF 版 MD5 不同，内容规范化（CRLF→LF）后一致（已验证例：`b0_train_items.jsonl` 实验室版 MD5 `db9b3f89…` ↔ 本包 sandbox 版 `60784ca0…`；正式判据是 exp01 的 14 项严格闸与 `b0_forgetting600.json` 内 digest `c46c6196…`，两者均已在实验室 strict 模式通过）。入库用 LF 版即可。
- **detail 命名**：经 Arena 回传的文件可能显示为 `.json`（内容为 JSONL，10800 行）；仓库内统一用脚本产出的 `.jsonl` 名。
- **不入库件**：LoRA adapter 权重（`*.pt`，含 ep1/ep2 快照）——由训练脚本确定性重生成，配置与 ΔW 已记录在案（`lora_adapter_config.json`）；模型基座权重同理不在仓库。缺陷轮次脚本版本（exp02 `68060cc9…` / exp03 `a12e12ad…` / exp04 `1c134234…`）保存在实验室 `scripts_defective_eot/` 归档，MD5 见 `FREEZE_LOG_B0.md`，本包只收 B0-C 版。
- **冒烟数据不入库作证据**：`b0_detail_smoke*` / `b0_runlog_smoke*` 未收录（其 MD5 链与 runlog 字段已在判定文件 §0/冒烟条目中记录），冒烟 log 收录于 `logs/`。
- **判定口径**：B0-C 轮标签 `NO_LABEL_THREE_GATES_NOT_ALL_PASS`（Δ=11.7pp 全报）；缺陷轮次 51.6pp 作废、不得引用（见 `results_b0_defective/` 说明与 erratum §11）。
- 本清单自身 MD5 以上传时实测为准（收录后即为冻结记录的一部分）。
