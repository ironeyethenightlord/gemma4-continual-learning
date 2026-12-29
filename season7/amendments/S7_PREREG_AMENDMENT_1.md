# S7 预注册修订 1（2026-12-29，Stage 0–3 结果产生之前）

修订依据：P0 schema 审计、queries 画像、Stage 3 候选集构建、anaphora 生成。
此时已看过的数据仅限 corpus 结构与计数；任何 Stage 的模型结果均未产生。
以下各条自本修订提交后生效；与原 §2/§6 冲突处以本修订为准。

## A1 · P0 结果钉死

- `triple_source=fields`，读法 `entity / attr / value`（+ `unit`），
  文件 `season4/data/s4_facts_aug.jsonl`，2290 行，coverage 100%（≥95% 硬门过）。
- 槽的 canonical value = `"{value}{unit}"`（如 `940米`），unit 不得丢弃，
  否则答案校验口径错误。

## A2 · Stage 3 不可答分母（取代原 251）

原 251（171+60+20）是流式协议时刻子集，不是静态文件筛选结果，退役。
S7 Stage 3 主分母改为静态口径，合计 544：

| 子集 | n | 规则 |
|---|---|---|
| sibling_static | 430 | split∈{train,val,test} 的 sibling_negative；评测时按 split 建注册表并**排除该类查询的 forbidden 事实**（leave-sibling-out） |
| unknown_all | 94 |全部 unknown_negative（train30/val10/test10/stream44） |
| deleted_exact | 20 | stream delete 事件目标槽位的 exact 查询 |

- 可答分母（错误拒答）保持 **320**（test positives），不变。
- stream@600 sibling（167，specific-confusable 口径）只作次要诊断，不进主判定。

## A3 · Anaphora 考题锁定

- 生成脚本 `s7_exp03_make_anaphora.py`；规则：test 可答集每个 distinct gold
  实体 1 条，context 问另一属性（不泄漏 gold 值），query 为“它的{attr}是多少？”。
- 生成 60 条；合并后 Stage 1 可答考题 380 条：exact 120 / paraphrase 120 /
  partial_name 80 / anaphora 60（15.8%），非 literal 68.4% —— P1 过线。
- L3 验证器输入必须包含 `context_text`；只给 query 文本的输入视为规格错误。
- anaphora 60 条只进 Stage 1 解析考，不进 Stage 3 错误拒答分母（保持 320）。

## A4 · Stage 0 分母钉死（exp04 实测）

| 门 | n | 门槛换算 |
|---|---|---|
| G1 更新泄漏 | 40 | 旧值被答出 == 0 |
| G2 已删误答 | 20 | 被答出 == 0 |
| G3 未知误答 | 94 | ≤1% ⇒ 实际允许 0 条误答 |
| G4 两跳 | 20 chains | ≥90% ⇒ 至少 18/20 |
| G5 单/双槽 | 320 | 单槽正确率 ≥ 双槽 − 1pp |

## A5 · 验证器训练与盲测纪律

- L3 负样本（N1–N4）由 **train facts** 生成配对，不拟合 sibling_negative 查询行；
  后者只作评测集（含 Stage 3 的 430 条），避免训练/评测同源。
- 阈值校准使用与 train/test 实体不相交的 calibration 集，阈值在 test 评测前冻结。
- Stage 1 训练开跑前须补 Amendment 2 钉死：verifier 模型规格、训练超参、
  calibration 切分方式。在此之前 Stage 1 不得开跑；Stage 0 不受影响。

## A6 · Stage 2 延期钉死

字节口径（持久化字节如何计量、与文本基线如何同口径）与质量指标
（端到端问答准确率、样本量、随机种子数）必须在 Amendment 2 中钉死，
且须在任何 1k/10k 生成之前。未钉死前 Stage 2 不得开跑。
