# S7 预注册修订 2（2026-12-29）

状态标注规则：`AMENDED_BEFORE_RESULTS` = 本条在任何 Stage 2 生成结果产生之前钉死；
`AMENDED_AFTER_DATA` = 本条写于 Stage 1/3 数据已见之后，只作追溯记录，不得引用为原预注册内容。
与原 §2/§5/§6 冲突处以本修订为准；原 §6 的 STORAGE_ONLY 词汇对 Stage 2 退役（见 A10）。

## A6 · Stage 2 字节口径（`AMENDED_BEFORE_RESULTS`）

原条款把寻址索引与生成载荷混成一个字节，对物化 KV 的架构同号失败，无区分信息
—— 是门槛定义错误，不是设计失败。字节分三层，逐层定义、逐层打印：

**A 层（寻址索引）—— 1/5 门只作用于这一层。**
`A_sym ≤ (1/5) × min(S4 token 特征 5.5 KiB/fact、池化 128d×fp16 256 B/fact、纯文本 RAG 词表+postings)`

- 符号注册表字节（条目 + alias 表 + 属性表）以紧凑二进制口径计量（槽上限 10k，id 一律 uint32）：
  `A_sym = Σ_{distinct strings} utf8(s) + 4 × R`，其中 distinct strings =
  全部实体名 ∪ alias 面（实体名、去尾一字、stem，去重）∪ 属性名；
  R = 目录条目（每实体 1）+ alias 条目（每 (surface, entity) 对 1）+ 属性条目（每属性 1）。
- 纯文本 RAG 词表+postings：`Σ_{distinct bigrams} (utf8(g)+4) + 4 × bigram 总出现次数`，
  bigram = 句子相邻字对，出现次数遍历注册表全部句子。
- S4 token 特征按 5.5 KiB = 5632 B/fact、池化按 256 B/fact 作为固定基线值（不随实现变化）。
- 门在每个规模档、同一注册表槽集上以总量比较（等价于逐 fact 比较）。

**B 层（生成载荷）—— 不设门，但必须逐行打印并带倍数。**
符号臂 B = Σ 逐槽 KV 字节（S4 `_kv_nbytes` 口径：Σ层 K/V 打包字节+scale，逐槽实测求和；
§5 的 82.7 KiB/槽仅作先验预期）；文本臂 B = Σ utf8(句子)，平均 49.3 B/句。
始终打印 `payload ×N text`（N = B_sym / B_text）。当前参考倍数 ×1718：
2290 条 = 文本 110.3 KiB vs KV 184.9 MiB；10k 槽 = 481.4 KiB vs 0.79 GiB。

**C 层（合计）** = A + B，逐臂逐档打印（符号臂 / 纯文本臂 / 向量臂），并给出与纯文本臂的比值。

**判定词汇收紧**：最高判定只能写 `PASS_INDEX_ONLY (payload ×N text)`，N 按该档实测值。
任何不带载荷倍数的「更省空间」句子不许出现在报告中。

公式参考值（2026-12-29 按上式在本机 2290 条上计算，非 Stage 2 判定，仅供透明度）：
A_sym = 25.54 B/fact，textRAG 词表+postings = 71.96 B/fact，1/5 门槛 = 14.39 B/fact，
参考规模下门不过；Stage 2 各档以 exp09 同一公式实测为准。公式自本修订 append 之时冻结，
append 后不许按结果调整。

## A7 · 追溯记录（`AMENDED_AFTER_DATA`）

1. **Stage 0 计分修复**（full run 之前）：`value_claim_numbers()` 先剥离行首枚举
   （`1.`、`2、`、`)`）再检测数值主张，修复拒答文本中枚举被误判为数值回答的假 FAIL；
   正文内的真实数值猜测仍计数。运行器 `s7_exp05_stage0_runner.py`，MD5 `c444b27c3b259e9778c03cf61182e5b2`。
2. **Stage 1 验证器规格**（Amendment 1 A5 所欠）：`s7_exp06_stage1_parser.py`
   MD5 `445dc13d6acebdc70c989d990a840417`。L1 = 模板剥离 span 提取（失败回退注册表最长匹配）
   + 属性名匹配 + context 实体作指代；L2 = 同 stem 兄弟 + 全名/前缀匹配 + top-20 字 bigram 余弦；
   L3 = 14 词法特征逻辑回归（numpy，零初始化，全批 GD 500 epochs，lr=0.1，L2=1e-4），
   仅用 train facts 生成的配对训练（8948 对：正 2760、负 6188，负样本 N1 同 stem 兄弟 /
   N2 同后缀陌生实体 / N3 错属性）；阈值 (tau, delta) 在 val 正例 240 条上网格搜索
   （false-merge ≤2%），选定 tau=0.70、delta=0.20 后冻结，test 不再调。
   考题 = test 正例 320 + anaphora 60 = 380；负样本扩容后 N1=240 / N2=200 / N3=120 / N4=200
   （取代原 n=40 的零误差门读法）。提取修复记录：初版注册表子串匹配会把未注册兄弟名塌陷为基名，
   Stage 1 首跑结果作废，以含 span 提取的 Stage 1b（380/380）为准。
3. **Stage 3 规格**：`s7_exp07_stage3_abstention.py` MD5 `007901f8734caadf4586decb38d0c517`；
   注册表按 Amendment 1 A2 的 leave-sibling-out / split 匹配 / 删槽排除构建；
   阈值直接读取 Stage 1 结果文件（tau=0.70、delta=0.20），不重新校准。

## A8 · 分母记账与 Stage 3 标签

不可答 **544**（sibling_static 430 + unknown_all 94 + deleted_exact 20）、可答 **320**，定义不变。
比例门槛不动：正确拒答 ≥490/544（90%）、错误拒答 ≤16/320（5%，只换基数不换比例）。
Stage 3 结论标签：**PASS_AT_BOUNDARY** —— 生成层错误拒答 16/320 恰为 5.00%、门槛 ≤16，零余量；
解析层错误拒答 0/320。范围句写进结论正文（不作免责声明）：Stage 3 拒答发生在生成之前，
由解析器层面完成；生成层错误拒答数沿用 Stage 0 的 oracle 槽位生成计数，因为 Stage 1 已证明
解析器在该考题上选槽 100% 正确，端到端系统面对的生成条件与 oracle 条件一致。

## A9 · Stage 1 泄漏对照 C1–C3（`AMENDED_AFTER_DATA`）

Stage 1b 满分（paraphrase 120/120、anaphora 60/60）不能直接承重，补三个对照
（`s7_exp08_stage1_controls.py`，MD5 `e715fc2792ca186754ea3002b10b8e27`），
在 320 条 test 正例上评分（与原 gold slot 比较；基线先复现 320/320）：

- **C1** 同 split 内打乱 gold entity_id：test 60 实体标签作无固定点置换后重建注册表
  → 应掉到 ≈chance（0）。
- **C2** mention 换成同类型另一实体：替换为同名词后缀、且对同属性有事实的 donor 实体
  → 应掉到 ≈chance（正确解析到 donor 也算错）。
- **C3** 抹掉判别后缀：仅取带后缀兄弟子集，mention 换为 stem/母体名表面
  → 必须掉；不掉说明验证器根本没读后缀。

门槛：任一对照保留 ≥50% 正确率 → 记 **LEAK_SUSPECT**，Stage 1 结果不得支撑 Stage 2。
沙盒预跑（不计证据，仅证脚本可跑）：基线 320/320；C1 0/320；C2 0/320（320 条全部解析到 donor）；
C3 0/240。正式证据以本机运行输出为准。

## A10 · Stage 2 判定、质量与延迟（`AMENDED_BEFORE_RESULTS`）

三臂两档：`符号+KV`、`纯文本 RAG`、`纯向量地址器（S4/S6 基线）`；档位 1k / 10k 槽。

- **质量主判据**：端到端生成准确率——可答 320 条中答对（值+单位校验，同 Stage 0 `score_r` 口径）
  的比例，逐臂逐档计算；质量门 = 符号臂 ≥ 纯文本臂 − 2pp。
  不可答正确拒答率（544 口径，A8）为次判据，两数分开报。另报每臂槽位命中率作诊断
  （区分「找错了」与「生成没遵从」）。
- **延迟与字节同表**：每档一张表含 A/B/C 三层字节（带倍数）与端到端单查询延迟 p50
  （同机、同题集、逐臂测）。延迟门 = 符号臂 p50 ≤ 纯文本臂 p50 + 20 ms。
  ×1718 是存储代价，S7 拿它换读时算力；延迟不达标这笔交易不成立，不能只报「索引更小」。
- **判定词汇**：

  | 条件 | 判定 |
  |---|---|
  | A 门过 ∧ 质量门过 ∧ 延迟门过 | `PASS_INDEX_ONLY (payload ×N text)` |
  | A 门过 ∧ 质量掉 2–5pp | `INDEX_ONLY_NO_QUALITY_GAIN`（不是 PASS） |
  | A 门不过 ∨ 质量掉 >5pp ∨ 延迟超 +20 ms | `FAIL`（附原因） |

- **确定性**：解析/验证器确定性；生成 greedy；任何随机成分种子固定 20261228。
- **待钉（缺此条 10k 档不许开跑）**：A10.1 须在 exp09 脚本交付前钉死 10k 档构造规格
  （生成规则、种子、槽位/题量分母、不可答集构造、同 exp09 的三臂实现与检索定义、
  文本臂生成方式）。1k 档构造 = 现有 stream split 1000 槽注册表。

---
附则：Stage 2 开跑前置条件 = 本修订 append 入预注册 §8 ∧ A9 对照在本机判 `CONTROLS_PASS`
∧ A10.1 钉死。缺一条，不得开跑任何 Stage 2 生成。
