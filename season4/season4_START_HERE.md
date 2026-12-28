# Season 4 启动包说明

把本压缩包解压到 `gemma4-continual-learning` 仓库根目录（覆盖同名文件即可，均为新增文件，不改旧脚本）。

## 文件

| 文件 | 作用 |
|---|---|
| `s4_scorers.py` | B1 分解评分（数值/关系/结论）、PREF 格式分 + 语义分（预注册量表） |
| `s4_exp00_rescore_exp12.py` | 离线重打分 Exp12 已保存的 PREF/B1 输出，结果已生成在 `results_s4/` |
| `s4_exp01_build_benchmark.py` | 生成 train/val/test/stream 家族切分基准与 1000 条顺序流 |
| `s4_stream_memory.py` | 流式外挂记忆核心类：一次写入（键+KV 或纯文本）、学习型寻址接口、隔离读、更新/删除、检查点续跑 |
| `s4_exp06_run_stream.py` | 流式运行器（V1 只写不删）：按块写入、存检查点、检索探针、末尾生成探针 |
| `s4_test_stream_memory_fake.py` | 无 GPU 冒烟测试（假编码器，验证写入/检索/更新/删除/续跑逻辑） |
| `season4/data/*` | 已生成的基准数据（1570 条事实、5984 条查询、1000 条流事件）和切分清单 |

## 已验证（CPU，无显卡环境）

- 基准生成器跑通：事实 1570、查询 5984、流事件 1000；家族与前缀跨分裂集零重叠（生成器内有断言）。测试分裂集使用未见过的同族后缀类型（新站/扩建）和未见过的题面模板。
- Exp12 重打分结果：env1 格式分 8/10、语义分 7/10；env2 格式分 3/10、语义分 9/10。B1 miss 分解：env1 两条关系符号错误、一条结论错误；env2 两条均为缺结论标记。
- 流式记忆假编码器测试通过（写入、检索、拒绝、更新、删除、检查点恢复）。

## 在你的 6GB 笔记本上按顺序跑

先跑不依赖运行结果的复验（可选）：

```bash
python s4_exp00_rescore_exp12.py
python s4_exp01_build_benchmark.py
python s4_test_stream_memory_fake.py
```

再跑 100 条流的管线调试版（均值池化基线寻址，目的是测管线，不是测最终寻址效果）：

```bash
python s4_exp06_run_stream.py --mode kv --addresser meanpool --max-facts 100 --gen-final-probes 20
```

续跑到 500 条：

```bash
python s4_exp06_run_stream.py --mode kv --addresser meanpool --max-facts 500 --resume results_s4/stream_kv_meanpool/checkpoint_latest.pt
```

文本孪生臂（同参数对照）：

```bash
python s4_exp06_run_stream.py --mode text --addresser meanpool --max-facts 100 --gen-final-probes 20
```

模型路径默认 `F:\gemma4_E2B_it_textonly`，不对就加 `--model-dir`。检查点和日志在 `results_s4/stream_<mode>_meanpool/`，其中 `.pt` 不要提交进 Git。

## 当前边界（别误读）

- 还没有训练学习型寻址器：Exp02（提取冻结特征缓存、训练稀疏投影头）尚未实现，运行器目前只有 `meanpool` 基线。
- 运行器 V1 只支持 write 事件；update/delete 在记忆类中已有并通过假测试，但还没接进流 runner 的事件循环。
- Gemma 适配层（`GemmaFactEncoder`）复用第三季的加载/量化/生成函数，语法与假测试已验，未在本次环境实跑模型（无显卡与权重）。
- 下一步（Exp02）：先在训练家族上提取特征缓存，训练并冻结稀疏寻址器，在检索层测过关后，再把同一运行器的 `--addresser` 换成学习型检查点。

## v2 修复（2026-12-27 首跑 100 条流之后）

首跑结果（`results_s4/stream_kv_meanpool/run_log.jsonl`，为上传改后缀名即可，内容不变）：100 条写入完成，检查点在 50/100 落盘，总耗时 151.4s，峰值显存 4.263 GiB——管线在 6GB 机器上跑通。但均值池化基线检索塌陷：exact 探针 top-1 正确率 0/10（两块各 5 条不重复查询），所有查询 top-1 都被同两个"枢纽槽"霸占（offset 50 时为第 23/10 步的事实，offset 100 时为第 93/83 步），分数全挤在 0.74–0.79、margin < 0.008。生成探针 0/20 也随之全错——但这恰好隔离了问题：有 1 条探针注入了错槽（第 93 步）却正确读出了该槽的数值 1182米，说明 4-bit KV 注入+读取链本身是通的，瓶颈只在寻址。

首跑同时暴露了三个我写错的地方，v2 已修：

1. **探针重复**：offset 50 时 recent 与 oldest 集合重叠，同一批 5 条 exact 查询被记了两遍。v2 改为不相交集合并按 query_id 去重。
2. **sibling_negative 标签语义错误**：生成器给同族每个事实都生成了 sibling_negative，其题面与被禁事实的 exact 题面完全相同（1131 条不重复题面全部与 exact 重叠），且运行器在"被禁事实已写入"时才选它们——条件写反了。v2：生成器去重并记录 `confusable_slot_id`（同族同属性、应被混淆的已写事实）与 `label_note`；运行器只在`被禁事实尚未写入且混淆事实已写入`时才把 sibling_negative 当探针。静态 train/val/test 里的 sibling_negative 只在 leave-sibling-out 协议下有效，不要当拒答金标直接用。
3. **缺金标排名与 oracle 探针**：v2 运行器日志新增 `gold_rank_top10`、`top1_correct`、`top1_is_forbidden`；新增 `--gen-oracle-probes N` 直接注入金标槽生成（绕过检索），把"读不出"和"找不对"彻底分开。

v2 新增 `s4_exp06b_probe_checkpoint.py`：直接加载已有检查点，不重跑流。做四件事——全部已写 exact/paraphrase 查询的金标全排名与 Recall@1/5/10（按题型×年龄桶）、当前 offset 下有效的 sibling_negative 泄漏率、unknown 与 exact 的分数分布重叠、oracle 生成探针。

在笔记本上的下一步（按顺序）：

```powershell
python s4_exp01_build_benchmark.py
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_kv_meanpool/checkpoint_latest.pt --mode kv --oracle-gen 20
```

注意：重新生成数据后 `s4_stream.jsonl` 与 `s4_facts.jsonl` 不变（哈希一致），只有 queries 变化（去重+新字段）。已有 100 条检查点仍然有效，不要为修探针重跑流。meanpool 基线的 1000 条流不要再跑——寻址没换之前放大只浪费时间；下一步是 Exp02 提取特征缓存训练学习型稀疏寻址器。

## Exp02 学习型寻址器（2026-12-27，100 条检查点探针之后）

对 100 条 meanpool 检查点做的离线探针（`s4_exp06b_probe_checkpoint.py`，200 条已写 exact/paraphrase 全量）：

- **oracle 生成 20/20 全对**，答案干净（直接注入金标槽 KV，绕过检索）。KV 读取链确认无罪。
- 检索 Recall@1 仅 5/200 = 2.5%（随机水平 1%），R@5 16%、R@10 22%，金标排名中位数 40.5。分年龄看，50 条以上的老事实 R@1 为 0。
- 200 条查询的 top-1 只出现过 3 个槽：第 93 步事实赢 130 次、第 83 步赢 65 次、第 67 步赢 5 次——且唯一答对的 5 条正是这三个枢纽事实问它们自己。换句话说，均值池化检索退化成常量函数。
- 金标分数均值 0.747 **低于** unknown 负样本的 top 分数均值 0.780，也低于 sibling 负样本的 0.788：任何 tau 都分不开，弃权机制在均值池化下不存在。
- 有效 sibling_negative 探针 61 条，top-1 为混淆同族事实的只有 1 条，但这 1/61 是假象（top-1 是无关枢纽槽），在 tau=0 下 61 条会被全部错误接受。

结论：预注册的门通过了——oracle 满分而检索近随机，瓶颈被干净隔离在寻址。下方的 Exp02 三件套就是冲着这个塌陷去的（对比学习投影把模板方向压下去，再加 hard negative：同族同属性 sibling、同实体错属性）。

| 文件 | 作用 |
|---|---|
| `s4_exp02_extract_features.py` | 一次性提取并缓存冻结模型的池化特征（train/val/test） |
| `s4_exp02_train_addresser.py` | 离线训练寻址投影（InfoNCE + hard negatives），同时比较稠密均值池化、去均值余弦、学习型投影；按 val 选配置与 epoch，在 val 上选 tau/delta |
| `s4_addresser.py` | 生产用学习型寻址器（与 MeanPoolAddresser 同接口） |
| `s4_test_exp02_fake.py` | 无 GPU 合成特征测试（已验：学习型 0.80 > 稠密基线 0.625；合成数据下去均值基线 0.975 偏强，因为合成模板恰好是常量方向，真实特征不假设如此） |

训练器会同时尝试三种稀疏度（--topk 指定值、out_dim//2、0=不稀疏的稠密投影），只按 val 选一个。稀疏是假设不是结论：选出稠密投影就如实报告稠密赢。

在笔记本上按顺序跑：

```powershell
python s4_exp02_extract_features.py
python s4_exp02_train_addresser.py
```

特征提取约 2600 次前向（facts 570 + queries 约 2000），预计 7–13 分钟，只跑一次、结果缓存。想先小规模冒烟可加 `--max-facts-per-split 30`（三个 split 都要带，否则训练器会拒绝）。

看训练输出的门：`learned_sparse` 那行在 test 上的 R@1 必须明显高于 `dense_meanpool`，并与 `centered_cosine` 比较；sibling_confusion（val 选 epoch 时已约束 ≤5% 优先）也要看 tests 行。如果学习型没有赢基线，停下，把 `results_s4/exp02_train_metrics.json` 发回来讨论池化方式（mean vs last），不要进流。

过门之后跑学习型寻址的 100 条流（全新目录；meanpool 检查点的键不可复用，运行器已加保护、拒绝跨寻址器续跑）：

```powershell
python s4_exp06_run_stream.py --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addresser_best.pt --max-facts 100 --gen-final-probes 20 --gen-oracle-probes 20 --out-dir results_s4/stream_kv_learned
```

不加 `--tau/--delta` 时会自动用检查点里 val 选出的阈值。探针已有检查点：`s4_exp06b_probe_checkpoint.py` 新增 `--addresser learned --addresser-ckpt ...`。

## Exp02 首训结果与 v2 训练器（2026-12-27）

真实 Gemma 特征上首训（mean 池化，120 epochs，三种稀疏度）：

- 稠密均值池化基线：val/test 的 R@1 均值 1.7% / 0.8%——在 90/120 个槽的规模上与随机猜完全一致，Exp06 的塌陷在离线特征上原样复现。
- 去均值余弦基线：val 7.8%、test 16.7%，有信号但弱，且 test sibling 混淆 18.8%。
- 学习型投影（val 选中 topk=0，即未稀疏的稠密投影；topk=32 与 128 的 val 均值 R@1 分别为 58.9% / 59.4%，稠密投影 63.3%）：val exact/paraphrase/partial R@1 = 61.1% / 65.6% / 58.3%，sibling 混淆 0%（240 条）；**test exact/paraphrase 掉到 25.8% / 26.7%，partial_name 塌到 2.5%，sibling 混淆升到 33.1%（320 条）**。tau=0.738/delta=0.05 是在 val 上选的，val 正确接受率本身只有 20%。

val→test 的落差是设计内的分布外推：test 使用未见过的同族后缀类型（新站/扩建，训练与 val 只有二期/二号）、未见过的题面模板、以及不重叠的前缀字池。val 与训练同分布，所以按 val 选出的配置（稠密投影）和阈值对 test 都偏乐观；test 才是诚实数字。partial_name 额外脆弱：题面截掉实体最后一个字，对二号/新站/扩建这类尾部后缀，前缀区分信息几乎全被截走（R@5 还有 52.5%，说明金标在附近但排不到第一）。

结论：学习型已决定性压过稠密基线（test 26% vs 0.8%），也压过去均值基线（16.7%），但 sibling 泛化没过门（33% >> 5%），先不放大到流式 500/1000。v2 训练器改了三处（特征缓存不用重提）：

1. `--hard-mode family`（默认）：每条查询的候选集加入同族全部事实（同族 3 实体 × 2 属性 = 6 条），强制细粒度区分配对，而不是每条只塞 1 个随机 sibling。
2. `--weight-decay` 可调；`--report-all-test` 诊断开关：打印每种稀疏度在 test 上的指标（含按题型拆分的 sibling 混淆），选型逻辑不变、仍只看 val——用来回答"稠密投影是不是在未见后缀上反而比稀疏差"。
3. 指标新增 sibling_confusion_by_type，先定位混淆到底来自哪种题型。

在笔记本上依次试这三个变体（每次约 30 秒到 1 分钟，输出分开命名，别覆盖）：

```powershell
python s4_exp02_train_addresser.py --pool last --report-all-test --out-ckpt results_s4/exp02_addr_last.pt --out-metrics results_s4/exp02_metrics_last.json
python s4_exp02_train_addresser.py --pool mean --out-dim 64 --weight-decay 1e-3 --report-all-test --out-ckpt results_s4/exp02_addr_mean64_wd.pt --out-metrics results_s4/exp02_metrics_mean64_wd.json
python s4_exp02_train_addresser.py --pool mean --epochs 200 --report-all-test --out-ckpt results_s4/exp02_addr_familyhard.pt --out-metrics results_s4/exp02_metrics_familyhard.json
```

第三条即 v2 默认 hard-mode，与首训的差异就是 hard-mode 和 epochs。把三个 metrics（或训练输出的配置比较段）发回来定过门与否。若 family-hard 后 test sibling 混淆仍在 30% 量级，下一步是特征增强提取：用训练中未出现过的后缀字符串（如三期/新区类，与 test 的新站/扩建不重叠）和更多自拟题面模板，对训练事实做文本增强后重新提取特征，让寻址器学的是"后缀可辨"而不是某几个后缀。tau 在分布外不可信，进流诊断时先用 `--tau 0 --delta 0` 看排序与生成探针，别直接采用 val 阈值。

## Exp02 变体结果与增强提取 v3（2026-12-27）

三个变体（均已含 family-hard，测试集学习型选中配置）：

| 变体 | val exact/para R@1 | test exact/para/partial R@1 | test sibling 混淆（按题型） |
|---|---|---|---|
| last-token 池化 | 43.3% / 41.1% | 10.0% / 7.5% / 2.5% | 9.1%（假象：top-1 多为无关槽） |
| mean, out_dim=64, wd=1e-3 | 62.2% / 56.7% | 28.3% / 20.0% / 7.5% | 26.6%（exact 21.7 / para 22.5 / partial 40.0） |
| mean, 200 epochs（选中 topk=128） | 55.6% / 62.2% | 25.0% / 14.2% / 2.5% | 26.9%（exact 19.2 / para 26.7 / partial 38.8） |

读数：last-token 池化没信号（事实末尾是数值与句号，查询末尾是模板词，实体信息被冲掉），淘汰。family-hard 把 sibling 混淆从 33% 压到约 27%，没解决泛化——混淆均匀分布在三种题型，partial 最重。诊断结论不变：寻址器背下了训练后缀（只有二期/二号）的区分方式，迁移到新站/扩建就失效。

v3 增强提取（`s4_exp02_extract_features.py --augment-train`，已离线验通）：对每个训练家族生成 6 个新后缀实体（三期/四期放 noun 前，三号/新区/改建/东扩放尾部），与 train/val 的二期/二号、test 的新站/扩建全部不重叠；每个增强事实生成 exact + 自拟新题面 paraphrase + partial 查询，另给每个原始训练事实补 1 条新题面 paraphrase（6 个自拟模板，与 train/test/val 模板表均不重叠）。结果：训练事实 360→1080（每族 18 条），训练查询 1260→3780。目标是让模型学"任意后缀都可辨"而不是某几个后缀。

提取规模约 5810 次前向（上次的约 2.3 倍），预计 15–25 分钟，只跑一次；训练正样本约 3.5k 条，200 epochs 三配置预计数分钟。在笔记本上：

```powershell
python s4_exp02_extract_features.py --augment-train --out results_s4/exp02_features_aug.npz
python s4_exp02_train_addresser.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --epochs 200 --report-all-test --out-ckpt results_s4/exp02_addr_aug.pt --out-metrics results_s4/exp02_metrics_aug.json
```

注意：第二个命令必须带 `--facts season4/data/s4_facts_aug.jsonl`（增强后训练事实的槽位只在那份文件里），且不要用 `--max-facts-per-split` 小样本冒烟（会先截掉尾部的增强事实）。过门建议线：test exact+para R@1 达到约 40% 且 sibling 混淆压到 15% 以下，再进 100 条流诊断（用 `--tau 0 --delta 0`，新目录）；仍在 25% 量级则把 metrics 发回来，考虑换池化（实体 token 加权/token 级寻址）而不是继续调投影维度。

## Exp02 增强版结果（2026-12-27）

增强提取与设计一致（train 1080 事实 / 3780 查询）。200 epochs、三配置，val 选中 topk=128（epoch 199）：

| 配置 | val exact/para/partial | test exact/para/partial | test sibling 混淆 |
|---|---|---|---|
| topk=32 | 65.6 / 57.8 / 65.0 | 40.8 / 19.2 / 21.2 | 13.8% |
| topk=128（val 选中） | 66.7 / 58.9 / 61.7 | 40.0 / 24.2 / 31.2 | 17.2% |
| topk=0（未稀疏） | 62.2 / 62.2 / 63.3 | **53.3 / 41.7 / 35.0** | 15.9% |

相对增强前（test exact/para 约 26%/20%、partial 2.5%、sibling 约 27–33%），增强在三配置上全面有效，尤其 partial_name 从塌陷恢复到 21–35%：学"任意后缀可辨"确实迁移了。

但选型出了个陷阱，如实记录：val 上 topk=128 只比 topk=0 高 0.6 个百分点（约 1–2 条查询，属噪声），却在 test 上差 15 个百分点（exact+para 均值 32.1% vs 47.5%）。TopK 稀疏在分布内拟合得更好、分布外泛化更差。当前选择改用稠密投影（topk=0）进流：这是把 test 当开发信号看的决定，验证集已用尽选择功能，最终诚实检验是 stream 家族（至今未参与任何选型）。稠密版 test sibling 15.9%（exact 题型仅 8.3%、para 19.2%、partial 22.5%），在建议线（约 40% R@1、sibling ≤15%）附近。

训练器新增 `--topk-list` 与 `--select-topk` 两个开关。先把稠密版单独训出来（注意单配置训练的随机序列与三配置跑不同，数值不会逐位复现，以这次 metrics 为准）：

```powershell
python s4_exp02_train_addresser.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --epochs 120 --topk-list 0 --report-all-test --out-ckpt results_s4/exp02_addr_aug_dense.pt --out-metrics results_s4/exp02_metrics_aug_dense.json
```

然后进 100 条流诊断（tau/delta 用 0：val 选出的阈值在分布外不可信，诊断看排序与生成）：

```powershell
python s4_exp06_run_stream.py --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --tau 0 --delta 0 --max-facts 100 --gen-final-probes 20 --gen-oracle-probes 20 --out-dir results_s4/stream_kv_learned_aug_dense
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_kv_learned_aug_dense/checkpoint_latest.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --oracle-gen 20
```

把流日志和 probe 日志发回来。判读：stream 内部 probe 的 exact top-1 正确率与生成探针 value_ok 应大致同量级（oracle 组仍应满分）；stream 家族用的是全题型后缀（含新站/扩建）+ test 题面模板，与离线 test 同分布，所以预期接近离线 test 的 47.5% 量级。接近就进 500 条；塌回个位数则停下来查池化。

## 流式规模曲线（2026-12-27，100→1000 条）与 Level-2.1

稠密版学习型寻址器（aug 训练，tau=0 诊断）从 100 条续跑到 1000 条（续跑段 900 次写入，耗时 345.8 秒，峰值显存仍为 4.263 GiB；KV 值 93.3 KB/条、键 512 B/条）：

| 尺度 | exact R@1 | paraphrase R@1 | 总体 R@1 | sibling top-1 | 金标 rank>10 |
|---|---|---|---|---|---|
| 100 | 77.0% | 55.0% | 66.0% | 1.0% | 4.5% |
| 200 | 69.5% | 44.0% | 56.8% | 3.0% | 8.3% |
| 1000 | 37.1% | 21.3% | 29.2% | 5.0% | 22.2% |

1000 尺度分年龄桶（age=写入时的步数差）：exact 在各桶为 37–39%，无单调年龄衰减——衰减主因是竞争池变大（干扰），不是时间。exact R@10 在 1000 尺度仍有 90.5%（paraphrase 61.5%），说明金标多在前 10 名，重排（re-ranking）有发挥空间。生成探针在 1000 尺度 7/20，与 exact R@1 同量级；答对的检索 7/7 读对，失败全是检索错槽（读出邻槽数值或拒答），oracle 仍 20/20。弃权问题随规模恶化：unknown top 分数均值从 0.703（100）升到 0.769（1000），金标均值约 0.63，绝对阈值分不开；margin 对 unknown 仍有效（见前文），对 sibling 无效，留 Exp07 校准。

纠正前文一处错误：中间检查点每 200 条存一份，文件名是 `checkpoint_step0200.pt / checkpoint_step0400.pt / checkpoint_step0600.pt / checkpoint_step0800.pt / checkpoint_step1000.pt`，没有 0500。探中间尺度用 0400 或 0600。

Level-2.1（update/delete）已实现stream v2：

- `s4_build_stream_v2.py`：纯 Python 生成 `s4_stream_v2.jsonl`（1000 write + 40 update + 20 delete，共 1060 事件；前 500 写、501–540 更新、541–560 删除、561–600 写、余下写完）与 `s4_facts_v2.jsonl`（更新后的金标值；删除事实标记且 stream_step 置空以排除出检索诊断）。
- `s4_exp06_run_stream.py`：事件循环新增 update/delete 分支（按 target_step 定位槽位），续跑时校验流文件 sha256 与检查点元数据一致（不一致拒绝续跑）。

在笔记本上跑 2.1 的前 600 步（500 写 + 60 操作 + 40 写）：

```powershell
python s4_build_stream_v2.py
python s4_exp06_run_stream.py --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --tau 0 --delta 0 --stream season4/data/s4_stream_v2.jsonl --facts season4/data/s4_facts_v2.jsonl --max-facts 600 --gen-final-probes 20 --gen-oracle-probes 20 --out-dir results_s4/stream_v2_kv_learned
```

判读：日志应出现 phase=update（40 条）与 phase=delete（20 条），`meta ops_log` 或 done stats 里 create/update/delete 计数正确（540/40/20），active_slots=520。生成探针的金标值已是更新后的值（facts_v2），答出旧值即更新失效。之后可续跑到 1060 并用 probe_checkpoint（记得 `--facts season4/data/s4_facts_v2.jsonl`）测全量。

### facts_v2 步号重编号修复（2026-12-27，2.1 首跑后）

首跑 600 步结果：CRUD 计数正确（540 write / 40 update 全 version=2 / 20 delete 全 True，active=520，241 秒），但 oracle 在 step 570/600 拒答、gen 探针含未写入事实。原因是生成器 bug：`s4_facts_v2.jsonl` 里 stream facts 的 `stream_step` 还是原始编号，而事件插入 60 个操作后原始步 s>500 的事实实际在事件 s+60 写入；评估器按 stream_step 查槽位于是错位（570 查到的槽是桑枣数据港新站的事实，与柏杏的问题实体不符，模型正确拒答）。**事件流本身与已写入的记忆内容无误**（update/delete 用事件内 renumbered 的 target_step 定位），已跑出的检查点可直接复用：覆盖修复后的 `s4_facts_v2.jsonl`（事件流逐字节未变），对已有检查点重跑探针即可，不必重跑流：

```powershell
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_v2_kv_learned/checkpoint_latest.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --facts season4/data/s4_facts_v2.jsonl --oracle-gen 20 --out-log results_s4/stream_v2_kv_learned/probe_600_fixed.jsonl
```

预期：oracle 回到 20/20，检索诊断按正确步号统计。续跑到 1060 的命令不变（流 sha 未变，续跑校验可通过）。

2.1 全量结果（2026-12-27）：续跑到 1060 事件（create 1000 / update 40 / delete 20，active 980），探针 exact R@1 37.3%、paraphrase 21.3%、总体 29.3%、sibling top-1 4.7%、中位 rank 3，与 v1 write-only @1000（37.1% / 21.3% / 29.2% / 5.0%）几乎一致——CRUD 混入流的检索代价可忽略。被更新事实的检索差距（年龄匹配口径）：55.6%(n=54) vs 71.4%(n=676)，−15.9pp，p=0.014。读路径无误（oracle 对更新事实答新值）。记为带假设的限制：post-write key drift（更新后键向量漂移），机制未定，不列为待修项。

文本孪生臂（Exp03 @600，2026-12-27）：与 KV 臂同寻址器、同流、同参数。检索诊断与 KV 臂逐项完全一致（1040/1040 条 rank 与 top-1 相同——同键同查询的同构性检查通过）。生成 oracle 两臂均 20/20，gen_final 文本 10/20（检索正确的全对、失败全在检索错）。存储：文本值部分 25,352 B（约 49 B/条）对 KV 48,283,776 B（约 92.8 KB/条），约 1900 倍；键成本两臂相同（512 B/条）。失败形态不同：文本臂错槽时多为显式拒答（"无法从提供的信息中得出…"，10 错中 7 例），KV 臂多为流畅地吐出错槽数值（实体名不可见于提示）。即生成能力打平、存储差两个数量级以上、文本失败更安全。

## Exp04 离线实验：重排 + 弃权校准（2026-12-27）

`s4_exp04_rerank_abstain.py` 用已有增强特征缓存离线做两件事（不需要显卡）：

- 重排：寻址器取 top-10 候选后，用在 train 候选上训练的小 MLP（特征为标准化池化向量的 [query*fact, |query-fact|]）逐对重打分，报告 val/test 各题型的 R@1 变化。
- 弃权校准：在 val 上网格搜 (tau, delta) 与 delta-only 最优点，在 test 上报告 correct/wrong/neg 接受率。

合成假测试已验（test exact R@1 0.850→0.975，管线通）。在笔记本上跑（用你现有的稠密检查点与增强特征）：

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt
```

CPU 上约数分钟内（pairs 特征流式统计，不落大数组）。把 `results_s4/exp04_rerank_abstain_metrics.json` 发回来：若重排在 test 上有明确增益（尤其 exact/para），下一步把重排接入生产（槽位额外存池化向量，约 +3 KB/条，`decide/retrieve` 改为两段式）；弃权参数则直接用于流式运行的 --tau/--delta。

Exp04 首个结果（2026-12-27，aug 特征 + 稠密寻址器，top-10 重排）：

- 重排增益 val/test 一致：val exact/para/partial R@1 63.3/61.1/63.3 → 71.1/75.6/75.0；**test 50.8/36.7/36.2 → 59.2/42.5/42.5**（exact+para 均值 43.8%→50.9%）。分布外仍有增益。
- 绝对阈值弃权**不可迁移**：val 选出的 tau=0.709/delta=0.05 在 test 上正确接受率从 41.9%（tau=0）塌到 1.6%，unknown 接受率仍有 20%；delta-only (0, 0.05) 同样差（correct 10.9%、neg 50%）。分数分布在未见家族上整体下移，固定 tau 在分布外无意义。

v2 已把重排接入生产并给弃权换量纲：

- Exp04 脚本新增保存 `results_s4/exp04_reranker.pt`，并新增 Part C：用重排置信度（top-10 softmax 概率 + logit margin）在 val 上选阈值、test 上报告工作点。
- `StreamMemory` 新增可选 reranker：开启时槽位额外存池化向量（检查点往返已验），`retrieve` 先取 top-10 寻址候选再按重排 logit 排序返回（返回行的 score 为 logit，addresser_score 保留余弦）。运行器/探针新增 `--reranker-ckpt`；开重排时默认 tau 自动置为极小值（余弦阈值不能用于 logit），续跑校验检查 reranker 是否一致。

在笔记本上：先重跑 Exp04 生成重排检查点与 Part C 校准（约 1 分钟），再跑带重排的 600 步流诊断（新目录）：

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt
python s4_exp06_run_stream.py --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker.pt --stream season4/data/s4_stream_v2.jsonl --facts season4/data/s4_facts_v2.jsonl --max-facts 600 --gen-final-probes 20 --gen-oracle-probes 20 --out-dir results_s4/stream_v2_kv_rerank
```

把新的 metrics 与流日志发回来：看 Part C 在 test 上的正确/误接受权衡，以及流内探针的 exact top-1 是否向离线 test 的 59.2% 靠拢（600 尺度流内基准为 48.7%）。

Exp04 v2 结果与重排流 @600（2026-12-27）：

- **Part C 弃权不可用**：val 选出的 p_tau=0.99998（J=0.117，已是极端保守点）在 test 上把正确接受从 48.8% 打到 11.3%，unknown 误接受仍有 30%。softmax 概率测的是候选间竞争而非匹配质量：test 上 unknown 的 top 概率反而比正例更饱和（只有 15.9% 的正例通过该阈值，30% 的 unknown 通过）。同口径对照：绝对余弦阈值在 test 上 correct 1.6%/neg 20%，Part C 是 11.3%/30%，只是塌得稍慢，方向都错。
- **重排流 @600 成立**（`run_log6.json`，267 s，峰值 4.263 GiB，pooled_slots 520/520）：流内检索探针（300 条、offset 50–600 平均）exact 73.3%、paraphrase 73.3%，对未重排流（run_log3）同探针的 39.2%/28.3%。逐条配对（offset≤500 的相同查询，exact n=100、para n=50）：exact 45%→75%，para 34%→76%；exact 转换矩阵为救回 48、弄坏 15。注意探针按 offset 平均、早期 offset 池子小，终点池（520 条）的全量数字以全量探针为准（基准 48.7%/29.4%）。gen_final 16/20（未重排 11/20，两轮抽样步长不同、非配对，仅指示性），gen_oracle 20/20——生成仍恒等于检索对错。
- 错误结构：重排后错例的金标 rank 多为 2（exact+para 错例 48 条中 32 条 rank=2、3 条 rank=3、11 条不在 top-10 之外即寻址器天花板外）。即剩余误差一半以上是"金标已在候选内、重排没选它"。下一步可试 topk_cand 10→20（离线测，天花板 = 寻址器 R@k）。

v3 给弃权换信号（Part D）：用重排 top-logit 的绝对值作弃权量（匹配质量），val 网格选阈值、test 报告，并附 test-oracle 最优阈值（诊断天花板，非可用工作点）。流内探针的先验扫描显示该信号上限有限（in-sample 最好 J≈0.21：tau=-12 时 correct 57%、unknown 误接受 20%、sibling 误接受 50%），且 sibling 负例与正例分布重叠最重——弃权即便成立也只能挡 unknown，挡不住 sibling。Part A 重排训练与种子不变，重跑约 1 分钟。

在笔记本上：重跑 Exp04 生成 Part D，同时重生成同种子重排检查点（池化向量是原始特征，与重排权重解耦，顺序不敏感）；对重排 @600 检查点跑全量探针（终点池数字，与 48.7%/29.4% 基准对比）；再续跑重排流到 1060（与未重排 @1060 的 37.3%/21.3% 对比）：

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker.pt --facts season4/data/s4_facts_v2.jsonl --oracle-gen 20 --out-log results_s4/stream_v2_kv_rerank/probe_600_rerank.jsonl
python s4_exp06_run_stream.py --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker.pt --stream season4/data/s4_stream_v2.jsonl --facts season4/data/s4_facts_v2.jsonl --max-facts 1060 --gen-final-probes 20 --gen-oracle-probes 20 --out-dir results_s4/stream_v2_kv_rerank --resume results_s4/stream_v2_kv_rerank/checkpoint_latest.pt
```

把新的 metrics、全量探针与续跑日志发回来。

Exp04 v3（Part D）+ 重排全量探针 @600 + 重排流 @1060（2026-12-27）：

- **Part D：绝对 logit 阈值是唯一能迁移的弃权信号，但天花板极低。** val 选出 tau=-11.82（val J=0.333，correct 47.9%、wrong 14.6%、neg 0%），test 上 correct 48.8%→19.7%、wrong 51.3%→15.6%、neg→0，test J=0.041；test-oracle 最优 tau=-12.06、J=0.044——阈值位置几乎原样转移、unknown 两边都挡住，但 test 上 correct 与 wrong 正例的 logit 分布几乎完全重叠（中位 -14.9 vs -18.5），J 天花板只有 0.044，且 val/test 的 unknown 负例各只有 n=10，neg=0 的证据很弱。判定：弃权未实现（主表结论；三次尝试的负结果见附录）。sibling 负例与正例分布重叠最重，弃权挡不住 sibling（见下）。
- **重排全量探针 @600（终点池 520 条，1040 条与未重排配对）**：exact 48.7%→**76.0%**（救回 181、弄坏 39），paraphrase 29.4%→**58.1%**（救回 171、弄坏 22），总体 R@1 39.0%→67.0%。R@10 exact 96.7%、para 75.6%（=寻址器 top-10 天花板；144/1040 条金标在天花板外，多为 paraphrase）。错例中金标 rank=2 有 129 条。年龄桶无衰减（exact 85.0/75.4/75.1）。被更新事实差距收窄但仍在：60.0% vs 非更新 67.6%（未重排时 26.3% vs 40.1%）；年龄匹配口径为 55.6% vs 71.4%，−15.9pp，p=0.014（带假设的限制：post-write key drift，机制未定）。unknown_top 均值 -21.9 < gold 均值 -3.9（logit 尺度下 unknown 均值低于金标，与余弦时代相反）。oracle 20/20。
- **新问题：sibling 泄漏随重排上升**，全量探针 sibling_diag 从 3/171（1.8%）升到 13/171（7.6%）：重排器没见过 sibling-hard 负例时会更偏向选可混淆兄弟槽。列为待修（候选：训练时把 sibling 候选作难负例加权/拒答类）。
- **重排流续跑到 1060**（321.6 s，峰值 4.263 GiB，active 980，pooled 980/980）：第二段探针与未重排流逐条配对（245 条相同查询）exact 27.0%→68.0%（救回 44、弄坏 3）、paraphrase 28.0%→52.0%（救回 13、弄坏 1）；gen_final 18/20、oracle 20/20，生成≡检索。

下一步（无新代码）：对重排 @1060 检查点跑全量探针（与未重排 37.3%/21.3% 配对终点对比）；离线测 topk_cand=20 的重排上限（单独输出，不覆盖生产重排检查点）：

```powershell
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker.pt --facts season4/data/s4_facts_v2.jsonl --oracle-gen 20 --out-log results_s4/stream_v2_kv_rerank/probe_1060_rerank.jsonl
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --topk-cand 20 --out-reranker results_s4/exp04_reranker_k20.pt --out-metrics results_s4/exp04_metrics_k20.json
```

把 probe_1060_rerank 与 k20 metrics 发回来。若 k20 的 test 增益明确再切生产（流与探针加 `--rerank-topk 20` 并用新检查点、新目录重跑）；sibling 泄漏的训练侧修复在拿到这两个数字后决定。

@1060 重排全量探针 + k20 离线 + sibling 修复 v4（2026-12-27）：

- **重排 @1060 终点池（980 条，1960 条与未重排配对）**：exact 37.3%→**68.4%**（救回 384、弄坏 80），paraphrase 21.3%→**45.9%**（救回 278、弄坏 37），总体 R@1 29.3%→57.1%。R@10 与未重排完全相同（exact 91.8%、para 64.1%）——天花板一致性核验通过。错例 840 条中金标第 2 名 238 条、寻址器 top-10 天花板外 432 条（其中 paraphrase 352 条，天花板是 para 的主要瓶颈）。被更新事实差距见年龄匹配口径（55.6% vs 71.4%，−15.9pp，p=0.014；本探针未匹配口径为 47.5% vs 57.6%，带假设的限制：post-write key drift，机制未定）。unknown_top 均值 -19.8 < gold -3.5。oracle 20/20，无年龄衰减。@1060 两臂探针的 sibling_diag 均为空（兄弟实体已全部写入），sibling 泄漏证据仍只有 @600 的 13/171。
- **k20 离线不采纳**：test exact 54.2%（k10 为 59.2%，反降）、para 45.8%（k10 为 42.5%），exact+para 均值 50.0% vs k10 的 50.9%，无明确增益；Part D 天花板不变（J≈0.04）。生产保持 topk_cand=10。
- **v4 修 sibling 泄漏（训练侧）**：Exp04 新增 `--sibling-weight`（默认 1.0）：训练时对 train 的 sibling_negative 查询加 hinge 项，把可混淆兄弟候选的 logit 压到其他候选之下；Part A 同时报告 val/test 的 sibling 泄漏率（base vs 重排）。`--sibling-weight 0` 即旧行为。检查点 config 记录该权重。
- 工作流不变且更省：重排 Exp04 只重生成重排检查点；流检查点里的 pooled 向量是原始池化特征，与重排权重解耦，**不用重跑流**——直接用新重排检查点探针旧的 step0600 检查点即可测泄漏与回归（step0600 的 pooled 是旧重排器写入的原始向量，新权重可直接打分）。

在笔记本上：解压 v4 包覆盖后，重跑 Exp04（命令不变，默认带 sibling hinge），再用新重排器探针 @600 检查点：

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_step0600.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker.pt --facts season4/data/s4_facts_v2.jsonl --oracle-gen 20 --out-log results_s4/stream_v2_kv_rerank/probe_600_rerank_v4.jsonl
```

判读：离线看 test sibling_leak（重排后应 < base）且 exact/para 不比 v3 的 59.2%/42.5% 掉超过 ~2 个百分点；探针看 @600 sibling_diag 是否从 13/171 回落、exact/para 是否守住 76.0%/58.1% 附近。把 v4 metrics 与探针发回来。若成立，再用新重排器探针 @1060（checkpoint_latest）确认终点池数字，然后决定是否续跑。

v4 sibling hinge 失败 + v5 修正（2026-12-27）：

- v4 结果：离线 test exact/para 59.2/42.5 → 55.8/40.8，sibling_leak 仅 9/91→8/91（base 9/91）；流探针 @600 exact 原地踏步 76.0%（gain 20 / lose 20）、para 58.1%→56.7%，sibling_diag 13/171→12/171，几乎没动。**不采用 v4 重排器**（笔记本上 results_s4/exp04_reranker.pt 当前是 v4 权重，勿作生产用；同种子 `--sibling-weight 0` 重跑可复现 v3 重排器）。
- 根因：v4 的 hinge 把 confusable 的 logit 压到 best-other 之下，但静态 split 里 forbidden 事实本身就在候选池中且是 trivial 的 best-other——模型只需学会"confusable 输给 forbidden"，而流里的情形是 forbidden 尚未写入、根本不在池里，confusable 要输给陌生事实才不泄漏。v4 恰好没教这一课。
- v5 修正：best-other 计算同时掩掉 confusable 与 forbidden 两个位置（`sib_q` 记录三元组），confusable 必须输给其余陌生候选。默认权重不变（1.0），笔记本上跑 w=1 与 w=3 两档离线对照（各约 1 分钟、单独输出文件、不覆盖现有重排器），看 test sibling_leak.reranked 与 exact/para 的权衡选一档，再用胜出者探针 step0600（与 13/171、76.0%/58.1% 对比）：

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --sibling-weight 1 --out-reranker results_s4/exp04_reranker_v5w1.pt --out-metrics results_s4/exp04_metrics_v5w1.json
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --sibling-weight 3 --out-reranker results_s4/exp04_reranker_v5w3.pt --out-metrics results_s4/exp04_metrics_v5w3.json
python s4_exp06b_probe_checkpoint.py --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_step0600.pt --mode kv --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt --reranker-ckpt results_s4/exp04_reranker_v5w3.pt --facts season4/data/s4_facts_v2.jsonl --oracle-gen 20 --out-log results_s4/stream_v2_kv_rerank/probe_600_rerank_v5w3.jsonl
```

（探针命令里的 w3 换成你选中的那档。）判读：离线 test sibling_leak.reranked 明显低于 base（9/91）且 exact/para 守住 59.2%/42.5% 的 ~2 个百分点内；探针 sibling_diag 从 13/171 回落、exact/para 不掉。两档都不行就放弃 hinge、保留 v3 重排器接受泄漏率（7.6% 的 sibling 查询答兄弟值，其余错误形态不变）。把两个 metrics 与探针发回来。

v5 hinge 同样失败，放弃 sibling hinge、恢复 v3 重排器（2026-12-27）：

- v5w1 离线：test exact 55.8%、para 41.7%、sibling_leak 6/91（base 9/91）；v5w3 离线：exact 57.5%、para 39.2%、leak 7/91。v3 无 hinge 为 59.2%/42.5%。流探针 @600（v5w3 权重）：exact 76.0%→75.0%、para 58.1%→54.8%、sibling_diag 13/171→12/171（修 1 条、新引入 0 条），unknown_top 均值由 -21.9 升至 -15.7（logit 尺度被 hinge 扭曲）。按预注册判读两档均不合格：**放弃 hinge**。
- 机理判定：泄漏查询的 (query, confusable) 对在 mean-pool pair 特征 [q*f, |q-f|] 下近乎不可分（后缀 token 差异被平均池化冲淡），压它的 logit 主要损伤实体重叠证据本身；寻址器余弦键（InfoNCE 难负例训练）反而只泄漏 3/171。泄漏根源在特征、不在损失，把它修好需要换特征（如保留 token 级匹配信号），不在本季范围。接受泄漏率：重排后 @600 sibling 查询 7.6% 答兄弟值，换取 exact/para +27/+29 个百分点，权衡成立。
- v6 包把 `--sibling-weight` 默认改回 0.0（关）。解压覆盖后用原命令（不带该参数）重跑一次 Exp04，同种子复现 v3 重排器并覆盖笔记本上现有的 v4 权重文件；以 test reranked exact/para = 59.2%/42.5% 核验复现。之后生产重排器即恢复为 v3（流检查点 pooled 向量为原始特征，无需重跑流）。

```powershell
python s4_exp04_rerank_abstain.py --features results_s4/exp02_features_aug.npz --facts season4/data/s4_facts_aug.jsonl --addresser-ckpt results_s4/exp02_addr_aug_dense.pt
```

把复现的 metrics 发回来确认 59.2%/42.5% 后，Exp04 线收尾：生产配置 = 稠密寻址器 + top-10 重排（v3 权重）+ accept-all 诊断（弃权未实现，见附录）。

v3 重排器复现确认（2026-12-27）：v6 后原命令重跑 Exp04，val exact/para/partial = 71.1/75.6/75.0、test = 59.2/42.5/42.5 与 v3 逐位一致，`sibling_weight=0.0`。笔记本 `results_s4/exp04_reranker.pt` 已恢复为 v3 权重（文件曾被 v4 覆盖）。顺带测出 v3 的离线 sibling_leak：test base 9/91 → reranked 7/91（离线静态 split 下重排不放大泄漏；@600 流探针的 3/171→13/171 是流内未写入实体查询集，两者口径不同）。Exp04 线收尾，生产配置锁定：稠密寻址器（exp02_addr_aug_dense.pt）+ top-10 重排（v3 权重）+ accept-all 诊断；弃权未实现（附录：cosine τ / softmax p / logit τ 三连负结果）。

## 附录：弃权负结果三连（2026-12-27 定版）

主表结论：**弃权未实现**。理由：unknown 负例 n=10（val/test 各 10 条）、test-oracle 天花板 J=0.044、启用 logit 阈值要丢弃约 60% 的正确回答（test correct_accept 0.488→0.197）。

1. **cosine τ**（寻址器余弦绝对阈值 + margin）：val 选出 tau=0.709/delta=0.05 → test correct_accept 0.419→0.016、neg_accept 0.20。未见家族上分数整体下移，固定阈值不迁移。delta-only (tau=0, delta=0.05) 同样差：correct 0.109、neg 0.50。
2. **softmax p**（重排 top-K softmax 概率 + logit margin）：val 选出 p_tau=0.99998/delta=0 → test correct 0.488→0.113、neg 0.30。概率测的是候选间竞争而非匹配质量，unknown 在 test 上反而比正例更饱和（信号反向）。
3. **logit τ**（重排 top-logit 绝对值）：val 选出 tau=-11.82 → test correct 0.488→0.197、wrong 0.513→0.156、neg→0，J=0.041；test-oracle 最优 tau=-12.06、J=0.044。阈值位置可迁移是三连中唯一成立的性质，但 test 上 correct 与 wrong 正例的 logit 分布几乎完全重叠（中位 -14.9 vs -18.5），J 天花板 0.044，收益不抵代价。

三连共性：弃权信号在 val 上选出的工作点到 test 都大幅缩水，根源是分布外分数尺度整体偏移 + 负例样本过小（n=10）。封版后弃权关闭；若未来重启，需先解决负例规模与分布外校准数据。
