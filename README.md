Continual Learning for Gemma-4 on a 6 GB Laptop
六季总览见下，从自我证伪、120 条容量悬崖与实体绑定墙，到 CLS 双速记忆、动态海马体，再到学习型寻址与重排的规模边界，以及值掩码重键、冻结头 IDF 证伪、OOD 后缀瓶颈定位与 token 级 MaxSim 的预注册证伪。

2026-11-27 至 2026-12-29｜单台 RTX 3060 Laptop（6 GB 显存，PLE-on-CPU）｜额外算力支出 0 元｜全部峰值显存约 4.25–4.56 GiB。

This repository documents a controlled, self-falsifying investigation into whether Gemma-4 can learn from new experience under severe small-compute constraints. It is not a claim that general continual learning has been solved: the value of the work is the route-by-route falsification, the evidence ledgers, and the failure boundaries that remain.

先说结论

最初的问题是：

能不能让同一个 Gemma-4 在不回放旧数据、不训练全部参数的前提下，通过新经历持续学习并改变后续判断，同时不破坏原有能力？

六季跑下来，答案被拆成了几条更小、更可验证的结论：

把记忆强灌到最后一层出口，不等于学会推理。 第一季从最后一层读出记忆时，间接比较 B1 只有 5%；第二季把原始 KV 放进注意力层可见的位置后，同类探针达到 10/10。
固定容量矩阵记忆存在可测量的容量斜率。 第一季 fam 每写入 40 条约上涨 0.12（约 +0.0031/条）；到 120 条时旧知识的 fam 中位数已越过 0.40 门限，外推约在 166–170 条彻底失效。
实体绑定是核心墙，不是门限没调好。 池化、词袋共享和纯稠密向量门无法可靠区分本体与同族新实体：第一季同族实体 20/20 抄了本体答案；第二季同族后缀的最高余弦 0.947 甚至高于正样本上限 0.944。
离散事实与全局规则需要不同的记忆载体。 第二季把精确事实放进零反传、零原文保存的 4-bit KV 海马体，把环境规则/偏好放进顶层 LoRA 并合并回权重，双系统联测达到 R=20/20、B1=19/20、SIB_leak=0/20。
动态记忆必须按单槽隔离读写。 第三季证明：新值追加会造成 5/10 的新旧值精神分裂，多槽 KV 硬拼只有 7/20；改为原地覆写/物理删除，并逐槽隔离读出后，CRUD、别名/指代与真 2-Hop 在受控测试中闭环。
学习型寻址能扛住 10 倍规模，但排序分辨率扛不住。 第四季把规则路由换成学习型稀疏寻址后，纯寻址 exact R@1 从 100 条的 77.0% 掉到 1000 条的 37.1%；接一个 top-10 重排器（几十行 MLP）后回升到 68.4%，1060 事件尺度生成探针从 7/20 回到 18/20。
外部 KV 相对“直接贴原文”的价值在空间，不在质量。 第四季的文本孪生臂在 1040 条查询上与 KV 臂检索结果逐项相同（1040/1040），生成打平（10/20 vs 11/20），存储相差约 167 倍（含键口径）。
“不知道就说不知道”没有做出来。 第四季三条弃权信号（余弦阈值、softmax 置信度、绝对 logit）全部失败；即便是事后在测试集上作弊选阈值，J 上限也只有 0.044。对答案不存在的 251 条查询（171 兄弟 + 60 未知 + 20 被删），系统 100% 给出了数值。
值漏进键引发的漂移不是更新槽掉点原因，冻结平均池化头也吃不下非等权重。 第五季掩掉 value token 让更新槽键漂移下降 90.1%，但全库 R@1 纹丝不动（+0.0pp, 174/174）；同等位移下 vm (0.0968) 中性而随机删词 rm (0.0900) 暴跌 -9.1pp，证实查询对齐方向与值方向近乎正交。冻结头上强上 IDF 全军覆没（-3.4pp ~ -7.6pp），但事后配对检验显示 idf 显著优于随机置换 idfrand（全库 +2.8pp, p=0.00651），只是目标难题组不显著（+0.8pp, p=0.659）。真正的全库头号瓶颈是 OOD 后缀 新站/扩建（比其余三类低 11.3pp R@1 / 16.5pp R@10）。
纯 MaxSim 晚期交互在预注册协议下干净 FAIL，且 S2 的绝对水位差已定性为候选池差异。 第六季在固定 epoch 120、每臂 k=18 seed、同一全库候选池下，maxsim − mean_head = −3.06pp（−4.39σ, McNemar p=2.77e-11），门槛 +3.00pp 未动，不翻案；idf_head − mean_head = −0.12pp（p=0.616）。S2b 诊断确认 9.27% 与 D1b 的 35.38% 之差是候选池 2290 vs 120 造成的（K*=183 可复现 35.38%），不是训练失败或过拟合；因此 §7 条件臂 maxsim_qw 不启用——H1 成立时稀释效应根本未被测到，给不存在的病开药属于事后找理由。
硬件与基座

项目	说明
硬件	RTX 3060 Laptop，6 GB 显存；0 预算个人实验
运行方式	PLE-on-CPU，主要实验峰值显存 4.25–4.56 GiB
第一季基座	G:\gemma4_exp01_ple_share2：PLE 35→18 共享压缩，约省 2.12 GiB，纯文本 PPL 恶化 32.8%
无损对照基座	F:\gemma4_exp00_baseline：bf16，未压缩 PT
指令基座	F:\gemma4_E2B_it_textonly：由 google/gemma-4-E2B-it 砍除音视权重、保留文本权重与聊天模板
第二季合并模型	F:\gemma4_E2B_it_cls_merged：顶层 LoRA 睡眠巩固后按 W' = bf16(W + ΔW) 合并导出
第三～六季基座	F:\gemma4_E2B_it_textonly（未再合并权重；寻址器与重排器均为外部小模型，不碰基座权重）
模型权重不在本仓库中；报告与代码中的 F:\、G:\ 为作者本地路径示例。复现实验前需按报告准备对应的基座衍生版本并替换 --model-dir。

六季总览

阶段	核心问题	主要路线	关键结果	被证伪或留下的边界
第一季：自我证伪	固定容量神经矩阵能否零回放持续记事实且不伤旧知识？	双锚顺序 LoRA、Titans 风格快权矩阵、RLS 更新、混合键、熟悉度门	120 条内旧知识保留 18/18，但 fam 中位数升至 0.406，42/60 越过门限	同族实体 20/20 抄本体；hit & eos=25%；B1=5%
第二季：CLS 双系统	压缩到底背不背锅？事实与规则能否分工记忆？	三方单变量归因、4-bit KV 海马体、顶层 LoRA 睡眠合并	海马体 100 条仅 8.08 MiB；双系统 R=20/20、B1=19/20；合并后 RULE=10/10、RET=10/10	固定小软槽过拟合且摧毁拒答；env2 的 PREF 从 8/10 回退到 3/10
第三季：动态海马体	无原文海马体能否更新、删除、理解别名/指代并做真 2-Hop？	动态 CRUD、物理字节账本、别名门、对话指代、单槽隔离读出	UPDATE=20/20、硬删真释放 1.750 MiB；ALIAS/COREF/BRIDGE 均 20/20；隔离 2-Hop 20/20	多槽 KV 硬拼失败；cls_merged_v2 因过拟合弃用；开放域指代未测
第四季：学习型寻址与规模	规则路由换成学习型寻址后，规模上去还准吗？比原文强在哪？	InfoNCE 稀疏寻址 + 同族难负例、top-10 重排、文本孪生对照、1060 事件 CRUD	active=980，峰值 4.263 GiB；纯寻址 37.1% → 重排 68.4%；生成 7/20 → 18/20	弃权失败（251 条不可答 100% 作答）；paraphrase R@10=64.1%；更新槽掉点；重排加剧兄弟泄漏 3/171 → 13/171
第五季：值掩码、IDF 与后缀定位	更新槽掉点是旧值漏进键引发的漂移吗？冻结头上 IDF 能救难题后缀吗？	值掩码重键（base/vm/rm）、冻结头五臂 IDF（含 idfrand）、--match-cells 回归修复、事后配对检验	drift -90.1% 但 R@1 +0.0pp；证实值方向与查询近乎正交；idf 全库优于 idfrand（+2.8pp, p=0.00651）	值掩码假说证伪；冻结头 IDF 全输 base（-3.4 ~ -7.6pp），目标 hard 组对 idfrand 不显著；定位 OOD 后缀 新站/扩建 为全局头号瓶颈
第六季：MaxSim 预注册证伪	token 级晚期交互（MaxSim）能否在同池、同协议下显著打败 mean_head，解掉 OOD 后缀混淆？	S0 复现门、S0b 配对噪声探针、D1 曲线诊断、S1 token 特征抽取、S2 三臂主训练（mean_head/idf_head/maxsim）、S2b 池规模诊断	S0 PASS；S0b S0B_NOISE_DOMINATES；S1 零截断；S2 maxsim − mean_head = −3.06pp（p=2.77e-11）GATE FAIL；S2b 确认水位差为池规模（H1）	纯 MaxSim 假说证伪；§7 maxsim_qw 不启用；OOD 后缀问题未被解决，留待后续方向
第一季：先把三条路跑塌，再量出容量悬崖

第一季的正式标题是：试图让 Gemma-4 靠经历持续学习，最后把自己的高分拆穿了三次。

先被排除的三条路线

顺序 LoRA：早期双锚实验（Step 10–12）证明有教师锚点时可保住旧知识（Step 12 双锚 train-A 8/8、train-B 8/8、新留出 12/12、PPL +2.63%），但阶段 B 中段 A 仍一度被冲到 0/8 再拉回（“锚是恢复力不是免疫力”）；一旦无旧数据与教师锚点零回放写入，终评变成 23/24 恒答 B。
显式拒识：盲测中“熟悉实体但缺少所问属性”出现 16/16 全错，说明拒识绑在了实体名字上，没有绑定 (实体, 属性)。
外部证据账本：可以管住输出有效性，但 12 次撤销没有改变神经记忆摘要，也没有真正改变模型内部状态。
同时，早期矩阵实验定位到一个元凶：约 80% 的遗忘来自共享慢权 W_o 漂移。冻结慢权后，实验才聚焦到快权记忆本身。

19/20 高分如何被自己拆穿

v5.14 双视图矩阵曾在宽松口径下达到召回 19/20。随后用严格重打分器与预注册七门槛复核，结果只通过 1 门。只读键探针发现原先取问题末尾换行位置的键主要编码回答格式而不是实体身份；换成整段问句均值键后，区分无关旧知识 AUC 可达 1.0，但区分同族新实体 AUC 只有 0.605。

v5.28 与盲测收官

第一季最终的 v5.28 是混合键而非纯神经键（LEX=0.7 的确定性词袋投影占 70%），写入时使用了模板对比增强。在全新盲集 close_s1（44.9 分钟）上：

写入 40、80、120 条时，旧知识保留均为 100% (18/18)；但 ret fam 中位数依次为 0.160 / 0.294 / 0.406。
120 条时，42/60 条旧知识越过 0.40 门限，注入率由 0% 上升到 3.3%。
同族新实体 sib=20/20 全部抄本体答案；unknown any 泄漏 80%。
教过题第一行命中 75%，但正常吐出的 hit & eos 只有 25%；间接比较 B1=1/20 (5%)。
第二季：三方归因，CLS 双速记忆与睡眠巩固

三方单变量对照（压缩 PT vs 无损 PT vs 无损 IT）：三组在 120 条时的容量斜率几乎相同（悬崖不是压缩造成的）；压缩版独有 20% 分布外乱码；停机失灵主要归因于 PT 基座；三组从最后一层出口注入记忆时，B1 仍接近零。
KV 记忆的物理规律：Gemma-4 E2B 前 15 层（L0..14）独立存储 KV，顶层 L15..34 跨层共享。原始 KV 进入注意力层时，回忆与间接比较可达 10/10；4-bit KV 量化几乎无损（10/10），2-bit 直接崩溃；固定小软槽被改写测试揭穿为过拟合。
CLS 双系统闭环：
海马体（快系统）：100 条虚构事实编码为 CPU RAM 中的 4-bit 打包 KV，共 8.08 MiB（82.7 KiB/条），零反传、零原文保存；按实体边界加载单条后，R_plain=20/20、B1=20/20、SIB_leak=0/20。
新皮层（慢系统）：顶层 LoRA r=4 (L15..34) 学全局规则/偏好，按 ‖ΔW‖/‖W‖=1.766% 合并后，RULE=10/10、RET=10/10。
联测：R=20/20、B1=19/20、SIB_leak=0/20、SIB_abs=18/20。诚实边界：env2 的 PREF 由 8/10 回退至 3/10。
第三季：动态海马体、别名指代与真 2-Hop

动态 CRUD 与字节账本：原地清零覆写 UPDATE=20/20, leak=0（追加负对照崩成 5/10, leak=5/10）；硬删除 20 条真释放 1,835,136 B (1.750 MiB)；链式更新 v2→v3 为 +0 B 且 10/10；持久化审计 RAW_value_text_hits=0/15,509。
诚实审计与失败样本：concise_b1 引爆“是否”偏置（是:8 / 否:72）；修复 kv_map=None 误剥 bug；弃用因缺拒答锚点而摧毁 UNK_abs/SIB_abs 的 cls_merged_v2。
别名、指代与单槽隔离定律：受控别名门与双轮指代 20/20（误报 0/20）；真 2-Hop 中桥接实体从第一跳槽位解码，HOP_BRIDGE_OK=20/20。多槽 KV 硬拼失败（2-Hop 7/20，4 槽比较 3/10）；改为单槽隔离接力后，2-Hop 达 20/20（比较题计分 9/10，真实绑定与数学 10/10）。
第四季：学习型寻址、重排与增删改的规模边界

4.1 从规则路由到学习型寻址

冻结基座池化特征 + InfoNCE 训练 256 维投影头，难负例取同族全部 6 条事实；后缀增强后训练事实 360→1080（三期/四期/三号/新区/改建/东扩），与 val（二期/二号）、test（新站/扩建）不重叠。

配置	test exact	test para	test partial	sibling 混淆
topk=32	40.8%	19.2%	21.2%	13.8%
topk=128（val 选中）	40.0%	24.2%	31.2%	17.2%
topk=0（稠密，采用）	53.3%	41.7%	35.0%	15.9%
选型陷阱记录：val 上 topk=128 只高 0.6pp（噪声），test 上却差 15pp；最终采用稠密投影并明确声明验证集已用尽，诚实检验改用未参与选型的 stream 家族。

4.2 规模曲线与 top-10 重排

纯寻址（tau=0）exact R@1 从 100 条 77.0% 掉到 200 条 69.5%、1000 条 37.1%（para: 55.0% → 44.0% → 21.3%），但 1000 尺度 exact R@10 仍有 90.5%（para 61.5%）。接 top-10 MLP 重排（[q*f, |q−f|]）后：

尺度	题型	无重排 R@1	重排后 R@1	查询数
600	exact / para	48.7% / 29.4%	76.0% / 58.1%	520 / 520
1060	exact / para	37.3% / 21.3%	68.4% / 45.9%	980 / 980
生成探针 @1060 从 7/20 升至 18/20（oracle 全程 20/20）。峰值显存 4.263 GiB，耗时 321.6 s（write 0.26 s / update 0.18 s / delete 0.0006 s）。

4.3 文本孪生对照

同寻址器、同流、同参数，检索逐项相同（1040/1040），生成打平（10/20 vs 11/20）。存储：值口径 92.8 KB vs 49 B（≈1900 倍）；含键口径 93.9 KB vs 561 B（≈167 倍）。

4.4 增删改（1060 事件，active 980）

更新：年龄匹配后 exact R@1 为 55.6% (n=54) vs 71.4% (n=676)，差 −15.9pp（p=0.014）；oracle 答新值，确认问题在键侧（机制留待第五季检验）。
删除：存储层 0/20 召回 / 0/20 残值泄漏；行为层 20/20 均返回另一个实体的同属性数值。
4.5 弃权三连与 hinge 四变体（全部失败）

余弦阈值（test 正确接受率 41.9% → 1.6%）、softmax 置信度（48.8% → 11.3%，unknown 误接受 30%）、绝对 logit（事后作弊选阈值 J 天花板仅 0.044）。
hinge 四变体在流内探针全为 12/171（关掉 hinge 的纯 CE 也能达同级离线水平），按预注册止损放弃。
第五季：值掩码重键、冻结头 IDF 与 OOD 后缀瓶颈

第五季直接检验第四季留下的“更新槽掉点”悬案，并尝试用零训练成本的 token 级加权修复检索。全部实验在 results_s4/stream_v2_kv_rerank/checkpoint_latest.pt（active=980、1960 条 exact+paraphrase 查询）上完成。

5.1 S5a：值掩码重键（H1 机制成立、因果证伪）

检查确认全部查询均不含 ASCII 数字（单侧掩码即足够）。三臂对比：base（原键）、vm（剔除 value span 重键，零额外字节）、rm（随机删除等量 token 负对照）。

一致性与审计：cos(recomputed unmasked, stored) median=1.0000000, min=1.0000000 (n=980)；keep_ratio mean=0.7483, min=0.6111；"fallbacks": []；s5_exp03 审计 PASS。
机制成立：40/40 更新槽 drift_vm < drift_base（中位数 0.0126 → 0.0012，−90.1%）。
因果证伪：全库 R@1 完全持平（base 0.2934 → vm 0.2934, +0.0pp, fixed 174 / broke 174），R@10 微降（0.7796 → 0.7577）；更新子集 base→vm 为 −1.2pp（5/6, McNemar p=1, 95% CI [−8.8, +7.5]）；匹配 gap 为 +9.8pp → +10.1pp。VERDICT: FAIL_key_drift_hypothesis_falsified（G1/G3 FAIL, G2 PASS, G4 因 sibling leak n=0 改记 N/A）。
正交性几何发现：cos(key_base, key_vm) 中位 0.90322（位移 0.0968），base vs rm 中位 0.91003（位移 0.0900）。几乎相同的位移幅度，结果却是 +0.0pp vs −9.1pp——说明查询对齐方向与值 token 变化方向近乎正交；drift_base (0.0126) 仅为 vm 总位移的 1/8。
5.2 静默 bug 修复与残留缺口分层

工具审计：发现 s5_exp02_compare_rekey.py 的 --match-cells type,age,attr 静默读了缺失的 'attr'（实际键为 'gold_attr'），导致 attr 退化为常量。现已改为显式别名表 + 缺失/恒定即抛错，并补回归测试 s5_test_match_cells.py（21 项全过）。
排除属性混淆：按真实 type × age_bucket × gold_attr 硬匹配（updated_cells=26, no_ctrl=0, kept=80/80），base 更新 gap 为 +10.0pp（0.2000 vs 0.2995），vm 为 +10.6pp（0.1875 vs 0.2936），rm 为 +3.4pp（0.1625 vs 0.1969）；11 个有更新属性中 9 个掉点。
排除 600-+ 桶内年龄混淆：80 条更新查询分布为 600-+ 桶 70 条、300-599 桶 10 条；在 600-+ 内更新槽中位年龄反而更年轻（778.0 vs 834.5），且是整条排名分布后移（R@1 0.1857 vs 0.2993, R@10 0.6429 vs 0.7820, med_rank 6.0 vs 3.0）。
定位全局头号瓶颈——test-only OOD 后缀 新站/扩建：错例中 same_core=0.0%, same_p2=0.0%（不是同名核心兄弟撞车，而是跨实体的 X新站 → Y新站 撞车）。在大样本未更新查询（n=1880）上：
hard(新站+扩建)（n=746）：R@1=0.2292（新站 0.2043, 扩建 0.2540），R@10=0.6863
rest(二号+二期+无后缀)（n=1134）：R@1=0.3422，R@10=0.8510（差 −11.3pp R@1 / −16.5pp R@10）
更新槽后缀分层（事后探索 / hypothesis-generating）：新站+扩建 在更新槽占 44/80 (55.0%) vs 未更新 39.7%（约解释 2.0pp）；分层后 新站+扩建 R@1 从 0.229 → 0.091（exact 0.308 → 0.182, para 0.150 → 0.000 [0/22], R@10 0.686 → 0.523, med 4.0 → 9.5, slot 置换 p=0.0536）。易后缀（n=36, 18 槽）总 R@1 持平（0.342 vs 0.333），但 exact R@1（0.425 → 0.333, −9.2pp）与 R@10（0.851 → 0.778, −7.3pp）仍偏弱，不能断言易后缀完全无劣势。
5.3 S5b：冻结头五臂 IDF 加权池化（VERDICT: FAIL）

--idf-source stream（980 条在库事实，distinct tokens=103；因单数字分词，IDF 给值 token 权重占比 0.258 vs mean-pool 0.252，仅 +0.6pp）。[replication] 1.00000002、[consistency] 1.0000000。

臂	相对 base 位移 (1-cos)	总 R@1 (n=1960)	总 R@5	总 R@10	hard R@1 (n=746)	rest R@1 (n=1134)
base	0.0000	0.2934	0.6423	0.7796	0.2292	0.3422
vm	0.0968	0.2934 (+0.0pp)	0.6296	0.7577	0.2172	0.3510
idf	0.0479	0.2597 (−3.4pp)	0.5755	0.7464	0.2064	0.2963
idfrand	0.0422	0.2316 (−6.2pp)	0.5740	0.7398	0.1997	0.2575
vmidf	0.1595	0.2173 (−7.6pp)	0.5423	0.6959	0.1810	0.2443
预注册门槛 I1/I2/I3/I5 FAIL、I4 PASS（仅因 hard 跌得比 rest 少），VERDICT: FAIL。

事后配对检验（s5_exp05_posthoc.py，post-hoc）：

idf vs idfrand：全库 idf 显著优于随机置换 +2.8pp（225/170, McNemar p=0.00651, 95% CI [+0.8, +4.8]），但目标 hard(新站+扩建)（n=790）上不显著（+0.8pp, p=0.659）。
vmidf vs idf：叠加上 vm 后额外暴跌 −4.2pp（104/187, p=1.31e-06, 95% CI [−6.0, −2.6]），呈超加性分布错配税（hard 上 −2.4pp, p=0.0475）。
updated-gap 分解：idf 下 gap 缩至 +0.7pp 主要是 matched 对照塌了 −5.5pp（0.2995 → 0.2449），updated 仅 +3.7pp（p=0.453）；vmidf 下 updated 甚至跌了 −2.5pp。
注：早期 exp04 运行日志中曾有两处纯打印 bug（lowest/highest-weight 排序打反/重复；[idf mass] 对照值误打为 keep_ratio=0.748 而非 1−keep_ratio=0.252），已在封版 s5_exp04_idf_pooling.py 中修复。

第五季的可保留结论

冻结等权平均池化头无法吸收非等权改动，不再打补丁。
全局固定权重（如 IDF）天生两头挨打：在 @600 同核兄弟探针上需要保留后缀区分兄弟，在 @1060 跨实体全库检索上又需要压制 OOD 后缀避免撞车。
第六季（S6）转向新训练的 pairwise token 级 late-interaction（MaxSim），并评估 K ∈ {10, 50, 100, full}（覆盖 hard 后缀 R@10=0.6863 的召回天花板），以 3 seed 与 S0 复现门为硬约束——结果见下一节：该路线在预注册协议下被证伪。
第六季：MaxSim 晚期交互的预注册证伪（S0 → S2b）

第六季的预注册目标（S6_PREREG.md）：用 token 级 late-interaction MaxSim（d=128）替换 mean-pool cosine 单向量寻址器，在同一候选池、同一协议下与 mean_head、idf_head（条件臂 maxsim_qw）做配对比较，硬门槛为 maxsim − mean_head ≥ +3.00pp 且 McNemar p<0.05。全季结论先行：主假说 FAIL，§7 条件臂不启用，OOD 后缀问题未被解决。

6.1 S0 复现门 PASS，S0b 配对路线止损

S0：seed 20261228 逐位复现生产基线（+0.00pp），PASS；但同时暴露单臂训练噪声极大（exact sd=4.21pp）。
S0b（10 seed，--pool {mean,last}，s0b_report.json）：S0B_NOISE_DOMINATES。exact（n=120）unpaired sd 4.21pp vs paired sd 5.33pp（ratio 1.27，mean delta −28.83pp, 10/10）；paraphrase ratio 0.99；partial_name ratio 1.19。两个不同结构的头共享 seed 并不能降低差值方差，配对路线作废。
6.2 D1 曲线诊断与 §6.4 协议修订

阈值悬崖假说证伪：sib <= 0.05 tier 1/0 硬切几乎没触发（d1_report-2.json 中 8/10 seed epochs_over_tier=1，chosen val_sib 为 0.000–0.017）；软惩罚 λ sweep（0.0–20.0）各值结果逐位相同。
val 选模型不可靠：val（59.67%）与 test（39.72%）差 19.95pp，按 val 挑最高 epoch 引入约 3.75pp winner's curse；F3 trailing window 平均（10/20/40/60）把 val_mean 降到 54.64–55.07% 且抬高 val_sd，弃用。
split_half 审计：固定 epoch 120 时 n_items=421 给出 sd_observed=2.25pp（r=0.5744, reliability=0.7296, sd_true=1.92pp, sd_meas=1.17pp）；分母审计确认 n_pos=320（120/120/80），0 negative hits，且 2.25 × 421/320 = 2.96pp 精确对上。interleaved（r=0.285）与 contiguous（r=0.590）split 的差异在 n=10 采样噪声（SE≈0.32）内，用 split_half 降 k 的捷径被拒。
§6.4 定案：取消 val early stopping，改用固定 epoch 120（test_sd 从 4.71pp 降到 2.96pp，−37%；基线 mean_head test R@1 从 39.72% 变为 35.38%，须按新协议重训）+ 每臂 k=18 seed（se=0.99pp, +3pp = 3.04σ）。
6.3 S1 Token 特征抽取全绿

s6_exp01_extract_token_features.py（F:\gemma4_E2B_it_textonly 经 s3_exp03_alias_2hop.load_e2b_ple_cpu PLE-on-CPU 加载，dim=1536, float16, layer=-1, max_tokens=28, max_query_tokens=32）：

Facts 2290 行（41,746 tokens，均值 18.23，max 23，0.0% 截断，122.4 MiB）；Queries train 1260 / val 319 / test 421 / stream 3545（max 24，全部 0.0% 截断）。
总耗时 1424.2 s（23.7 min），峰值显存 4.26 GiB，problems: []（s1_tokfeat_manifest.json）。
抓出并堵死静默 bug：s1_facts_tok.npz 行序与 jsonl 行序 2290/2290 全错位，改为按 slot_id → NPZ row 映射 + 零训练余弦 join 校验（train R@1 0.333% vs chance 0.044%，7.6×）。
6.4 S2 三臂主训练：GATE FAIL（反向显著）

s6_exp02_train_maxsim.py（lr=0.001, proj_dim=128, batch_size=32, epochs=120, idf_buckets=4096；固定 epoch 120、每臂 k=18 seed、test 正样本 n=320，全库 2290 候选池；s2_maxsim_report.json）：

臂	test R@1 均值	sd	sem	test R@10 均值	单次耗时	VRAM
mean_head（基线）	9.27%	2.00pp	0.47pp	33.19%	24.4 s	0.92 GiB
idf_head（频率对照）	9.15%	1.71pp	0.40pp	33.77%	27.9 s	0.92 GiB
maxsim（治疗臂）	6.22%	1.65pp	0.39pp	29.84%	240.5 s	0.87 GiB
正式门槛判定（vs mean_head，18 seed 配对）：

对比	ΔR@1	sem	σ	McNemar b/c	p	结论
idf_head − mean_head	−0.12pp	0.22pp	−0.56σ	68 / 75	0.616	无显著差异
maxsim − mean_head	−3.06pp	0.70pp	−4.39σ	261 / 437	2.77e-11	GATE FAIL（反向显著）
18 个 seed 里 maxsim 有 13 个低于 mean_head，最低 −8.75pp；训练耗时为基线 10 倍。按预注册硬门槛（≥ +3.00pp 且 p<0.05）记账：干净 FAIL，不是噪声淹没。

6.5 S2b 诊断：26pp 水位差定性为候选池差异（H1）

S2 绝对水位（mean_head 9.27%）与 D1b 固定 epoch 120 的 35.38% 差 26pp。s6_exp02b_diagnose_gap.py（含 --self-test 合成台验证；修了 --arms 按字符遍历、maxsim 静默跑 mean_head、K* 二分求解三个真 bug）在实机上给出：

H1 池规模 SUPPORTED：S2 在全库 2290 候选池检索，D1b/S4 在本 split 120 候选池检索。POOL CURVE（3 seed，median rank 20，K=120 时 E[R@1]=42.56%，K=2290 时 10.52%）显示 K*=183 可复现 35.38%（E=35.45%，K=184 降到 35.36%，区间已 bracket）。
H2 过拟合 not supported：epoch sweep（3 seed）test R@1 从 epoch 0 的 0.00% 单调升到 epoch 120 的 10.52%（+10.52pp），无崩盘。
H3 recipe not needed。S4 trainer 的 eval 循环经 grep 确认池大小为读出而非假设；K=2290 端点退化回 R@1，rank 抓取无误。
S2 的 FAIL 不翻案：−3.06pp 是同一候选池、同一协议、18 个配对 seed 上的相对比较（p=2.8e-11），门槛 +3.00pp 没动。H1/H2 只影响“9.27% 和 35.38% 能不能相提并论”，不影响“maxsim 打不过 mean_head”。H1 成立意味着稀释效应根本未被测到，此时启用 §7 maxsim_qw 属于给不存在的病开药；故 §7 不启用，第六季就此结案归档（详见 S6_S2B_DIAGNOSE.md）。

第六季的可保留结论

实验纪律层面：预注册 → 止损（S0b）→ 协议修订（§6.4）→ 主实验（S2）→ 诊断（S2b）的归因链条完整，主假说被干净证伪且不挪门槛。
架构层面：当前这版纯 MaxSim（d=128、固定 epoch 120 配方）稳定且显著地不如 mean_head，且慢 10 倍；冻结头 IDF 在新训练头上同样无增益（−0.12pp, p=0.616）。
未解决：OOD 后缀 新站/扩建 混淆仍在；弃权（“不知道就说不知道”）仍未做出来。后续候选方向（未预注册，仅记录）：稠密向量 + 显式字面/N-gram 混合寻址、独立的实体-属性存在性判别、扩大 benchmark 解除 n=320 噪声墙。
仓库结构与报告

text

gemma4-continual-learning/
├── season1/   # 第一季：自我证伪、容量悬崖与早期双锚 LoRA 实验
├── season2/   # 第二季：三方归因、CLS 双系统与睡眠巩固
├── season3/   # 第三季：动态海马体、CRUD、别名指代与真 2-Hop
├── season4/   # 第四季：学习型寻址、top-10 重排、文本孪生对照与流式数据
├── season5/   # 第五季：S5a 值掩码、S5b 冻结头 IDF、回归测试、轻量 JSON 与 per-query jsonl
├── season6/   # 第六季：S6_START_HERE.md、S6_PREREG.md、S6_S2B_DIAGNOSE.md、
│              #   s6_exp01_extract_token_features.py、s6_exp01a_dump_curve.py、
│              #   s6_exp02_train_maxsim.py、s6_exp02b_diagnose_gap.py、
│              #   s0_report.json、s0b_report.json、d1_report.json、d1b_audit.json、
│              #   s1_probe.json、s1_tokfeat_manifest.json、s2_maxsim_report.json
├── .gitignore
├── LICENSE
└── README.md
第六季的特征文件（*.npz）、checkpoint（*.pt）与 per-seed 中间 JSON 不入库：前者可由 s6_exp01_extract_token_features.py 重跑生成，后者已汇总进 s2_maxsim_report.json（含 per-seed hits）。复现 S2b 时需本地保留 S4 的 exp02_metrics_aug_dense.json 供 [1] 读取池规模参考。
