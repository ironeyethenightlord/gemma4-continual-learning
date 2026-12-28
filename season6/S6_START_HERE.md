# S6 起点：先过 S0 复现门

> 状态（2026-12-28）：**S0 = PASS。S0b = `NOISE_DOMINATES`。D1 + D1b 已完成，F1/F2/F3 全证伪。**
> **协议已修订（`S6_PREREG §6.4`）：固定 epoch 120、取消 val 选模型、每臂 18 seed。S1 提取脚本已交付。**
> 结果见 `S6_S0_RESULT.md` / `S6_S0B_RESULT.md` / `S6_NOISE_PLAN.md`。

---

## 0. 你的实际布局（从 `tree.txt` 读出来的，已按它校准脚本）

```
G:\
  s4_exp02_train_addresser.py            <- 脚本平铺在卷根
  season4\data\s4_facts_aug.jsonl       <- 数据在 season4\data\，还在
  season4\data\s4_queries.jsonl
  results_s4\exp02_metrics_aug_dense.json   <- S0 的比对基准
  results_s4\exp02_features_aug.npz         <- 训练用的特征缓存
  results_s4\exp02_features_aug_meta.json   <- 可能直接记着用了哪份 facts
  results_s4\exp02_addr_aug_dense.pt
  results_s5\posthoc_idf.json
  ...另有约 149 个 QG01_* / step* / S2_* 目录
```

**关键点：这三样东西在三个不同文件夹里**，所以「找一个 repo 根」这个思路本身是错的。脚本 v3 改成**每个文件独立按名字解析**（cwd + 4 层父目录 → 常规子目录 → 深度 ≤3 的有界搜索），然后在表格里逐个报出找到的位置。你什么都不用配。

顺带**撤回**我上一轮的一个说法：我说过「`season4/data/` 已不存在，必须显式传 `--facts`」。那说的是 GitHub 上重构后的仓库；**你盘上 `season4\data\` 是好的**，训练器默认路径能用。显式传只是保险。

还有一条：`results_s4\exp02_features_aug_meta.json` 在。如果它记了 facts 文件名 / split 计数 / 模型目录，那「aug 还是 plain」这个问题就**不用阶梯试，直接读**。`--preflight` 会把它打印出来。

---

---

## 1. 当前状态：S0b 判噪声主导，S6 推迟

**配对设计已证否**（ratio ≈ 1，同 seed 配对不降噪）。现在关闭 MaxSim，先治训练噪声，方案见 **`S6_NOISE_PLAN.md`**。

三步：**D1 诊断**（已写，约 6 分钟）→ D2 三个修法各 10 seed → D3 判 `pooled sd ≤ 1.5pp`。

```powershell
python s6_exp01a_dump_curve.py              # 干跑：只验锚点 + 生成注入副本，不训练
python s6_exp01a_dump_curve.py --run        # 5 seed，约 6 分钟
```

D1 用**注入式仪器**：不改你的 trainer，生成一份带逐 epoch 记录的副本（`results_s6\_d1_patched_trainer.py`），并**用 S0 的 best_epoch 与 test R@1 做忠实性断言**——对不上就硬中止。

两条规矩写进代码了：所有排序只用 val，test 曲线只出现在标着 `[DIAGNOSTIC]` 的列里；测试里有一条专门把 test 全部翻转再跑，确认推荐不变。

---

---

## 1ter. 现在这一步：S1 逐 token 特征提取（2026-12-28 交付，已按源码接死）

`GemmaFactEncoder(model, tok, device='cuda:0', group_size=32)`，脚本**硬绑定**，没有任何猜绑定的 fallback。

**模型加载不自己写。** 之前那版 `from_pretrained` + `model.to(device)` 把 PLE 一起塞进显存，6 GB 直接 OOM。现在脚本**只调 S4 的 loader**，PLE-on-CPU 的摆法完全沿用你盘上那份：

```
[loader] s4_stream_memory.load_e2b_ple_cpu(device, model_dir)
[loader] order: REORDERED -- loader returned (tok, model)
```

`load_e2b_ple_cpu` 返回的是 **`(tok, model)`**，与直觉相反。脚本现在**不假设顺序**：先看哪个是 `nn.Module`（或带 `forward`/`parameters`），两个都判不出就用 `tok("x")` 探一次——真 tokenizer 会回 `input_ids`，模型拿字符串会 `TypeError`。判错了会重排并打印 `REORDERED`，顺序写进 binding 的 `model_loader`。两个都判不出来就**明确报错**，不再让 `TypeError: must be Tensor, not str` 在编码器深处炸。

按 `load_model_and_tok / load_encoder / load_model / build_encoder / ...` 的名字顺序找，找不到就**列出模块里所有 callable + 签名**然后停（不会退回自己加载）。名字对不上时用 `--loader-func` 直接点名，一步搞定。

**默认只 import 库模块 `s4_stream_memory`**。`s4_exp02_extract_features.py` 是脚本，import 它会把 top-level 代码跑一遍，所以不默认导入；真要用就 `--loader-module s4_exp02_extract_features`，脚本会提醒你这个副作用。诊断用 `--print-loaders`（1 秒，不加载模型）：

| | 做法 |
|---|---|
| fact | `text = "<bos>" + rec["sentence"].strip() + "\n"` → `tok(text, add_special_tokens=False)` → **`model.model(input_ids=ids, use_cache=False).last_hidden_state[0]`** |
| query | 直接调 `GemmaFactEncoder.encode_query(q["text"])`，返回 2-D `[T, 1536]` |
| 文本来源 | fact = `rec["sentence"]`，query = `rec["text"]`；**缺字段直接报错，不拼不猜** |

**为什么不用 `encode_fact`**：它默认 `use_cache=True` 并做 KV 4-bit 量化，而 S6 只要 `hidden`。脚本复刻它那四行、只把 `use_cache` 关掉——输出逐位等价，省掉量化开销和显存。绑定行会打印 `use_cache : False`。

### 冒烟（1 分钟，先跑这个再全量）

```powershell
python s6_exp01_extract_token_features.py --smoke --splits train,val,test,stream --model-dir "F:\gemma4_E2B_it_textonly"
```

`--smoke` = `--run --limit 32`，末尾 `SMOKE SUMMARY` 给：`[T, 1536]` 的 shape、pre-cap token 长度 p50/p90/p99/max、**精确截断率**（pre-cap 长度 > cap，非上界）、每 split 是否非空、go/no-go 三条。

**fact 截断率 > 5% 就先抬 `--max-tokens` 再开全量**——字节账和 MaxSim 成本都随它线性涨，这个决定必须在全量前做完。

全量 = 同一条命令去掉 `--smoke`。

### probe（改完仍会先跑这个）

```powershell
python s6_exp01_extract_token_features.py --probe --model-dir "F:\gemma4_E2B_it_textonly"
```

`[1]/[2] text field` 必须显示 `'sentence'` / `'text'` **present**；`[2] split check` 必须含 `stream`；`[0]` 里 `s4_stream_memory.py` 必须 OK。

### 输出

```
results_s6\s1_probe.json                  probe 记录
results_s6\s1_facts_tok.npz               ids / lens / vecs(fp16) / pre(截断前长度)
results_s6\s1_queries_<split>_tok.npz     train, val, test, stream
results_s6\s1_tokfeat_manifest.json       dim / layer / 截断率 / 字节账 / 绑定 / 来源 sha
```

**存原生维度（`--proj-dim 0`）**：128 维随时能线下投，投进去拿不回来。1536 维下 980 槽 ≈ 41 MiB（临时文件），投到 128 维约 3.4 MiB。

## 1quater. S2：三臂同协议训练（2026-12-28 交付）

读完 `s1_tokfeat_manifest.json` 的真实形状：**facts 2290 条（平均 18.2 token）、train 1260 / val 319 / test 421（320 正 + 101 负）、dim 1536、零截断、S1 跑 1424 s、峰值 4.26 GiB。**

| 臂 | 打分 | 说明 |
|---|---|---|
| `mean_head` | token 均值 → `Linear(1536,128)` → L2 → 点积 | **新协议重训基线**，不是 S4 旧权重 |
| `idf_head` | 同一段代码，token 按频率加权后再池化 | 回答「MaxSim 是不是只是频率加权」 |
| `maxsim` | `Linear(1536,128)` → 逐 token L2 → `Σ_i max_j(q_i·d_j)` | 晚期交互 |

三臂**只有打分函数和池化权重不同**，loss、优化器、batch、epoch、seed 列表全部相同。

### 冒烟（先跑这个）

```powershell
python s6_exp02_train_maxsim.py --probe                                      # 5 秒，不训练
python s6_exp02_train_maxsim.py --smoke --device cuda:0                      # 1 seed x 3 epoch
```

`--smoke` 会额外打印 **PROJECTION**：按实测速度外推到 3 臂 × 18 seed × 120 epoch 要多久。太长就说，**不要偷偷减 seed**——k=18 是让 +3pp 等于 3σ 的那个数。

### 全量

```powershell
python s6_exp02_train_maxsim.py --run --device cuda:0 --resume
```

约 54 次训练。`--resume` 跳过已存在的 `s2_<arm>_seed<seed>.json`，中断了重跑同一条命令即可。

### 硬规矩（写死在代码里）

- **固定最后一轮**，没有早停、没有 val 选模型。
- **test 只在最后一轮读一次**，全程不参与任何选择。
- 判定：`maxsim − mean_head ≥ +3.00 pp` **且** McNemar `p < 0.05`。脚本自己算并打印 PASS/FAIL，`+3pp` 达不到就写「+3pp 事先定好，不挪」。

### idf_head 的边界

IDF 是**在哈希 token 簇上**算的（4096 桶，`df` = 含该桶的 fact 数），因为 npz 里只有向量没有 token id。**这不是 S5 的 tokenizer 级 IDF**，报告里明写了。它只回答一个问题：MaxSim 的增益是不是频率加权。

## 1ter. S2 结果 + S2b 诊断（2026-12-28 交付）

S2 按 `§6.4` 判 **FAIL**：`maxsim − mean_head = −3.06 pp`（−4.39σ，McNemar b/c 261/437，
`p = 2.8e-11`，门槛 +3.00 pp）。`idf_head − mean_head = −0.12 pp`（`p = 0.616`）。
**判定不动，本文件不翻案。**

红灯：S2 的 `mean_head` 只有 **9.27 %**，D1b 固定 epoch 120 打出来是 **35.38 %**，差 26 pp。
先查这个，再决定「结案归档」还是「按 `§7` 启用 `maxsim_qw`」。

```bat
python s6_exp02b_diagnose_gap.py --self-test                                   :: 1 秒，纯数学
python s6_exp02b_diagnose_gap.py --seeds 3 --pools 5,10,20,50,120,240,480,980  :: 约 1 分钟
```

规则先定后看数：**H1 池规模**（`10 ≤ K* ≤ 200` 能复现 35.38 %）、**H2 过拟合**
（epoch 120 比 epoch 0 掉 > 0.5 pp）、**H3 recipe 差异**（前两者皆否）。
`K*` 是阶梯区间不是标量，脚本会同时打印 `E[K*]` 与 `E[K*+1]`，且 `K* < 10` 不算支持 H1。

这个脚本**不跑 maxsim**：`PooledHead` 没有晚期交互分支，`--arms maxsim` 直接报错退出，
而不是把 `mean_head` 顶着 `maxsim` 的名字跑一遍给你一个看起来像真的数。

细节与三种结论分别意味着什么：见 `S6_S2B_DIAGNOSE.md`。

## 1bis. 已完成的 S0b（留档，约 18 分钟）

```powershell
python s6_exp00b_paired_probe.py --run --n-seeds 10
```

结果：`S0B_NOISE_DOMINATES`，paired sd 5.33pp。见 `S6_S0B_RESULT.md`。

S0 已经过了，但那 10 个 seed 量出 exact 的 **sd = 4.21pp**，而 S1 要检测的效应只有 **+3pp**——噪声比效应大，S1 按原判据读不出来。S0b 用训练器自带的 `--pool {mean,last}` 做同 seed 配对，测差值 sd 降到多少：

| paired sd | 处置 |
|---|---|
| ≤ 1.5pp | S1 按配对设计开工 |
| 1.5–3.0pp | 还要扩 test 集，重定 n |
| ≥ 3.0pp | **S6 推迟**，先解决测例规模 |

`last` 只是占位对照臂。这个探针测的是**协议噪声**，不能用来支持或反对 late-interaction。

---

## 1bis. 历史命令（已完成，留档）

```powershell
# 0) 路径自检：脚本自己找 season4 的文件，平铺/子目录都行
python s6_paths.py

# 1) 环境自检：逐个列出需要的文件，缺什么直接说——先跑这个
python s6_exp00_s0_reproduce.py --preflight

# 2) 干跑：只打印命令，不训练
python s6_exp00_s0_reproduce.py

# 3) 实跑 10 个 seed（约 8 分钟，一次同时给出「能否复现」和「噪声底」）
python s6_exp00_s0_reproduce.py --run --n-seeds 10
```

或者一条：

```powershell
powershell -ExecutionPolicy Bypass -File s6_run_s0.ps1 -NSeeds 10
```

**已在你机器上实测：10/10 artifact 全部定位，layout OK。** 每个文件独立解析（含 `season4\data\`、`results_s4\` 这类常规位置）。真找不到才需要：

```powershell
set S6_DATA_DIR=G:\gemma4_lab
python s6_paths.py --repo G:\gemma4_lab
```

产出：`results_s6/s0_<ladder>_seed<seed>.{pt,json}` + **`results_s6/s0_report.json`**（把这个文件贴回来就够）。

**若 `--preflight` 说 feature cache 缺失**，先建一次（约 1 分钟，之后复用）：

```powershell
python s4_exp02_extract_features.py --augment-train --out results_s4\exp02_features_aug.npz
```

⚠️ 注意 `--aug-facts-out` 的默认值仍是 `season4/data/s4_facts_aug.jsonl`，那个目录已不存在。若它写失败，显式加：

```powershell
  --aug-facts-out s4_facts_aug.jsonl --aug-queries-out s4_queries_aug.jsonl
```

---

## 2. S0 在比什么（口径必须钉死）

比对目标是**地址器自己的静态 test 分**，读自 `season4/exp02_metrics_aug_dense.json`：

| type | 参考 R@1 |
|---|---|
| exact | **0.5083** |
| paraphrase | **0.3667** |
| partial_name | **0.3625** |
| sibling_confusion | 0.15 |

**不是** 59.2 / 42.5 —— 那是**重排器**的指标，我在此前的归档里混用过，已在 `S5_RESULT.md §4` 勘误。用错基准会让 S0 恒假通过。

门槛：每类 |Δ| ≤ 1pp，兄弟混淆 |Δ| ≤ 2pp。

---

## 2bis. 配方已全部销号：没有阶梯要试了（2026-12-28 修订）

`--preflight` 的实测输出把最后一个悬念也解掉了。**`exp02_features_aug_meta.json` 里 `splits.train.facts = 1080`**，而只有 `s4_facts_aug.jsonl` 的 train 是 1080（`s4_facts.jsonl` 是 360），两者 val/test/stream 完全相同。→ **aug 确认，plain 那一档直接删掉。**

现在三样都已落地，S0 是**单一配置**，不再盲试：

| 未记录项 | 定法 |
|---|---|
| `--topk-list` | `per_config_val` 的 key 只有 `['0']` → 显式传 0（dense only） |
| facts/features | meta 的 `splits.train.facts = 1080` → aug 对 |
| seed | **测**，10 seed 扫描，顺带出噪声底 |

meta 现在当**权威**用：`splits.train.facts` 跟实际 facts 文件的计数不一致就硬失败，不静默回退——数据被换过还跑 10 个 seed 是纯浪费。sha256 也会去比对 npz / facts / meta 自身，报出它到底覆盖哪个文件。

### 上一版的推测（已被上面的实测取代，留档）

我上一版让你按「default → topk_list_0」的阶梯盲试。**不用试了。** 参考 json 自己留了指纹：

```
per_config_val 的 key = ['0']
```

训练器默认候选阶梯是 `[32, 128, 0]`，三个都训再按 val 选最优。只有单个 `'0'` 说明当时**显式传了 `--topk-list 0`**（dense only）。`elapsed_sec 49.3` 也符合单配置（三配置约 3 倍）。

→ **架构不是自由参数。未记录的只剩两样：seed、以及 facts/features 用的是 aug 还是 plain。**脚本现在自动读指纹定 `--topk-list`，只对这两样做阶梯。

顺带一个实测数字：`s4_facts_aug.jsonl` 的 train 是 **1080** 条，`s4_facts.jsonl` 是 **360** 条；val/test/stream 两者完全相同（90/120/1000）。所以两个 facts 文件的 test 指标**可比**，阶梯试探是安全的——不会因为换了 split 而把差异读错。

## 3. 为什么 S0 卡在 MaxSim 之前

`exp02_metrics_aug_dense.json` **没有记录 seed**（trainer 默认 20261228），也没有记录是否走过 `--topk-list`。也就是说**产出生产 checkpoint 的那次训练，配方是不完整的**。

S6 的每一个结论都是"A 比 B 好 X pp"。如果基线本身在未记录的配方下有 ±X 的不确定性，那所有比较都是无根的。所以 S0 干两件事：

1. **定配方**：先跑 default，不过关再按 `--variants` 顺序试 `topk_list_0`，直到复现。
2. **量噪声**：跑 3 个 seed，看 mean-pool 头的自然波动有多大。

**第 2 点是 S5 没做过的事，而且它现在是主要产出。** 地址器在预计算特征上训（无 transformer 前向），单次约 50 s，所以 10 seed 只要 8 分钟。n=120 的 test 上 **1 个样本 = 0.83pp**——如果跨 seed 的 sd 就有 1.5pp，那「+3pp 且 p<0.05」只是 2σ，等于抛硬币。这个数不测出来，S1 的结论没法读。 S5 的 treatment 是确定性的，不需要 seed；S6 要训一个新头，必须知道噪声底。如果光 mean-pool 头跨 seed 就能摆 >1pp，那 S1 的 "+3pp 且 p<0.05" 门槛在这个样本量下没有意义，**必须先把门槛抬起来再写代码**——脚本会自动判 `S0_PASS_BUT_NOISY` 并明确说这件事。

预设的三种判定：

| 判定 | 含义 | 下一步 |
|---|---|---|
| `S0_PASS` | 复现，且 exact 跨 seed **sd ≤ 1.5pp** | 保持 +3pp，写 `s6_exp01_extract_token_features.py` |
| `S0_PASS_BUT_NOISY` | 复现，但 sd > 1.5pp | **先改 S6_PREREG §6**（门槛 = max(3, 2·sd)），记为预注册修正，再写代码 |
| `S0_PASS_NO_NOISE_ESTIMATE` | 只跑 1 seed、落在 ±2pp | 临时通过，**必须**补到 ≥10 seed |
| `S0_FAIL` | 任一 type \|mean−ref\| > 1pp | **S6 作废**，查配方漂移（脚本会打印阶梯与 config） |

判据用 **\|mean − ref\|**，不是「最接近的那个 seed」——后者在 10 seed 下对任何目标都会"接近"。

---

## 4. S0 通过后的路线（预注册 §8）

| 序 | 脚本 | 干什么 | 门槛 |
|---|---|---|---|
| S1 | `s6_exp01_extract_token_features.py` | 每槽 22×128 token 特征入库（5.5 KiB/槽 → 5.4 MiB@980） | 字节 ≤12 MiB |
| S2 | `s6_exp02_train_maxsim.py` | MaxSim 头，**3 seed** | 全体 R@1 ≥+3pp 且 p<0.05 |
| S3 | 同上，hard 子集读数 | 目标难题组 | hard 后缀 ≥+5pp；且 maxsim − idf_head ≥+2pp |
| S4 | 同上，easy 子集读数 | 防止"全面提升"其实是变差 | easy ≥−2pp |
| S5 | `s6_exp03_sweep_k.py` | K=10/50/100 粗召回 + MaxSim 精排 | p50 ≤+20ms、显存 ≤4.6 GiB |
| S6 | 兄弟检验 | 在 `checkpoint_step0600` 上评（@1060 时 n=0，记 N/A） | 不得高于 base |

**保留对照**：同训练协议的 IDF 加权单向量头（`idf_head`）。S3 的差值检验是对着**它**做的，不是对着 base——否则 MaxSim 赢了也分不清是"token 级打分"还是"多训了一个头"。

---

## 5. S5 留给 S6 的三条实证前提

（`posthoc_idf.json`，n=1960，配对 McNemar）

| 读数 | 值 | 对 S6 的含义 |
|---|---|---|
| `idf` 比 `idfrand` 好 | 全库 **+2.8pp, p=0.0065** | 频率信号**含**正信息 |
| 同上，在 hard 后缀上 | **+0.8pp, p=0.659** | 但**打不中**目标难题组 |
| `idf` 比 `vmidf` 好 | 全库 **+4.2pp, p<1e-5**；hard +2.4pp, p=0.0475 | 预注册预测的方向**反了** |

**这就是 S6 的存在理由**：单向量键 `key = W·(1/T)Σh_t` 里，W 对所有 token 共享，任何加权都只是**在池化之前换一组标量权重**，加权的结构上限就是"每个 token 一个实数"。全局频率统计能改善平均情况（+2.8pp），但在新站/扩建这类"同一后缀在库里高频、但这一个实例要区分"的场景上失效（+0.8pp, ns）——因为判别信息不在 token 的全局稀有度里，而在 query token 与 fact token 的**局部配对**上。MaxSim 是第一个能在这一步给局部分的形态。

顺带一句记账：token 特征 5.5 KiB/槽 → 980 槽 5.4 MiB，是 KV 值（79 MiB）的 6.8%、现有单向量键（0.49 MiB）的 11 倍；full-980 MaxSim 约 38.6M MAC ≈ 0.27 ms（内存带宽限）。K=10/50/100 时可忽略。**所以 S6 不是被算力卡的，是被显存卡的**——这也是 S5 门槛里字节/显存两项要单列的原因。

---

## 6. 文件表

| 文件 | 状态 |
|---|---|
| `S6_PREREG.md` | 已写（预注册，含 §6 门槛、§7 风险） |
| `s6_paths.py` | **v3，每个 artifact 独立解析**。在你布局的 1:1 复刻上 10/10 全中；另测平铺 / 嵌套两种 |
| `s6_exp00_s0_reproduce.py` | **rev3，meta 定 facts + 指纹定 topk + seed 扫描。数据计数不一致硬失败。用假 trainer 全分支实测通过**：σ0.6pp/5seed→PASS、σ1.5pp/10seed→NOISY 并给出「+3.7pp」建议、单 seed→PROVISIONAL、偏 4pp→阶梯跳过并 FAIL、特征缺失→不重复烧 seed；**未在真 GPU 上跑** |
| `s6_run_s0.ps1` | 封装脚本，**沙箱无 PowerShell，未实机验证** |
| `s6_exp01/02/03` | **尚未编写**。等 S0 判定 |
