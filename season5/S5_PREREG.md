# S5 · 值掩码重键：预注册

> **本文档在任何结果产生之前写定。** 门槛数值不允许在看到 Exp02 输出之后修改。
> 若门槛需要改，正确做法是作废本轮、开 S5b 重新预注册。

---

## 0. 为什么做这个（一句话）

S4 留下两个"尚未解决"，我判断它们是**同一个病**：地址器把整句平均成一个键，于是**值 token 主导了键**。

| S4 现象 | 差异维度 | 机制假说 |
|---|---|---|
| 兄弟槽泄漏 13/171 | 同属性、**不同实体**（差 1–2 个后缀字） | 后缀信号被值/模板淹没 |
| 被更新事实 −15.9pp（p=0.014） | 同实体、**不同值**（一个数字） | 值变了 → 键跟着漂 → post-write key drift |

你的 S4 报告把这个机制写成"未定"。这个实验就是去定它。

---

## 1. 假设

**H1**：键的漂移主要来自值 token。把值 span 从池化中剔除后——

- **H1a（主）**：同一实体改值前后的键，漂移显著变小 → 被更新事实的检索精度回升。
- **H1b（次）**：键里实体/后缀的相对权重上升 → 兄弟可分性略微改善。**预期效应很小**，因为兄弟共享同一个实体前缀和模板，掩码并不会给后缀增加新信号。见 §6 的诚实预期。

---

## 2. 三个臂

| 臂 | 键的算法 | 角色 |
|---|---|---|
| `base` | checkpoint 里存的键（原样） | 对照 |
| `vm` | 剔除值 span 后平均池化 | **处理**（H1） |
| `rm` | 剔除**同样条数**的随机 token | **负对照（关键）** |

**为什么 `rm` 不可省**：如果随机删同样多的 token 也涨点，那功劳是"平均的 token 变少了"，不是"值被去掉了"。这正是你在 S4 里踩过的坑（v4/v5 hinge 用了 trivial 的 best-other），同一类错误换了个壳。

**一个白送的优势**：`vm` 臂**完全确定性**，没有随机性，因此**不需要多 seed**。只有 `rm` 臂有 seed 方差（`--seed` 控制）。这意味主结论不受单 seed 问题影响——唯一一个免于此项审判的部件。

---

## 3. 预注册门槛（写死）

| 门 | 条件 | 含义 |
|---|---|---|
| **G1 核心** | `vm − base` 在**被更新事实**上 R@1 **≥ +10pp** 且 McNemar **p < 0.05** | H1a 成立 |
| **G2 不伤害** | `vm − base` 在**全体** exact+paraphrase 上 R@1 **≥ −2pp** | 不能为了救更新把别人弄坏 |
| **G3 对照有效** | `vm` 在更新子集上的增益 **≥ 2 × max(0, rm 的增益)** | 排掉"少池化几个 token"的解释 |
| **G4 兄弟不恶化** | `leak(vm) ≤ leak(base) + 1` 条 | 只要求不更差（理由见 §6） |

### 判读

| 组合 | 结论 | 下一步 |
|---|---|---|
| G1+G2+G3+G4 | **PASS** | 直接进生产寻址器；再重训一次地址器吃满收益 |
| G1 过，G3 挂 | **INCONCLUSIVE** | 是 token 数效应，不是值效应。H1 未被证实，如实记录 |
| G1 过，G2 挂 | **TRADEOFF** | 有效但有代价，需要重训地址器才能上生产 |
| G1 挂 | **FAIL** | 键漂移假说被证伪。**这也是有用的结论**——回去做 late-interaction |

⚠️ **G1 挂不丢人**：你的 40 个更新样本本身的样本量就小（−15.9pp 是 p=0.014，勉强显著）。若 G1 挂但**机制段（§5）显示 drift 确实下降**，结论应写成"H1 的机制成立但端到端不可测（n 太小）"，而不是"H1 错误"。这两句完全不同，别混。

---

## 4. 运行顺序

把 `s5_*.py` 和 `S5_PREREG.md` 拷到仓库根目录。

```powershell
# Step 0  零 GPU：校验值 span 检测器（已跑过，见 §7）
python s5_exp00_audit_value_mask.py --facts s4_facts.jsonl

# Step 1  零 GPU：代码自检（虚构数据，无证据力，只验通路）
python s5_test_rekey_fake.py

# Step 2  冒烟：只重键前 30 个槽，先看一致性门的读数
python s5_exp01_rekey_value_masked.py `
  --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt `
  --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt `
  --limit 30 --out results_s5/rekey_smoke.npz

# Step 3  全量重键（980 槽，约 6–7 分钟）
python s5_exp01_rekey_value_masked.py `
  --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt `
  --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt `
  --out results_s5/rekey_1060.npz

# Step 4  三臂对比 + 门槛判定（约 4–6 分钟）
python s5_exp02_compare_rekey.py `
  --rekey results_s5/rekey_1060.npz `
  --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt `
  --out results_s5/compare_1060.json
```

**Step 2 必须先跑，看这一行**：

```
[consistency] cos(recomputed unmasked key, stored key): median=... min=...
```

这个数同时验证三件事：文本构造（`<bos>`+`\n`）与写入路径一致、每个槽的句子恢复正确、update 事件的 `target_step` 处理正确。

- `median ≥ 0.9995` → 通路对得上，继续。
- `median < 0.9995` → **停下**，说明句子恢复或文本构造与写入路径不一致。脚本会自动 abort，不要用 `--allow-inconsistent` 绕过。

这个门比任何下游指标都重要：句子恢复错了，后面所有数字都是垃圾，而且错得很安静。

---

## 5. 机制段（比端到端更强的那半边）

Exp01 会顺带算一件 S4 没算过的事。对 40 个被更新的槽，两条句子都在手（v1 来自 write 事件，v2 来自 update 事件），于是可以直接量：

```
drift = 1 − cos( key(句子v1), key(句子v2) )
```

| 量 | 含义 |
|---|---|
| `drift_base` | 原键在改值后漂移多少 |
| `drift_vm` | 掩码键漂移多少 |

**这是对 H1 最直接的检验，而且不依赖检索、不受 n=40 之外的因素干扰。**

⚠️ **n 门槛（2026-12-28 补充，冒烟之后）**：机制段的结论只有 `n >= 20` 时才允许写 CONFIRMED，
否则一律报 `INSUFFICIENT_N`。冒烟跑（`--limit 30`）只碰到 2 个更新槽，87% 的降低只能算暗示。
已核 manifest：40 个 update target 全部存活、20 个 delete 目标与它们零重叠，所以全量跑 n = 40。
这一条是补的纪律，不是改门槛——原本就该有，是漏了。
如果 `drift_vm << drift_base`，机制成立；如果两者接近，H1 就是错的，后面的端到端差距也从这条读出来。

---

## 6. 我诚实的预期（写在这里以防事后自我欺骗）

| 项 | 预期 | 理由 |
|---|---|---|
| `drift_vm / drift_base` | 降到 20–50% | 因果注意会让值泄漏到其后的 token，所以**不会归零** |
| 更新子集 R@1 | +8 ~ +20pp | 直接受益 |
| 全体 R@1 | −1 ~ +3pp | 中性偏正；若明显变差说明实体信号也被削了 |
| **兄弟泄漏** | **改善很小（0–3 条）** | 掩码只削掉兄弟**共享**的值信号，不给后缀增加新信息。所以 G4 只要求"不更差" |
| 键字节数 | 完全不变 | 维度不变，所以这个修法**免费** |

**推论**：值掩码不是兄弟泄漏的解。兄弟泄漏的解是 P0 里的第二项（top-10 上做 token 级 late interaction）——那是换特征，而这是换池化。两个问题的根因确实同源，但**修法不同**，别指望一个动作打两个。

---

## 7. 已经跑过的（零 GPU，可复现）

```
$ python s5_exp00_audit_value_mask.py --facts s4_facts.jsonl
facts with sentence: 1570
perfect (unique span == value+unit, entity untouched): 1570/1570 = 100.0000%
VERDICT: SAFE

$ python s5_exp00_audit_value_mask.py --facts s4_facts_aug.jsonl
perfect: 2290/2290 = 100.0000%
VERDICT: SAFE
```

检测器规则：**ASCII 数字串 + 紧跟的 7 个单位之一**（万千瓦时 / 万立方米 / 万吨 / 兆瓦 / 公顷 / 台 / 米），长匹配优先。

为什么规则必须这么窄——你的数据集专门克宽规则：

| 陷阱 | 宽规则会怎样 | 窄规则 |
|---|---|---|
| 实体后缀是中文数字（`二期`/`二号`） | 把后缀也掩掉 → 毁掉实体身份 | 不碰中文数字 → 安全 |
| 单位 `台` 出现在 `观星台` 里 | 掩掉实体里的字 | 只在紧跟数字时才扩展 → 安全 |
| 1145 个实体无一含 ASCII 数字 | — | 句内数字必是值 |

实测：1145 个实体里含 ASCII 数字的数量为 **0**，含任一单位字的数量也为 **0**。

---

## 8. 已知局限（提前写，不留给审稿人）

1. **n_updated = 40**。G1 的门槛定在 +10pp 是因为这个样本量下更小的效应测不出来。别把 +10pp 当成精确值。
2. **单 seed** ——但只影响 `rm` 臂；`vm` 臂是确定性的。
3. **`rm` 对照的强度有限**：只匹配了 token 条数，没匹配 token 位置分布。若 `rm` 也涨点，说明"少池几个 token"普遍有好处，这本身就是一条值得单独写下来的发现。
4. **不加 reranker 为主读**。Exp04 的重排器是在 `base` pooled 上训的，套到 `vm/rm` pooled 上是分布外。所以 `--reranker-ckpt` 只作二级读数。
5. **不做生成探针**。S4 已证 `生成 ≡ 检索`（oracle 20/20，读路径零错误），所以检索指标足够，不必再烧一次生成。
6. **合成数据**。所有事实仍是受控虚构集合，结论只能说"在这个受控任务上"。

---

## 9. 如果 PASS，紧接着做什么

1. 用 `vm` 键**重训一次地址器**（`s4_exp02_train_addresser.py` 的输入换成 value-masked 特征），看 InfoNCE 在干净键上是否学到更多——因为现在的训练目标也在被值噪声干扰。
2. 把值掩码写进 `StreamMemory.write()` 的生产路径（改动极小：`Hash` 之前加一层行掩码），跑一次 300 条的流做回归。
3. 然后才动 P0 第二项（late-interaction 重排）。

---

## 10. 一句话

这个实验便宜、可复现、免费（键维度不变）、有负对照、主臂零随机性，且**无论 PASS 还是 FAIL 都能写进结论文档**——因为 FAIL 就意味着"键漂移假说被证伪"，那是一个干净的、有价值的阴性结果，正好符合你四季以来"先证伪，再归因"的做法。
