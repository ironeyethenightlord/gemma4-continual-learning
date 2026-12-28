# S5b · IDF 加权池化：预注册

> 2026-12-28。写在任何 S5b 结果产生之前。目标：在写 MaxSim 之前，用一个"极便宜"的对照去打新站/扩建的全局瓶颈。

---

## 0. 为什么是这个介入点

S5a 之后证据指向同一处：

| 来源 | 读数 |
|---|---|
| base 臂 R@1 | 0.2934 |
| base 臂 **R@10** | **0.7796** |
| 错例共享后缀 | top-1 错例中 19.6%（非更新）/ 26.6%（更新）与金标**共享后缀但不同核心实体** |
| 非更新集按后缀 R@1 | 新站 **0.204** / 扩建 **0.254** / 二号 0.333 / 二期 0.332 / 无后缀 0.361 |

金标 78% 的时间在前十名里，缺的是把对的排到第一 —— 这是**细粒度排序**问题，而撞车的正是高频共享后缀。

**地址器结构上修不了这个**：它的键是

```
key = W · (1/T) Σ_t h_t  =  (1/T) Σ_t W·h_t
```

投影在平均**之后**施加，所以 `W` 被所有 token 共享，**无法按 token 身份降权**。IDF 是最便宜的 token 身份加权。

---

## 1. 五个臂

| 臂 | 池化 | 角色 |
|---|---|---|
| `base` | 等权均值（生产键） | 对照 |
| `vm` | 等权均值，剔除值 span | S5a 参照（已知中性） |
| `idf` | IDF 加权，全部 token | 加权对照 |
| `vmidf` | IDF 加权，剔除值 span | **treatment** |
| `idfrand` | IDF 权重向量在位置上**随机置换**（权重多元集不变） | **负对照（关键）** |

`idfrand` 的作用：把"频率加权有用"与"任何非等权加权都在付分布错配的税"分开。

IDF 来源：`--idf-source stream`（默认），用 980 条在库事实的自身词频。**写入时可算、不用任何查询或标签**，无泄漏。
**不要用 `--idf-source train`**：新站/扩建是 test-only 后缀，train 里没见过 → 会被赋最大权重，效果正好相反。

---

## 2. 我写在这里的预期（防止事后自我欺骗）

**IDF 加权在冻结头下大概率掉点。** 理由是 `rm` 的 9.1pp：训练过的投影对"等权均值"这个输入分布是校准过的，任何偏离都付税。IDF 加权是比 rm 更大的分布偏移。

所以本轮真正测的是两件事：

1. **分布错配税有多大**（对照 `rm` 的 −9.1pp 校准）；
2. **在付完税之后，频率信息是否还剩净收益**。

---

## 3. 预注册门槛

| 门 | 条件 | 含义 |
|---|---|---|
| **I1 目标命中** | 新站+扩建 子集上 `vmidf − base` 的 R@1（非更新集，n≈746）**≥ +3pp** | 打中了瓶颈 |
| **I2 不伤害** | 其余后缀子集 `vmidf − base` **≥ −2pp** | 没把好的弄坏 |
| **I3 置换对照失败** | `vmidf` 在难题子集上的增益 **> `idfrand` 的增益** | 不是"任意加权"的功劳 |
| **I4 增益定位** | 难题子集增益 **> 其余子集增益** | 是针对后缀瓶颈，不是全库普涨 |
| **I5 整体不退化** | `vmidf − base` 全体 R@1 **≥ −2pp** | 没有全局代价 |

五门全过 → `PASS`（把 IDF 加权写进 `StreamMemory.write()`）。
I1 过但 I3 挂 → `INCONCLUSIVE`：是"非等权"而非"频率信息"。
I1 挂且 `idf ≈ vmidf ≈ idfrand` 三者彼此在 ±2pp 内且都低于 base → 见 §5。

---

## 4. 运行

```powershell
# 1  冻结头版（约 5–6 分钟）
python s5_exp04_idf_pooling.py `
  --checkpoint results_s4/stream_v2_kv_rerank/checkpoint_latest.pt `
  --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt `
  --out results_s5/idf_1060.npz

# 2  五臂对比 + 门槛（约 5–6 分钟）
python s5_exp02_compare_rekey.py `
  --rekey results_s5/idf_1060.npz --prereg idf `
  --addresser learned --addresser-ckpt results_s4/exp02_addr_aug_dense.pt `
  --match-cells type,age,attr --dump-per-query `
  --out results_s5/compare_idf.json
```

**必须看的两行**（在 `idf_1060_report.json` 与 exp04 的 stdout）：

```
[replication] cos(projector(mean_pool), encode_from_hidden) = ...
[idf mass]    share of total IDF weight on value tokens: mean=...
```

- `replication` 必须 ≈ 1.0；否则加权池化建立在一个错误的前向路径上，整轮作废。
- `idf mass` 若显示 IDF **上权**值 token（S5a 已证它们排序中性），那 I5 大概率挂 —— 这是设计里已知的张力，见 §6。

---

## 5. 判读规则（预先写死）

| 观察 | 结论 | 下一步 |
|---|---|---|
| 五门全过 | IDF 加权有效 | 写进生产 `write()`，再上 MaxSim |
| 三臂（idf/vmidf/idfrand）**彼此接近且都低于 base** | **本轮只测到分布错配税，对 IDF 的价值无信息** | 转 §7 重训路径；**不得**据此宣称 IDF 无效 |
| `vmidf` 明显 > `idfrand` 且 > base | 频率信息有净收益 | 转 §7，把增益固化成训练过的特征 |
| I1 挂但与 `vm` 的差在 ±2pp 内 | IDF 对后缀瓶颈无效 | 直接上 MaxSim，IDF 记作已排除 |

---

## 6. 已知的设计张力（提前承认）

S5a 证明值 token 排序中性且可删。IDF 按定义**上权稀有 token**，而每条事实的数值都唯一 → 会**上权值 token**。
所以 `vmidf`（先剔值、再加权）比 `idf` 更可能是正确形态。若 `idf` 输而 `vmidf` 不输，这本身就是对 S5a 结论的一次独立复现。

---

## 7. 若冻结头不可用：重训路径（未测试，需你确认后再动手）

IAF 加权的正确检验是**用 IDF 特征重训地址器**，而不是改冻结头的输入。你的 `s4_exp02_train_addresser.py` 读 `{split}_fact_{pool}` / `{split}_query_{pool}`，所以产出一个带 `_idf` 数组的 npz 后直接 `--pool idf` 即可。

需要改的是 `s4_exp02_extract_features.py` 的 `_pool`，大致三处：

1. 在 split 循环**之前**算 IDF（用全部 facts 的句子，与 `--idf-source all` 一致）：
   ```python
   from s5_exp04_idf_pooling import build_idf
   idf, _df, _N = build_idf(tok, [f["sentence"] for f in facts])
   default_w = math.log((_N + 1.0) / 1.0) + 1.0
   ```
2. `_pool` 多收一个参数并返回第三个向量：
   ```python
   def _pool(hidden, ids=None):
       mean, last = <原逻辑>
       if ids is None:
           return mean, last, mean
       w = np.array([idf.get(int(t), default_w) for t in ids], float)
       w = w / max(w.sum(), 1e-9)
       t = hidden.detach().cpu().float().numpy()
       return mean, last, (t * torch.tensor(w, dtype=torch.float32)[:, None]).sum(0).tolist()
   ```
3. 四个调用点改为接三个返回值，并写出 `arrays[f"{split}_fact_idf"]` / `arrays[f"{split}_query_idf"]`。

⚠️ **我没有在你的机器上验证过这个 patch**（无权重、无显卡）。改之前先 `--max-facts-per-split 30` 冒烟一次，确认 `--pool idf` 能训练、且 `feat_mean/feat_std` 的维度对得上。

---

## 8. 一句话

这一轮的**产出不是"IDF 有没有用"，而是"冻结头还能不能吸收任何 token 级改动"**。后者决定了 MaxSim 该怎么接：如果冻结头连加权都吃不下，MaxSim 就必须**作为新训练的头**接入，而不能直接套在现有地址器/重排器上。
