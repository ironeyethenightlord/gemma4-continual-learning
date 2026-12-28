## S2b — the 26 pp red flag (read this before you touch `§7`)

S2 (protocol `S6_PREREG §6.4`) came back:

| arm | test R@1 | R@10 |
|---|---|---|
| mean_head | 9.27 | 33.19 |
| idf_head | 9.15 | 33.77 |
| maxsim | **6.22** | 29.84 |

`maxsim − mean_head = −3.06 pp` (−4.39σ, McNemar b/c 261/437, p = 2.8e-11) against a
+3.00 pp threshold. **That verdict is final. Nothing in this file reopens it.**

But `mean_head` at 9.27 % in S2 is not the same animal as the 35.38 % that D1b printed,
and that 26 pp gap has to be explained before anyone writes the `maxsim_qw` arm — otherwise
we would be designing a fix for a dilution effect that may not exist.

### Run it

```bat
python s6_exp02b_diagnose_gap.py --seeds 3 --pools 5,10,20,50,120,240,480,980
```

Optional: `--epochs 120 --snapshots 0,1,5,10,30,60,120` (defaults), `--arms mean_head,idf_head`.

Free, no GPU needed, ~1 min of math first:

```bat
python s6_exp02b_diagnose_gap.py --self-test
```

### What it actually measures

* **`[1]`** reads `exp02_metrics_aug_dense.json` (if on disk) and greps S4's trainer for the
  eval loop — the pool size is *read*, never assumed.
* **`[2]`** re-trains `mean_head` from scratch with the frozen S2 settings, snapshotting the
  **gold rank inside the full 2290-fact pool** at epochs `0,1,5,...,120`. So epoch 0 is an
  untrained control.
* **`[3]`** turns those ranks into an exact pool curve: for every `K`,
  `E[R@1 at K] = mean over queries of P(gold rank ≤ K under uniform sub-sampling)`.
  That is the answer to "what would 35.38 % have been with only K candidates?", computed
  without re-running any experiment.
* **`[4]`** verdict, with the decision rule fixed before any number was seen.

### The three hypotheses and their rules

| | rule | meaning if supported |
|---|---|---|
| **H1** pool | `10 ≤ K* ≤ 200` reproduces 35.38 % | the two numbers are different measurements; never quote them side by side |
| **H2** overfit | `R@1(epoch 120) − R@1(epoch 0) < −0.5 pp` | the 120-epoch fixed protocol is not S4's recipe; level is not comparable to S4 |
| **H3** recipe | neither of the above | S2's absolute level is its own recipe's; comparisons to D1b/S4 are off-limits |

`K*` is a **step function bracket**, not a scalar: `E@K` can fall 17 pp between `K` and `K+1`
when `K` is small. The script prints `E[K*]` and `E[K*+1]`, and it refuses to call `K* < 10`
support for H1 — a "pool" of three candidates is not a pool, it means the model is near chance.

### Two things this script will not do

* It will not run `maxsim`. `PooledHead` has no late-interaction branch; passing
  `--arms maxsim` exits with an error instead of silently training `mean_head` under a
  `maxsim` label.
* It will not move the S2 threshold. Whatever `[4]` says, `maxsim − mean_head = −3.06 pp`
  stands: same pool, same protocol, 18 paired seeds.

### What each outcome means for `§7`

* **H1** → the −3.06 pp is still real and paired. But if the pool at eval was small, the
  dilution story in §7 risk 1 was never tested, and `maxsim_qw` addresses the wrong failure.
  Fix the protocol first.
* **H2** → the arms are all measured under a protocol that hurts `mean_head` by `X` pp.
  Whether that protocol also hurts `maxsim` more than `mean_head` is a *separate* question;
  it is not answered by S2, and it does not rescue S2.
* **H3** → S2 measured what it measured. `maxsim` lost by 3.06 pp with everything else held
  equal. Either accept the result and close Season 6, or invoke `§7` knowing that the
  evidence for "dilution" is now weaker than when §7 was written.
