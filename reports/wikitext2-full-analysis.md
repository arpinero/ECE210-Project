# WikiText-2 full sweep: findings and next experiments

The documented `all` preset completed all **109** runs: each has a matching
JSON result, completion log, and CSV row. All runs used 32,768 tokens per
update for 1,220 updates (39,976,960 sampled training tokens per run), with
three workers per GPU across two NVIDIA GB300s. The run used PyTorch
2.10.0+cu130. Small configurations have three seeds; tiny and medium
configurations have one seed, so scaling trends are descriptive.

## Where the biggest gains are

For small models at context 512, the means across three seeds are:

| Model (default variant) | Validation PPL | Test PPL | Train ms/step | Wall s/run |
|---|---:|---:|---:|---:|
| Transformer | 133.64 | 134.83 | 23.87 | 61.02 |
| GRU | 85.82 | 88.17 | 174.16 | 254.59 |
| StateLeaky | 135.74 | 137.07 | 61.20 | 119.78 |
| ComplexStateLeaky (log) | 155.32 | 155.59 | 43.03 | 96.03 |
| SecondOrderStateLeaky (dual) | 143.53 | 144.61 | 46.74 | 100.63 |

1. **Optimize the GRU first for runtime.** The GRU delivered the lowest test
   perplexity in every matched default comparison, but its 17 jobs accounted
   for **37.0% of summed worker wall time** (not 37% of elapsed sweep time,
   because jobs ran concurrently). For small GRUs, context 512 averaged
   **254.59 s** versus **708.68 s** at 2,048, while test perplexity only changed
   from **88.17 to 87.65**. Context 1,024 had the best mean validation score
   (**85.22**, versus **85.42** at 2,048). Use 512 for fast iteration; keep
   long-context jobs for final comparisons. Profile isolated GRU runs at
   512 and 2,048 before changing precision or replacing the recurrent kernel.
2. **Use zero-frequency initialization as the complex-model baseline.** It
   improved test perplexity from **155.59 to 135.97** at 512 and from **160.71
   to 141.13** at 1,024 versus log initialization; validation improved at both
   lengths too. It landed close to StateLeaky (137.07 and 141.16 on test), so
   the next experiment should test whether learned frequencies improve on
   first-order leakage, rather than assume the complex model is better.
3. **Keep the dual second-order readout.** At 512 it scored **144.61** test
   perplexity, versus **152.68** for single and **176.20** for cascade; dual
   also led at 1,024. At 512, dual had the lowest *estimated* energy among
   the five default models (28,604 nJ/token), but StateLeaky had better
   perplexity. The energy figures come from operation counts, not GB300
   power measurements, and do not establish a hardware energy saving.
4. **Make the context comparison cleaner.** Transformer test perplexity
   worsened from **114.54** at 128 to **171.84** at 2,048 under this setup.
   The current evaluator resets at non-overlapping windows and drops the
   last partial window, so changing context also changes evaluated token
   coverage and how much history each target sees. Re-evaluate with identical
   target positions and a sliding-window protocol before attributing the trend
   to longer context itself. Use validation, not test results, to pick any
   new hyperparameters, then evaluate the final selection on test.

## Throughput follow-up

The 3-worker sweep timings include GPU sharing and should not be presented as
isolated model measurements. The separate concurrency benchmark compares 2,
3, and 4 workers per GPU on an identical, shortened workload; it was still
running when this report was written. Do not change the default worker count
until both GPUs have completed all trials and the throughput improvement is
consistent. Also keep the batch size fixed when comparing concurrency.

Data: `../figures/summary.csv`; aggregate tables: `../tables.md`; raw runs and
logs: `../results/`, `../logs/`, and `../project_run.log`.