# BLINK-SC Compact Cue Utility: Cost Analysis

**Experiment:** `blink_sc_compact_cue_utility_v1`  
**Execution:** 72/72 attempts, zero retries, one visible Tesla T4  
**Budget:** 2 allocated GPU device-hours (7,200 s)  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

## 1. Accounting summary

| Quantity | Value | Share of 2 h / 7,200 s |
|---|---:|---:|
| Runner wall | 558.837767676 s | 7.76% |
| Kernel wall | 712.920079438 s | 9.90% |
| GPU active time (sum of request GPU times) | 456.760209150 s | 6.34% |
| Runner model-load/setup accounting | 48.820 s | 0.68% |
| Runner allocated device time | 558.837767676 s = 0.155232713 h | 7.76% |
| Kernel allocated device time | 712.920079438 s = 0.198033355 h | 9.90% |
| Budget headroom, single visible device | 6,641.162 s (1.845 h) | 92.24% |
| Conservative host-level two-device bound | 1,425.840158876 s = 0.396 h | 19.80% |

The scientific run used one visible device. Kaggle's host page displayed `GPU T4 x2`,
but the wrapper set `CUDA_VISIBLE_DEVICES=0`, the backend reported one allocated
device, and all model work ran on that device. The two-device row is a conservative
host-level bound, not a claim that the experiment used both GPUs. Even that bound is
well inside the 2 h cap.

No paid GPU, model training, fine-tuning, or DIFT rerun occurred. The historical
packaging and preflight GPU time is not added to this scientific-run accounting. The
runner's 48.820 s setup figure includes more than the pure model load (the model
metadata records 22.198 s for `from_pretrained`); it is reported as recorded, not
decomposed further.

## 2. Per-arm token and latency accounting

All 24 requests in each arm completed. Output length was exactly three tokens for every
response. Input tokens equal text tokens plus visual tokens.

| Arm | Requests | Input tokens | Visual tokens | Text tokens | Output tokens | Mean latency | Median latency | P95 latency | GPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 24 | 5,640 | 0 | 5,640 | 72 | 575.8 ms | 506.3 ms | 519.0 ms | 13.753 |
| R1 | 24 | 84,435 | 78,699 | 5,736 | 72 | 9,329.0 ms | 9,413.9 ms | 11,393.2 ms | 213.444 |
| R3 | 24 | 90,885 | 78,699 | 12,186 | 72 | 9,999.8 ms | 10,268.0 ms | 12,319.8 ms | 229.563 |

### Token deltas

- R3 vs R1 input: **+6,450 tokens** (+7.64%). Visual tokens are identical; the entire
  increase is text.
- R3 vs R1 text: **+6,450 tokens** (5,736 to 12,186, +112.4%).
- Per R3 request, text input is 507–508 tokens versus 239 for R1 and 235 for R0.
- Visual input per image-bearing request is 2,516–3,885 tokens; the two arms see the
  same per-sample visual token counts.
- R3 output: 72 tokens total, 3 per request; no truncation at `max_new_tokens=8`.

### Latency deltas

- R3 - R1 mean latency: **+670.764 ms** (+7.19%).
- R3 - R1 median latency: **+854.018 ms** (+9.07%).
- R3 - R1 P95 latency: **+926.556 ms** (+8.13%).
- R3 - R0 mean latency: **+9,424.035 ms** (R0 is text-only and much cheaper).

R0's mean includes a 2.381 s first-request warm-up; its median (506.3 ms) is a better
steady-state summary. R1 and R3 were also measured in one fixed order, so request-order
and thermal effects are not controlled. P95 is the empirical order statistic at
zero-based index `floor(0.95 * (n - 1))` (the 22nd of 24 requests), not an interpolated
quantile; it is reported as computed by the frozen analysis script.

## 3. Per-arm memory

| Arm | Peak allocated | Peak reserved | Peak allocated headroom | Peak reserved headroom |
|---|---:|---:|---:|---:|
| R0 | 6,130,601,472 B (6.131 GB) | 8,338,276,352 B (8.338 GB) | 9,505,436,160 B | 7,297,761,280 B |
| R1 | 11,016,999,936 B (11.017 GB) | 12,171,870,208 B (12.172 GB) | 4,619,037,696 B | 3,464,167,424 B |
| R3 | 11,645,663,232 B (11.646 GB) | 12,683,575,296 B (12.684 GB) | 3,990,374,400 B | 2,952,462,336 B |

The device reports 15,636,037,632 bytes total (15.636 GB). At the R3 peak, 2,808,938,496
bytes (2.809 GB) remained free; reserved headroom was 2.952 GB. The run did not need
offload, sequential image delivery, or an allocator workaround.

R3's peak is **628,663,296 bytes (0.629 GB)** above R1's peak allocated and
**511,705,088 bytes (0.512 GB)** above R1's peak reserved. The larger cue text and
sequence raise activation memory modestly, not catastrophically.

## 4. Cost per correct answer

Correct counts: R0 6, R1 6, R3 9, DIFT 14.

| Metric | GPU seconds per correct |
|---|---:|
| R0 | 13.753 / 6 = **2.292** |
| R1 | 213.444 / 6 = **35.574** |
| R3 | 229.563 / 9 = **25.507** |
| DIFT, cached wall | 641.756 / 14 = **45.840** |
| DIFT, allocated device time | 1,619.802 / 14 = **115.700** |
| Cached DIFT + R3, GPU wall | 871.319 / 9 = **96.813** |
| Cached DIFT + R3, allocated device time | 1,849.364 / 9 = **205.485** |

R3 is cheaper per correct answer than R1 because it gets three more correct for only
16.118 additional GPU seconds. That comparison is fragile: the +3 is non-significant,
and R3 remains more expensive per correct than DIFT. A marginal-cost calculation for
the three additional R3 correct answers over R1 is 16.118 / 3 = **5.373 s per
additional correct**, but the uncertainty is large and this is not a reliable
production cost.

## 5. Cached DIFT and end-to-end tool-assisted cost

The DIFT baseline was not rerun. Its historical resource record is reused as a cached
preprocessing cost.

| DIFT cost item | Value |
|---|---:|
| DIFT GPU wall | 641.756171346 s |
| DIFT allocated device time | 1,619.801725820 s |
| Per sample, wall | 26.740 s |
| Per sample, allocated | 67.492 s |
| Peak allocated | 6,687,616,512 B (6.688 GB) |
| Peak reserved | 7,669,284,864 B (7.669 GB) |
| DIFT correct | 14/24 |

End-to-end, if the cached DIFT preprocessing is charged to the R3 pipeline:

| End-to-end quantity | Value |
|---|---:|
| Cached DIFT + R3 GPU wall | 871.318701553 s |
| Cached DIFT + R3 allocated device time | 1,849.364256027 s |
| Per sample, GPU wall | 36.305 s |
| Per sample, allocated | 77.057 s |
| Per correct R3 answer, GPU wall | 96.813 s |
| Per correct R3 answer, allocated | 205.485 s |

If the full R3 kernel wall is serialized after DIFT, the upper-bound wall is
**1,354.676 s** (22.58 min), or **56.445 s per sample** and **150.519 s per correct**.
That bound includes model loading and verification; it is not the incremental cost of
one additional request.

The actual run paid only the R3 kernel cost. The DIFT term is an amortized cache cost,
not a second execution. The pipeline's 9 correct answers are fewer than DIFT's 14, so
the combined pipeline is both more expensive and less accurate than DIFT alone in this
sample.

## 6. Budget reconciliation

| Basis | Device-seconds | Device-hours | Share of 7,200 s |
|---|---:|---:|---:|
| Runner, one visible device | 558.837767676 | 0.155232713 | 7.76% |
| Kernel, one visible device | 712.920079438 | 0.198033355 | 9.90% |
| Conservative host bound, two physical T4s | 1,425.840158876 | 0.396066711 | 19.80% |
| Authorized cap | 7,200 | 2.000 | 100% |

All accounting bases are inside the cap. The run did not use the unused budget to
authorize extra attempts: 72/72 is the complete manifest, and no retry or follow-up
was run.

## 7. Caveats

1. **Single visible device, two-GPU host label.** The accounting above reports both the
   one-device scientific cost and a conservative two-device host bound.
2. **Latency is order-confounded.** Arms ran in fixed sample-major order; warm-up and
   thermal state are not randomized.
3. **DIFT is historical/cached.** Its wall and allocated figures come from a different
   run and must not be treated as a controlled same-kernel measurement.
4. **No energy or dollar cost.** The available GPU allocation was free; this report
   does not invent a price. Device-seconds are the common cost unit.
5. **Cost per correct is unstable at n = 24.** A one-answer change moves R3's cost per
   correct by roughly 2.6–3.2 s; the ratio is descriptive, not a production estimate.
6. **Output tokens are uniform.** All responses used three tokens, so output cost does
   not explain arm differences.

## 8. Cost bottom line

R3 costs **+7.19% latency**, **+7.55% GPU time**, and **+6,450 input tokens** versus R1
for a non-significant +3/24 accuracy point estimate. Against the cached DIFT pipeline,
R3 is cheaper than a full DIFT recomputation but produces fewer correct answers, and
the combined DIFT+R3 path costs about **96.8 GPU-wall seconds per correct answer**
versus **45.8** for DIFT alone. The run is comfortably inside the 2 h budget; the
problem is scientific utility, not budget exhaustion.
