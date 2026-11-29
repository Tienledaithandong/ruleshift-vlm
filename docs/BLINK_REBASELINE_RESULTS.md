# BLINK Re-Baseline Results

**Official run status:** `BLINK_REBASELINE_COMPLETED`  
**Kaggle kernel status:** `COMPLETE`  
**Experiment:** `blink_qwen7b_nf4_rebaseline_v1`  
**Branch:** `research/external-benchmark-rebaseline`  
**Run:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-qwen7b-nf4-rebaseline-v1  
**Packet digest:** `66a0d3c9775c61a61fbb17920c4ed4a31b349ea1a32796e08ab5766681eca694`

This is a fixed 60-sample, three-subtask validation re-baseline. It is **not** a full BLINK reproduction, a 14-task result, or a leaderboard entry. The headline number is a macro average over the three selected tasks, not the official 14-task BLINK score.

## 1. Bottom line

| Condition | Correct / 60 | Accuracy | Valid / 60 |
| --- | ---: | ---: | ---: |
| Official images + official prompt (visual) | **32** | **53.33%** | **60** |
| Matched text-only diagnostic (no images) | **25** | **41.67%** | **60** |
| Uniform random choice among presented options (expected) | — | **41.67%** | — |

The visual condition is **7/60 = 11.67 percentage points** above the matched text-only condition (95% cluster-bootstrap interval **0.0 to 23.33 points**; exact two-sided McNemar **p = 0.1185**). The interval includes zero, so this is a descriptive result, not confirmatory evidence of a visual advantage.

The matched text-only arm lands exactly on the random-choice expectation (25/60). The visual arm is only 7/60 above random. There were **zero invalid responses, zero response errors, zero retries, and zero cache hits**.

## 2. Exact accounting and execution

| Item | Observed |
| --- | --- |
| Planned requests | 120 |
| Attempted requests | **120** |
| Visual / text-only requests | **60 / 60** |
| Responses / evaluations | **120 / 120** |
| Automatic retries | **0** |
| Cache hits | **0** |
| Remaining under the 120 cap | **0** |
| Complete visual–text pairs | **60** |
| Response errors | **0** |
| Invalid option labels | **0** |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Quantization | NF4, double quantization, FP16 compute, SDPA, one T4, no offload, no training |
| Runtime | Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.6, accelerate 1.10.1, bitsandbytes 0.50.2, CUDA 13.0 |
| Hardware | One Tesla T4, 15,636,037,632 bytes total memory |
| Kernel wall time | **394.0 s** (wrapper start 02:10:55 UTC, finish 02:17:30 UTC) |
| Model load | **77.2 s** |
| Backend-recorded runtime | **323.8 s** |
| Training / fine-tuning | **None** |

Source verification: 195 files, 9,756,976 bytes, exact match to the private source manifest. The model snapshot was the pinned five-shard checkpoint. The official `prompt` field is preserved as `official_prompt`; the model prompt strips only a trailing newline and appends the fixed answer-format sentence, a recorded adaptation. The first request was `blink-ol-01-v`; the last was `blink-sr-20-t`; call indices are contiguous 1–120 and alternate visual then text-only within each sample.

The inner `run_summary.json` `started_at` and `finished_at` strings are equal; wall time above uses the wrapper’s authoritative timestamps. No inference metadata was repaired or rewritten.

## 3. Sampling and image-cluster audit

The sample is deterministic and independent of model outputs: ascending SHA-256 of `SAMPLING_SEED + "|" + official source idx`, first 20 per task. No sample was replaced, balanced, or retried.

| Task | Source validation rows | Selected | Choice counts | Gold labels in selected sample |
| --- | ---: | ---: | --- | --- |
| Object_Localization | 122 | 20 | all 2-choice | (A) 8, (B) 12 |
| Semantic_Correspondence | 139 | 20 | all 4-choice | (A) 9, (B) 3, (C) 5, (D) 3 |
| Spatial_Relation | 143 | 20 | all 2-choice | (A) 11, (B) 9 |

Across the 60 selected samples: **60 image clusters, every cluster size 1**, no selected shared image, and no selected shared image-set. The cluster bootstrap therefore resamples the same units as a sample bootstrap; this is documented rather than presented as extra protection.

Full-validation duplication found outside the selected sample: one exact-image pair in Semantic_Correspondence (`_42`, `_131`) and two exact-image pairs in Spatial_Relation (`_17`/`_27`, `_21`/`_108`; the latter are also exact image-set duplicates). The fixed hash sample selected none of those rows. Near-duplicate or semantically equivalent images beyond exact byte equality were **not** detected.

## 4. Primary metrics by task

| Task | n | Visual correct | Visual acc | Text correct | Text acc | Random expected | Visual − text | 95% paired cluster CI | Exact paired p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Object_Localization | 20 | 12 | 60.0% | 12 | 60.0% | 50.0% | 0.0 pp | −25.0 to +25.0 pp | 1.000 |
| Semantic_Correspondence | 20 | 5 | 25.0% | 3 | 15.0% | 25.0% | +10.0 pp | 0.0 to +25.0 pp | 0.500 |
| Spatial_Relation | 20 | 15 | 75.0% | 10 | 50.0% | 50.0% | +25.0 pp | 0.0 to +50.0 pp | 0.125 |
| **Overall** | **60** | **32** | **53.33%** | **25** | **41.67%** | **41.67%** | **+11.67 pp** | **0.0 to +23.33 pp** | **0.1185** |

“Random expected” is the per-sample expected accuracy of uniformly choosing among that sample’s presented options, averaged over the samples (2-choice = 0.50, 4-choice = 0.25). It is not a sampled random-agent run.

Absolute 95% cluster-bootstrap intervals: visual **40.0–65.0%**; text-only **28.3–53.3%**; visual − text **0.0 to +23.3 pp**. Intervals use 10,000 percentile bootstrap resamples of whole selected image clusters (seed 20261127). With 60 singleton clusters, they are numerically the same as sample bootstrap intervals.

The exact McNemar p-values are descriptive companions, not a multiplicity-corrected family of confirmatory tests. The per-task intervals and p-values are especially unstable at n = 20.

### Paired outcomes

| Task | Both correct | Visual only | Text only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Object_Localization | 9 | 3 | 3 | 5 |
| Semantic_Correspondence | 3 | 2 | 0 | 15 |
| Spatial_Relation | 9 | 6 | 1 | 4 |
| **Overall** | **21** | **11** | **4** | **24** |

## 5. Official evaluator result

The released `zeyofu/BLINK_Benchmark` evaluator (`eval/evaluate.py`, SHA-256 `3d73b4534bd6a0c6ec133de6f318bf0019582f79327290ea6d34f9f347ad4f82`) was run locally on subset-adapted answer and prediction files. The only adaptation was restricting its task list and files to the three frozen tasks and the 60 selected rows; labels and prediction values were not changed.

```text
Average Accuracy of model Qwen2.5-VL-7B-Instruct-NF4 on BLINK split val over all tasks is 53.33%
```

| Task | Official-evaluator accuracy |
| --- | ---: |
| Object_Localization | 60.0% |
| Semantic_Correspondence | 25.0% |
| Spatial_Relation | 75.0% |
| **Macro over the three selected tasks** | **53.33%** |

This agrees exactly with the run’s independent `official_subset_scoring.json`. It is **not** the official 14-task BLINK macro and must never be reported as one. The optional GPT-3.5 answer matcher was not used; scoring is exact string equality on `(A)`-style labels.

## 6. What the model actually emitted

Every response was a single valid label and exactly 3 output tokens. The failure is semantic, not a formatting collapse:

| Condition | (A) | (B) | (C) | (D) |
| --- | ---: | ---: | ---: | ---: |
| Visual | 16 | 43 | 0 | 1 |
| Text-only | 1 | 59 | 0 | 0 |
| Gold (selected sample) | 28 | 24 | 5 | 3 |

The text-only arm chose **(B) in 59 of 60** requests. Its 25 correct answers are exactly the random-choice expectation, but the mechanism is a label/position prior rather than a calibrated 41.67% policy. The visual arm also defaults to (B) in 43/60; its gain is not a broad improvement in option discrimination.

Per-task label behavior:

- **Object_Localization:** visual 14×B / 6×A, text 20×B. Visual and text both score 12/20; discordance is 3 vs 3. Images produced no net object-localization gain on this sample.
- **Semantic_Correspondence:** visual 17×B / 2×A / 1×D, text 20×B. Visual scores 5/20, exactly the 4-choice random expectation; text scores 3/20. The image pair did not yield reliable correspondence.
- **Spatial_Relation:** visual 12×B / 8×A, text 19×B / 1×A. Visual scores 15/20 versus 10/20; six visual-only correct versus one text-only. This is the largest visual-over-text gap, and its exact paired p is still 0.125.

## 7. Usage, latency, and memory

| Metric | Visual | Text-only |
| --- | ---: | ---: |
| Input tokens, mean / median / max | 1,481.8 / 508 / 4,281 | 127.9 / 114 / 207 |
| Visual tokens, mean / median / max | 1,351.25 / 391 / 4,070 | 0 / 0 / 0 |
| Output tokens | 3 per request | 3 per request |
| Latency, mean / median / max | 3,274.7 ms / 918.9 ms / 10,424.1 ms | 313.9 ms / 304.0 ms / 416.5 ms |
| GPU time, total | 186.1 s | 18.76 s |

Visual token counts are derived exactly from the recorded `responses[].metadata.image_grid_thw` grids using Qwen2.5-VL’s `spatial_merge_size=2`: `sum(t*h*w) / 4`. This is the visual patch-token count; it excludes the per-image vision start/end special tokens, and `input_tokens` is the backend’s total model-input count rather than text plus visual added separately. The raw responses were not modified; the derivation is preserved in `run/visual_token_audit.json`. All 60 visual requests had grids; the 40 one-image requests averaged 381.3 visual tokens (234–529); the 20 two-image Semantic requests averaged 3,291.15 (1,702–4,070). The two-image requests are the source of the large visual-token, input-token, and latency tail.

Peak GPU memory observed during the run: **12,467,568,640 bytes reserved** and **11,385,212,416 bytes allocated** (12.47 GB / 11.39 GB decimal), against 15.64 GB total. The model-load snapshot reported 5.94 GB allocated / 8.32 GB reserved; the request-time peak is the relevant figure.

The response schema did not expose a ready-made `visual_tokens` field; the audit derives the exact count from the recorded grids. No model call, retry, or prompt change was made to obtain it.

Non-fatal runtime warnings: `torch_dtype` deprecation, an ignored `temperature` generation flag while `do_sample=false`, and a bitsandbytes slow-kernel fallback for an unaligned inner dimension. There were no exceptions and no retries.

## 8. Interpretation

What is supported:

1. This frozen checkpoint, prompt, and NF4 backend produce valid exact labels reliably (60/60 in both conditions).
2. On this fixed 60-sample subset, visual input gives at most a small, uncertain overall advantage over the matched text-only prompt. The paired interval includes zero.
3. The clearest task-level gain is Spatial_Relation (+5 correct, 6 visual-only versus 1 text-only); Semantic_Correspondence gains only two net cases and remains at chance. Neither is statistically conclusive at n = 20.
4. Object_Localization shows no net visual gain over text-only; Semantic_Correspondence is at chance in the visual condition and is dominated by a (B) prior.
5. The text-only arm is not a meaningful “language-only reasoning” baseline in the sense of solving the task; it is a label-prior baseline that happens to land at random accuracy.

What is not supported:

- “Qwen2.5-VL-7B cannot do visual reasoning.” The sample is small, one checkpoint, one prompt, three tasks, and the text arm is diagnostic only.
- “BLINK score = 53.33%.” This is a three-task subset macro.
- “Visual input significantly improves BLINK performance.” The overall paired interval includes zero.
- “The model uses the images for object localization or semantic correspondence.” The observed label distributions and task results do not show that.
- “The custom RuleShift renderer was the sole problem.” This benchmark result does not isolate renderer, prompt, quantization, or model capability.

## 9. Artifacts and reproduction record

All raw records are preserved under `results/blink_qwen7b_nf4_rebaseline_v1/`. A complete SHA-256 list, including the final documents and audit files, is in `results/blink_qwen7b_nf4_rebaseline_v1/run/final_artifact_sha256.txt`.

| Artifact | SHA-256 |
| --- | --- |
| `run/requests.jsonl` | `1970aaf4c1789d08576d4d2dd0ea291a3ee724c58d47e073fac683fd714a2214` |
| `run/responses.jsonl` | `538abc4fa1e87cda1ecc29227313b33edd1ca893ba1ce9e471a3459e4bdb0297` |
| `run/evaluations.jsonl` | `dfb59e46381259b6d037bf6e9b786c28ed6e3db8d422f37c8ac2c3cd341b0edb` |
| `run/scores.json` | `be93f04665f68113c3a20bf607c370bc5a38801418d9416b5701ddbd575ed62b` |
| `run/visual_token_audit.json` | `f6b133609672c86e2001a48166d0f6a254a1d34c85769e9a79b8e1d65adf3ca4` |
| `run/accounting_audit.json` | `a6bc7cf7e7b23a8d660eee0615a28312935a610dc6eda073692da0abc1666a8d` |
| `run/official_answers.json` | `37c0ac7445bf2bfc5c3e324bd694425b521745f775238a72c160531a17a4bfa8` |
| `run/official_predictions.json` | `9b80b601a2eb1899207338c9ab19253ef83eb2b4689591c66a04149f9745f2db` |
| `official_evaluator/official_evaluator_result.json` | `6561545f7dd2a85b2b54b2415506dcfcc4c994186d72b6893c3e2a641e109764` |
| `KAGGLE_SUMMARY.json` | `c5dfd612188ef4d6a37759f48d0388653b16605f9c6635c1d5cd15b49d956d3f` |

Reproduction entry points: `scripts/build_blink_rebaseline.py` (packet build), `scripts/preflight_blink_rebaseline.py` (CPU 30-check preflight), `scripts/run_blink_rebaseline.py` (execute), `scripts/run_blink_official_subset_eval.py` (official subset evaluator), and the runnable notebook at `kaggle_stage/blink_qwen7b_nf4_rebaseline_v1_kernel/blink_qwen7b_nf4_rebaseline_v1.ipynb`. The packet and labels are frozen; do not rebuild them to “improve” this result.

## 10. Limitations that bound the claim

- 60 official validation examples from 3 of 14 subtasks, fixed-hash selected; not a probability sample of BLINK and not stratified by gold label.
- One model checkpoint, one NF4 configuration, one prompt adaptation (fixed answer-format sentence), one greedy decode.
- Gold label imbalance and strong (B) prior make aggregate accuracy alone misleading; the text-only arm confirms the prior.
- All selected image clusters are singletons; the cluster interval is not evidence against near-duplicate or semantic leakage.
- Visual-token counts are exact grid-derived values, not independently measured attention; there is no per-sample human verification of where the model looked.
- Semantic Correspondence contains 4-choice questions only; Object_Localization and Spatial_Relation contain 2-choice questions only in this sample.
- The run’s inner timestamps are degenerate; wall time is from the wrapper, and no timing value changes the accuracy result.

