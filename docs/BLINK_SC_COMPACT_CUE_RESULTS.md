# BLINK-SC Compact Cue Utility: Results

**Experiment:** `blink_sc_compact_cue_utility_v1`  
**Status:** **COMPLETE — 72/72 scientific requests completed, 0 retries, 0 failed attempts**  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1  
**Primary analysis:** R3 versus R1  
**Frozen DIFT baseline:** 14/24  

## 1. Bottom line

The compact R3 cue produced **9/24 correct** answers, compared with **6/24** for R1. The
paired difference is **+3/24 (+12.5 percentage points)**, exact two-sided McNemar
**p = 0.453125**, paired bootstrap 95% CI **[-8.33, +33.33] percentage points**. The
direction is positive, but the result is **not statistically reliable** at n = 24.

The frozen DIFT tool-only baseline remains **14/24**. R3 scored **9/24**, a point
difference of **-5/24 (-20.83 percentage points)**, exact McNemar **p = 0.125**, paired
bootstrap 95% CI **[-41.67, 0.00] percentage points**. The data provide **no evidence**
that R3 improves on the tool-only baseline, and the point estimate is lower.

The reasoning decomposition is the decisive result. R3 corrected only **1 of 10** DIFT
errors and corrupted **6 of 14** DIFT-correct predictions, for a net change of **-5**.
It recovered **none** of the answers ranked third or fourth by DIFT. Of R3's nine correct
answers, **eight are exact DIFT top-1 copies** and the remaining one is the candidate
DIFT ranked second. The compact cue therefore supplies no demonstrated additional reasoning beyond
the frozen DIFT record.

**Disposition:** preserve the result as exploratory development evidence; do not promote
the compact cue, do not tune on these 24 samples, and do not claim an R3-vs-R2 result.

## 2. Execution and validity

| Item | Value |
|---|---|
| Authorized / attempted / completed | 72 / 72 / 72 |
| Failed generation attempts | 0 |
| Automatic retries | 0 |
| Conditions | R0 24, R1 24, R3 24 |
| Samples | 24 unique, 3 arms, sample-major order |
| Output validity | 24/24 valid and strict-format in every arm (72/72 overall) |
| Output length | 3 generated tokens for every response |
| R2 executed | No |
| DIFT rerun | No |
| Evaluator read during generation | No |
| Runner wall | 558.837767676 s |
| Kernel wall | 712.920079438 s |
| Runner allocated device-hours (one visible device) | 0.15523271324333338 h |
| Kernel allocated device-hours (one visible device) | 0.19803335539944444 h |
| GPU budget | 7,200 s (2 h); runner 7.76%, kernel 9.90% |
| Peak allocated VRAM | 11,645,663,232 bytes (11.646 GB) |
| Peak reserved VRAM | 12,683,575,296 bytes (12.684 GB) |
| Minimum free VRAM | 2,808,938,496 bytes (2.809 GB) |

All 72 attempts were durably recorded before generation, all 72 raw responses were
persisted, and the manifest, backend, gate, audit, packet, model, and authorization
hashes were verified before the model was loaded. The run stopped on no technical,
integrity, memory, or budget violation because none occurred.

## 3. Per-arm accuracy

Wilson intervals are 95% and are computed on 24 paired samples.

| Arm | Correct / 24 | Accuracy | Wilson 95% CI | Valid | Strict format | Mean latency | GPU seconds |
|---|---:|---:|---|---:|---:|---:|---:|
| R0 (text only) | 6 | 0.250 | 0.120–0.449 | 24/24 | 24/24 | 575.8 ms | 13.753 |
| R1 (two images) | 6 | 0.250 | 0.120–0.449 | 24/24 | 24/24 | 9,329.0 ms | 213.444 |
| R3 (two images + compact cue) | 9 | 0.375 | 0.212–0.573 | 24/24 | 24/24 | 9,999.8 ms | 229.563 |
| DIFT tool-only (frozen) | 14 | 0.583 | 0.388–0.755 | — | — | — | — |

The DIFT baseline is the frozen historical result, not a rerun. Its one-sided binomial
p-value against random expectation is **0.0005230927809023456**, and its preserved
accuracy is **14/24**. The scientific run did not consume DIFT GPU time.

## 4. Primary paired result: R3 versus R1

| Quantity | Value |
|---|---|
| R1 correct | 6/24 (0.250) |
| R3 correct | 9/24 (0.375) |
| Paired difference, R3 - R1 | +3/24 = +0.125 |
| Both correct | 4 |
| R1 only correct | 2 |
| R3 only correct | 5 |
| Both wrong | 13 |
| Discordant pairs | 7 |
| Exact two-sided McNemar p | 0.453125 |
| Paired bootstrap 95% CI | [-0.083333, +0.333333] |
| Bootstrap | 100,000 percentile samples, seed 20261129 |

The confidence interval includes zero and the exact test does not reject a symmetric
discordance pattern. The result is compatible with a modest benefit, no benefit, or a
modest harm. It is not a confirmed improvement.

## 5. Secondary paired results

| Comparison | First | Second | Difference (first - second) | Both | First only | Second only | Both wrong | Exact McNemar p | Paired bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 vs R0 | 6 | 6 | 0.000 | 4 | 2 | 2 | 16 | 1.000000 | [-0.166667, +0.166667] |
| R3 vs R0 | 9 | 6 | +0.125 | 5 | 4 | 1 | 14 | 0.375000 | [-0.041667, +0.291667] |
| R3 vs DIFT | 9 | 14 | -0.208333 | 8 | 1 | 6 | 9 | 0.125000 | [-0.416667, 0.000000] |

R1 and R0 have identical aggregate accuracy but different correct sample sets: four
samples are correct in both, two are R0-only, and two are R1-only. R3 and DIFT share
eight correct samples; DIFT is correct alone on six, and R3 is correct alone on one.

## 6. Answer-position behavior

Each answer position contains six samples. Cells show correct / samples.

| Arm | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| R0 | 0/6 | 6/6 | 0/6 | 0/6 |
| R1 | 0/6 | 4/6 | 1/6 | 1/6 |
| R3 | 0/6 | 5/6 | 3/6 | 1/6 |
| DIFT | 4/6 | 4/6 | 4/6 | 2/6 |

Answer distributions:

| Arm | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| R0 | 0 | 24 | 0 | 0 |
| R1 | 0 | 18 | 1 | 5 |
| R3 | 0 | 14 | 5 | 5 |
| DIFT | 8 | 5 | 6 | 5 |

R0's degenerate all-B policy happens to score 6/24 because six samples have answer B.
R1 and R3 remain strongly B-biased. R3 never answers A, and none of R0/R1/R3 is
accurate on A; the compact cue does not repair the A-position failure.

## 7. DIFT correction, corruption, and copying

| Quantity | Value |
|---|---|
| DIFT correct / errors | 14 / 10 |
| R3 correct | 9 |
| DIFT errors corrected by R3 | 1/10 (`brc-sc-02`) |
| DIFT-correct predictions corrupted by R3 | 6/14 (`brc-sc-06`, `-09`, `-12`, `-17`, `-19`, `-20`) |
| Maintained correct | 8 |
| Maintained wrong | 9 |
| Net change versus DIFT | -5 |
| DIFT top-1 agreement | 14/24 (0.583) |
| DIFT top-2 agreement | 19/24 (0.792) |
| Correct answers ranked 3rd or 4th by DIFT recovered | 0 |

DIFT's own prediction is always its top-1 label. Top-1 agreement means R3's label equals
that label; top-2 agreement means R3's label is one of DIFT's two highest-scoring labels.
Elsewhere, `dift_rank` means the rank of the **correct answer**, not the rank of the DIFT
prediction. These are different quantities and are not interchangeable.

R3's nine correct answers decompose as **eight DIFT top-1 copies plus one answer
whose correct option DIFT ranked second** (`brc-sc-02`). There is no correct answer
that required overturning both DIFT top-1 and top-2 and recovering a lower-ranked
candidate. Agreement with DIFT is recorded as agreement only; it is **not** evidence
of additional reasoning.

| Correct-answer rank in DIFT score order | Samples | R3 correct |
|---|---:|---:|---:|
| 1 (DIFT correct) | 14 | 8 |
| 2 | 5 | 1 |
| 3 | 1 | 0 |
| 4 | 4 | 0 |

### Required cases

| Case | Answer | DIFT | R0 | R1 | R3 | Outcome |
|---|---|---|---|---|---|---|
| `brc-sc-03` | C | A (top-1; correct answer C ranked 4th, margin 0.1632) | B | B | B | maintained wrong; fourth-ranked answer not recovered |
| `brc-sc-14` | A | D (top-1; correct answer A ranked 2nd, margin 0.000402) | B | B | D | copied a near-tied wrong top-1; maintained wrong |

In `brc-sc-03` the correct answer was DIFT's lowest-ranked candidate and all three
Qwen arms (R0/R1/R3) answered B. In `brc-sc-14` DIFT's top-1 margin was only 0.000402
and R3 copied D, although A was the correct answer and DIFT's second-ranked candidate. These cases show
the failure mode directly: the compact cue did not cause the model to test the
lower-ranked candidate or resolve a near-tie.

## 8. Integrity and provenance

- Frozen executable manifest: `3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125`.
- Backend config: `a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47`.
- Technical gate: `86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca`.
- Workload audit: `3e954085456d1a3a9f3c5cf36631973c804922e17c2723c1109f15484029b6cd`.
- G1 source packet: 148 files verified; parent manifest `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab`.
- Experiment packet: 21 files verified; checksums `27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0`.
- Preserved authorization-record bytes: `896df9c308b8fa2160e5b3eeeaf11e74be68df04226adebbc6e07e1501a715a1`; assistant correction: `54b99411133383c396f47a696b9a72c5a267bcbd96b43c96f62471fadef3c594`.
- Model: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`; frozen NF4 backend, FP16 compute, SDPA, greedy decoding, `max_new_tokens=8`, `use_cache=True`.
- Runtime: Transformers 4.57.6, bitsandbytes 0.50.2, Accelerate 1.10.1, torch 2.11.0+cu130, CUDA 13.0.
- 72 unique payload hashes; all 24 samples present; answer positions A/B/C/D six each; 72 attempts; 72 responses; 72 attempt results; zero retries.
- R0 has no image, no vision tensor, and no image grid. R1 and R3 have two images, exact grids, and exact token/grid checks. R3 additionally carries the frozen compact-cue text.
- Kaggle's host label showed `GPU T4 x2`, but the wrapper set `CUDA_VISIBLE_DEVICES=0`; the run reported `allocated_devices=1` and used one visible T4. A conservative host-level bound counting both physical devices is 1,425.84 device-seconds (0.396 h), still below the 2 h budget.

### Authorization-hash correction caveat

The preserved `AUTHORIZATION.json` is an assistant-produced structured record of the
human authorization message, not a human-signed document. Its bytes were preserved after
the pre-launch stop, but the record cannot by itself establish who typed the malformed
literal. Its `packet_checksums_sha256` value has 63 hexadecimal characters and cannot be
a SHA-256 digest. The actual 21-file packet checksum is the 64-character
`27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0`; the supplied
string equals it with one `e` missing at zero-based index 25.

`AUTHORIZATION_CORRECTION.json` is also assistant-authored, not a human-signed
amendment. It records the relationship, verifies all 21 packet files, and states that no
frozen packet bytes, manifest rows, or scientific scope changed. The correction record is
internally inconsistent about whether the malformed literal came from the human message
or the assistant's transcription; this packet does not resolve that authorship question.
An auditor should inspect the correction and the conversation record rather than treat
the correction as an additional authorization. The request count (72), manifest hash,
backend hash, and gate hash all match the preserved authorization record.

### Packaging checksum correction

The Kaggle wrapper wrote its checksum file before the final `KAGGLE_SUMMARY.json` update,
so the downloaded manifest listed `b4c518b5d16fc09a5aae66505ea948635758b52cdce550b2441b6a0ede8df3fc`
for a summary whose final digest is
`5b43d120f98b7457715f2851c7bd2601e516dc4e77a3c1589403ec3e9ad784e2`. All other
downloaded entries matched. The local analysis packet preserves the downloaded manifest
as `checksums.as_downloaded.sha256`, adds `PACKAGING_CORRECTION.json`, and regenerates
`checksums.sha256`. No raw response, attempt record, prediction, summary, or evaluator
output was changed. The Kaggle-hosted archive retains the original stale entry; the
corrected local archive is the analysis packet.

## 9. Limitations

1. **Exploratory n = 24.** The confidence intervals are wide, and the study is not a
   confirmatory benchmark. No population claim follows.
2. **Six samples per answer position.** Position-specific estimates are especially
   fragile, and R0's all-B policy makes R0 a prior baseline rather than a meaningful
   text-reasoning control.
3. **The DIFT baseline is frozen historical work, not a rerun.** It used a different
   execution and hardware envelope; only its 14/24 answer record is reused.
4. **No multiplicity adjustment.** R3-vs-R1 is the pre-specified primary comparison;
   the secondary comparisons are descriptive.
5. **The compact cue is text appended to a fixed prompt.** The experiment cannot
   separate cue content from added prompt length or attention dilution.
6. **The R3-vs-R2 question remains unanswered.** R2 was not run, and this experiment
   is not an exact P² reproduction.
7. **No causal claim.** The observed copying and position bias are consistent with the
   failure pattern but are not a mechanistic identification.

## 10. Artifacts and checksums

All paths are relative to the repository root.

| Artifact | SHA-256 |
|---|---|
| `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/results/blink_sc_compact_cue_utility_v1/run1/responses.jsonl` | `cc713a8f4c2710f1773602fbc1a61fa0a7231f252e09df2ea217c4940e168d7d` |
| `.../run1/predictions.json` | `720c59f131c345d4e65930745244d3639c2728b0de98fcd81fcb10bfdba091e2` |
| `.../run1/predictions.csv` | `f57fb8925d6c0eac2e4de9cb7dc5505614632ed189d72f13884eeab53155ea15` |
| `.../run1/run_summary.json` | `14e32fb27e49ebe1e4f7bdf7ddb0b63e4c25bc319eb669c897a9a6fd5c53e1de` |
| `.../run1/KAGGLE_SUMMARY.json` | `5b43d120f98b7457715f2851c7bd2601e516dc4e77a3c1589403ec3e9ad784e2` |
| `.../run1/checksums.sha256` | `4b432d26806fa60ac4bd3d9e565ac4f370baf578547a5ade29dcb59a1d800f1c` |
| `.../run1/PACKAGING_CORRECTION.json` | `c5991affba4b0fd86877cbdeb9098097fa6d44adac38a063a970aa270c70afed` |
| `.../run1/verification.json` | `ba155a5ad43f8f08629f1e74101f5f29c304eb62adb8fe25b5bdd8dc5e298e37` |
| `results/blink_sc_compact_cue_utility_v1_execution/analysis/summary.json` | `acacd83f79759bfba66cf5a87f1226adccf4bb0967f1069dbe119165dff3ab43` |
| `results/blink_sc_compact_cue_utility_v1_execution/analysis/per_sample.csv` | `b5c476dc866a89ae4236bfa395ac76363a9dbc51323cb1b291e52323e4cc6153` |
| `results/blink_sc_compact_cue_utility_v1_execution/blink_sc_compact_cue_scientific_run1_corrected.zip` | `f812b284dd6cf727ae8345de6c2fe47a06a35acc70b00e15de4651bf4ce5e40c` |
| `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/blink_sc_compact_cue_scientific_run1.zip` (original Kaggle output) | `c226882b47b0ce88fbd231e17a25d065c6c1b65920c114eac5c9756a9e0941fd` |

Kernel: https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

## 11. Final statement

The 72-request run is technically complete and internally valid. The compact cue's
direction versus R1 is positive, but the paired evidence is not significant. Against
the preserved DIFT baseline, R3 is lower in point accuracy, corrects only one DIFT
error, corrupts six DIFT-correct answers, recovers no third- or fourth-ranked answer,
and obtains eight of its nine correct answers by agreeing with DIFT's top-1. The
compact cue therefore has **no demonstrated utility as additional visual reasoning**
in this experiment. The appropriate decision is to hold, preserve the packet, and
require a separate design and authorization before any follow-up.
