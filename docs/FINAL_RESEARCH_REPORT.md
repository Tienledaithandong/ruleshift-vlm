# Final Research Report: RuleShift-VLM and BLINK-SC Compact-Cue Line

**Status:** **CLOSED - NO-GO** for the current Qwen2.5-VL-7B-Instruct NF4 compact-cue reasoning and DIFT-VLM arbitration approach.

**Date:** 2026-11-29 (UTC)

**Decision basis:** Human decision after the completed 72-request scientific experiment, dated 2026-11-29.

**Document scope:** CPU documentation and audit only. No VLM request, specialist-tool execution, GPU use, benchmark, training, prompt tuning, model scaling, routing policy, or follow-up implementation was performed for this report.

**Primary experiment:** `blink_sc_compact_cue_utility_v1`

**Final kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

---

## 0. Executive summary

| Item | Result |
|---|---:|
| R0: text only | 6/24 (25.0%) |
| R1: two original images | 6/24 (25.0%) |
| R3: two images plus compact DIFT cue | 9/24 (37.5%) |
| DIFT tool-only baseline, preserved | 14/24 (58.3%) |
| Primary R3 minus R1 | +3/24 = +12.5 percentage points |
| Exact two-sided McNemar, R3 vs R1 | p = 0.453125 |
| Paired bootstrap 95% CI, R3 minus R1 | -8.33 to +33.33 percentage points |
| R3 minus DIFT | -5/24 = -20.833 percentage points |
| Exact two-sided McNemar, R3 vs DIFT | p = 0.125 |
| DIFT errors corrected by R3 | 1/10 |
| DIFT-correct predictions corrupted by R3 | 6/14 |
| DIFT rank-3 or rank-4 answers recovered by R3 | 0/5 |
| Perfect-selection oracle, DIFT or R3 | 15/24 = 62.5% |
| Oracle gain over DIFT alone | 1/24 = 4.167 percentage points |

The final experiment is technically complete: 72 authorized attempts, 72 completed responses, zero retries, zero failed attempts, and 72 valid strict-format outputs. It does not support the compact-cue intervention. R3 is three answers above R1, but the paired result is not statistically reliable at n = 24. R3 is five answers below the frozen DIFT tool-only baseline in point accuracy and corrects only one of DIFT's ten errors while corrupting six of its fourteen correct predictions.

The result does **not** show statistical equivalence between R3 and R1, and it does **not** show that Qwen2.5-VL-7B, NF4 quantization, or VLMs generally are incapable. The interval for R3 minus R1 extends to +33.33 points, and the interval for R3 minus DIFT includes zero. The appropriate conclusion is narrower: in this 24-sample development design, the compact cue did not demonstrate incremental reasoning utility beyond the frozen DIFT record.

The original dense-versus-compact question, R3 versus R2, remains **unanswered**. The earlier 96-request G2 run failed technically after two completed responses when the three-image R2 workload exceeded T4 memory. The two partial G2 responses were not merged into this experiment.

---

## 1. Original research question

### 1.1 Program question

The broader RuleShift research question was:

> When hidden environment dynamics change without warning, do frozen vision-language agents choose probes whose control value justifies their cost, and can structured counterfactual outcome reasoning reduce probe-decision regret and improve closed-loop return without access to the environment's generative model?

The program tested several partial proxies for that question: direct-action feasibility, prompt/belief sensitivity, NF4 capacity, structured counterfactual parsing, visual rule induction, atomic grounding, and a BLINK re-baseline. None of those tests was a real closed-loop RGB RuleShift experiment. The broad program question therefore remains unanswered.

### 1.2 Final experiment question

The final experiment narrowed the question to an offline semantic-correspondence task:

> Among 24 approved BLINK semantic-correspondence samples, does adding a compact, frozen DIFT-derived text cue to the same two original images change the frozen model's exact-answer accuracy relative to the matched image-only arm?

The primary estimand was the paired difference:

`Delta = (1/24) * sum_i (Y_R3_i - Y_R1_i)`

where `Y` is 1 only when the generated option exactly matches the frozen evaluator's answer. The comparison is a bundled manipulation: R3 changes the evidence supplied to the model, not merely the serialization of a dense map. It cannot isolate a compact-versus-dense representation effect.

### 1.3 Secondary questions

1. Does R1 improve over the text-only R0 arm?
2. Does R3 improve over the preserved DIFT tool-only baseline of 14/24?
3. Which DIFT errors does R3 correct, and which DIFT-correct predictions does R3 corrupt?
4. How often does R3 agree with DIFT's top-1 and top-2 candidates?
5. Does R3 recover answers that DIFT ranked third or fourth?
6. What are the answer-position distributions and per-position accuracies?
7. What are the input, visual, and output token counts, latency, memory, and end-to-end costs?

### 1.4 Questions this archive does not answer

- **R3 versus R2:** the dense-versus-compact representation question was not executed to completion. The G2 partial run produced no R2 or R3 response.
- **Broad RuleShift closed-loop utility:** no real RGB closed-loop experiment with the frozen model was completed.
- **General model capability:** the samples are 24 development items, not a population benchmark.
- **Causal effect of NF4:** no full-precision matched comparison was run.
- **Exact P-squared reproduction:** this is not an exact reproduction of the prior P-squared study.

---

## 2. Complete experimental chronology

Dates are recorded where the packet records them. The order below is the execution order, not a claim that every phase used the same model, prompt, or budget.

| Stage | Date (UTC) | Real attempts / completed | Outcome and disposition |
|---|---:|---:|---|
| Archived Qwen2.5-VL-3B P1 pilot | pre-2026-11-24 | 27 / 27 | 81 decisions from 27 distinct requests and 54 cache hits; all 81 selected `PROBE_RED`. Historical pilot only. |
| CPU research checkpoint | 2026-11-24 | 0 / 0 | Harness and references consolidated; no new model calls. |
| VLM decision smoke, A1 | not recorded | 12 / 12 of 48 | All 12 valid, 4/12 optimal, all `COMMIT`; A1 non-constant gate failed; A2/A3/controls not run. |
| Prompt/belief diagnostic | 2026-11-26 | 48 / 48 | Four arms, 12 each; all 48 valid and all `COMMIT`; visual-smoke gate failed. Together with A1 this is the 60-response BF16 3B evidence set. |
| 7B capacity feasibility | not recorded | 0 / 0 of 30 | Two setup attempts found a 15.636 GB T4 below the preregistered 19 GiB floor; no 7B request was attempted. Thirty-request stub audit only. |
| NF4 capacity feasibility | 2026-11-27 | 60 / 60 | 3B and 7B, 30 requests each; all controls passed; every benchmark response selected `COMMIT`; capacity gate failed; direct-action NF4 approach closed. |
| Structured counterfactual | not recorded | 0 / 0 | Stopped before inference: a deterministic public parser reached 12/12 on the proposed task, so a VLM arm had no remaining decision role. |
| Visual rule induction v2 | 2026-11-27 | 6 / 6 of 36 | Six positive controls attempted, 0/6 valid structured outputs; strict gate failed; 30 requests left unused. |
| Atomic visual grounding | 2026-11-27 | 18 / 18 | 18/18 valid; visual 9/12, both-correct pairs 3/6, object role 2/4; preregistered gates failed. |
| BLINK re-baseline | not recorded | 120 / 120 | 60 visual and 60 matched text-only; visual 32/60, text-only 25/60; +7/60, 95% cluster interval 0 to +23.33 points, exact McNemar p = 0.1185. Descriptive only. |
| BLINK SC-only G1, DIFT | not recorded | 0 VLM / 24 DIFT | DIFT completed all 24 samples; tool-only 14/24. No VLM request. |
| BLINK SC G2, 96-request representation run | not recorded | 3 / 2 | R0 and R1 completed; R2 failed on CUDA OOM at the third request; 93 unstarted; no R2/R3 response; primary question not estimable. |
| Compact-cue GPU preflight | 2026-11-29 | 2 synthetic / 2 | Packaging failure in v1 cost 14.559 s with zero attempts; v2 produced exactly two synthetic, unscored generations. Total preflight 249.976759 allocated device-seconds. |
| Compact-cue scientific run | 2026-11-29 | 72 / 72 | R0 24, R1 24, R3 24; zero retries; all strict outputs; primary result non-significant; compact-cue line closed by human decision. |

The final 72-request run was the only scientific execution under the `APPROVE 72` authorization. The archived pilot, A1, prompt/belief, NF4, v2, atomic, BLINK, G2, and DIFT stages are prior evidence and prior budgets. They were not rerun, merged, or charged to the 72-request authorization.

---

## 3. Methods and hypotheses

### 3.1 Final sample and design

- **Samples:** 24 approved BLINK semantic-correspondence items, `brc-sc-01` through `brc-sc-24`.
- **Answer balance:** six samples each with the correct answer at A, B, C, and D.
- **Images:** the two original images per sample; no downscaling, cropping, re-encoding, or substitution.
- **Arms:** R0 text-only, R1 two images plus question, R3 two images plus the frozen compact DIFT perception program. R2 was excluded because its three-image workload had already exceeded T4 memory.
- **Model:** `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- **Quantization and runtime:** NF4 double quantization, FP16 compute, SDPA, greedy decoding, `max_new_tokens=8`, `use_cache=True`, one visible Tesla T4. Runtime pins: Transformers 4.57.6, bitsandbytes 0.50.2, Accelerate 1.10.1, torch 2.11.0+cu130, CUDA 13.0.
- **Prompts:** inherited byte-for-byte from the approved G1 records. No prompt tuning was performed.
- **Execution:** one frozen 72-row sample-major manifest, 24 samples times three arms. Every attempt was recorded and fsynced before `backend.generate()`. No retry existed in the runner.
- **Leakage control:** the runner did not read the evaluator or reference answers; labels were used only after generation for scoring.

### 3.2 Hypotheses

| ID | Hypothesis | Operational test |
|---|---|---|
| H1 (primary) | R3 improves exact accuracy over R1 | Paired difference, exact McNemar, paired bootstrap CI |
| H2 | R1 improves over R0 | Same paired methods |
| H3 | R3 improves over the frozen DIFT baseline | Paired difference and exact McNemar on the same 24 samples |
| H4 | R3 uses the cue as reasoning, not merely as a top-1 copy | Correction of DIFT errors, corruption of DIFT-correct answers, top-1/top-2 agreement, rank recovery |
| H5 | R3 recovers answers DIFT ranked third or fourth | Per-sample rank transition |
| H6 | The cue's accuracy benefit, if any, justifies its cost | Tokens, latency, GPU seconds, memory, cost per correct |

These were development questions, not a confirmatory gate. No accuracy stopping rule or significance threshold was used to continue or stop the run.

### 3.3 Analysis

- Per-arm accuracy with Wilson 95% score intervals.
- Paired differences; exact two-sided McNemar tests; paired bootstrap with 100,000 percentile samples and seed `20261129`.
- Both-correct, arm-only, and both-wrong counts for each comparison.
- DIFT correction, corruption, maintenance, and net-change decomposition.
- DIFT top-1 and top-2 agreement; rank of the correct answer in DIFT score order.
- Answer-position distributions and per-position accuracy.
- Input, visual, and output token sums; per-request latency; GPU active time; peak allocated and reserved VRAM.
- P95 latency uses the empirical order statistic at zero-based index `floor(0.95 * (n - 1))`, the 22nd of 24 requests; it is not interpolated.

### 3.4 Earlier methods

The earlier phases used different interfaces and are not pooled with the final accuracy estimate. The A1 and prompt/belief diagnostics tested direct-action JSON with a constant-action gate. The NF4 capacity study tested 3B and 7B direct action with six positive controls per model. The v2 study required structured positive-control tables before base or nuisance inference. The atomic study used a one-enum answer contract with matched masks. The BLINK re-baseline used official images and prompts with a matched text-only arm. The G2 study planned R0, R1, R2, and R3 on 24 SC samples with a 96-request cap. The DIFT G1 study was a specialist-tool-only stage.

---

## 4. Results

### 4.1 Execution validity

| Item | Result |
|---|---:|
| Authorized / attempted / completed | 72 / 72 / 72 |
| Failed generation attempts | 0 |
| Automatic retries | 0 |
| Valid outputs | 72/72 |
| Strict-format outputs | 72/72 |
| Invalid outputs | 0 |
| Output tokens per response | 3 for every response |
| Truncated responses | 0 |
| R2 executed | No |
| DIFT rerun | No |
| Reference answers read during generation | No |

All 72 raw responses and all 72 attempt records are preserved. The run completed within the 72-attempt and 2-device-hour limits.

### 4.2 Per-arm accuracy

Wilson intervals are 95% and are computed on 24 paired samples.

| Arm | Correct / 24 | Accuracy | Wilson 95% CI | Valid | Strict | Mean latency | GPU seconds |
|---|---:|---:|---|---:|---:|---:|---:|
| R0 text only | 6 | 0.250 | 0.120 to 0.449 | 24/24 | 24/24 | 575.8 ms | 13.753 |
| R1 two images | 6 | 0.250 | 0.120 to 0.449 | 24/24 | 24/24 | 9,329.0 ms | 213.444 |
| R3 two images plus cue | 9 | 0.375 | 0.212 to 0.573 | 24/24 | 24/24 | 9,999.8 ms | 229.563 |
| DIFT tool only, preserved | 14 | 0.583 | 0.388 to 0.755 | not applicable | not applicable | not applicable | cached |

The DIFT row is a score-ranking result, not generated text. Its `Valid` and `Strict` cells are therefore marked not applicable rather than 24/24. The preserved baseline is 14/24; its one-sided binomial p-value against a 0.25 random expectation is 0.0005230927809023456.

### 4.3 Primary comparison: R3 versus R1

| Quantity | Value |
|---|---:|
| R1 correct | 6/24 (0.250) |
| R3 correct | 9/24 (0.375) |
| Difference, R3 minus R1 | +3/24 = +0.125 = +12.5 points |
| Both correct | 4 |
| R1-only correct | 2 (`brc-sc-01`, `brc-sc-22`) |
| R3-only correct | 5 (`brc-sc-02`, `brc-sc-07`, `brc-sc-08`, `brc-sc-11`, `brc-sc-23`) |
| Neither correct | 13 |
| Discordant pairs | 7 |
| Exact two-sided McNemar p | 0.453125 |
| Paired bootstrap 95% CI | -0.083333 to +0.333333 (-8.33 to +33.33 points) |

The point estimate is positive, but the p-value is not small and the interval includes zero and effects larger than the observed one. The result is **not statistically reliable** at this sample size. It is also not evidence of equivalence.

### 4.4 Secondary comparisons

Table orientation is explicit: `First` and `Second` identify the arms, and the difference is always `First - Second`.

| Comparison | First correct | Second correct | Difference (first - second) | First-only IDs | Second-only IDs | Both | Neither | Exact p | Paired 95% CI |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| R1 vs R0 | 6/24 | 6/24 | 0/24 = 0.0 | `brc-sc-01`, `brc-sc-22` | `brc-sc-02`, `brc-sc-23` | 4 | 16 | 1.000000 | -0.166667 to +0.166667 |
| R3 vs R0 | 9/24 | 6/24 | +3/24 = +0.125 | `brc-sc-01`, `brc-sc-07`, `brc-sc-08`, `brc-sc-11` | `brc-sc-18` | 5 | 14 | 0.375000 | -0.041667 to +0.291667 |
| R3 vs DIFT | 9/24 | 14/24 | -5/24 = -0.208333 | `brc-sc-02` | `brc-sc-06`, `brc-sc-09`, `brc-sc-12`, `brc-sc-17`, `brc-sc-19`, `brc-sc-20` | 8 | 9 | 0.125000 | -0.416667 to 0.000000 |

R1 and R0 are tied at 6/24 with opposite two-sample replacements. R3 is three points above R0, but that difference is not statistically reliable. R3 is five points below DIFT; the interval reaches zero, so the data do not establish an inferiority effect, but the point estimate is lower.

### 4.5 DIFT correction, corruption, and rank recovery

| DIFT correct | R3 correct | Count | Samples |
|---|---|---:|---|
| Yes | Yes | 8 | both correct |
| Yes | No | 6 | `brc-sc-06`, `brc-sc-09`, `brc-sc-12`, `brc-sc-17`, `brc-sc-19`, `brc-sc-20` |
| No | Yes | 1 | `brc-sc-02` |
| No | No | 9 | `brc-sc-03`, `brc-sc-04`, `brc-sc-05`, `brc-sc-10`, `brc-sc-14`, `brc-sc-16`, `brc-sc-18`, `brc-sc-21`, `brc-sc-22` |

- DIFT errors corrected: **1/10**.
- DIFT-correct predictions corrupted: **6/14**.
- Net improvement over DIFT: **-5**.
- Transitions from R3 versus DIFT: maintained correct 8, maintained wrong 9, corrected 1, corrupted 6.
- Agreement with DIFT top-1: **14/24 = 58.3%**.
- Agreement with DIFT top-2: **19/24 = 79.2%**.
- Correct answers ranked third or fourth by DIFT: **5 samples**.
- Those rank-3/4 answers recovered by R3: **0/5**.

The `dift_rank` field is the rank of the **correct answer** in DIFT score order, not the rank of the DIFT prediction. DIFT's prediction is always its top-1 candidate.

| Correct-answer rank in DIFT order | Samples | R3 correct on those samples |
|---|---:|---:|
| 1 | 14 | 8 |
| 2 | 5 | 1 |
| 3 | 1 | 0 |
| 4 | 4 | 0 |

Of R3's nine correct answers, eight are exact DIFT top-1 copies and one (`brc-sc-02`) is the candidate DIFT ranked second. None is a rank-3/4 recovery. Copying is recorded as agreement only; it is not counted as additional reasoning.

### 4.5.1 Per-sample transitions

The DIFT column is the DIFT top-1 prediction. The rank column is the rank of the correct answer in DIFT score order. The last column compares R3 with DIFT.

| Sample | DIFT top-1 | R0 | R1 | R3 | Correct-answer DIFT rank | R3 vs DIFT |
|---|---|---|---|---|---:|---|
| brc-sc-01 | C | B | C | C | 1 | shared correct |
| brc-sc-02 | A | B | D | B | 2 | corrected |
| brc-sc-03 | A | B | B | B | 4 | shared wrong |
| brc-sc-04 | B | B | B | B | 4 | shared wrong |
| brc-sc-05 | D | B | D | D | 2 | shared wrong |
| brc-sc-06 | A | B | B | B | 1 | corrupted |
| brc-sc-07 | D | B | B | D | 1 | shared correct |
| brc-sc-08 | C | B | B | C | 1 | shared correct |
| brc-sc-09 | D | B | B | B | 1 | corrupted |
| brc-sc-10 | A | B | B | B | 4 | shared wrong |
| brc-sc-11 | C | B | B | C | 1 | shared correct |
| brc-sc-12 | A | B | B | B | 1 | corrupted |
| brc-sc-13 | B | B | B | B | 1 | shared correct |
| brc-sc-14 | D | B | B | D | 2 | shared wrong |
| brc-sc-15 | B | B | B | B | 1 | shared correct |
| brc-sc-16 | D | B | B | D | 4 | shared wrong |
| brc-sc-17 | C | B | D | D | 1 | corrupted |
| brc-sc-18 | C | B | B | C | 3 | shared wrong |
| brc-sc-19 | A | B | B | B | 1 | corrupted |
| brc-sc-20 | A | B | B | B | 1 | corrupted |
| brc-sc-21 | A | B | B | B | 2 | shared wrong |
| brc-sc-22 | C | B | D | C | 2 | shared wrong |
| brc-sc-23 | B | B | D | B | 1 | shared correct |
| brc-sc-24 | B | B | B | B | 1 | shared correct |

The table makes the pattern visible: R3 is identical to R1 on most rows; the five R3 gains are `02`, `07`, `08`, `11`, and `23`, while its two losses against R1 are `18` and `22`. Against DIFT it gains only `02` and loses `06`, `09`, `12`, `17`, `19`, and `20`.

### 4.6 Answer-position behavior

| Correct-answer position | Samples | R0 correct | R1 correct | R3 correct | DIFT correct |
|---|---:|---:|---:|---:|---:|
| A | 6 | 0 | 0 | 0 | 4 |
| B | 6 | 6 | 4 | 5 | 4 |
| C | 6 | 0 | 1 | 3 | 4 |
| D | 6 | 0 | 1 | 1 | 2 |
| Total | 24 | 6 | 6 | 9 | 14 |

| Arm | Answer distribution |
|---|---|
| R0 | B 24 |
| R1 | B 18, C 1, D 5 |
| R3 | B 14, C 5, D 5 |
| DIFT | A 8, B 5, C 6, D 5 |

**No VLM condition predicted answer A.** This is a behavioral fact about these three Qwen arms on this sample; it is not a general claim about the model family. DIFT did predict A on eight samples.

R3's net movement relative to R1 is four predictions from B to C: B falls from 18 to 14 and C rises from 1 to 5. D remains five; A remains zero.

### 4.7 Required cases

**`brc-sc-03` (correct answer C; no recovery).** DIFT scores were A 0.38061463832855225, B 0.18919725716114044, C 0.08142697066068649, D 0.21741244196891785. DIFT top-1 was A; the correct C was ranked fourth; the top-1 margin was 0.1632021963596344. R0, R1, and R3 all answered B. All three Qwen arms were wrong; R3 did not output a DIFT top-2 candidate and did not recover the low-ranked correct answer.

**`brc-sc-14` (correct answer A; apparent top-1 copy).** DIFT scores were A 0.32839879393577576, B 0.2519249320030216, C 0.2976876199245453, D 0.3288012742996216. DIFT top-1 was D, but the margin over A was only 0.0004024803638458252; the correct A was ranked second. R0 and R1 answered B; R3 answered D. All were wrong. R3's answer is an exact copy of DIFT top-1 on a near-tie, not evidence of resolving the lower-ranked candidate.

**`brc-sc-02` (the single R3-only correct).** R3 corrected a DIFT error, but the answer was the candidate DIFT ranked second, not a rank-3/4 recovery. It is the one unique correct prediction R3 contributes beyond DIFT.

### 4.8 Earlier headline results retained for context

| Phase | Headline | Disposition |
|---|---|---|
| Archived 3B pilot | 81 decisions from 27 requests; all `PROBE_RED` | Historical pilot only |
| A1 smoke | 12/12 valid; all `COMMIT`; 4/12 optimal | Gate failed |
| Prompt/belief | 48/48 valid; all `COMMIT` | Gate failed; 3B line closed |
| NF4 capacity | 60/60 requests; 12/12 controls passed; both 3B and 7B benchmark all `COMMIT` | Direct-action NF4 approach closed |
| v2 | 6/6 attempted positive controls; 0/6 valid structured outputs | Gate failed; 30 requests unused |
| Atomic | 18/18 valid; 9/12 exact visual; 3/6 both-correct pairs; 2/4 object role | Gates failed |
| BLINK re-baseline | 32/60 visual vs 25/60 text; +11.67 points; p = 0.1185; interval includes zero | Descriptive only |
| DIFT SC-only | 14/24 = 58.3% | Tool-only baseline preserved |
| G2 | 3 attempts, 2 responses, R2 OOM | Technical failure; R3-vs-R2 not estimable |

---

## 5. Positive, negative, and inconclusive results

### 5.1 Positive results

- The final technical pipeline worked: 72/72 attempts completed, 72/72 valid, 0 retries, and exact token delivery on every request.
- The frozen DIFT tool-only baseline is a positive result on this sample: 14/24, Wilson interval 0.388 to 0.755, one-sided p = 0.000523 against 0.25 chance.
- The BLINK re-baseline produced a descriptive visual advantage of +7/60 over matched text-only, but its interval includes zero and the result is not confirmatory.
- The compact cue produced a positive point direction versus R1 (+3/24), and R3 was cheaper per correct answer than R1 in this run.
- Positive controls in the NF4 capacity study passed 12/12 across the two models, showing that the models could emit each requested action under explicit instruction.

### 5.2 Negative results

- The 3B direct-action diagnostics collapsed to `COMMIT`: A1 12/12, prompt/belief 48/48, and NF4 48/48 benchmark responses (12/12 controls passed).
- The v2 positive-control gate failed before base or nuisance inference; 0/6 positive controls were valid.
- The atomic diagnostic failed its exact-answer, pair-consistency, and object-role gates.
- The compact cue did not demonstrate incremental reasoning utility: it corrected 1/10 DIFT errors, corrupted 6/14 correct DIFT predictions, recovered 0/5 rank-3/4 answers, and eight of its nine correct answers were DIFT top-1 copies.
- R3 was not above the DIFT point estimate; it was five answers below it.
- No VLM arm predicted A on any of the six A-correct samples.

### 5.3 Inconclusive results

- **R3 versus R1:** the +12.5-point estimate is compatible with zero and with a large positive effect. The experiment does not establish either superiority or equivalence.
- **R3 versus DIFT:** the -20.833-point estimate is not statistically established as inferiority; the interval reaches zero. It is also not evidence that the two are equivalent.
- **R3 versus R2:** no R2 or R3 response exists from G2; the dense-versus-compact question is unanswered.
- **BLINK visual versus text:** the +11.67-point estimate has an interval from 0 to +23.33 and p = 0.1185; it is descriptive, not confirmatory.
- **Broad RuleShift utility:** no closed-loop RGB experiment was completed, so the program question remains unanswered.
- **General model capability:** 24 development samples and a single checkpoint cannot support a general incapability claim.

---

## 6. Technical failures versus scientific failures

| Event | Classification | Consequence |
|---|---|---|
| 7B capacity hardware stop | Technical / resource | The 15.636 GB T4 was below the preregistered 19 GiB floor; zero 7B requests were made. |
| G2 R2 CUDA OOM | Technical | The third request attempted 4.03 GiB with 2.65 GiB free and 11.91 GiB already in use; two responses completed, 93 requests unstarted, no R3-vs-R2 estimate. |
| Prompt/belief Kaggle v1 and v2 | Technical / packaging | Zero model calls in each; only v3 executed the 48 requests. |
| Compact-cue preflight v1 packaging failure | Technical / packaging | 14.559 s, zero scored attempts; v2 reran the preflight only and produced two synthetic, unscored generations. |
| G1 DIFT smoke setup failure | Technical | 28.791 s, zero samples; included in all-attempt accounting; the successful smoke and remaining stages produced the 24 records. |
| Compact-cue checksum packaging mismatch | Technical / metadata | The wrapper wrote checksums before finalizing `KAGGLE_SUMMARY.json`; raw scientific records were not changed. |
| 63-character authorization checksum literal | Provenance / clerical | The literal is not a valid SHA-256; the actual 64-character digest was computed from the manifest bytes. No character was inferred as authorization. |
| Constant `COMMIT` behavior | Scientific | The model did not produce the required action variation; this is a behavioral result, not a parser or load failure. |
| v2 positive-control failure | Scientific / interface | The model produced no valid structured positive-control table; the run stopped by design. |
| Atomic gate failure | Scientific | Semantic object-role binding and one movement case failed despite perfect formatting. |
| Compact-cue negative result | Scientific | The cue did not show incremental reasoning utility on this sample. |

Technical failure explains why some questions were not answered. It does not convert a failed scientific gate into a positive result, and no failed stage was retried to manufacture one.

---

## 7. DIFT and VLM complementarity

### 7.1 Paired outcome table

| DIFT | R3 | Count | Interpretation |
|---|---|---:|---|
| Correct | Correct | 8 | shared successes |
| Correct | Wrong | 6 | DIFT-only successes; R3 corrupted them |
| Wrong | Correct | 1 | R3-only success (`brc-sc-02`) |
| Wrong | Wrong | 9 | shared failures |

DIFT alone: 14/24. R3 alone: 9/24. Union: 15/24. The two predictors are not complementary in a way that supports the compact cue: R3 adds one unique correct answer while losing six that DIFT already had.

### 7.2 Oracle upper bound

A perfect retrospective selector that chooses the correct prediction when either predictor is correct would score:

`8 + 6 + 1 = 15/24 = 62.5%`

Its maximum improvement over DIFT on this fixed sample is:

`15/24 - 14/24 = 1/24 = 4.167 percentage points`

This is a retrospective fixed-prediction upper bound on 24 development samples. It is not a deployable arbitration policy, not an estimate of a population-level oracle, and not evidence that a selector can be learned. No arbitration policy was developed or authorized.

### 7.3 Copying and reasoning

DIFT top-1 agreement was 14/24; top-2 agreement was 19/24. Eight of R3's nine correct answers were exact top-1 copies, and the ninth was a top-2 candidate. The single correction (`brc-sc-02`) is real but too small to offset six corruptions. The data therefore do not show that the compact cue added reasoning beyond the DIFT record; they show that R3 usually reproduced DIFT's leading candidate and sometimes departed from it incorrectly.

### 7.4 Required failure cases

The two required cases show different failure modes:

- `brc-sc-03`: DIFT put the correct C last, with a large top-1 margin. All three Qwen arms answered B. This is a specialist-tool failure that the VLM did not repair.
- `brc-sc-14`: DIFT's top-1 D beat the correct A by 0.000402; R3 copied D. This is an apparent top-1 copy on a near-tie, not evidence of resolving the ambiguity.

---

## 8. Reproducibility and provenance limitations

### 8.1 Frozen scientific artifacts

| Artifact | SHA-256 |
|---|---|
| Request manifest | `3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125` |
| Backend configuration | `a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47` |
| Technical gate | `86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca` |
| Packet checksum manifest, computed file digest | `27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0` |
| Run checksum manifest | `4b432d26806fa60ac4bd3d9e565ac4f370baf578547a5ade29dcb59a1d800f1c` |
| Raw responses | `cc713a8f4c2710f1773602fbc1a61fa0a7231f252e09df2ea217c4940e168d7d` |
| Predictions JSON | `720c59f131c345d4e65930745244d3639c2728b0de98fcd81fcb10bfdba091e2` |
| Analysis summary | `acacd83f79759bfba66cf5a87f1226adccf4bb0967f1069dbe119165dff3ab43` |
| Per-sample analysis | `b5c476dc866a89ae4236bfa395ac76363a9dbc51323cb1b291e52323e4cc6153` |

The packet checksum manifest is 1,971 bytes and has 21 entries; all 21 entries verify. The run checksum manifest has 14 entries; all 14 verify. The G1 source packet has 148 immutable files and parent manifest `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab`; its checksum manifest is `928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286`.

### 8.2 Authorization provenance audit

The audit distinguishes three different things:

1. **Human-provided authorization:** the human decision label and scope in the conversation. There is no cryptographic human signature, reviewer identity, or independently signed authorization file.
2. **Assistant-generated recommendations:** the protocol, feasibility, results, analysis, and decision documents. These are scientific work products, not human approvals.
3. **Assistant-generated structured execution records:** `AUTHORIZATION.json`, `AUTHORIZATION_CORRECTION.json`, run summaries, manifests, and packaging corrections. Their presence records what the assistant wrote; it does not create human provenance.

`AUTHORIZATION.json` is a 1,320-byte assistant-generated record. It contains a 63-character `packet_checksums_sha256` literal:

`27097535216d498e530cc052de989bdab4fe6560ebf081fffb437255d393ca0`

That string has 63 hexadecimal characters and is not a valid SHA-256. Independently hashing the 1,971-byte checksum manifest produces the 64-character digest:

`27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0`

The two strings agree through zero-based index 25. At index 26 the computed digest has `e` and the supplied literal has `9`; the digest is one character longer thereafter. The correction's insertion-at-25 wording reconstructs the same string because the literal already has an `e` at index 25, so the audit does not assign which adjacent `e` was inserted. This is a computed comparison, not a reconstruction of the literal, and no character was added to the preserved authorization record.

`AUTHORIZATION_CORRECTION.json` records an `e` insertion at index 25 and records the actual digest, but it is assistant-generated and internally inconsistent: its `reason` calls the literal the human authorization's, while its `note` calls it the assistant's prior transcription. The correction also has no author identity or signature. The origin of the missing character is therefore unresolved. The correction's hash is `54b99411133383c396f47a696b9a72c5a267bcbd96b43c96f62471fadef3c594`; the original authorization record's hash is `896df9c308b8fa2160e5b3eeeaf11e74be68df04226adebbc6e07e1501a715a1`.

The audit found no 63-character checksum literal in the earlier Markdown reports; their rendered 64-character strings are computed digests. This report intentionally reproduces the preserved 63-character literal only for audit. If a downstream copy displayed 63 characters without that context, that literal is not a valid SHA-256 and must not be treated as one. The preserved 63-character field remains invalid regardless of the computed digest.

### 8.3 Packaging correction

The Kaggle wrapper wrote `checksums.sha256` before finalizing `KAGGLE_SUMMARY.json`. The downloaded manifest therefore listed:

`b4c518b5d16fc09a5aae66505ea948635758b52cdce550b2441b6a0ede8df3fc`

The actual summary digest is:

`5b43d120f98b7457715f2851c7bd2601e516dc4e77a3c1589403ec3e9ad784e2`

The local packet preserves the downloaded manifest as `checksums.as_downloaded.sha256` (SHA-256 `8ccb321b3b9472f6c5c2b0208bc755567017471040a4ec664cb217c0d64e6f36`; 12 entries, one stale entry) and adds `PACKAGING_CORRECTION.json` (SHA-256 `c5991affba4b0fd86877cbdeb9098097fa6d44adac38a063a970aa270c70afed`). The corrected local `checksums.sha256` has 14 entries and verifies all 14. The raw responses, predictions, attempt records, and summary bytes were not modified.

The corrected archive is `blink_sc_compact_cue_scientific_run1_corrected.zip`, SHA-256 `f812b284dd6cf727ae8345de6c2fe47a06a35acc70b00e15de4651bf4ce5e40c`, 70,367 bytes. The original archive is `blink_sc_compact_cue_scientific_run1.zip`, SHA-256 `c226882b47b0ce88fbd231e17a25d065c6c1b65920c114eac5c9756a9e0941fd`, 69,954 bytes. The Kaggle-hosted archive retains the stale manifest; the corrected local packet is the analysis packet.

### 8.4 Hardware and allocation

The Kaggle page reported `GPU T4 x2`. The wrapper set `CUDA_VISIBLE_DEVICES=0`; the run summary records `allocated_devices = 1`, and all runner accounting uses one visible device. This is **single-visible-device execution on a two-GPU host**, not a claim that the host physically allocated only one T4. A conservative host-level bound counts both physical devices for the full kernel wall and is reported separately.

### 8.5 Scientific limitations

- n = 24; the experiment is exploratory development evidence, not a population estimate.
- Arms ran in fixed sample-major order; latency is order-confounded and not randomized.
- DIFT is a historical cached measurement from a different run, not a controlled same-kernel comparator.
- The sample is one BLINK task (semantic correspondence), not full BLINK.
- The compact cue is a bundled manipulation; it does not isolate representation from information access.
- No repeat run, no second seed, and no prompt variation were performed.
- No full-precision comparison was run, so NF4 causation is not established.
- The G2 partial responses are preserved but not merged; the 96-request R3-vs-R2 dataset was not produced.
- The experiment is not an exact P-squared reproduction and is not a deployable arbitration policy.

---

## 9. Cumulative request and compute accounting

### 9.1 Real VLM generation attempts

| Phase | Attempts | Completed responses | Notes |
|---|---:|---:|---|
| Archived 3B P1 pilot | 27 | 27 | 81 decisions; 54 cache hits; historical |
| A1 decision smoke | 12 | 12 | 12 of 48 planned; gate stop |
| Prompt/belief diagnostic | 48 | 48 | Four arms of 12 |
| 7B capacity feasibility | 0 | 0 | 30 stub requests; hardware stop |
| NF4 capacity feasibility | 60 | 60 | 3B 30 and 7B 30; 12 controls |
| Structured counterfactual | 0 | 0 | Parser audit only |
| Visual rule induction v2 | 6 | 6 | 6 of 36; gate stop |
| Atomic visual grounding | 18 | 18 | Full 18 |
| BLINK re-baseline | 120 | 120 | 60 visual and 60 text-only |
| BLINK SC G2 | 3 | 2 | R2 OOM; 93 unstarted |
| Compact-cue scientific run | 72 | 72 | Final experiment |
| **Current line, excluding archived pilot** | **339** | **338** | One failed G2 attempt |
| **All listed real attempts** | **366** | **365** | Includes archived pilot |

The 72-request authorization applies only to the final row. The earlier rows are prior evidence with their own caps; they were not rerun or merged. The one failed real attempt is `brc-sc-01-r2` in G2; it produced no response record.

### 9.2 Synthetic technical tests

| Suite | Executions | Real model? |
|---|---:|---|
| Decision smoke stub dry run | 48 | No, deterministic stub |
| Prompt/belief stub dry run | 48 | No, deterministic stub |
| NF4 capacity stub dry run | 60 | No, deterministic stub |
| 7B capacity stub dry run | 30 | No, deterministic stub |
| v2 synthetic runner dry run | 36 | No, deterministic stub |
| Compact-cue GPU preflight | 2 | Yes, real NF4 model; synthetic fixture; unscored |
| **Total synthetic technical executions** | **224** | 222 no-model stubs plus 2 real-model unscored generations |

These are counted once from the canonical dry-run summaries; subset re-runs and repeated packaging preflights are not double-counted. They are not part of the 366 scientific generation attempts. If all backend `generate` calls are counted together, the total is 366 real scientific calls plus the 2 synthetic GPU calls; the 222 stub calls do not load the model.

### 9.3 Specialist-tool executions

| Item | Count / value |
|---|---:|
| DIFT samples executed | 24 (4 smoke + 20 remaining) |
| DIFT attempts | 3 (one setup failure with 0 samples, two successful stages) |
| DIFT tool-only correct | 14/24 |
| LLMDet executions | 0 |
| VLM requests in G1 | 0 |
| Training runs | 0 |
| Final compact-cue DIFT reruns | 0 |
| DIFT all-attempt wall | 838.691 s |
| DIFT all-attempt allocated device-seconds | 1,677.383 s (two devices) |
| DIFT successful-sample allocated device-seconds | 1,619.801725820 s |
| DIFT GPU wall | 641.756171346 s |

The 24 DIFT records are cached evidence. The final compact-cue run consumed zero new DIFT GPU time.

### 9.4 Compute accounting

Only the final compact-cue experiment has a complete one-device budget reconciliation. Earlier phases used different allocation counts, measurement boundaries, and in some cases only partial runtime records. The table reports exact recorded values and does not invent a single cross-phase total.

| Phase | Wall | GPU active | Allocated device-seconds |
|---|---:|---:|---:|
| A1 smoke | 83.261 s real-execute | 24.1888 s | not recorded as a single device-second total |
| Prompt/belief | 277.856475111 s kernel | 111.571374894 s | not recorded as a single device-second total |
| NF4 capacity, 3B + 7B | 499.333246356 s kernel combined | 85.00992653 s combined | 499.333246356 s, one visible device per run |
| v2 | 411.815 s wall | not consolidated in the report | not recorded as a single device-second total |
| Atomic | 173.9 s kernel | 27.29 s | not recorded as a single device-second total |
| BLINK re-baseline | 394.0 s kernel | 186.1 s | not recorded as a single device-second total |
| G2 partial run | not separately recorded | not separately consolidated | 533.88 s (recorded 0.1483 device-hours at two allocated devices) |
| Compact-cue final | 558.837767676 s runner; 712.920079438 s kernel | 456.76020915 s | 558.837767676 s runner; 712.920079438 s kernel |
| DIFT G1 | 838.691 s all attempts | 641.756171346 s | 1,677.383 s all attempts (two devices); 1,619.801725820 s successful samples |

For the final compact-cue run:

| Quantity | Value |
|---|---:|
| Runner wall / one-device allocated | 558.837767676 s = 0.155232713 h |
| Kernel wall / one-device allocated | 712.920079438 s = 0.198033355 h |
| GPU active time | 456.76020915 s |
| Conservative two-physical-device host bound | 1,425.840158876 s = 0.396066711 h |
| Authorized budget | 7,200 device-seconds = 2 h |
| Runner budget share | 7.76% |
| Kernel budget share | 9.90% |
| Conservative dual-host share | 19.80% |
| Peak allocated VRAM | 11,645,663,232 bytes |
| Peak reserved VRAM | 12,683,575,296 bytes |
| Minimum free VRAM | 2,808,938,496 bytes |
| Minimum allocated headroom | 3,990,374,400 bytes |
| Runner model-load/setup | 48.819625715 s |
| Pure `from_pretrained` metadata | 22.19812039599998 s |

The three time concepts are distinct: **GPU active** is the sum of per-request GPU intervals; **runner wall** is one-device elapsed time for the scientific run; **kernel wall** includes wrapper and setup work; **allocated device-seconds** multiply wall by allocated devices. The dual-host bound is an upper accounting bound, not an observed second-GPU use.

### 9.5 Cost summary

| Metric | R0 | R1 | R3 |
|---|---:|---:|---:|
| Input tokens | 5,640 | 84,435 | 90,885 |
| Visual tokens | 0 | 78,699 | 78,699 |
| Text tokens | 5,640 | 5,736 | 12,186 |
| Output tokens | 72 | 72 | 72 |
| Mean latency | 575.760 ms | 9,329.032 ms | 9,999.795 ms |
| Median latency | 506.349 ms | 9,413.936 ms | 10,267.954 ms |
| P95 latency | 519.049 ms | 11,393.243 ms | 12,319.799 ms |
| GPU seconds | 13.753 | 213.444 | 229.563 |
| Peak allocated | 6,130,601,472 B | 11,016,999,936 B | 11,645,663,232 B |
| Peak reserved | 8,338,276,352 B | 12,171,870,208 B | 12,683,575,296 B |

R3 versus R1: mean latency +670.764 ms (+7.19%), median +854.018 ms (+9.07%), P95 +926.556 ms (+8.13%), GPU time +16.118 s (+7.55%), and input text +6,450 tokens. R3 text is 507 to 508 tokens per request; R1 text is 239 per request; R0 text is 235 per request. All outputs were exactly three generated tokens.

Cost per correct answer, using observed GPU seconds: R0 2.292 s, R1 35.574 s, R3 25.507 s. DIFT cached preprocessing is 45.840 s per correct on GPU wall or 115.700 s per correct on allocated device time. Charging cached DIFT to R3 gives 96.813 s per correct on GPU wall and 205.485 s per correct on allocated device time. The R3-per-correct advantage over R1 is fragile because the +3 accuracy difference is non-significant.

End-to-end cached accounting: DIFT plus R3 is 871.318701553 s GPU wall and 1,849.364256027 allocated device-seconds. A full serialized kernel plus DIFT wall is 1,354.676 s, or 56.445 s per sample and 150.519 s per correct answer. These are descriptive development costs; no energy or dollar price is invented because the GPU allocation was free.

---

## 10. Reusable research components

The archive contains reusable artifacts, not a claim that the intervention succeeded:

| Component | Location | Reuse value |
|---|---|---|
| Frozen 72-row request manifest | `results/blink_sc_compact_cue_utility_v1/request_manifest.json` | Exact arm/sample/payload mapping with 72 unique hashes |
| Backend and technical gate | `results/blink_sc_compact_cue_utility_v1/backend_config.json`, `technical_gate.json` | Frozen model, quantization, runtime, and feasibility contract |
| One-shot runner | `scripts/run_blink_sc_compact_cue.py` | Hash verification, pre-generation attempt logging, no-retry execution, per-request accounting |
| Analysis implementation | `scripts/analyze_blink_sc_compact_cue.py` | Wilson intervals, exact McNemar, paired bootstrap, DIFT rank decomposition, cost tables |
| Raw run packet | `results/blink_sc_compact_cue_utility_v1_execution/.../run1/` | 72 attempts, 72 responses, predictions, summaries, verification |
| DIFT G1 packet | `results/blink_representation_controlled_sc_only_v1/g1_dift_final/` | 24 canonical records, maps, R2/R3 payloads, tool-only evaluator |
| Corrected packaging pattern | `PACKAGING_CORRECTION.json`, `checksums.as_downloaded.sha256` | Explicit separation of downloaded metadata from corrected local checksums |
| Audit trail | `AUTHORIZATION.json`, `AUTHORIZATION_CORRECTION.json`, `docs/` reports | Evidence of what was authorized, executed, and later corrected, including the unresolved 63-character literal |

The reusable value is the frozen protocol, integrity discipline, and negative evidence. The code and packets are not a production router, not a trained system, and not authorization for another run.

---

## 11. Final closure decision

**Decision: NO-GO. Close the current RuleShift-VLM and BLINK-SC compact-cue research line.**

Reasons:

1. The compact cue's primary gain over the matched image-only arm is not statistically reliable at n = 24.
2. The compact cue is below the frozen DIFT tool-only baseline in point accuracy and does not repair DIFT's errors at a useful rate.
3. The reasoning decomposition is unfavorable: 1/10 DIFT errors corrected, 6/14 correct DIFT predictions corrupted, and 0/5 rank-3/4 recoveries.
4. Eight of nine R3 correct answers are exact DIFT top-1 copies, so the experiment does not demonstrate incremental reasoning.
5. The perfect-selection oracle offers only 1/24 over DIFT on this fixed sample; there is no basis for an arbitration policy.
6. The earlier direct-action, v2, atomic, and G2 stages already failed their technical or scientific gates; the compact cue does not reverse that pattern.

The original dense-versus-compact representation question remains unanswered because R2/R3 did not complete. The broad RuleShift closed-loop question also remains unanswered. Neither gap is a reason to run another experiment under the current line.

**Hard stop:** no further VLM requests, specialist-tool runs, GPU usage, benchmark creation, model scaling, prompt tuning, training, routing policy, credential creation, automatic merge, or follow-up implementation. Any future work would require a new protocol, a new budget, fresh samples, and separate explicit human authorization.

---

## Appendix A. Direct checksum audit

The audit hashed the checksum manifest bytes directly:

- Path: `results/blink_sc_compact_cue_utility_v1/checksums.sha256`.
- Byte length: **1,971**.
- Entries: **21**; all 21 targets verify.
- Direct SHA-256: `27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0` (64 characters).

The preserved authorization literal is 63 characters:

`27097535216d498e530cc052de989bdab4fe6560ebf081fffb437255d393ca0`

The literal is one character shorter. The strings agree through zero-based index 25; at index 26 the computed digest has `e` and the literal has `9`, and the digest remains one character longer. The correction record describes an `e` insertion at index 25; because the literal already has an `e` there, that description reconstructs the same string without identifying which adjacent `e` was inserted. The insertion is assistant-generated and its stated origin conflicts with its own note. This archive therefore records both facts without treating the correction as human provenance: the preserved literal is invalid as SHA-256, and the computed digest is valid for the manifest bytes.

---

## Appendix B. Artifact index

| Artifact | Path or hash |
|---|---|
| Final report | `docs/FINAL_RESEARCH_REPORT.md` |
| Final kernel | https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1 |
| Results | `docs/BLINK_SC_COMPACT_CUE_RESULTS.md` |
| Paired analysis | `docs/BLINK_SC_COMPACT_CUE_PAIRED_ANALYSIS.md` |
| Failure analysis | `docs/BLINK_SC_COMPACT_CUE_FAILURE_ANALYSIS.md` |
| Cost analysis | `docs/BLINK_SC_COMPACT_CUE_COST_ANALYSIS.md` |
| Next decision, superseded by this NO-GO | `docs/BLINK_SC_COMPACT_CUE_NEXT_DECISION.md` |
| Protocol | `docs/BLINK_SC_COMPACT_CUE_PROTOCOL.md` |
| Feasibility | `docs/BLINK_SC_COMPACT_CUE_FEASIBILITY.md` |
| Raw run packet | `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/results/blink_sc_compact_cue_utility_v1/run1/` |
| Raw responses hash | `cc713a8f4c2710f1773602fbc1a61fa0a7231f252e09df2ea217c4940e168d7d` |
| Predictions JSON hash | `720c59f131c345d4e65930745244d3639c2728b0de98fcd81fcb10bfdba091e2` |
| Analysis summary hash | `acacd83f79759bfba66cf5a87f1226adccf4bb0967f1069dbe119165dff3ab43` |
| DIFT G1 packet | `results/blink_representation_controlled_sc_only_v1/g1_dift_final/` |
| G1 parent manifest | `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab` |
| G1 checksum manifest | `928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286` |

All scientific reports in this archive are in English.
