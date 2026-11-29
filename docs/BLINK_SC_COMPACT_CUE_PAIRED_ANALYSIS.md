# BLINK-SC Compact Cue Utility: Paired Analysis

**Experiment:** `blink_sc_compact_cue_utility_v1`  
**Design:** 24 unique samples, three paired arms R0/R1/R3, 72 requests  
**Primary comparison:** R3 versus R1  
**Preserved DIFT baseline:** 14/24  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

## 1. Analysis specification

All comparisons use the same 24 samples. A sample contributes one binary outcome per arm:
strictly valid answer equal to the frozen reference answer. The analysis is paired at the
sample level; it does not treat the 72 requests as independent observations.

| Element | Specification |
|---|---|
| Primary comparison | R3 - R1 accuracy |
| Exact test | Two-sided exact McNemar test on discordant pairs |
| Interval | Paired percentile bootstrap, 100,000 resamples of samples, seed 20261129 |
| Per-arm interval | Wilson score 95% interval |
| Secondary comparisons | R1 - R0, R3 - R0, R3 - frozen DIFT |
| Multiplicity | None; primary is pre-specified, secondaries are descriptive |
| Missing data | None; 72/72 responses present |
| Invalid outputs | None; all 72 strict-format valid |

The exact McNemar p-value is the two-sided binomial probability of the observed split
among discordant pairs under p = 0.5. The bootstrap resamples the 24 paired sample
outcomes, preserving the within-sample correlation across arms.

## 2. Why the primary result is not significant

| Quantity | R3 vs R1 |
|---|---|
| R1 accuracy | 6/24 = 0.250 |
| R3 accuracy | 9/24 = 0.375 |
| Difference | +3/24 = +0.125 |
| Both correct | 4 |
| R1 only correct | 2 (`brc-sc-18`, `brc-sc-22`) |
| R3 only correct | 5 (`brc-sc-02`, `-07`, `-08`, `-11`, `-23`) |
| Both wrong | 13 |
| Discordant pairs | 7 |
| Exact two-sided McNemar p | 0.453125 |
| Paired bootstrap 95% CI | [-0.083333, +0.333333] |

Only seven samples change correctness between R1 and R3. The split is five in R3's
favor and two in R1's favor, which is insufficient to distinguish the arms at this
sample size. The interval spans a 41.7-point range and includes zero. The observed +3
is a point estimate, not an established improvement.

R3 gains on `brc-sc-02` (D to B), `-07` (B to D), `-08` (B to C), `-11` (B to C), and
`-23` (D to B). It loses on `brc-sc-18` (B to C) and `-22` (D to C). The five gains
span B (two), C (two), and D (one); both losses move to C. R3 still never answers A.

## 3. Secondary paired comparisons

| Comparison | First | Second | Difference (first - second) | Both | First only | Second only | Both wrong | Discordant | Exact McNemar p | Paired bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 vs R0 | 6 | 6 | 0.000 | 4 | 2 (`01`, `22`) | 2 (`02`, `23`) | 16 | 4 | 1.000000 | [-0.166667, +0.166667] |
| R3 vs R0 | 9 | 6 | +0.125 | 5 | 4 (`01`, `07`, `08`, `11`) | 1 (`18`) | 14 | 5 | 0.375000 | [-0.041667, +0.291667] |
| R3 vs DIFT | 9 | 14 | -0.208333 | 8 | 1 (`02`) | 6 (`06`, `09`, `12`, `17`, `19`, `20`) | 9 | 7 | 0.125000 | [-0.416667, 0.000000] |

R1 and R0 have identical aggregate accuracy but disagree on four samples. R0's all-B
policy is correct on the six B-answer samples; R1 gets four B answers right and adds
one C and one D, while missing two B answers that R0 gets right. Aggregate equality
therefore hides different behavior and should not be read as evidence that images add
nothing.

R3 versus DIFT is the most important secondary comparison. R3 is **five correct answers
lower** in point accuracy. DIFT is correct alone on six samples and R3 is correct alone
on one. The exact p-value is 0.125, so the data do not establish inferiority by a
conventional test, but the point estimate and the decomposition both favor DIFT. The
bootstrap interval reaches zero at its upper endpoint; it does not support a claim that
R3 exceeds DIFT.

## 4. Complete per-sample transitions

`DIFT top-1` is the frozen tool prediction. The parenthesized number is the **rank of
the correct answer** in the DIFT score ordering, not the rank of the DIFT prediction.
Thus `(1)` means DIFT is correct; `(4)` means the correct answer was DIFT's
lowest-ranked candidate.

Bold labels are correct.

| Sample | Answer | DIFT top-1 (answer rank) | R0 | R1 | R3 | R3 vs DIFT | R1 vs R3 |
|---|---|---|---|---|---|---|---|
| brc-sc-01 | C | C (1) | B | **C** | **C** | maintained_correct | maintained_correct |
| brc-sc-02 | B | A (2) | **B** | D | **B** | corrected | corrected |
| brc-sc-03 | C | A (4) | B | B | B | maintained_wrong | maintained_wrong |
| brc-sc-04 | D | B (4) | B | B | B | maintained_wrong | maintained_wrong |
| brc-sc-05 | C | D (2) | B | D | D | maintained_wrong | maintained_wrong |
| brc-sc-06 | A | A (1) | B | B | B | corrupted | maintained_wrong |
| brc-sc-07 | D | D (1) | B | B | **D** | maintained_correct | corrected |
| brc-sc-08 | C | C (1) | B | B | **C** | maintained_correct | corrected |
| brc-sc-09 | D | D (1) | B | B | B | corrupted | maintained_wrong |
| brc-sc-10 | D | A (4) | B | B | B | maintained_wrong | maintained_wrong |
| brc-sc-11 | C | C (1) | B | B | **C** | maintained_correct | corrected |
| brc-sc-12 | A | A (1) | B | B | B | corrupted | maintained_wrong |
| brc-sc-13 | B | B (1) | **B** | **B** | **B** | maintained_correct | maintained_correct |
| brc-sc-14 | A | D (2) | B | B | D | maintained_wrong | maintained_wrong |
| brc-sc-15 | B | B (1) | **B** | **B** | **B** | maintained_correct | maintained_correct |
| brc-sc-16 | A | D (4) | B | B | D | maintained_wrong | maintained_wrong |
| brc-sc-17 | C | C (1) | B | D | D | corrupted | maintained_wrong |
| brc-sc-18 | B | C (3) | **B** | **B** | C | maintained_wrong | corrupted |
| brc-sc-19 | A | A (1) | B | B | B | corrupted | maintained_wrong |
| brc-sc-20 | A | A (1) | B | B | B | corrupted | maintained_wrong |
| brc-sc-21 | D | A (2) | B | B | B | maintained_wrong | maintained_wrong |
| brc-sc-22 | D | C (2) | B | **D** | C | maintained_wrong | corrupted |
| brc-sc-23 | B | B (1) | **B** | D | **B** | maintained_correct | corrected |
| brc-sc-24 | B | B (1) | **B** | **B** | **B** | maintained_correct | maintained_correct |

Transition counts over DIFT: corrected 1, corrupted 6, maintained correct 8,
maintained wrong 9. Transition counts over R1: corrected 5, corrupted 2, maintained
correct 4, maintained wrong 13.

## 5. DIFT correction and corruption decomposition

| DIFT state | Samples | R3 correct | R3 wrong |
|---|---:|---:|---:|
| DIFT correct | 14 | 8 | 6 |
| DIFT wrong | 10 | 1 | 9 |

| Transition | Count | Samples |
|---|---:|---|
| Corrected DIFT error | 1 | `brc-sc-02` |
| Corrupted DIFT-correct answer | 6 | `brc-sc-06`, `-09`, `-12`, `-17`, `-19`, `-20` |
| Maintained correct | 8 | `01`, `07`, `08`, `11`, `13`, `15`, `23`, `24` |
| Maintained wrong | 9 | `03`, `04`, `05`, `10`, `14`, `16`, `18`, `21`, `22` |

The net change versus DIFT is **1 - 6 = -5**. In the single correction the correct
answer was ranked second by DIFT. R3 recovers **no** answer that DIFT ranked third or
fourth.

### Answer-rank conditioning

| Rank of correct answer in DIFT | Samples | R3 correct | R3 accuracy |
|---|---:|---:|---:|
| 1 | 14 | 8 | 0.571 |
| 2 | 5 | 1 | 0.200 |
| 3 | 1 | 0 | 0.000 |
| 4 | 4 | 0 | 0.000 |

R3 is most accurate when DIFT is already correct, which is the signature of copying.
When DIFT is wrong, R3 recovers only one of ten errors.

### Agreement is not reasoning

Top-1 agreement means R3's label equals DIFT's top-scoring label; top-2 agreement means
R3's label is one of DIFT's two highest-scoring labels. In contrast, `dift_rank` in the
next section is the rank of the **correct answer**, not the rank of the DIFT prediction.

| Agreement measure | Count | Rate |
|---|---:|---:|
| R3 equals DIFT top-1 | 14/24 | 0.583 |
| R3 equals one of DIFT top-2 | 19/24 | 0.792 |
| R3 correct and equals DIFT top-1 | 8 | — |
| R3 correct and does not equal DIFT top-1 | 1 (`brc-sc-02`) | — |

Of R3's nine correct answers, eight are exact DIFT top-1 copies. The ninth is the
candidate DIFT ranked second. No correct answer required rejecting DIFT's top-1 and
recovering a rank-3 or rank-4 candidate. Copying the tool prediction is recorded as
**agreement**, not as evidence that the compact cue performed additional reasoning.

The 14 top-1 agreements include six **wrong** DIFT predictions (`brc-sc-04`, `-05`,
`-14`, `-16`, `-18`, `-22`). Agreement therefore does not imply correctness; it also
transmits DIFT's errors.

## 6. Required cases

### `brc-sc-03` — correct answer ranked fourth not recovered

| Field | Value |
|---|---|
| Correct answer | C |
| DIFT top-1 | A |
| DIFT scores | A 0.38061463832855225; B 0.18919725716114044; C 0.08142697066068649; D 0.21741244196891785 |
| DIFT top-1 margin | 0.1632021963596344 |
| Rank of correct answer C | 4 |
| R0 / R1 / R3 | B / B / B |
| Correctness | all wrong |

DIFT put C last. R3 answered B, which is not DIFT's top-1 and not in DIFT's top-2
(A, D). The compact cue did not recover the lowest-ranked candidate; all three arms
collapsed to B.

### `brc-sc-14` — near-tie copied

| Field | Value |
|---|---|
| Correct answer | A |
| DIFT top-1 | D |
| DIFT scores | A 0.32839879393577576; B 0.2519249320030216; C 0.2976876199245453; D 0.3288012742996216 |
| DIFT top-1 margin | 0.0004024803638458252 |
| Rank of correct answer A | 2 |
| R0 / R1 / R3 | B / B / D |
| Correctness | all wrong |

D and A were separated by 0.000402, but DIFT selected D. R3 also selected D, exactly
the top-1 prediction and a member of the top-2. This is the clearest single case of
apparent copying: the cue did not resolve the near-tie in favor of A, and R0/R1's B
answer was replaced by D without a correctness gain.

## 7. Answer-position analysis

| Arm | A correct | B correct | C correct | D correct |
|---|---:|---:|---:|---:|
| R0 | 0/6 | 6/6 | 0/6 | 0/6 |
| R1 | 0/6 | 4/6 | 1/6 | 1/6 |
| R3 | 0/6 | 5/6 | 3/6 | 1/6 |
| DIFT | 4/6 | 4/6 | 4/6 | 2/6 |

R3's +3 over R1 comes from B (+1) and C (+2); D is unchanged at 1/6 and A remains
0/6. The compact cue shifts some answers from B to C but does not create a balanced
answer policy. R3's prediction distribution is B 14, C 5, D 5, A 0.

## 8. Statistical interpretation

- The primary test is **not significant**. The 95% paired interval includes zero and
  spans a wide range of plausible effects.
- The DIFT comparison is also **not significant** at the conventional threshold, but
  its point estimate is negative and its decomposition is unfavorable. A
  non-significant result is not evidence of equivalence or superiority.
- The 24-sample design was deliberately exploratory. Six samples per answer position
  cannot support stable position-specific claims.
- The secondaries are not multiplicity-adjusted and should not be promoted to
  confirmatory findings.
- The paired analysis preserves the sample pairing, but it cannot remove the
  information-access asymmetry between the compact cue and DIFT.

## 9. Bottom line

The compact cue changes answers and produces a small positive point difference over
R1, but the paired evidence does not establish an improvement. Against DIFT, R3 is
lower in point accuracy, corrects one error, corrupts six correct predictions, and
recovers no rank-3 or rank-4 answer. Eight of its nine correct answers are DIFT top-1
copies. The paired analysis therefore does not support incremental reasoning utility.

Full per-sample data: `results/blink_sc_compact_cue_utility_v1_execution/analysis/per_sample.csv`  
Machine-readable summary: `results/blink_sc_compact_cue_utility_v1_execution/analysis/summary.json`  
Raw responses: `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/results/blink_sc_compact_cue_utility_v1/run1/responses.jsonl`  
Checksums: `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/results/blink_sc_compact_cue_utility_v1/run1/checksums.sha256`
