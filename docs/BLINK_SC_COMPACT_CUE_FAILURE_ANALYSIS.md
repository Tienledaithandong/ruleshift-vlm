# BLINK-SC Compact Cue Utility: Failure Analysis

**Experiment:** `blink_sc_compact_cue_utility_v1`  
**Execution status:** **complete, technically valid, 72/72 responses**  
**Scientific outcome:** **the incremental-utility hypothesis is not supported**  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

## 1. No technical failure occurred

The run did not fail technically. It completed all 72 authorized attempts with zero
retries, zero failed generations, zero invalid outputs, and no memory or budget
violation.

| Check | Result |
|---|---|
| Attempts / completed / failed | 72 / 72 / 0 |
| Automatic retries | 0 |
| Strict-format valid outputs | 72/72 |
| R0 image delivery | 0 images, no vision tensor, no grid |
| R1 image delivery | 2 images, exact grids, exact token counts |
| R3 image delivery | 2 images, exact grids, exact token counts, cue present |
| Peak allocated VRAM | 11,645,663,232 bytes |
| Peak reserved VRAM | 12,683,575,296 bytes |
| Minimum free VRAM | 2,808,938,496 bytes |
| OOM / allocator failure | None |
| Runner wall | 558.837767676 s |
| Allocated device time | 558.837767676 s (0.1552 h) |
| GPU budget | 7,200 s (2 h); no violation |

The failure is therefore **scientific**, not operational: the compact cue did not
produce evidence of additional reasoning. The execution is usable evidence about that
failure.

## 2. The hypothesis that failed

The experiment asked whether a compact textual DIFT cue added to the two-image R1
prompt would improve answer accuracy relative to R1, and whether that improvement
would reflect reasoning beyond the DIFT tool-only answer.

| Question | Observed | Verdict |
|---|---|---|
| Does R3 beat R1? | 9/24 vs 6/24; +3; p = 0.453125; CI [-8.33, +33.33] pp | Not established |
| Does R3 beat DIFT? | 9/24 vs 14/24; -5; p = 0.125; CI [-41.67, 0.00] pp | No evidence; point estimate lower |
| Does R3 correct DIFT errors? | 1/10 | Weak |
| Does R3 preserve DIFT-correct answers? | 8 preserved, 6 corrupted (of 14) | Poor |
| Does R3 recover samples whose correct answer ranked 3rd/4th? | 0/5 | None |
| Is R3 correct beyond copying DIFT top-1? | 1/9 (candidate DIFT ranked second; 0 rank-3/4) | Essentially no |

The correct interpretation is **not** that the compact cue is proven harmful, nor that
it is equivalent to R1. The correct interpretation is that the data do not support a
claim of incremental utility, and the DIFT decomposition points against it.

## 3. Failure modes

### 3.1 The answer prior dominates

R0 answered B on all 24 samples and scored 6/24 only because six reference answers are
B. R1 and R3 remained B-heavy: R1 answered B 18 times, R3 14 times. R3 never answered
A. None of the three Qwen arms (R0/R1/R3) was correct on any A-answer sample.

| Arm | B predictions | A correct | B correct | C correct | D correct |
|---|---:|---:|---:|---:|---:|
| R0 | 24 | 0/6 | 6/6 | 0/6 | 0/6 |
| R1 | 18 | 0/6 | 4/6 | 1/6 | 1/6 |
| R3 | 14 | 0/6 | 5/6 | 3/6 | 1/6 |
| DIFT | 5 | 4/6 | 4/6 | 4/6 | 2/6 |

R3's prediction distribution moves four net answers from B to C (B 18 to 14, C 1 to 5),
while D stays at five and A stays at zero. The +3 over R1 is consistent with a modest
B-to-C shift, not with general visual reasoning; the aggregate distribution alone does
not establish which individual transitions produced the gain.

### 3.2 The compact cue anchors on DIFT

Eight of R3's nine correct answers are exact DIFT top-1 copies. In the ninth
(`brc-sc-02`), the correct answer was the candidate DIFT ranked second. R3 equals
DIFT top-1 on 14/24 samples and DIFT top-2 on 19/24 (top-2 means R3's label is one of
DIFT's two highest-scoring labels). Fourteen top-1 agreements include six wrong DIFT
predictions, so agreement
also transmits errors.

| Quantity | Count |
|---|---:|
| R3 correct | 9 |
| R3 correct = DIFT top-1 | 8 |
| R3 correct = correct answer ranked 2 by DIFT | 1 |
| R3 correct = correct answer ranked 3/4 by DIFT | 0 |
| R3 top-1 agreements | 14 |
| Of those, wrong | 6 |
| DIFT errors corrected | 1/10 |
| DIFT-correct predictions corrupted | 6/14 |
| Net change versus DIFT | -5 (1 corrected - 6 corrupted) |

This is the central failure: the pattern is consistent with the cue making the model
more likely to reproduce the tool's answer, not more likely to evaluate whether the tool
is right.

### 3.3 No lower-ranked recovery

The experiment specifically asked whether R3 could recover correct answers ranked
third or fourth by DIFT. It recovered **none**. In the only correction, the correct answer was
ranked second by DIFT.

| Correct-answer rank in DIFT | Samples | R3 correct |
|---|---:|---:|
| 1 | 14 | 8 |
| 2 | 5 | 1 |
| 3 | 1 | 0 |
| 4 | 4 | 0 |

The one sample whose correct answer DIFT ranked third (`brc-sc-18`) was answered C by
R3, while the correct answer was B; R1 had B correct. The four samples whose correct
answer DIFT ranked fourth (`brc-sc-03`, `-04`, `-10`, `-16`) were all wrong under R3.
The cue did not induce search over candidates the tool ranked low.

### 3.4 Near-ties are copied rather than resolved

`brc-sc-14` is the diagnostic case. DIFT scored D 0.328801 and A 0.328399, a margin of
only 0.000402, and selected D. The correct answer was A. R3 selected D, exactly the
DIFT top-1. R0 and R1 selected B. The compact cue replaced one wrong answer with
another wrong answer and reproduced the tool's near-tie choice.

`brc-sc-03` is the complementary case. DIFT put the correct C last, with score 0.0814
versus 0.3806 for A; R3 answered B, outside DIFT's top-2. The cue neither copied the
tool nor recovered C. Together the two cases show that the cue does not reliably
propagate the tool's evidence or correct it.

### 3.5 Added prompt length did not buy accuracy

R3 used 90,885 input tokens versus 84,435 for R1, an increase of 6,450 tokens (+7.64%).
The visual tokens were identical (78,699); the entire increase was text (12,186 versus
5,736, +112.4%). R3 latency was 9,999.8 ms versus 9,329.0 ms (+670.8 ms, +7.19%), and
R3 GPU time was 229.563 s versus 213.444 s (+16.118 s, +7.55%). The extra cue text
therefore had a measurable cost and no reliable accuracy return.

This is a descriptive association, not a causal decomposition. The experiment cannot
separate cue content, added length, prompt ordering, or attention dilution.

### 3.6 The sample is too small for a stable conclusion

With 24 samples and six per answer position, the 95% Wilson intervals are wide:
R1 12.0–44.9%, R3 21.2–57.3%. The primary paired interval spans -8.3 to +33.3
percentage points. A three-answer gain is compatible with chance, small benefit, or
small harm. The study was designed as exploratory development evidence, not a
confirmatory benchmark.

## 4. What did not fail

- **Data integrity:** all 72 manifest rows executed exactly once; no substitutions;
  72 unique payload hashes; 72 pre-generation attempt records; 72 raw responses;
  72 attempt results.
- **Leakage control:** the runner did not read the evaluator or reference answers
  during generation; scoring began only after responses were frozen.
- **Memory:** the worst R3 request peaked at 11.646 GB allocated and 12.684 GB
  reserved, with 2.809 GB free; no OOM and no eviction workaround.
- **Budget:** 558.84 s of allocated runner device time (0.155 h), 7.76% of the 2 h
  budget; kernel wall 712.92 s (0.198 h), 9.90%. Even a conservative host-level
  two-device bound is 1,425.84 s (0.396 h), still below 2 h.
- **Frozen objects:** manifest, backend, gate, audit, source packet, model revision,
  quantization, prompts, images, annotations, DIFT records, and evaluator were not
  modified.

## 5. What the failure does and does not mean

**It does mean:** in this 24-sample experiment, the compact cue did not provide
reliable incremental reasoning. Its point accuracy over R1 is positive but
non-significant; its point accuracy against DIFT is lower; it corrects one DIFT error
and corrupts six; it recovers no low-ranked answer; and most of its correct answers
are copies of DIFT top-1.

**It does not mean:** that every possible compact cue is useless; that the model cannot
reason about these images; that R3 is proven inferior to R1; or that the R3-vs-R2
question has been answered. The experiment tested one frozen cue, one model, one
quantization, and 24 samples. It cannot support those broader claims.

## 6. What must not be done next

1. Do not tune the prompt or cue on these 24 samples and report the tuned result as
   confirmation.
2. Do not add R2 or rerun DIFT under this authorization.
3. Do not merge these responses with the two historical G2-v1 responses.
4. Do not scale the model, retrain, or use a paid GPU without separate authorization.
5. Do not describe the +3/24 as a win or the -5/24 as proven inferiority.
6. Do not stop or restart the run to obtain a more favorable sample.

## 7. Failure-analysis bottom line

The execution succeeded; the incremental-utility hypothesis did not. The compact cue
is dominated by the answer prior and by DIFT anchoring, does not recover low-ranked
answers, and adds prompt cost without a reliable accuracy gain. The correct disposition
is to preserve the evidence, mark the compact-cue route as **not supported**, and
require a new design and separate authorization before any follow-up.
