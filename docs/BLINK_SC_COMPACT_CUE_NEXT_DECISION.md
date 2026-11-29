# BLINK-SC Compact Cue Utility: Next Decision

**Experiment:** `blink_sc_compact_cue_utility_v1`  
**Execution:** complete, 72/72, zero retries  
**Decision:** **HOLD — do not advance the compact-cue route; no follow-up is authorized**  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

## 1. Decision summary

The run is technically sound and scientifically informative, but it does not support
the compact cue as an incremental reasoning intervention. The primary R3-vs-R1
difference is positive but non-significant; R3 is lower than the preserved DIFT
baseline in point accuracy; and the DIFT decomposition shows one corrected error
against six corrupted correct predictions, with no recovery of third- or fourth-ranked
answers.

| Question | Answer |
|---|---|
| Did the authorized run complete? | Yes: 72/72, 0 retries, 0 invalid outputs |
| Did R3 beat R1? | No reliable evidence: +3/24, p = 0.453125, CI [-8.33, +33.33] pp |
| Did R3 beat DIFT? | No evidence; 9/24 vs 14/24, point estimate -5, p = 0.125 |
| Did R3 add reasoning beyond copying? | No demonstrated addition: 8/9 correct = DIFT top-1; 0 rank-3/4 recoveries |
| Is the DIFT baseline preserved? | Yes: 14/24, unchanged |
| Is R3-vs-R2 answered? | No; R2 was not run |
| Should the compact cue be promoted? | No |
| Should another run start automatically? | No |

## 2. Why the decision is HOLD

### 2.1 The primary comparison is inconclusive

R3 scored 9/24 and R1 6/24. The paired difference is +3/24 (+12.5 percentage points),
but the exact McNemar p-value is 0.453125 and the paired bootstrap interval spans
-8.33 to +33.33 points. Seven samples are discordant, five favoring R3 and two favoring
R1. This is not a basis for promotion.

### 2.2 The DIFT comparison is unfavorable

The frozen baseline is 14/24. R3 is 9/24, five answers lower. R3 corrects one of ten
DIFT errors (`brc-sc-02`) but corrupts six of fourteen DIFT-correct predictions
(`brc-sc-06`, `-09`, `-12`, `-17`, `-19`, `-20`). The net change is -5. DIFT-only
correct samples outnumber R3-only correct samples six to one.

### 2.3 The correct answers are mostly copies

Eight of R3's nine correct answers equal DIFT top-1. The ninth is the answer DIFT
ranked second. No correct answer required rejecting DIFT's top-1 and recovering a
rank-3 or rank-4 candidate. Agreement with DIFT is not evidence of additional
reasoning, and in this run it is the dominant explanation of R3's successes.

### 2.4 The cue did not fix the position prior

R0 answered B on all 24 samples. R1 answered B 18 times; R3 14 times. R3 never answered
A, and none of R0/R1/R3 was correct on an A-answer sample. The compact cue moved four
net predictions from B to C but did not produce a balanced answer policy or a general
visual-reasoning gain.

### 2.5 The sample cannot carry a confirmatory claim

Twenty-four samples, six per answer position, wide intervals, and no multiplicity
adjustment make this exploratory development evidence. A larger effect would be needed
to justify a confirmatory study; this run does not provide one.

## 3. What to do now

1. **Freeze and preserve** the run packet, raw responses, attempts, predictions,
   summaries, analysis, and checksums.
2. **Record the compact-cue route as not supported** in this experiment.
3. **Do not tune** the cue, prompt, images, or sample selection on these 24 samples.
4. **Do not add R2** or rerun DIFT under this authorization.
5. **Do not merge** these responses with the two historical G2-v1 responses.
6. **Do not scale** the model, train, fine-tune, or buy GPU time.
7. **Do not describe** +3/24 as a win or -5/24 as proven inferiority.
8. **Do not launch** another scientific run without separate written authorization.

## 4. What a future authorization would need to justify

If the research direction is revisited, a new authorization should require at least:

- **New samples**, not the same 24, to avoid selection and adaptation on this result.
- A **pre-registered** primary comparison and a sample size chosen for a plausible
  effect, rather than a 24-sample exploratory convenience design.
- An intervention designed to test **independent evidence use**, not merely a textual
  restatement of DIFT's top-1; otherwise copying remains the dominant explanation.
- A **pre-specified copying analysis**, including top-1/top-2 agreement, correction and
  corruption counts, and rank-3/4 recovery.
- A **fixed answer-position balance** and a non-degenerate R0 control.
- Clear rules for **no prompt tuning on evaluation samples**, no R2 unless separately
  authorized, no DIFT rerun, and no merging with historical responses.
- A complete **cost and integrity plan** before launch.

None of these conditions is satisfied by the present packet, and none is authorized
now.

## 5. Integrity caveats attached to this decision

- The preserved authorization record's packet-checksum literal had 63 hexadecimal
  characters. The actual 21-file checksum is 64 characters; an assistant-authored
  correction record binds the supplied literal to the actual digest. The record and the
  correction are both assistant-produced, not human-signed; the record bytes were
  preserved. The correction is internally inconsistent about whether the malformed
  literal came from the human message or the assistant's transcription. An auditor
  should inspect the correction and the conversation record.
- The Kaggle wrapper's downloaded checksum manifest listed a stale pre-finalization
  `KAGGLE_SUMMARY.json` digest. The local analysis packet preserves the downloaded
  manifest, adds a packaging-correction record, and regenerates checksums; raw records
  were not modified. The Kaggle-hosted archive retains the original entry.
- Kaggle's page displayed `GPU T4 x2`; execution used `CUDA_VISIBLE_DEVICES=0` and one
  allocated device. The 0.155 h runner and 0.198 h kernel figures are one-device
  figures; a conservative two-device host bound is 0.396 h, still below 2 h.

## 6. Bottom line

**HOLD.** The experiment is complete and worth preserving, but the compact cue has not
earned a follow-up. Its primary gain over R1 is not statistically reliable, it is lower
than the DIFT baseline in point accuracy, it corrects one DIFT error while corrupting
six correct predictions, and it recovers no low-ranked answer. The correct next action
is archival and a separate human decision, not another run.
