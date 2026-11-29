# RuleShift-VLM v2: Ablation Record

Status: **NO VLM ABLATION WAS RUN. THE POSITIVE GATE STOPPED THE EXPERIMENT AT 6/36 REQUESTS.**

This document records what the run can and cannot say about ablations. It does
not propose changing the frozen v2 packet.

## 1. Bottom line

v2 contains positive and nuisance controls, but it does not contain an ablation
block. The only executed block was the six positive controls. Because that
block failed, no base or nuisance request ran, and no input-modality, prompting,
quantization, candidate-binding, or parser ablation was executed.

There is therefore **no VLM ablation result** in this run. Any table below
marked "not run" is a statement about missing evidence, not an estimate.

## 2. What did run, and why it is not an ablation

| Item | Status | Why it is not an ablation |
| --- | --- | --- |
| 6 positive controls | ran; 0/6 valid | A gate, not a manipulated condition. |
| 24 base requests | not run | Blocked by the positive gate. |
| 6 nuisance controls | not run | Blocked by the positive gate. |
| Strict parser | ran | The frozen evaluator contract; its rejection is the primary result. |
| Fence-stripped diagnostic | post-hoc only | Diagnoses content inside the same six responses; not an official condition, not a rerun. |
| CPU CV parser baselines | pre-existing | CPU reference values, not VLM calls. |

The fence-stripped diagnostic is useful because it shows the result is not
purely a parser artifact, but it must not be entered as a second experimental
arm. It uses the same six generations and the same images.

## 3. CPU baselines (not VLM ablations)

These are the frozen CPU reference values. They were not measured on the six
model outputs and do not substitute for a VLM condition.

| Baseline | Paired/exact | Mean regret | Table accuracy |
| --- | ---: | ---: | ---: |
| Text-only blind | 0.5 | 1.6228125 | n/a |
| Random | 0.3333333333333333 | 1.4285677083333332 | 0.0 |
| CPU CV parser | 1.0 | 0.0 | 1.0 |
| Oracle | 1.0 | 0.0 | n/a |
| Oracle information gain | 1.0 | 0.0 | n/a |
| Public-only information gain | 0.5 | 1.6228125 | n/a |

The CV parser recovers 24/24 base tables, 24/24 base actions, and 12/12 control
tables. That is a baseline and a caveat: the catalog is explicit enough for a
four-coordinate template parser, so a future VLM pass would not by itself
establish VLM necessity or superiority.

## 4. Candidate ablations and their status

| Candidate question | Status | Minimum requirement |
| --- | --- | --- |
| Does the model use the image at all? | not run | A paired image/no-image or shuffled-image condition with the same prompts. |
| Does the public text drive the answer? | not run | A text-only or public-facts-only condition; the current prompt always includes text. |
| Is the six-row catalog too dense? | not run | A fewer-candidates or larger-crop condition, separately frozen. |
| Is NF4 the cause? | not run | The same checkpoint and prompts under a different, separately authorized precision. |
| Is the prompt schema the cause? | not run | A separately frozen prompt with a different output contract; changing v2 would break comparability. |
| Does contact-sheet exposure help? | not run and not valid as stated | Contact sheets are human-only; they are not a model input in v2. |
| Does parser leniency change the conclusion? | **answered diagnostically** | Fence removal gives 0/6 exact tables and 0/6 positive actions; no new calls needed. |

## 5. Why no ablation can be inferred from this run

With only six positive calls, three unique positive images, and zero base calls,
there is no manipulation with an independent comparison. Even the apparent
differences among the six outputs are not an ablation: the prompts differ, the
images repeat in pairs, and the model is deterministic. No condition has a
matched control arm.

Specifically, the run cannot attribute the failure to:

- vision versus language use;
- image resolution versus prompt complexity;
- NF4 versus FP16;
- candidate-row density versus schema design;
- model scale versus task difficulty.

Those are hypotheses for a future experiment, not findings.

## 6. What a valid future ablation would require

If the research question is retained, a new experiment would need:

1. a new experiment id and preregistration, not an edit to v2;
2. a frozen prompt and parser contract that is tested before the real run;
3. at least one independent visual stimulus per request (the v2 reuse pattern
   would otherwise cluster the analysis);
4. one manipulated factor at a time, with the others held fixed;
5. the same no-retry, no-repair, positive-first discipline;
6. a separately authorized request budget;
7. human inspection of the stimuli before inference.

None of those conditions is authorized or implemented here.

## 7. Conclusion

The ablation record is empty by design. The correct statement is: **the
positive-control gate failed before any ablation could be run**, so the
experiment provides no evidence for or against any of the candidate causes.
Ablation claims would require new calls and a new protocol.
