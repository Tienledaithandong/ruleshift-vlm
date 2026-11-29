# RuleShift-VLM v2: Next Decision

Status: **CLOSED AS A FAILED POSITIVE-CONTROL GATE. NO FURTHER v2 CALLS. NO MERGE.**

Kernel: https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-visual-rule-induction-v2

## 1. Decision

Do not spend the remaining 30 requests. Do not rerun v2. Do not change the
prompt, parser, images, references, or model to turn the failure into a pass.
Do not merge.

The one authorized launch is complete. Its result is:

- 6 real model calls, all positive controls;
- 0/6 valid structured outputs under the frozen parser;
- 0/6 exact positive tables;
- 0/6 exact positive actions;
- 0/24 base requests and 0/6 nuisance requests executed;
- 30 requests unused but **not authorized for a replacement run**;
- 0 automatic retries and 0 cache hits.

v2 is closed as `POSITIVE_CONTROL_GATE_FAILED`. The correct record is a negative
development-feasibility signal, not a base-pair result.

## 2. Why stopping is the right call

The positives are a prerequisite. A model that cannot satisfy the frozen output
contract on six known controls cannot produce interpretable base-pair data. If
the run had continued, the 24 base and 6 nuisance calls would have measured a
model that had already failed the format and table checks, and the 36-request
budget would have been exhausted without a valid comparison.

The post-hoc fence-only diagnostic reinforces the stop: even after removing the
markdown fences, the exact-table count is still 0/6 and the positive-action
count is still 0/6. Three of six tables are schema-invalid; the other three
repeat one generic row across all candidates. A parser relaxation alone would
not rescue the experiment.

Changing the prompt or parser now would be a different experiment. It would break
the frozen comparison and would make the six recorded failures no longer a test
of v2. That requires a new id, new preregistration, and explicit authorization.

## 3. Options

### Option A: close and archive (recommended)

Keep the CPU packet, the failed six-call record, the raw transcripts, the 18
human-review sheets, and these reports. Make no further model calls. Report the
outcome as a development-feasibility failure with an output-contract component
and a table-grounding component.

Cost: zero. This is the only option that needs no new authorization.

### Option B: human review, then a separately authorized new experiment

A human may inspect the six transcripts and the 18 contact sheets and decide
that a *new* experiment is worth designing. That new experiment would need:

- a new experiment id, not `vlm_visual_rule_induction_v2`;
- a new preregistration and frozen artifacts;
- independent visual stimuli (v2 has six unique base images for 24 requests and
  three unique positive images for six controls);
- a pre-tested output contract, including a decision about markdown fences;
- a separate request budget and a new positive gate;
- the same no-retry, no-repair, positive-first discipline;
- human inspection before any inference.

This is not authorized by the v2 approval and is not started here.

### Option C: more offline analysis of the six failures

The useful offline analysis is already done: strict parse, fence-stripped parse,
field accuracy, schema validity, response duplication, image hashes, and
effective-stimulus counts. Additional analysis cannot create a base-pair result.
It may be used only to inform a future design, not to upgrade this one.

## 4. What must not happen

- Do not automatically retry the six positives.
- Do not spend the remaining 30 requests on base or nuisance controls.
- Do not strip fences, coerce roles, fill candidates, or select a best response
  and call the result valid.
- Do not tune the prompt on these six outputs.
- Do not describe the failure as proof that VLMs cannot do visual rule
  induction, that NF4 is the cause, or that the renderer is unreadable.
- Do not merge the branch.
- Do not overwrite the failed status or the version-1 failure artifacts.

## 5. Preservation

Branch: `research/visual-rule-induction-v2`

Historical commits including `4487401` and `28eb78d` remain reachable. No merge
was performed. The six raw responses, `run_summary.json`, `preflight.json`,
`evaluations.jsonl`, the 18 contact sheets, and the kernel summary are preserved
under `kaggle_stage/vlm_visual_v2_output_v2/`. The generated results directory
is git-ignored, so the raw execution record is preserved on disk rather than
silently replaced.

Reports:

- `docs/VISUAL_RULE_INDUCTION_V2_RESULTS.md`
- `docs/VISUAL_RULE_INDUCTION_V2_FAILURE_ANALYSIS.md`
- `docs/VISUAL_RULE_INDUCTION_V2_VLM_ABLATION.md`
- `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md` (this file)

## 6. Request accounting

| Item | Count |
| --- | ---: |
| Planned v2 maximum | 36 |
| Version 1 real calls (preflight failure) | 0 |
| Version 2 real calls | 6 |
| Total real model calls across v1+v2 | **6** |
| v2 requests remaining under the cap | 30 |
| Automatic retries | 0 |
| Cache hits | 0 |
| Base requests executed | 0 |
| Nuisance requests executed | 0 |

The 30 unused requests are an accounting remainder, not a standing permission.
Any new call requires a new explicit decision.

## 7. Final statement

The experiment stopped exactly where its preregistered gate said it should. The
result is a **0/6 positive-control failure** on the frozen Qwen2.5-VL-7B NF4
setup, with a strict-format failure on all six calls and a table-grounding
failure visible even after a non-scoring fence-only diagnostic. No base or
nuisance evidence exists. The branch is preserved and unmerged.
