# RuleShift-VLM v2: Next Gate

Status: **HISTORICAL PRE-EXECUTION SNAPSHOT. SUPERSEDED BY THE EXECUTED RUN.**
Current authorized requests: **0** (historical)
Proposed maximum: **36**
CPU packet: `results/vlm_visual_rule_induction_v2/`
Human review packet: `docs/VISUAL_RULE_INDUCTION_V2_VISUAL_REVIEW.md`
Branch: `research/visual-rule-induction-v2`
Merge: not authorized and not performed

> **Post-execution note (2026-11-27):** The gate was subsequently approved and
> run once. It stopped at `POSITIVE_CONTROL_GATE_FAILED` after six positive
> controls: 0/6 valid, 0/6 exact tables, 0/6 exact actions, 30 requests unused,
> and no base or nuisance inference. See
> `docs/VISUAL_RULE_INDUCTION_V2_RESULTS.md` and
> `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md`. Do not reuse this document
> as a current authorization.

## 1. What is ready

The CPU-only packet and execution path are prepared:

- 12 matched development pairs and 24 base visual contexts;
- 6 positive controls and 6 nuisance controls;
- 36 frozen request images and 18 human-review contact sheets;
- public manifest, privileged reference manifest, request manifest, cache
  manifest, baselines, and CPU audit;
- 26 CPU gates, all passing;
- 38 v2 tests (31 core + 7 runner) and a 566-test repository suite passing;
- a runner that enforces the positive-first order, the 6/6 control gate,
  no-repair parsing, no retries, and the 36-request cap;
- a preflight that checks the frozen digest, all 36 hashes, unique cache keys,
  order, and zero evaluator leakage;
- a synthetic 36/36 pipeline check that is explicitly labeled non-evidence;
- a private Kaggle source dataset with 145 verified files;
- a prepared Kaggle kernel that checks Python 3.13, torch 2.11.0+cu130, CUDA
  13.0, the pinned Transformers/Accelerate/bitsandbytes versions, one T4,
  memory headroom, the exact 16-file checkpoint, and the source hashes before
  the first call.

No model was loaded. No Kaggle kernel was pushed or started. No GPU or paid
compute was used. No real request was sent.

The kernel is intentionally not pushed yet: `kaggle kernels push` starts the
GPU job, so it is part of the inference authorization, not the preparation.

## 2. Framing

This experiment is a **development feasibility / visual perception and
structured prediction sanity benchmark**, not a definitive or confirmatory test
of complex visual rule induction.

The blocking finding remains: the image-only CPU CV parser recovers 24/24 base
tables, 24/24 base actions, and 12/12 control tables. The current images make
the table explicit enough for a four-coordinate template parser. Therefore even
a perfect VLM score cannot establish that VLMs are necessary, superior to CV, or
capable of inducing hidden rules from ambiguous evidence.

A high score would show only that the frozen model can read this catalog and
emit the schema under NF4. A low score would be a real visual-grounding or
structured-generation signal. Neither outcome is a confirmatory rule-induction
claim.

## 3. Decision options

### Option A: approve the frozen 36-request feasibility smoke

This is the only pending execution option. It measures whether
Qwen2.5-VL-7B-Instruct, under the frozen NF4 configuration, reads the same visible
table and emits the required JSON at this catalog scale.

Cost: 36 new requests, one free T4 session, model load, and analysis time.

It requires the human visual checklist in
`docs/VISUAL_RULE_INDUCTION_V2_VISUAL_REVIEW.md` to be completed first. It does
not authorize a confirmatory claim, a harder benchmark, model scaling, prompt
tuning, or a merge.

### Option B: stop and report the CPU packet

Keep the CPU packet, the 26 gates, the CV finding, the synthetic pipeline check,
and the prepared execution path as the result. Spend no requests. This preserves
the honest conclusion that the current catalog is explicit table reading, not
hard rule induction.

### Option C: defer v2 and design a harder benchmark separately

This is a new research task, not a change to v2. It would require a new
preregistration, new frozen artifacts, a new human gate, and a separate request
budget. It must not reuse or modify the frozen v2 images, prompts, references,
selector, or reserved maps `210`-`239`.

## 4. GO checklist for Option A

A human must explicitly confirm all of the following in a new message:

1. I opened the 18 contact sheets or `v2_contact_sheets.zip` and completed the
   visual checklist.
2. The request images contain meaningful visual evidence, not evaluator labels,
   answer tables, role words, or arbitrary action markers.
3. I authorize exactly 36 new requests for `vlm_visual_rule_induction_v2`.
4. I accept the CV-solves-task caveat and the development-feasibility framing.
5. I approve the frozen model, revision, NF4 configuration, and free Kaggle T4
   platform.
6. The request manifest is frozen; no prompt, image, checkpoint, selector, or
   reference will change during execution.
7. There are no retries, no repair, no best-of-n, no fallback, and no
   evaluator-table reconstruction.
8. I accept the stop rules and the 36-request hard cap.
9. There is no merge and no automatic publication.

Without all nine, the answer is no-go.

## 5. Execution boundary after a GO

- Run the six positive controls first; require 6/6 exact tables and exact
  actions before the 24 base requests.
- Do not auto-abort the base block for incorrect structured predictions.
- Run the six nuisance controls last.
- Use only the frozen request manifest; send each request once.
- Parse strictly and score invalid responses as invalid; never repair them.
- Do not feed the reference manifest, contact sheets, evaluator outputs, or
  baseline answers to the model.
- Stop on technical, identity, image-tensor, provenance, leakage, or budget
  violations.
- Stop at 36 requests.
- Report all 36 outcomes, including failures.
- Do not tune prompts on the results.
- Do not merge.

## 6. Current state

CPU complete. Execution path prepared. Source dataset uploaded. Kernel not
pushed. Inference zero. Human visual gate open.
