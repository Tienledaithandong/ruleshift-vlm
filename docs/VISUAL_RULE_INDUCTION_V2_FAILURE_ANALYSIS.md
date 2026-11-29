# RuleShift-VLM v2: Failure Analysis

Status: **POSITIVE_CONTROL_GATE_FAILED. NO BASE OR NUISANCE DATA. NO MERGE.**

This document explains why the one authorized run stopped after six requests.
It distinguishes the primary recorded failure from post-hoc observations. The
post-hoc observations are diagnostics, not official scores, and they did not
alter the run.

## 1. The recorded failure

The runner executed positive controls `vlm-v2-cp-01` through `vlm-v2-cp-06`.
Every response violated the output contract by wrapping the JSON object in a
markdown code fence: the first line contained three backticks followed by `json`,
and the last line contained three backticks. The exact bytes are preserved in
`run/raw/responses.jsonl`.

The frozen evaluator calls `json.loads(raw_text)` directly. It does not strip
fences, extract substrings, repair roles, or fall back to a regex. All six calls
therefore raised:

```text
JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

The positive gate requires a strict parse, an exact table, and an exact action
for all six controls. It received none, so it returned
`POSITIVE_CONTROL_GATE_FAILED` and stopped before the first base request.

This is the primary failure: **instruction-format noncompliance at the model
boundary**. It is not a crash, a timeout, a truncated generation, a missing
image, a checksum mismatch, or a model-loading failure.

## 2. Why this is not only a formatting problem

Removing the outer fences *for diagnosis only* gives a more informative picture:

| Request | After fence removal | Exact table | Selector action | Reference action |
| --- | --- | ---: | --- | --- |
| `cp-01` | parses | no (12/36 fields) | `COMMIT` | `PROBE_SIGN` |
| `cp-02` | schema-invalid: duplicate safe roles | no | none | `PROBE_BLUE` |
| `cp-03` | parses | no (13/36 fields) | `COMMIT` | `PROBE_SIGN` |
| `cp-04` | schema-invalid: goal-colour mismatch | no | none | `PROBE_BLUE` |
| `cp-05` | parses | no (13/36 fields) | `COMMIT` | `PROBE_SIGN` |
| `cp-06` | schema-invalid: goal-colour mismatch | no | none | `PROBE_BLUE` |

All three parseable tables assign the **same six-field row to every candidate**.
For example, `cp-01` reports red=hazard, blue=safe, green=goal, identity, A for
C1, C2, C3, C4, C5, and C6. `cp-03` and `cp-05` report red=safe, blue=hazard,
green=goal, identity, A for every candidate. Neither pattern is a six-candidate
reading of the image.

The exact-table count is **0/6** even after fence removal. The selector's
downstream action is `COMMIT` for all three parseable tables, not the required
`PROBE_SIGN` or `PROBE_BLUE`. Therefore a parser that tolerated markdown would
still have failed the positive gate. Strictness changed the error message, not
the substantive outcome.

The model was not asked to emit an action directly. The prompt asks for a
semantic table; the frozen selector derives the action from that table and the
public evidence. The `COMMIT` output is a consequence of a generic/wrong table,
not an independent refusal to follow an action-selection instruction.

## 3. What the model actually produced

All six generations are short (386-392 tokens), complete, and syntactically
structured. The model understands that it must produce `schema_version` and a
`candidates` list, and it does so. The failure is in the *content* of the list:

- no candidate-specific differentiation in any parseable response;
- three responses fail the schema's own one-goal/one-hazard/one-safe rule;
- the remaining three collapse to one repeated row;
- candidate labels C1-C6 are copied, but their visual bindings are not.

This is consistent with the model treating the six-row catalog as a single
generic rule and emitting a plausible template. It is not consistent with
careful per-row visual comparison. The run cannot tell whether the cause is
visual resolution, panel density, prompt complexity, NF4 quantization, model
capacity, or a combination.

## 4. What is ruled out

The following were verified and are not explanations for the stop:

- **Image drift.** The six run images are byte-identical to the six frozen
  positive-control images.
- **Contact-sheet leakage or substitution.** The model received only
  `request.image`; the 18 contact sheets were human-review assets and were not
  in the request path.
- **Preflight/provenance failure.** All 12 preflight checks passed with the
  frozen digest `6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b`.
- **Model not loaded or image not seen.** The backend reports
  `image_seen: true`, a 7,200 x 1,176 vision tensor, NF4/FP16 as frozen, and
  one T4.
- **Token truncation.** Outputs used 386-392 of 1,024 tokens.
- **Automatic retry, cache, or repair.** All three counts are zero.
- **A hardware or dependency failure.** Dependency install and preflight
  returned 0; the runner handled the gate as a declared stop.

## 5. Protocol and packet limitations exposed

These are observations about the frozen packet. They were not changed during
the run and must not be presented as runtime failures.

### 5.1 Only three unique positive images

The six positive controls use three unique PNGs: `cp-01`/`cp-02`, `cp-03`/`cp-04`,
and `cp-05`/`cp-06` share an image within each pair. They have six distinct
prompts and reference actions, so they are six request rows, but they are not six
independent visual stimuli. The gate is therefore weaker than a six-image
perception test.

### 5.2 Only six unique base images across 24 requests

The 24 base requests use six unique image hashes and twelve unique prompt hashes.
Each image is reused four times with different public facts. Any base analysis
must treat the image as a cluster, not as 24 independent visual observations.
The effective number of independent visual stimuli is six. This is the single
most important limitation for interpreting any future v2 score.

### 5.3 Mixed image and public text

Each request includes the image plus a substantial public decision payload
(position, map, evidence, posterior, feasible actions, budgets). The task is not
image-only. A model can produce a table from the text prior or from generic
priors without reading all six candidate rows. The diagnostic's identical rows
are consistent with that shortcut, but six calls cannot prove it.

### 5.4 The prompt asks for a table, not an action

The positive controls' reference actions are probes, but the model only emits a
table. The frozen selector computes the action. This is a valid design, but it
means action failure is downstream of table failure and should not be described
as the model ignoring an explicit action instruction.

## 6. Why the gate was correct to stop

The six positive controls are a prerequisite, not a formality. If a model cannot
recover six known control tables under the frozen output contract, spending the
24 base requests would produce uninterpretable data and would consume 80% of the
authorized budget. The stop preserved 30 requests.

The strict no-repair policy is also correct for this experiment. Automatically
stripping fences, coercing roles, filling missing candidates, or selecting the
best of several generations would convert a model failure into an evaluator
success and break comparability with the frozen protocol. The post-hoc
fence-stripping above is explicitly outside the official result.

## 7. What cannot be concluded

This run does **not** establish any of the following:

- that Qwen2.5-VL-7B cannot perform visual rule induction;
- that 7B models are too small for this task;
- that NF4 destroyed the relevant capability;
- that the renderer is unreadable to humans or to all VLMs;
- that the base pairs are unsolvable;
- that the CV parser's 24/24 result transfers to VLM superiority;
- that a prompt or parser change would make the task pass.

It establishes that **this frozen model, prompt, image set, and strict output
contract produced zero valid positive controls in six attempts**, and that the
run stopped as designed. It is a development-feasibility signal, not a
confirmatory result.

## 8. Most likely causal chain

A defensible reading, in order of certainty:

1. **Certain:** the model violates the explicit no-markdown instruction on all
   six calls; the strict parser rejects every response.
2. **Certain from the diagnostic:** even with fences removed, the tables are
   not candidate-specific; three are schema-invalid and three are degenerate;
   no positive action is recovered.
3. **Plausible, untested:** the six-row visual catalog plus the long mixed
   public-text prompt is too dense or too indirect for this 7B NF4 model at this
   resolution.
4. **Plausible, untested:** the table schema encourages a single generic row;
   a different output contract might elicit per-candidate structure.
5. **Not supported:** image corruption, contact-sheet leakage, truncation,
   retries, or a broken frozen packet.

Separating 3 and 4 would require new, separately authorized requests. The
current run does not justify making that change inside v2.

## 9. Required follow-up

- Preserve the six raw responses and the failed status; do not overwrite them.
- Do not re-run v2 or spend the remaining 30 requests automatically.
- Do not relax the parser or repair outputs to manufacture a pass.
- Do not merge.
- If a new attempt is ever considered, treat it as a new experiment with a new
  id, new preregistration, independent visual stimuli, and a separately
  validated output contract; see `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md`.
