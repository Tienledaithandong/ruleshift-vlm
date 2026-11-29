# VLM Structured Counterfactual Next Gate

**Experiment ID:** `vlm_structured_counterfactual_v1`
**Status:** `STOPPED_BEFORE_INFERENCE`
**Decision:** `REDESIGN_BENCHMARK_REQUIRED`
**New real requests:** **0 / 36**
**Next action:** benchmark redesign, not prompt tuning

## 1. Immediate disposition

Close this experiment without inference. Do not:

- freeze or tune a structured prompt;
- run the 36-request stub or any real request;
- create a Kaggle kernel for this benchmark;
- rerun Q4;
- scale above 7B or change NF4 settings;
- merge this branch automatically.

The selector and schema are preserved as design evidence. The 36-request budget
is unspent, but it is not a standing authorization for a different benchmark. A
redesigned experiment needs a new preregistration and a new authorization.

## 2. Why the gate failed

The public candidate descriptions already determine the decisive conditional
outcomes closely enough that:

- a deterministic public parser reaches 12/12 reference actions;
- a public information-gain heuristic reaches 11/12;
- the historical Q4 direct-action arm reaches 4/12.

The proposed VLM would therefore be a text re-encoder, not a source of new
decision information. The visual arm would be image-rendered text
comprehension, because the existing card draws candidate descriptions,
posterior bars, and evidence as text and has no independent pictorial encoding
of each rule's role table.

The architecture is not the problem. The selector uses predictions and changes
actions under intervention in 9/12 contexts. The benchmark is the problem.

## 3. Research pivot

The next study should be **visual counterfactual role induction**, not another
structured-prompt cycle.

The object of study should be a benchmark where:

- candidate rules are opaque in text;
- each candidate's goal/hazard/safe mapping is shown only through visual
  counterfactual evidence;
- the model predicts a compact role table;
- a separate public selector chooses the action;
- the reference evaluator is isolated and never prompted.

This shifts the question from "can the model copy a role table from prose?" to
"can the model infer a conditional table from visual evidence that text does not
contain?"

## 4. Minimum redesign requirements

### 4.1 Benchmark construction

1. **Opaque text.** Text supplies candidate IDs, payoff constants, prior,
   posterior, costs, budget, horizon, action menu, and output schema. It does
   not describe goal/hazard/safe roles, movement semantics, or probe outcomes.
2. **Visual-only role evidence.** Each candidate has a visual vignette or
   counterfactual panel showing its role mapping. The mapping is not repeated
   in text.
3. **No OCR answers.** Do not render the role table, role words, candidate
   descriptions, or posterior bars as text in the image. If a label is needed,
   use a pictogram and document it.
4. **Non-solvable by public parser.** Run a deterministic parser and an
   information-gain baseline before inference. If either reaches the decision
   gate, redesign again; do not spend model requests.
5. **Fresh contexts.** Do not reuse the 12 seen development contexts as the
   confirmatory benchmark. The existing set can remain a regression sanity
   check only.

### 4.2 Objective and selector

6. Publish the finite-horizon recurrence, blue likelihood `1 - epsilon` versus
   `epsilon / 2`, probe continuation, horizon, and tie order. Or ask the model
   only for the role table and let a public selector compute all actions.
7. Keep the selector generic. It must consume the predicted table, public
   posterior, costs, noise, budget, and horizon. It must not call
   `RULE_BY_ID` for true outcomes or repair the table with hidden truth.
8. Keep the exact reference evaluator separate from prompt construction and
   selector inputs.
9. Preserve the prediction intervention: replace correct predicted outcomes
   with incorrect ones and require action changes. Report the intervention rate.

### 4.3 Controls and baselines

10. Include modality-specific controls that require reading the visual role
    evidence, not just emitting the schema. Controls never enter benchmark
    accuracy.
11. Include always-commit, information-gain, random valid tables, exact
    outcomes, and the historical Q4 comparator.
12. Report the gap to the best public non-VLM baseline. A model that only ties
    information gain has not demonstrated a contribution.
13. Include a text-only arm with the same visual facts removed or scrambled, so
    the visual contribution is identifiable.

### 4.4 Freeze and execution

14. Freeze schema, prompts, context IDs, image hashes, payloads, checkpoint,
    NF4 configuration, parser, selector, reference evaluator, baselines,
    request manifest, generation settings, controls, metrics, and stopping
    rules before the first request.
15. Run a complete CPU preflight and a stub dry run before staging.
16. Use only the authorized free Kaggle T4 and the frozen 7B checkpoint; no
    training, fine-tuning, paid GPU, or model scaling.
17. No prompt changes after the first real request. No retries. Count failures
    against the cap.
18. If one modality's controls fail, skip only that arm and preserve the
    failure. Do not pool controls into accuracy.

## 5. Candidate future design (not authorized)

A future `vlm_visual_counterfactual_roles_v2` could use:

- six opaque candidate IDs;
- three small visual panels per candidate showing goal, hazard, and safe cells
  under that candidate, without role words;
- one held-out visual probe outcome to prevent a static legend from replacing
  inference;
- a strict six-row table schema;
- the same finite-horizon selector;
- 12 fresh contexts balanced across the three actions;
- six visual controls plus six schema controls per arm.

This is a sketch, not a preregistration. It requires new contexts, new images,
new hashes, and a new authorization.

## 6. Acceptance gate for the next experiment

The next experiment may claim a VLM contribution only if:

- the public parser and information-gain baselines are below the decision gate;
- the VLM table is at least 11/12 valid and 8/12 optimal;
- at least one prediction per action class is correct;
- actions are non-constant;
- mean regret is below both the historical Q4 result and the best public
  non-VLM baseline;
- predictions demonstrably drive selections;
- the visual arm loses its advantage when the visual role evidence is removed
  or scrambled;
- controls pass without entering accuracy.

If the VLM ties or loses to the public baselines, the result is a negative
benchmark result. Do not respond with another prompt-tuning cycle.

## 7. What remains preserved

- 60 historical BF16 3B responses;
- 60 NF4 requests, including 12 controls;
- 108 preserved benchmark `COMMIT` decisions;
- commit `173701e` and the accepted NF4 branch;
- the untouched, hardware-blocked BF16 7B experiment with 0/30 budget used;
- this experiment's CPU audit, parser, selector, tests, and five documents.

No historical result was modified. No new model request was made. No Kaggle
kernel exists for this experiment.

## 8. Final recommendation

Stop the current structured-counterfactual line before inference. Preserve the
negative design result. Invest the next cycle in benchmark construction: make
the conditional role table genuinely visual and genuinely absent from text,
then evaluate whether structured predictions add decision value. Do not spend
the unspent 36-request budget merely to complete the original plan.
