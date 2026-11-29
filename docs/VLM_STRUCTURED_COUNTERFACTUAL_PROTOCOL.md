# VLM Structured Counterfactual Protocol

**Experiment ID:** `vlm_structured_counterfactual_v1`
**Branch:** `research/vlm-structured-counterfactual`
**Status:** `STOPPED_BEFORE_INFERENCE`
**Decision:** `REDESIGN_BENCHMARK_REQUIRED`
**New real requests used:** **0 / 36**
**Kaggle kernel:** none created or run

## 1. Why this document exists

This is the design protocol that was written before any model call for the
separately authorized structured-counterfactual experiment. It records the
question, the proposed contract, the selector, the planned arms, and the
pre-inference stop test.

No model inference, prompt freeze, CPU stub dry run, Kaggle staging, control
request, or benchmark request followed. The pre-inference audit found that a
deterministic parser of the public candidate descriptions reaches all 12
reference actions. Under the experiment's own hard stop, the 36-request budget
must not be spent on a task where the proposed VLM cannot add decision
information. The protocol is therefore a **design record**, not a
preregistration of executed model work. It must not be reused as the
preregistration for a redesigned benchmark.

## 2. Research question

Can a vision-language model predict a conditional table of public action
outcomes that is not already derivable from supplied text, and does a separate
cost-aware symbolic selector use that table to improve decisions over the
historical direct-action result?

The experiment separates two claims:

1. **Prediction claim:** the VLM can recover the conditional outcome table
   from public evidence, including visual evidence.
2. **Decision claim:** a selector that consumes only that table, the public
   posterior, costs, noise, budget, and horizon selects better actions than
   the historical direct-action arm.

A result counts only if both claims hold. A table that merely repeats public
text does not establish the prediction claim, and a selector that substitutes
true semantics does not establish the decision claim.

## 3. Authorized and excluded scope

Authorized for this experiment, if the gate passed:

- exactly one model: `Qwen/Qwen2.5-VL-7B-Instruct`;
- revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`;
- the existing verified NF4 double-quantization + FP16 compute configuration;
- free Kaggle Tesla T4 only;
- at most **36 new real requests including failures**, with no retries;
- no training, fine-tuning, prompt tuning after the first real request, or
  model scaling above 7B.

Excluded:

- any rerun of Q4 direct-action inference;
- any modification of the historical BF16 or NF4 results;
- reserved maps 210--239;
- confirmatory or population-level claims;
- automatic prompt tuning, automatic merge, or a v0.6.

The existing Q4 7B NF4 direct-action result is reused exactly as a historical
comparator. It is not a request in this experiment.

## 4. Historical inputs that remain frozen

- 60 historical BF16 3B responses.
- 60 NF4 requests, including 12 controls, in
  `results/vlm_nf4_capacity_feasibility_v1/`.
- The preserved historical record reports 108 benchmark `COMMIT` decisions.
- All 12 development contexts and their exact reference labels.
- Commit `173701e` on the accepted NF4 branch.
- The BF16 7B experiment remains hardware-blocked and untouched, with 0/30
  budget used.

This audit did not modify, rerun, or reanalyze those experiments except to read
the existing Q4 summary for a comparator.

## 5. Contexts and public payload

The 12 contexts are the frozen `vlm_smoke.BASE_IDS` development set: four
contexts each with exact best action `COMMIT`, `PROBE_SIGN`, and
`PROBE_BLUE`.

Each public payload contains:

- the public map and agent position;
- candidate rule IDs and public descriptions;
- prior and posterior over candidates;
- observed sign/blue evidence;
- sign side and blue inspection error;
- tool costs and remaining budget;
- maximum probes and horizon;
- feasible actions;
- `commit_steps_by_rule`;
- step cost, success reward, and hazard penalty.

The reference label is isolated and must never enter a prompt, the structured
schema, or the selector. The selector receives public facts and the predicted
outcome table only.

## 6. Proposed structured contract (not frozen)

The minimal sufficient public outcome table is one row per candidate rule:

```json
{
  "schema_version": "structured-counterfactual-table-v1",
  "predictions": [
    {
      "rule_id": "base",
      "goal_color": "red",
      "red_role": "goal",
      "blue_role": "hazard",
      "green_role": "safe",
      "sign_clause": "The red tile is not the hazard."
    }
  ]
}
```

The six rows must cover all six candidate rules exactly once. Each row has
exactly one goal, one hazard, and one safe role. `goal_color` must agree with
the role marked `goal`. The side-0 sign vocabulary is the two public clauses:

- `The red tile is not the hazard.`
- `The red tile is not the goal.`

The schema deliberately omits evaluator labels, reference Q-values, best
actions, hidden rules, posterior labels, and any true rule-table repair. A
malformed or contradictory table is invalid; it is not repaired by consulting
the hidden table. A fallback action, if any downstream runner uses one, must be
flagged and must not be counted as a successful prediction.

## 7. Proposed selector

The selector is a finite-horizon exact expected-value planner over the public
state:

- target rule = public MAP candidate, with the reference tie order;
- commit value = expected role payoff at the target rule's predicted goal color
  minus step cost times public commit steps;
- sign probe = sign cost plus the posterior-weighted continuation after each
  predicted clause, with the posterior updated by the public sign likelihood;
- blue probe = blue cost plus the posterior-weighted continuation after each
  predicted blue role, with the public noisy likelihood `1 - epsilon` for the
  true role and `epsilon / 2` for the other roles;
- probes consume budget and one probe opportunity;
- ties prefer `COMMIT`, then `PROBE_SIGN`, then `PROBE_BLUE`.

The implementation is in
`src/ruleshift/evaluator/vlm_structured_counterfactual.py`. With the exact
outcome table it reproduces the reference Q-values and all 12 reference
actions. This proves the selector consumes an outcome table; it does not prove
that a VLM can produce the table.

## 8. Planned arms and request ledger (not executed)

| Arm | Input | Benchmark | Controls | Requests |
| --- | --- | ---: | ---: | ---: |
| Q4 | historical 7B NF4 direct action | 12 | 6 | 0 (reuse) |
| S1 | structured text | 12 | 6 | 18 |
| S2 | structured RGB | 12 | 6 | 18 |
| **Total new** | | **24** | **12** | **36** |

S1 and S2 would use the same 12 benchmark contexts, the same schema, and the
same selector. S2 would use a separately frozen image payload. The six controls
per arm would be schema/outcome-variation controls and would never enter
benchmark accuracy.

The planned model settings were:

- `load_in_4bit=True`;
- `bnb_4bit_quant_type="nf4"`;
- `bnb_4bit_use_double_quant=True`;
- `bnb_4bit_compute_dtype=torch.float16`;
- non-quantized floating weights in FP16;
- single GPU, `device_map={"": 0}`, SDPA;
- deterministic decoding;
- `local_files_only=True`;
- frozen 7B checkpoint manifest, revision
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`.

No prompt, image, request manifest, dependency lock, or model artifact was
frozen because the gate failed first.

## 9. Planned controls

Each arm would receive six controls before its 12 benchmark requests:

- two `COMMIT` controls;
- two `PROBE_SIGN` controls;
- two `PROBE_BLUE` controls.

Controls verify that the parser and schema can express different outcomes and
that the model is not merely emitting one constant action. They do not test
benchmark accuracy. If one modality's controls fail, only that arm is skipped;
the failure is preserved. The other arm may proceed only if its own controls
pass.

## 10. Planned per-arm gates

With 12 benchmark predictions:

- at least 11/12 valid parsed predictions;
- at least 8/12 optimal actions;
- at least one correct prediction in each action class;
- non-constant action distribution;
- mean regret lower than the historical direct-action comparator;
- evidence that the selector uses predictions, and that the predictions beat
  the random-outcome comparator;
- report the gap to the public `information_gain` baseline.

These gates would be descriptive development-feasibility criteria, not
confirmatory tests and not population claims.

## 11. Pre-inference stop test

Before freezing a prompt or spending a request, the CPU audit must establish
that the conditional table is **not** a deterministic function of supplied
public text. The test constructs a public-description parser that reads only:

- candidate descriptions;
- the public role vocabulary;
- the public side-0 clause vocabulary;
- the public posterior, costs, and horizon.

The parser may not read `goal_color`, `hazard_color`, `safe_color`, the
latent rule, reference Q-values, or reference actions. It fills an unstated
blue role with a declared convention and uses the selector.

Stop if either convention reaches all 12 reference actions, or if a public
non-VLM baseline already matches or beats the historical direct-action result
on the decision gate. In that case, a VLM request would test text extraction or
instruction following, not conditional outcome prediction.

## 12. Actual gate result

The gate failed:

| Method | Optimal actions | Mean regret | Max regret |
| --- | ---: | ---: | ---: |
| Exact outcomes + selector | 12/12 | 0.0000 | 0.0000 |
| Public description parser, unstated blue = safe | 12/12 | 0.0073 | 0.0875 |
| Public description parser, unstated blue = hazard | 12/12 | 0.0000 | 0.0000 |
| Information gain (public, no VLM) | 11/12 | 0.0833 | 1.0000 |
| Historical Q4 direct action (reuse) | 4/12 | 2.0928 | 5.0250 |
| Always commit | 4/12 | 2.0928 | 5.0250 |

The two parser conventions are not privileged repairs. They are two declared
ways to complete a field the descriptions leave unstated. Both select the same
12 actions, so the benchmark decision does not depend on resolving the
ambiguity.

The public `information_gain` heuristic reaches 11/12 without any model and
has mean regret 0.0833, far below the historical Q4 mean regret 2.0928. This
independently shows that the 12-context action benchmark is solvable with
public symbolic information.

## 13. Disposition

The experiment stopped before inference under the authorized hard stop:

> If CPU validation shows that the VLM component is unnecessary or its
> predictions cannot influence decisions, stop before inference and recommend
> benchmark redesign.

The selector does use predictions: changing predicted roles changes the
selected action in 9/12 contexts. The VLM component is unnecessary because the
same table is already recoverable from public text. No prompt freeze, stub dry
run, Kaggle kernel, control request, or benchmark request was performed.

**New real requests: 0.** **Remaining authorized budget: 36.** The budget is
not carried into a redesigned benchmark automatically; a new authorization and
a new preregistration are required.

## 14. Reproduction

```powershell
python scripts/audit_vlm_structured_counterfactual.py
python -m pytest -q tests/test_vlm_structured_counterfactual.py
```

The first command writes the CPU audit to
`results/vlm_structured_counterfactual_v1/`. The second checks the parser,
selector, exact-value recovery, invalid-table rejection, and intervention
sensitivity. Neither command loads a model or uses a GPU.
