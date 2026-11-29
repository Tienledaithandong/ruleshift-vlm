# VLM Structured Counterfactual Design and Audit

**Experiment ID:** `vlm_structured_counterfactual_v1`
**Status:** stopped at the CPU design gate before any model inference
**Decision:** `REDESIGN_BENCHMARK_REQUIRED`

## 1. Executive finding

The proposed experiment separates structured outcome prediction from action
selection. The selector half is implementable and behaves correctly: with a
predicted outcome table it performs finite-horizon expected-value planning, and
with the exact table it reproduces the reference Q-values and all 12 actions.
Changing predicted roles changes the selected action in 9/12 contexts.

The prediction half is not experimentally meaningful on the existing
12-context benchmark. The conditional role table is a deterministic function of
the public candidate descriptions. A parser that reads only those descriptions
and uses a declared convention for an unstated blue role reaches **12/12**
reference actions. The public `information_gain` heuristic also reaches
**11/12** without any model. A VLM would therefore be asked to re-express
public text, not to supply information that is missing from the text.

This is a benchmark-validity failure, not a selector failure and not evidence
that the model is generally incapable. The correct action is to redesign the
benchmark and preregister a new experiment, not to tune this prompt or spend the
36 requests.

## 2. What was audited

| Component | File | Finding |
| --- | --- | --- |
| Exact three-action reference | `src/ruleshift/evaluator/vlm_decision.py` | Authoritative finite-horizon recurrence for these 12 contexts; supplies `q_commit`, `q_sign`, `q_blue`. |
| Direct-action prompt | `src/ruleshift/evaluator/vlm_smoke.py` | Public payload is complete as JSON but the prose claims completeness while candidate descriptions omit roles; action semantics and objective are underspecified. |
| Structured macro predictor | `src/ruleshift/agents/structured_vlm.py` | Predicts two macro outcomes with `outcomes_v1`; not the six-rule conditional role table and not a strict table parser. |
| Macro value selector | `src/ruleshift/agents/value_selector.py` | Q-hat / continuation design for a different macro action universe; not the three-action exact reference planner. |
| Family A exact solver | `src/ruleshift/evaluator/exact_solver.py` | Microtask gate/lock solver with a different state and action space; not interchangeable with the grid-rule benchmark. |
| Grid belief engine | `src/ruleshift/agents/grid_belief.py` | Public observation update; unnecessary here because the posterior and evidence are frozen and supplied. |
| Public planner | `src/ruleshift/public_api/grid_planner.py` | A* over public dynamics; `commit_steps_by_rule` is already public, so COMMIT does not require a new visual prediction. |
| Visual card | `src/ruleshift/evaluator/vlm_decision_visual.py` | 512x320 card renders the map, candidate descriptions, posterior bars, evidence, costs, and budget. This is text-rich and duplicates public text facts. |
| NF4 backend / Kaggle staging | `src/ruleshift/agents/vlm_nf4_backend.py`, `kaggle_stage/vlm_nf4_kernel_7b/` | Reusable runtime and checkpoint handling; no inference was run for this experiment. |

The audit did not modify any historical module, result, prompt, or commit. It
read the existing Q4 summary only to obtain the comparator.

## 3. Candidate descriptions do not fully encode the role table

The six public descriptions are:

| Rule | Public description | Explicit roles |
| --- | --- | --- |
| `base` | Movement follows the chosen direction; the red tile is the goal. | red goal; blue/green unstated |
| `remap_swap` | Movement follows the chosen direction, but up/down and left/right are swapped; the red tile is the goal. | red goal; blue/green unstated |
| `remap_rotate` | Movement follows the chosen direction, but the direction is rotated clockwise; the red tile is the goal. | red goal; blue/green unstated |
| `slippery` | Movement follows the chosen direction, but the agent may slip and slide two cells; the red tile is the goal. | red goal; blue/green unstated |
| `hazard_goal_swap` | The blue tile is the goal and the red tile is a hazard. | blue goal; red hazard; green safe by elimination |
| `sign_composition` | Green is the goal and red is a hazard; movement is ordinary. | green goal; red hazard; blue safe by elimination |

For four of six rules, the hazard color is not named. The description
`"the red tile is the goal"` does **not** logically imply that blue is the
hazard and green is safe. It only names the goal. The direct prompt nevertheless
states:

> The public facts below are complete for this decision.

That claim is false for the role table. In the final development context,
`vlm-dev-layout-b-hazard-confident-cheap-0.05-`, the posterior places
probability 0.1 on `base` and the correct action is `PROBE_BLUE`. The blue
role under `base` is unstated. The exact best action remains `PROBE_BLUE`
whether the unstated blue role is filled as safe or hazard, but the prompt does
not tell the model which convention is intended.

This is a historical prompt/semantics issue. It is documented here; the
historical experiments are not edited.

## 4. The objective is not operationally specified

The direct prompt asks for the action with the highest "exact expected control
value" over "the remaining horizon" and says the objective accounts for cost,
budget, step cost, reward, hazard, and noise. It does not state:

1. the finite-horizon recurrence;
2. the blue observation likelihood `1 - epsilon` versus `epsilon / 2`;
3. that a probe consumes a decision and leaves a continuation;
4. how `max_probes` and `horizon` govern that continuation;
5. tie-breaking for probes, only for `COMMIT`;
6. how the posterior should be updated after a probe.

A model cannot reliably compute the reference Q-values from this prose without
already knowing the recurrence. The prompt supplies the inputs to the exact
solver but not the solver. This is consistent with, but does not prove, the
historical constant-`COMMIT` behavior. The audit does not claim a causal
explanation from observational history.

## 5. S2 would be image-rendered text comprehension

The existing 512x320 decision card draws:

- the map and markers;
- the candidate-rule panel with descriptions;
- prior/posterior bars;
- observed sign and blue evidence;
- tool costs and remaining budget;
- inspection error.

The visual arm would therefore see the same candidate descriptions and
posterior that S1 sees as text. If the card were reused unchanged, S2 would
duplicate public facts and test OCR/image-rendered text comprehension. If the
descriptions were removed from the card, the card would no longer encode the
conditional role table; the map alone does not reveal why `base` assigns blue
as hazard. The card has no independent visual encoding of each candidate's
role mapping.

For these 12 contexts, the public map, posterior, evidence, and
`commit_steps_by_rule` already determine the decision inputs. Geometry is not a
separate decision fact: commit steps are supplied for every rule. A visual
prediction therefore has no benchmark-relevant fact to recover that text does
not already supply.

## 6. CPU sufficiency audit

### 6.1 Method

The audit parser uses only:

- `context.candidate_descriptions()`;
- regexes for a named goal and a named hazard;
- the public role vocabulary;
- the public side-0 clause vocabulary;
- the public posterior, costs, and horizon.

It does not read `goal_color`, `hazard_color`, `safe_color`, `latent_rule`,
reference Q-values, or reference actions. The evaluator's exact table is used
only in a separate upper-bound path.

When a description leaves the hazard unnamed, the parser fills the blue role
with one of two declared conventions:

- **safe convention:** blue is safe and green is hazard;
- **hazard convention:** blue is hazard and green is safe.

Both produce a schema-valid row with exactly one goal, one hazard, and one safe
role. Neither convention is derived from the hidden table.

### 6.2 Results

| Method | Optimal actions | Mean regret | Max regret | Action counts |
| --- | ---: | ---: | ---: | --- |
| Exact outcomes + selector | 12/12 | 0.0000 | 0.0000 | 4/4/4 |
| Public parser, safe convention | 12/12 | 0.0073 | 0.0875 | 4/4/4 |
| Public parser, hazard convention | 12/12 | 0.0000 | 0.0000 | 4/4/4 |
| Information gain | 11/12 | 0.0833 | 1.0000 | 3/4/5 |
| Historical Q4 direct action | 4/12 | 2.0928 | 5.0250 | 12/0/0 |
| Always commit | 4/12 | 2.0928 | 5.0250 | 12/0/0 |
| Random valid outcome tables + selector (128 seeds) | mean 0.521 | mean 0.731 | -- | -- |

The safe convention's only regret is 0.0875 in the final context, where the
unstated `base` blue role changes the predicted blue-probe value but not the
selected action. The hazard convention happens to match the hidden `base`
blue role and reproduces all reference values exactly; that match is a
consequence of the declared convention, not an input from the hidden table.

The important result is not that one convention is exact. It is that **both
conventions select the same 12 reference actions**, and a public
`information_gain` rule independently selects 11/12. The benchmark does not
require a learned conditional predictor.

### 6.3 Selector sensitivity

The selector is not a constant policy and does not substitute true semantics.
With the exact table it exactly reproduces `q_commit`, `q_sign`, and
`q_blue`. Swapping two predicted roles for a positive-posterior rule changes
the action in 9/12 contexts. The canonical case is the final context:

- exact table: `PROBE_BLUE`;
- swap `base` red and blue roles: `COMMIT`;
- the selector's values change accordingly.

This closes the "predictions are ignored" failure mode. It does not rescue the
prediction claim: the table can be produced by a public parser.

## 7. Why the experiment stops

The proposed VLM path is:

`public text -> structured table -> selector -> action`.

The audit establishes:

`public text -> deterministic parser -> same decisive outcomes -> selector -> same actions`.

If a deterministic function of the input already reaches 12/12, a model's
output cannot add decision information on this benchmark unless the model
predicts something other than the public table. The proposed schema does not
ask for anything else. The experiment would measure whether a 7B VLM can
reproduce a six-row table from text, not whether structured VLM predictions add
useful downstream decision information.

The presence of a visual arm does not fix this. The visual card is built from
the same descriptions and posterior, and the map-only facts are already
summarized by `commit_steps_by_rule`. The S2 arm would test image-rendered text,
which the authorization explicitly says must not be presented as general visual
understanding.

Continuing would violate the stated hard stop and spend the 36-request budget
on a non-identifying question. No model request was made.

## 8. Redesign requirements

A future benchmark must make the conditional outcome table genuinely
underdetermined by public text. At minimum:

1. **Opaque candidates.** Public text gives candidate IDs and non-semantic
   labels only. It does not describe goal/hazard/safe mappings, movement
   semantics, or probe outcomes.
2. **Image-only role evidence.** Each candidate's conditional roles are encoded
   in a visual artifact: trajectory vignettes, role legends, counterfactual
   outcome grids, or equivalent. Text supplies only payoff constants, action
   menu, posterior, costs, budget, and output schema.
3. **No rendered answers.** The image must not contain the table, role words, or
   candidate descriptions as OCR-able text. A text/image duplication audit and
   image hashes belong in the preregistration.
4. **Complete objective.** Publish the recurrence, observation likelihood, tie
   order, horizon, and probe continuation, or ask the model only for the table
   and let a public selector compute the action.
5. **Strong public baselines.** Include a deterministic parser, information
   gain, random valid tables, and exact outcomes. Require the model to beat the
   best public non-VLM baseline, not merely the historical direct-action arm.
6. **Prediction intervention.** Replace correct predicted outcomes with
   incorrect ones and verify action changes. Preserve the exact selector and
   isolated reference evaluator.
7. **Modality-specific controls.** Controls must require reading the visual
   role evidence, not just emitting a schema. They remain outside benchmark
   accuracy.
8. **Fresh preregistration.** Do not reuse this protocol, these 12 seen
   contexts, or this 36-request ledger. A new benchmark needs a new
   authorization and a new freeze before inference.

## 9. What would count as a genuine VLM contribution

A future experiment would need to show all of the following:

- the table is not recoverable by the deterministic parser from public text;
- the VLM's table is at least 11/12 valid and 8/12 optimal;
- the selector's action changes under prediction interventions;
- the VLM arm beats the random-table and information-gain baselines;
- the visual arm's gain disappears when the visual role evidence is removed or
  scrambled;
- controls pass without entering accuracy.

Without the first condition, the experiment is not a test of VLM contribution.
With the first condition absent, the correct result is a benchmark redesign,
not another prompt-tuning cycle.

## 10. Limitations

- The audit covers 12 development contexts, not a population.
- The parser is regex-based and specific to the published descriptions and
  side-0 clause vocabulary; it is a benchmark audit, not a general semantic
  parser.
- The two conventions are declared completions of an unstated field; the
  hazard convention's exact Q-match is not independent evidence of visual
  understanding.
- No model was run, so this document cannot say how the 7B VLM would have
  performed. It says the experiment would not identify a VLM contribution on
  this benchmark.
- The information-gain baseline is an existing public heuristic; it was not
  tuned for these 12 contexts in this audit.
- Historical 108 `COMMIT` decisions are reported as preserved context, not as
  a causal diagnosis.
