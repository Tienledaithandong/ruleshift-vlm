# VLM Structured Counterfactual Ablation

**Experiment ID:** `vlm_structured_counterfactual_v1`
**Status:** `STOPPED_BEFORE_INFERENCE`
**Decision:** `REDESIGN_BENCHMARK_REQUIRED`

## 1. Purpose

This ablation asks two separate questions:

1. Does the selector actually use a predicted outcome table, rather than
   ignoring it or substituting true semantics?
2. Does the proposed VLM add information beyond the public text and the
   available non-VLM baselines?

The first answer is yes. The second answer is no on the existing benchmark.
That combination is why the experiment stops before inference.

## 2. Baselines

All rows use the same 12 contexts and the same exact reference evaluator. The
historical Q4 row is the preserved 7B NF4 direct-action result; it was not
rerun.

| Method | What it uses | Optimal | Mean regret | Max regret |
| --- | --- | ---: | ---: | ---: |
| Exact outcomes + selector | Privileged exact table, upper bound only | 12/12 | 0.0000 | 0.0000 |
| Public parser, safe convention | Public descriptions + public facts | 12/12 | 0.0073 | 0.0875 |
| Public parser, hazard convention | Public descriptions + public facts | 12/12 | 0.0000 | 0.0000 |
| Information gain | Public posterior/evidence/costs | 11/12 | 0.0833 | 1.0000 |
| Random valid tables + selector | Random schema-valid table | mean 0.521 | mean 0.731 | -- |
| Historical Q4 direct action | 7B NF4 VLM, direct action | 4/12 | 2.0928 | 5.0250 |
| Always commit | No prediction | 4/12 | 2.0928 | 5.0250 |

The exact row is not a learned model. It verifies that the selector and the
reference evaluator agree. The public parser rows are the key benchmark-validity
ablation: they use no VLM and no hidden outcome field.

## 3. Exact selector check

For every context, the selector with the exact table produces:

- the reference best action;
- `q_commit` equal to `label.q_commit`;
- `q_sign` equal to `label.q_sign` when feasible;
- `q_blue` equal to `label.q_blue` when feasible.

This is a strict check that the finite-horizon recurrence, tie order, posterior
conditioning, and noisy blue likelihood were implemented consistently with
`vlm_decision.py`. It is not a model result.

## 4. Public-description ablation

### 4.1 Why the descriptions are sufficient

For the six candidate rules, the public descriptions name:

- a goal color for every rule;
- a hazard color for `hazard_goal_swap` and `sign_composition`;
- no hazard color for `base`, `remap_swap`, `remap_rotate`, and
  `slippery`.

The parser assigns the named goal and hazard. When the hazard is unnamed, it
fills the blue role with a declared convention and gives the remaining color the
complementary role. The selector then uses the public posterior and costs.

The parser does not read the hidden goal/hazard/safe fields and does not receive
reference Q-values. The side-0 clause vocabulary is public in this audit; the
12 contexts all use side 0.

### 4.2 Why both conventions pass

- **Safe convention:** base-like rules get blue safe and green hazard.
- **Hazard convention:** base-like rules get blue hazard and green safe.

Both tables are schema-valid. Both select `COMMIT` in the four commit contexts,
`PROBE_SIGN` in the four sign contexts, and `PROBE_BLUE` in the four blue
contexts. The only difference is the predicted blue-probe value in the final
context, where the selected action remains `PROBE_BLUE` under both
conventions.

A model prediction that agreed with one convention or the other would not
provide new decision information. It would only pick a completion of the same
public text.

### 4.3 Why this is not a privileged repair

The conventions are declared before scoring and are applied uniformly. They do
not inspect `RULE_BY_ID[rule].goal_color`, `hazard_color`, `safe_color`,
`latent_rule`, the label, or the reference action. The fact that the hazard
convention happens to match `base`'s hidden blue role is a property of this
small benchmark, not a hidden-label substitution.

## 5. Random-outcome comparator

The random comparator samples a schema-valid table:

- a random goal color per rule;
- a random hazard among the remaining colors;
- a random public sign clause.

The selector then chooses an action from that table. Across 128 seeds:

- mean optimal-action accuracy: **0.5208**;
- minimum seed accuracy: **0.4167**;
- maximum seed accuracy: **0.5833**;
- mean of per-seed mean regret: **0.7310**;
- range of per-seed mean regret: **0.1599--1.0280**.

This comparator is descriptive, not a confidence interval. It shows that the
selector can turn even wrong tables into some correct probes, and that the
public parser is clearly above the random-table distribution. A future VLM arm
must beat this comparator; matching it would not be a contribution.

## 6. Prediction intervention

For each context, the audit searches positive-posterior rules and role swaps
for a perturbation that changes the action. It finds one in 9/12 contexts. The
perturbation preserves schema validity and does not read a new hidden field.

| Context (short) | Perturbed rule | Swap | Exact action | Perturbed action |
| --- | --- | --- | --- | --- |
| `layout-a-base-rotate-50-expensive-0.00-` | `base` | red/blue | COMMIT | PROBE_BLUE |
| `layout-a-base-hazard-50-cheap-0.15-blue:safe` | `base` | red/blue | PROBE_SIGN | COMMIT |
| `layout-b-all-uniform-cheap-0.30-blue:goal` | `base` | red/blue | PROBE_SIGN | COMMIT |
| `layout-b-sign-confident-cheap-0.15-blue:hazard` | `base` | red/green | PROBE_SIGN | COMMIT |
| `layout-c-base-hazard-90-default-0.05-blue:goal` | `base` | red/blue | PROBE_SIGN | COMMIT |
| `layout-c-hazard-sign-50-cheap-0.05-sign...` | `hazard_goal_swap` | blue/green | PROBE_BLUE | COMMIT |
| `layout-a-base-hazard-sign-uniform-cheap-0.05-sign...` | `hazard_goal_swap` | blue/green | PROBE_BLUE | COMMIT |
| `layout-c-hazard-sign-50-default-0.00-sign...` | `hazard_goal_swap` | blue/green | PROBE_BLUE | COMMIT |
| `layout-b-hazard-confident-cheap-0.05-` | `base` | red/blue | PROBE_BLUE | COMMIT |

Nine of twelve contexts change action. This confirms the selector is sensitive
to predicted outcomes. The intervention is not evidence that a VLM would
produce the correct table; it only rules out the "selector ignores predictions"
failure mode.

## 7. Information-gain gap

The public information-gain heuristic is the most important non-VLM
comparator:

- information gain: 11/12 optimal, mean regret 0.0833;
- historical Q4: 4/12 optimal, mean regret 2.0928;
- public parser: 12/12 optimal, mean regret 0.0000--0.0073.

The historical direct-action result is far below a simple public heuristic. The
new structured method was supposed to close that gap. The CPU audit shows the
gap can be closed without a VLM at all. A future structured-VLM experiment must
therefore use a benchmark where this shortcut is unavailable and must report the
gap to information gain, not only to Q4.

## 8. What the ablation does not show

- It does not show that Qwen2.5-VL-7B would fail the table task. The model was
  never run.
- It does not show that visual encodings cannot convey role information. The
  existing card simply does not convey a non-textual role table.
- It does not establish a general claim about VLM structured prediction.
- It does not validate any S1/S2 control, because no control was requested.
- It does not turn the exact-outcome selector into a learned predictor.

## 9. Conclusion

The selector architecture is sound and prediction-sensitive. The benchmark is
not identifying: public text already determines the decisive table, and a
public information-gain rule already beats the historical direct-action
result. The correct conclusion is a benchmark redesign, not another
structured-prompt iteration.
