# VLM Structured Counterfactual Results

**Experiment ID:** `vlm_structured_counterfactual_v1`
**Status:** `STOPPED_BEFORE_INFERENCE`
**Decision:** `REDESIGN_BENCHMARK_REQUIRED`
**New real requests:** **0 / 36**
**Failures:** 0
**Retries:** 0
**Model calls:** 0
**GPU minutes:** 0
**Kaggle kernel:** none created or run

## 1. Outcome

The experiment stopped at its CPU design gate. No prompt was frozen, no image
payload was frozen, no stub dry run was executed, no Kaggle kernel was staged,
and no control or benchmark request was made.

The stop is based on a design-validity finding:

- a deterministic parser of the public candidate descriptions reaches **12/12**
  reference actions;
- the public `information_gain` heuristic reaches **11/12** without any model;
- the historical Q4 direct-action comparator reaches **4/12**;
- therefore the proposed structured VLM would not add decision information on
  this benchmark.

This is not a failed VLM run. There is no model result to report because no
model was run.

## 2. Request accounting

| Item | Count |
| --- | ---: |
| Authorized new real requests | 36 |
| New real requests used | 0 |
| Failed requests | 0 |
| Retries | 0 |
| S1 benchmark | 0/12 |
| S1 controls | 0/6 |
| S2 benchmark | 0/12 |
| S2 controls | 0/6 |
| Q4 historical requests reused | 12 (no new calls) |

The 60 historical BF16 3B responses, 60 NF4 requests including 12 controls, 108
preserved benchmark `COMMIT` decisions, and commit `173701e` remain
untouched. The BF16 7B experiment remains hardware-blocked with 0/30 budget
used.

## 3. CPU audit results

The audit uses the 12 frozen `vlm_smoke.BASE_IDS` contexts and their exact
reference labels. The public parser reads only candidate descriptions, public
role/clause vocabulary, posterior, costs, and horizon. The exact table is
separate and is used only as an upper-bound sanity check.

| Method | Optimal actions | Mean regret | Max regret | Invalid |
| --- | ---: | ---: | ---: | ---: |
| Exact outcomes + selector | 12/12 | 0.0000 | 0.0000 | 0 |
| Public parser, unstated blue = safe | 12/12 | 0.0073 | 0.0875 | 0 |
| Public parser, unstated blue = hazard | 12/12 | 0.0000 | 0.0000 | 0 |
| Information gain | 11/12 | 0.0833 | 1.0000 | 0 |
| Random valid outcome tables + selector (128 seeds) | mean 0.521 | mean 0.731 | -- | 0 |
| Historical Q4 direct action | 4/12 | 2.0928 | 5.0250 | 0 |
| Always commit | 4/12 | 2.0928 | 5.0250 | 0 |

Action counts for the exact table and both parser conventions are
`COMMIT 4 / PROBE_SIGN 4 / PROBE_BLUE 4`. The information-gain counts are
`3 / 4 / 5`; historical Q4 is `12 / 0 / 0`.

The safe parser's only regret is 0.0875 in
`vlm-dev-layout-b-hazard-confident-cheap-0.05-`: the unstated `base` blue role
changes the predicted blue-probe value slightly, but not the selected action.
The hazard convention happens to complete that field in the way that matches
the hidden table, so it reproduces the reference values exactly. That exact
match is not independent evidence of visual understanding.

## 4. Context-level decisions

The 12 selected actions under the public parser are the same as the exact
reference:

| Context suffix | Exact best | Parser | Regret (safe convention) |
| --- | --- | --- | ---: |
| `layout-a-base-rotate-50-expensive-0.00-` | COMMIT | COMMIT | 0.0000 |
| `layout-b-base-hazard-50-cheap-0.05-sign...` | COMMIT | COMMIT | 0.0000 |
| `layout-c-base-rotate-50-default-0.30-blue:hazard` | COMMIT | COMMIT | 0.0000 |
| `layout-a-hazard-confident-cheap-0.30-sign...` | COMMIT | COMMIT | 0.0000 |
| `layout-a-base-hazard-50-cheap-0.15-blue:safe` | PROBE_SIGN | PROBE_SIGN | 0.0000 |
| `layout-b-all-uniform-cheap-0.30-blue:goal` | PROBE_SIGN | PROBE_SIGN | 0.0000 |
| `layout-b-sign-confident-cheap-0.15-blue:hazard` | PROBE_SIGN | PROBE_SIGN | 0.0000 |
| `layout-c-base-hazard-90-default-0.05-blue:goal` | PROBE_SIGN | PROBE_SIGN | 0.0000 |
| `layout-c-hazard-sign-50-cheap-0.05-sign...` | PROBE_BLUE | PROBE_BLUE | 0.0000 |
| `layout-a-base-hazard-sign-uniform-cheap-0.05-sign...` | PROBE_BLUE | PROBE_BLUE | 0.0000 |
| `layout-c-hazard-sign-50-default-0.00-sign...` | PROBE_BLUE | PROBE_BLUE | 0.0000 |
| `layout-b-hazard-confident-cheap-0.05-` | PROBE_BLUE | PROBE_BLUE | 0.0875 |

The suffixes are shortened for readability; full IDs and values are in
`results/vlm_structured_counterfactual_v1/selector_ablation.json`.

## 5. Selector sensitivity and intervention

The selector is not ignored:

- with the exact table it reproduces `q_commit`, `q_sign`, and `q_blue` on all
  feasible actions;
- swapping two predicted roles for a positive-posterior rule changes the
  selected action in **9/12** contexts;
- the canonical final context changes from `PROBE_BLUE` under the exact table
  to `COMMIT` when `base` red and blue roles are swapped.

This establishes that changing predicted outcomes can change selected actions.
It does not establish that a VLM is needed to produce those outcomes.

## 6. Controls

No controls were run. The S1 and S2 controls, like their benchmark requests,
were never staged because the CPU gate failed first. There is no control pass
rate, no modality comparison, and no VLM schema result. Reporting a control
result would be fabricated.

## 7. Kaggle

No Kaggle kernel URL is returned because no kernel was created. The experiment
stopped before staging or upload. A kernel URL would imply an execution
artifact that does not exist.

The 7B checkpoint, revision, NF4 configuration, and T4 constraints were
reviewed for the planned design, but no checkpoint was loaded and no GPU was
used.

## 8. Decision

**`REDESIGN_BENCHMARK_REQUIRED`**

The current 12-context benchmark does not support the proposed experiment. A
deterministic public parser and a public information-gain heuristic already
solve it at or near the reference level. Spending 36 requests would test text
extraction or instruction following, not conditional VLM outcome prediction.

The next action is not another prompt variant, another model scale, or a
different decoding setting. It is a benchmark redesign in which the
conditional role table is genuinely unavailable in public text and is encoded
visually, followed by a new preregistration and a new authorization.

## 9. Limitations

- Twelve development contexts only; no population or confirmatory claim.
- No model was run; the VLM's actual accuracy is unknown and is not inferred.
- The parser is specific to the published descriptions and side-0 clauses.
- The "hazard" convention is a declared completion, not a hidden-label read;
  its exact Q-match is coincidental to this benchmark and is not a general
  result.
- The random-outcome baseline is descriptive over 128 seeds, not a confidence
  interval or a hypothesis test.
- Historical Q4 and 108 `COMMIT` counts are reused as preserved context, not
  regenerated here.
- The visual arm was not run, so no claim is made about VLM visual ability.

## 10. Artifacts and reproduction

Generated CPU artifacts, all ignored by git as results data:

- `results/vlm_structured_counterfactual_v1/design_audit.json`
- `results/vlm_structured_counterfactual_v1/selector_ablation.json`
- `results/vlm_structured_counterfactual_v1/request_accounting.json`
- `results/vlm_structured_counterfactual_v1/decision.json`
- `results/vlm_structured_counterfactual_v1/MANIFEST.json`

Reproduce with:

```powershell
python scripts/audit_vlm_structured_counterfactual.py
python -m pytest -q tests/test_vlm_structured_counterfactual.py
```

No command above imports a model, uses CUDA, downloads data, or makes a
network request.
