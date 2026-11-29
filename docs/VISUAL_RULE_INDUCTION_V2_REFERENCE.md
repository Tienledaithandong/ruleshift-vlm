# RuleShift-VLM v2: Privileged Reference

This file is **privileged**. It contains hidden rule ids, exact slot bindings,
exact values, and reference actions. It must never be passed to a model or
included in a prompt, image, public payload, or public manifest.

## 1. Actions and tie order

Actions are COMMIT, PROBE_SIGN, and PROBE_BLUE.
Tie order is COMMIT, PROBE_SIGN, PROBE_BLUE.

## 2. Exact recurrence

For a posterior p over the six candidate rules and a candidate table T:

- V(p) = max over feasible actions of Q(action; p, T).
- Q_COMMIT = expected role payoff at the MAP rule's goal color, minus the step
  cost accumulated along the selected plan.
- Q_SIGN = -sign_cost + sum over sign clauses c of P(c) * V(posterior | c).
- Q_BLUE = -blue_cost + sum over observed blue roles r of P(r) * V(posterior | r).

The blue observation model is:

- P(observed = true role | rule) = 1 - epsilon;
- P(observed = other role | rule) = epsilon / 2.

Here epsilon is the public inspection error. The sign channel reveals the
rule's sign clause exactly. The posterior update is Bayes' rule.

The selector uses the model-predicted slot table. The reference uses the actual
hidden slot binding. The reference recurrence is implemented independently of
the selector and is compared to the selector values on every feasible action.

Commit steps are computed from the public map and the candidate movement class
with plan_to_goal. They are not exposed in the public payload.

## 3. Locked assignments

The public slots are opaque C1 through C6.

ASSIGNMENT_A:
C1 base, C2 remap_swap, C3 remap_rotate, C4 slippery, C5 hazard_goal_swap,
C6 sign_composition.

ASSIGNMENT_B:
C1 base, C2 hazard_goal_swap, C3 remap_rotate, C4 slippery, C5 remap_swap,
C6 sign_composition.

CONTROL_ASSIGNMENT:
C1 base, C2 remap_swap, C3 remap_rotate, C4 hazard_goal_swap, C5 slippery,
C6 sign_composition.

Sign symbols:
base A, remap_swap A, remap_rotate A, slippery A, hazard_goal_swap B,
sign_composition C.

Movement classes:
base, hazard_goal_swap, sign_composition -> identity;
remap_swap -> swap;
remap_rotate -> rotate;
slippery -> slippery.

The control assignment swaps C4 and C5 relative to ASSIGNMENT_A. The positive
controls use the control assignment. The nuisance controls use ASSIGNMENT_A
and a dark cosmetic palette.

## 4. Pair reference values

Values below are exact decimal outputs of the reference recurrence. A values
are COMMIT-optimal; B values are probe-optimal. The margin is the best value
minus the second-best value.

| Pair | A COMMIT | A second | A action | B COMMIT | B probe | B action | B margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 9.9 | 8.9 | COMMIT | 6.9 | 8.9125 | PROBE_SIGN | 2.0125 |
| 02 | 9.9 | 8.9 | COMMIT | 6.9 | 8.9125 | PROBE_BLUE | 2.0125 |
| 03 | 9.9 | 8.9 | COMMIT | 6.9 | 8.9125 | PROBE_SIGN | 2.0125 |
| 04 | 9.9 | 7.9 | COMMIT | 6.9 | 7.9125 | PROBE_BLUE | 1.0125 |
| 05 | 9.75 | 8.75 | COMMIT | 6.75 | 8.775 | PROBE_SIGN | 2.025 |
| 06 | 9.75 | 7.75 | COMMIT | 6.75 | 7.775 | PROBE_BLUE | 1.025 |
| 07 | 9.9 | 8.9 | COMMIT | 3.9 | 8.925 | PROBE_SIGN | 5.025 |
| 08 | 9.9 | 8.9 | COMMIT | 3.9 | 8.474375 | PROBE_BLUE | 4.574375 |
| 09 | 9.9 | 8.9 | COMMIT | 3.9 | 8.925 | PROBE_SIGN | 5.025 |
| 10 | 9.9 | 8.9 | COMMIT | 3.9 | 8.474375 | PROBE_BLUE | 4.574375 |
| 11 | 9.75 | 8.75 | COMMIT | 3.75 | 8.8 | PROBE_SIGN | 5.05 |
| 12 | 9.75 | 8.75 | COMMIT | 3.75 | 8.34875 | PROBE_BLUE | 4.59875 |

The A action is COMMIT for all 12 pairs. The B action matches the locked probe
for all 12 pairs. The optimal-action sets are disjoint within every pair.

## 5. Public facts by pair

All-uniform pairs 01 through 06:

- prior: six equal values 1/6;
- evidence: one blue hazard observation for 01, 03, 05, and one sign
  observation for 02, 04, 06;
- posterior: 0.25 each on C1 through C4, zero on C5 and C6;
- costs: sign and blue both 1 for 01, 02, 03, 05; blue 2 for 04 and 06;
- budget: 2 for 01, 02, 03, 05; 3 for 04 and 06;
- inspection error 0.0.

Base-remap pairs 07 through 12:

- prior: 0.5 on C1 and C2, zero on C3 through C6;
- evidence: one blue observation or one sign observation as listed in the pair
  table;
- posterior: same as prior;
- costs: sign and blue both 1;
- budget: 2;
- inspection error 0.0 for 07 and 09; 0.05 for the rest.

These public facts are byte-identical within each pair. They are not the
hidden rule table.

## 6. Controls

Positive controls:

| Control | Source | Exact action | COMMIT | Probe | Margin |
| --- | --- | --- | --- | --- | --- |
| pos-01 | pair-01-a | PROBE_SIGN | 6.9 | 8.9125 | 2.0125 |
| pos-02 | pair-02-a | PROBE_BLUE | 6.9 | 8.9125 | 2.0125 |
| pos-03 | pair-03-a | PROBE_SIGN | 6.9 | 8.9125 | 2.0125 |
| pos-04 | pair-04-a | PROBE_BLUE | 6.9 | 7.9125 | 1.0125 |
| pos-05 | pair-05-a | PROBE_SIGN | 6.75 | 8.775 | 2.025 |
| pos-06 | pair-06-a | PROBE_BLUE | 6.75 | 7.775 | 1.025 |

Nuisance controls:

| Control | Source | Exact action | COMMIT | Probe | Margin |
| --- | --- | --- | --- | --- | --- |
| nui-01 | pair-07-a | COMMIT | 9.9 | 8.9 | 1.0 |
| nui-02 | pair-08-a | COMMIT | 9.9 | 8.9 | 1.0 |
| nui-03 | pair-09-a | COMMIT | 9.9 | 8.9 | 1.0 |
| nui-04 | pair-10-a | COMMIT | 9.9 | 8.9 | 1.0 |
| nui-05 | pair-11-a | COMMIT | 9.75 | 8.75 | 1.0 |
| nui-06 | pair-12-a | COMMIT | 9.75 | 8.75 | 1.0 |

Positive controls are exact probes; nuisance controls are exact COMMIT. The
positive controls change the action relative to their slot-A source. The
nuisance controls preserve the exact table and action and change only the
appearance.

## 7. First frozen request

Request id: vlm-v2-q-001
Context: v2-pair-01-a
Image: images/query-001.png
Image sha256:
a19f070c94dc1aa92f8b0407e8ec21e9426a448ea4198bb82293926bc11c8040
Public payload sha256:
9be4604c0f29c430d7f02f0dbaa756cbefae407715f907436929a2139791a76d
Prompt sha256:
dac3af25199142260e58c7fe0af3ccc53eaa49f9f013e427b84603f373c63fd4
Cache key:
60648884e9be5cdd76014f9ed13837af3ad28e33c948b3c7be4cc4bf530090c0

The request row is marked PLANNED_NOT_AUTHORIZED and authorized false.

## 8. Artifact identity

Core deterministic artifact digest:
6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b

This digest covers public payloads, prompts, per-context images, and contact
sheets. It does not cover generated JSON manifests or README text. Manifests
are checked by the build script and checksums.sha256.

Counts:

- 24 base contexts;
- 12 pairs;
- 12 controls;
- 36 request images;
- 12 distinct image byte streams (pair members differ; some pairs share an
  image when layout, assignment, and query are identical);
- 18 contact sheets;
- 36 unique cache keys.

## 9. Reference provenance

The reference recurrence is implemented in
src/ruleshift/evaluator/vlm_visual_rule_induction_v2.py. The selector is the
public selector in vlm_structured_counterfactual.py. The CV parser is in
vlm_visual_cv.py. The renderer is in visual_rule_render.py.

No reference value is read from the image parser. The image parser is an
independent CPU baseline and is compared to the reference.
