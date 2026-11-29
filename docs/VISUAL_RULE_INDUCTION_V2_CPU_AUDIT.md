# RuleShift-VLM v2: CPU Audit

Status: CPU_READY_FOR_HUMAN_GATE
Inference used: 0
Model loaded: no
GPU used: no
Full test suite: 566 passed, exit 0
V2 test files: 31 core + 7 runner = 38 passed

## 1. What was run

Build and audit:

    set PYTHONPATH=src
    python scripts/build_vlm_visual_rule_induction_v2.py

Regression gate:

    set PYTHONPATH=src
    python -m pytest -q

The build runs twice in memory, compares the deterministic artifact digest,
evaluates the CPU baselines, checks leakage, builds the 26-gate audit, writes
the generated packet under results/vlm_visual_rule_induction_v2/, and writes
checksums. It does not import torch or transformers and does not send a request.

## 2. Generated packet

- 24 base visual contexts in 12 pairs.
- 6 positive controls and 6 nuisance controls.
- 36 request images under images/.
- 18 human-review contact sheets under contact_sheets/.
- public_manifest.json with 24 base rows and 12 control rows, all with generic
  kind query; no hidden rule ids or references.
- reference_manifest.json, privileged, with actual rule ids, exact tables,
  values, and actions.
- request_manifest.json with 36 frozen rows, all authorized false and
  PLANNED_NOT_AUTHORIZED.
- cache_manifest.json with 36 entries.
- baselines.json, cpu_audit.json, synthetic_dry_run.json, README.md,
  checksums.sha256.

Counts from the audit:

- 36 request images;
- 12 distinct image byte streams;
- 24 duplicate image hashes across distinct cache identities;
- 36 unique cache keys;
- 18 contact sheets.

The 12 unique images are expected: the image encodes the public map and the
slot semantics, while posterior and evidence are public text. Pair members
always differ; pairs reusing a layout and assignment can share an image. The
cache key includes the prompt hash, so all 36 identities remain unique.

### Repeated image streams (exact map)

The 36 requests contain only 12 distinct PNG byte streams. The repetitions are
intentional and must be accounted for in review and inference:

| Image SHA-256 prefix | Requests sharing the exact same PNG | Count |
| --- | --- | --- |
| 1c7b8f43f8d6 | vlm-v2-cn-01, vlm-v2-cn-02 | 2 |
| d0182f141220 | vlm-v2-cn-03, vlm-v2-cn-04 | 2 |
| fe5568f49cd6 | vlm-v2-cn-05, vlm-v2-cn-06 | 2 |
| 04e2c084dfdd | vlm-v2-cp-01, vlm-v2-cp-02 | 2 |
| d352d8153c87 | vlm-v2-cp-03, vlm-v2-cp-04 | 2 |
| 5aa7bb4917a0 | vlm-v2-cp-05, vlm-v2-cp-06 | 2 |
| a19f070c94dc | vlm-v2-q-001, q-003, q-013, q-015 | 4 |
| 42a5b4f87ab4 | vlm-v2-q-002, q-004, q-014, q-016 | 4 |
| 4b9aeaf4faef | vlm-v2-q-005, q-007, q-017, q-019 | 4 |
| 96639fd7028f | vlm-v2-q-006, q-008, q-018, q-020 | 4 |
| 87411504b284 | vlm-v2-q-009, q-011, q-021, q-023 | 4 |
| ff6f051a8071 | vlm-v2-q-010, q-012, q-022, q-024 | 4 |

Every base pair still has two different images: within pairs 01-12 the A and B
members map to different streams. No model call is cached or de-duplicated:
the runner sends all 36 requests with unique cache keys and records the repeated
image hashes explicitly. A model that memorizes an image stream therefore
cannot distinguish pair A from pair B by image alone; the public prompt and
posterior text carry that difference, and the paired design relies on it.

The 6 positive controls reuse three images in two-request blocks, and the 6
nuisance controls reuse three images in two-request blocks. Those repeated
streams are deliberate nuisance/control replication, not 36 independent images.

## 3. Gate results

All 26 gates passed:

base_context_count, control_count, paired_public_inputs_identical,
paired_images_differ, paired_optimal_actions_disjoint, non_forced_contexts,
action_coverage, exact_selector_reproduction, independent_recurrence,
cv_table_recovery, cv_control_recovery, oracle_reproduction, text_only_ceiling,
public_information_gain_is_nonvisual, random_predictor_is_valid,
positive_controls_change_action, nuisance_controls_preserve_semantics,
valid_controls, no_public_leakage, request_accounting, cache_accounting,
authorization_boundary, deterministic_rebuild, synthetic_dry_run,
human_readable_contact_sheets, no_model_loaded.

Selected details:

- 24 base contexts, 12 pairs, 12 controls.
- Paired public payload and prompt hashes match in all 12 pairs.
- Paired images differ in all 12 pairs.
- Every slot-A reference is COMMIT; every slot-B reference is its locked probe.
- Every pair has disjoint optimal-action sets.
- Reference actions: 12 COMMIT, 6 PROBE_SIGN, 6 PROBE_BLUE.
- Every context has at least two feasible actions; none is forced.
- Selector reproduces 36/36 exact references.
- Independent recurrence equals selector values on every feasible action.
- CV recovers 24/24 base tables and 12/12 control tables.
- Oracle reproduces 24/24 actions with zero regret.
- Text-only paired accuracy is 0.5, the designed ceiling.
- Public-only information gain is 0.5 (degenerates to COMMIT).
- Random predictor is valid on 24/24 contexts after feasibility resampling.
- Positive controls flip 6/6 actions.
- Nuisance controls preserve 6/6 tables and actions while changing appearance.
- All 12 controls are valid.
- No forbidden public key, prompt rule name, prompt description, filename rule
  name, or image-metadata rule name was found.
- Request accounting is 24 query, 6 positive, 6 nuisance; zero authorized.
- Deterministic rebuild digest:
  6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b

## 4. Baselines

The baselines use the same public selector where applicable. Information access
is documented in baselines.json.

| Baseline | Decision accuracy | Paired accuracy | Mean regret | Exact table | Valid predictions | Actions |
| --- | --- | --- | --- | --- | --- | --- |
| Text-only blind | 0.5 | 0.5 | 1.6228125 | n/a | 24 | 24 COMMIT |
| Random valid predictor | 0.3333333333333333 | 0.3333333333333333 | 1.4285677083333332 | 0.0 | 24 | 8/8/8 |
| CV parser | 1.0 | 1.0 | 0.0 | 1.0 | 24 | 12 COMMIT, 6 SIGN, 6 BLUE |
| Oracle predictor | 1.0 | 1.0 | 0.0 | 1.0 | 24 | 12 COMMIT, 6 SIGN, 6 BLUE |
| Oracle information gain | 1.0 | 1.0 | 0.0 | n/a | 24 | 12 COMMIT, 6 SIGN, 6 BLUE |
| Public-only information gain | 0.5 | 0.5 | 1.6228125 | n/a | 24 | 24 COMMIT |

The random predictor draws a seeded table and resamples until every slot has a
plan. It sees the public map but no image and no reference. The CV parser sees
the image but no reference, prior-to-slot binding, posterior-to-slot binding, or
expected action.

The CV parser is a serious finding, not a footnote: with the published renderer
coordinates and tile colors, it recovers every row exactly. At this scale the
visual task is explicit. A VLM result would confirm whether the model reads the
same visible table; it would not establish that the model induces a hidden rule
from ambiguous evidence.

## 5. Controls

Positive controls: 6/6 exact probes, margins 2.0125, 2.0125, 2.0125, 1.0125,
2.025, 1.025.

Nuisance controls: 6/6 exact COMMIT, margin 1.0, table identical to source,
image changed to the dusk palette.

The nuisance design caught a real rendering bug during development: the first
dusk palette made the sign glyph the same colour as the sign board. The CV
parser could not read it, which correctly failed the semantic-preservation
check. The renderer now uses a fixed dark sign ink on the cream board in every
palette. The regenerated controls pass CV recovery 12/12.

## 6. Leakage checks

The audit recursively checks public payload keys against a forbidden-key set
including context id, pair id, source context id, reference, exact table, slot
binding, latent rule, commit steps, candidate rules, rule id, action, optimal
actions, values, image hash, request id, cache key, image path, and expected
action.

It also checks prompts for hidden rule names and exact rule descriptions,
filenames for hidden rule names, and image metadata for hidden rule names.
All checks returned zero hits.

The word slippery is intentionally public as a movement class and is also a
public rule id. It is excluded from the token check and documented. No hidden
rule name or full description appears.

## 7. Determinism and tests

Two independent in-memory builds produced the same artifact digest. The digest
covers public payloads, prompts, images, and contact sheets. The generated
manifests are checked by checksums.sha256.

The separate synthetic request dry run feeds each of the 36 frozen rows a
synthetic oracle response through canonical JSON, the strict parser, and the
public selector. It parses 36/36, recovers 36/36 exact tables, selects 36/36
exact actions, and reports no failures. It is explicitly synthetic_only and
model_loaded false; it validates the pipeline, not the VLM.

The v2 core test file adds 31 tests covering counts, matched inputs, disjoint
actions, exact values, independent recurrence, selector reproduction, CV
recovery, controls, leakage, request accounting, cache identity, text ceiling,
random validity, parsing strictness, selector dependency, deterministic rebuild,
and contact-sheet isolation. The v2 runner test file adds 7 CPU-only tests
covering frozen order, digest, RGB frame identity, no-repair invalid output,
full synthetic pipeline, checksums, and the strict positive-control stop.

The full repository suite passes: 566 tests, exit code 0.

## 8. Honest limitations

- No VLM was run. There is no v2 model result and no claim about VLM accuracy.
- The CV parser solves the task at the current catalog scale. The benchmark is
  currently an explicit visual-table extraction test, not a hard rule-induction
  test.
- The 24 contexts use 12 unique images because public text carries posterior and
  evidence. This is intentional and documented, but it limits claims about
  image-level diversity.
- The oracle information-gain baseline also solves the task; the design makes
  probing optimal by construction. This is a property of the reference, not
  evidence about a model.
- The exact reference depends on the locked slot binding. The public interface
  is matched, but the actual hidden tables are not. This is the central design
  tradeoff and must be stated in any write-up.
- The 36-request budget is proposed, not authorized. No request has been sent.
