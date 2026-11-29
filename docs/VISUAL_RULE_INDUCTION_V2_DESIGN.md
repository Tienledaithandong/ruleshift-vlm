# RuleShift-VLM v2: Visual Rule Induction and Counterfactual Planning under Uncertainty

Status: CPU design and implementation complete; **zero inference authorized**.
Branch: research/visual-rule-induction-v2
Experiment: vlm_visual_rule_induction_v2
Output: results/vlm_visual_rule_induction_v2/
Model: Qwen/Qwen2.5-VL-7B-Instruct, revision cc594898137f460bfe9f0759e9844b3ce807cfb5
Platform target: free Kaggle Tesla T4, NF4, no training or fine-tuning
Commit preserved: 28eb78d and all historical evidence

## 1. Hard stop

This document describes a **CPU-only** benchmark. It does not authorize a
Kaggle kernel, model download, model load, GPU job, paid compute, prompt
tuning, symbolic policy optimization, model scaling, or any real request.
The frozen request manifest contains 36 planned requests and marks all of them
PLANNED_NOT_AUTHORIZED. The authorized inference count is **0**.

The v1 experiment remains historical evidence. Its 36 requests were not used;
its decision was REDESIGN_BENCHMARK_REQUIRED. The v2 branch does not modify the
v1 protocol or results.

## 2. Scientific question

Can a vision-language model recover a hidden candidate-rule table from visual
before/after interactions, movement diagrams, and sign glyphs, and can that
prediction be consumed by a public counterfactual selector to choose the
expected-value-optimal action under uncertainty?

The target is **structured visual rule induction**, not direct action guessing.
The model must emit a six-row candidate table. The selector then computes the
decision from that table and the public posterior. The evaluator does not
repair or complete a malformed table.

## 3. Why v1 failed and what changes

V1 gave the model public text and role descriptions that already determined the
outcome table. The model could answer without reading visual evidence; the
direct-action path collapsed to COMMIT (4/12 optimal). V2 removes rule names,
descriptions, role words, commit-step counts, and expected actions from the
public input.

### 3.1 The matched-table constraint

The user requires, within each pair:

- byte-identical non-image model input;
- matched candidate menu, prior, posterior, costs, and budget;
- different semantically relevant visual evidence;
- independently recomputed references;
- disjoint optimal-action sets.

A literal matched six-row rule table cannot also produce disjoint optimal
actions when the public posterior and costs are matched, because the same table
would induce the same expected values. The benchmark therefore uses **opaque
slot binding**:

- The public interface exposes six opaque candidate slots C1 through C6. The
  public menu, prior, posterior, evidence, costs, and budget are identical
  within a pair.
- The visual catalog binds those slots to different rule programs in member A
  and member B.
- The public selector consumes the model-predicted table as a slot-to-semantics
  table. The same public posterior then yields different expected values.
- The exact reference is recomputed independently from the actual bound rules.

This is a matched **interface**, not a matched **actual rule table**. The design
document states this explicitly because it is the key scientific tradeoff. The
VLM must read the visual binding; it cannot infer it from the public text.

## 4. Corpus

12 development pairs, 24 base visual contexts.

Each pair has a slot-A context and a slot-B context. Both members share the
same source map, public posterior, evidence, candidate menu, costs, and budget.
They differ only in the image and the hidden slot binding.

Locked pair specifications:

| Pair | Source context | Probe | Layout |
| --- | --- | --- | --- |
| v2-pair-01 | vlm-dev-layout-a-all-uniform-cheap-0.00-blue:hazard | PROBE_SIGN | layout-a |
| v2-pair-02 | vlm-dev-layout-a-all-uniform-cheap-0.00-sign:The red tile is not the hazard. | PROBE_BLUE | layout-a |
| v2-pair-03 | vlm-dev-layout-b-all-uniform-cheap-0.00-blue:hazard | PROBE_SIGN | layout-b |
| v2-pair-04 | vlm-dev-layout-b-all-uniform-default-0.00-sign:The red tile is not the hazard. | PROBE_BLUE | layout-b |
| v2-pair-05 | vlm-dev-layout-c-all-uniform-cheap-0.00-blue:hazard | PROBE_SIGN | layout-c |
| v2-pair-06 | vlm-dev-layout-c-all-uniform-default-0.00-sign:The red tile is not the hazard. | PROBE_BLUE | layout-c |
| v2-pair-07 | vlm-dev-layout-a-base-remap-50-cheap-0.00-blue:hazard | PROBE_SIGN | layout-a |
| v2-pair-08 | vlm-dev-layout-a-base-remap-50-cheap-0.05-sign:The red tile is not the hazard. | PROBE_BLUE | layout-a |
| v2-pair-09 | vlm-dev-layout-b-base-remap-50-cheap-0.05-blue:goal | PROBE_SIGN | layout-b |
| v2-pair-10 | vlm-dev-layout-b-base-remap-50-cheap-0.05-sign:The red tile is not the hazard. | PROBE_BLUE | layout-b |
| v2-pair-11 | vlm-dev-layout-c-base-remap-50-cheap-0.05-blue:safe | PROBE_SIGN | layout-c |
| v2-pair-12 | vlm-dev-layout-c-base-remap-50-cheap-0.05-sign:The red tile is not the hazard. | PROBE_BLUE | layout-c |

Every slot A is exactly COMMIT-optimal. Every slot B is exactly probe-optimal.
Across the 24 base contexts the reference actions are 12 COMMIT, 6 PROBE_SIGN,
and 6 PROBE_BLUE. Every context has at least two feasible actions, so no context
is forced.

## 5. Visual evidence

The canvas is 1000 by 1400 pixels. It contains:

1. A query grid with the public map, agent position, and a blank signpost.
2. Six candidate rows labelled only C1 through C6.
3. In each row, before/after frames for the red, blue, and green roles. The
   frames show whether the role is a goal (star), hazard (X), or safe (check),
   plus health pips.
4. A 5 by 5 movement mini-grid with an agent and ghosted resulting positions.
5. A sign board with one glyph: triangle, circle, or square.

The image carries no rule names, role words, posterior values, costs, action
labels, JSON, or reference values. The renderer uses a shared visual grammar
across palettes.

The 24 contexts use 12 distinct image byte streams because the image encodes
the map plus slot semantics, while the posterior and evidence differ in public
text. Pair members always have different images; pairs that reuse a layout and
assignment legitimately share an image. Cache identity is not based on image
hash alone: all 36 cache keys are unique because the prompt or image differs.

## 6. Public and privileged split

The model receives exactly:

- a generic prompt describing the channels, movement codes, sign codes, and
  output schema;
- one canonical public JSON payload;
- one image.

The public payload contains: schema version, layout id, public map, agent
position, opaque candidate slots, prior, posterior, evidence, sign side,
inspection error, tool costs, tool budget, spent units, remaining budget,
maximum probes, horizon, feasible actions, step cost, success reward, hazard
penalty, and a generic visual-channel description.

The public payload does **not** contain context id, pair id, member, source
context id, actual rule ids, rule descriptions, candidate ordering semantics,
commit steps, reference action, reference values, image hash, request id, or
cache key. The prompt does not name a hidden rule or contain its description.
The movement code "slippery" is intentionally public and is also a public rule
id; this collision is documented and excluded from token-level hidden-name
checks.

The privileged reference manifest contains actual rule ids, the exact table,
the exact values, and the reference action. It is never a model input.
Contact sheets are marked **HUMAN REVIEW ONLY - NOT MODEL INPUT**.

## 7. Candidate table contract

The model must return JSON with:

- schema_version: visual-rule-table-v1;
- six candidates, each with candidate_id C1 through C6;
- goal_color, red_role, blue_role, green_role;
- movement: identity, swap, rotate, or slippery;
- sign_symbol: A, B, or C.

Validation requires exactly one goal, one hazard, and one safe role per row;
goal_color must name the goal role; red, blue, and green must all be covered;
movement and sign codes must be in their vocabularies; no duplicate or missing
candidate ids; no extra fields. A malformed table is an invalid response, not a
repair opportunity.

## 8. Controls

Six positive controls reuse slot-A public contexts but bind the C4 and C5
semantics differently. Their exact action flips from COMMIT to the pair probe.
They test whether a semantic change in the visual table changes the selected
action.

Six nuisance controls reuse slot-A public contexts and preserve the exact
semantics, but change the palette to a dark theme and make cosmetic layout
changes. Their exact action remains COMMIT. They test whether appearance-only
changes leave the table and decision stable.

All 12 controls are generated with independently recomputed references.

## 9. CPU baselines

The CPU audit evaluates:

1. Text-only blind policy: public payload, no image, always COMMIT.
2. Random outcome predictor: seeded random valid table, resampled until every
   slot has a plan, then the same selector; no image.
3. Simple image-processing CV parser: known renderer coordinates and tile
   colors, no posterior-to-slot binding.
4. Oracle outcome predictor: separate exact table, same selector.
5. Oracle information gain: exact table, pure expected-entropy probe rule.
6. Public-only information gain: no slot-role model, therefore degenerates to
   COMMIT. This documents that the public posterior alone is not enough.

Baseline information access is stated in the audit output. The CV parser is an
image-only baseline and does not read the reference manifest.

## 10. Gates and decision

The CPU gate requires: 24 base contexts, 12 controls, byte-identical paired
public inputs and prompts, different paired images, disjoint optimal actions,
action coverage, no forced contexts, independently recomputed references,
selector reproduction, CV recovery, oracle reproduction, text-only ceiling at
or below 0.5 paired accuracy, valid random predictor, positive controls changing
action, nuisance controls preserving semantics, no public leakage, 36 unique
request/cache identities, zero authorized requests, deterministic rebuild,
a complete synthetic request dry run through the strict parser and selector,
and human-readable contact sheets.

The CPU audit passed all 26 gates. However, the image-only CV parser recovered
all 24 base tables and all 24 actions, and all 12 control tables. At this
catalog scale the visual grammar is explicit enough for a template parser. A
VLM run would therefore be a confirmatory test of explicit visual table
extraction, not a discriminative test of rule induction under uncertainty.

That finding is part of the deliverable, not a hidden caveat. The human gate
must decide whether to authorize the frozen 36-request run as a calibration /
confirmatory run or to request a harder renderer before any inference.

## 11. What was not done

- No model load, no Kaggle kernel, no GPU, no paid compute.
- No real VLM request.
- No prompt tuning on model outputs.
- No benchmark optimization from VLM behavior.
- No change to the v1 protocol.
- No reserved maps 210 through 239.
- No symbolic v0.6 work.
- No additional direct-action tuning.
- No merge.
