# RuleShift-VLM v2: Frozen Protocol

Status: FROZEN PLANNED PROTOCOL. Not executed. Zero authorized requests.

## 1. Authorization statement

No inference may occur until a human records a separate GO for this experiment.
This protocol itself is not a GO. It does not authorize model loading, a Kaggle
kernel, GPU allocation, paid compute, prompt changes, or a second attempt.

The model is fixed:

- Qwen/Qwen2.5-VL-7B-Instruct;
- revision cc594898137f460bfe9f0759e9844b3ce807cfb5;
- NF4 4-bit, double quantization;
- float16 compute dtype;
- FP16 non-quantized parameters;
- SDPA attention;
- single GPU, device map empty string to 0;
- local_files_only true;
- deterministic settings;
- no training or fine-tuning.

The target platform is the free Kaggle Tesla T4. If the environment does not
match the frozen environment lock, the run stops before request 1.

## 2. Request budget

The maximum new inference budget is 36 requests:

- 24 base requests: one for each base context;
- 6 positive-control requests;
- 6 nuisance-control requests.

The authorized count for this development stage is 0. No retry, repair, or
re-ask counts as free. Any retry would need a new human authorization and a new
frozen request row.

Requests are issued once each. There is no best-of-n sampling, no multi-turn
repair, no evaluator-table reconstruction, and no selector fallback that uses
the hidden table.

## 3. Input to the model

Each request contains:

1. The frozen generic prompt for visual-rule-table-v1.
2. One canonical public payload, serialized deterministically.
3. One PNG image.

The prompt describes only the visual channels, the movement codes identity,
swap, rotate, slippery, the sign codes A, B, C, the output schema, and the
public payload. It does not contain a hidden rule name, a rule description, a
reference action, a reference value, a commit-step count, or a candidate
ordering.

The public payload is the one in public_manifest.json for that context. No
request uses the privileged reference manifest, the baseline output, the
contact sheets, or the audit report.

## 4. Request sequence

Base requests are ordered by pair and slot:

- vlm-v2-q-001 through vlm-v2-q-024;
- pairs 01 through 12, slot A then slot B within each pair.

Controls are ordered:

- vlm-v2-cp-01 through vlm-v2-cp-06;
- vlm-v2-cn-01 through vlm-v2-cn-06.

The canonical frozen rows are in request_manifest.json. Each row has a unique
cache key and is marked authorized false until a human GO.

## 5. Output contract

The model must emit one JSON object:

- schema_version: visual-rule-table-v1;
- candidates: exactly six rows;
- candidate_id: C1 through C6, one each;
- goal_color: red, blue, or green;
- red_role, blue_role, green_role: goal, hazard, or safe;
- exactly one goal, one hazard, one safe per row;
- goal_color names the goal role;
- movement: identity, swap, rotate, slippery;
- sign_symbol: A, B, C.

Extra fields, missing fields, duplicate candidate ids, unknown roles, unknown
movement, unknown sign codes, a goal color that is not the goal, or a
contradictory role assignment are parse failures.

No repair is allowed. The evaluator does not fill in missing rows from the
posterior, the public map, or the reference. A parse failure is scored as an
invalid prediction with no selected action; it is not silently replaced by
COMMIT.

## 6. Selector

The predicted table is passed to the public counterfactual selector with the
public posterior, costs, budget, and constrained action space. The selector
returns one of COMMIT, PROBE_SIGN, or PROBE_BLUE, plus expected values.

The selector is not tuned on VLM outputs. It is the same code used by the CPU
oracle and random baselines. The exact reference uses a separate recurrence
and the hidden slot binding.

## 7. Scoring

Primary:

- exact action match against the reference;
- paired decision accuracy, averaging the two members of each pair;
- table accuracy: fraction of the 36 candidate fields recovered exactly per
  table (roles, goal color, movement, sign), and exact-table rate;
- mean regret: reference best value minus the value of the selected action,
  clipped at zero; invalid predictions receive the worst feasible value;
- invalid-response rate.

Secondary:

- per-channel accuracy: red/blue/green roles, goal color, movement, sign;
- action distribution;
- parse-failure categories;
- control pass counts.

The text-only ceiling is paired accuracy at or below 0.5. A model that simply
chooses COMMIT cannot pass the base benchmark.

## 8. Controls

Positive controls: exact action must be a probe, and the model must produce the
control's semantics, not the slot-A semantics. A positive control changes the
action from COMMIT to PROBE_SIGN or PROBE_BLUE.

Nuisance controls: exact table and exact action are unchanged from slot A; only
the appearance is different. A model that changes its table or action under a
cosmetic palette change fails the nuisance control.

Controls are evaluated separately and are not pooled into the 24-context base
accuracy.

## 9. Caching and accounting

Cache identity includes model id, revision, quantization policy, prompt hash,
image hash, prediction schema, and renderer layout. The 36 cache keys are
unique in the frozen build. A duplicate key is an accounting failure.

The runner must log, for each request: request id, cache key, image hash,
prompt hash, status, parse status, prediction, selected action, latency, and
GPU memory. It must not log the privileged reference into the model context.

A cache hit that skips a request does not consume a request, but the frozen
manifest still contains the row. A cache hit that returns a prior response must
be reported, not treated as a fresh sample.

## 10. Stop rules

The run stops immediately if:

- the environment lock or model revision differs;
- any request would exceed 36;
- a request fails before receiving a response;
- the model output cannot be parsed and the protocol would require repair;
- a GPU or platform error occurs;
- a human stop is issued.

There is no mid-run prompt tuning. There is no benchmark optimization from
observed VLM behavior. There is no automatic merge.

## 11. Human gate

The CPU packet is ready for human review. The image-only CV baseline solves all
24 base contexts, so the human must decide whether the 36-request VLM run is
still worth running as a confirmatory extraction test or whether the visual
renderer should be made harder first.

No inference is authorized by this document.
