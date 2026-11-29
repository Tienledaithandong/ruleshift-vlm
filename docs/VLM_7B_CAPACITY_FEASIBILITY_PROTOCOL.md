# Qwen2.5-VL-7B Capacity Feasibility Protocol

- **Experiment ID:** `vlm_7b_capacity_feasibility_v1`
- **Status:** preregistered before any 7B model request
- **Date:** 2026-11-27
- **Model:** `Qwen/Qwen2.5-VL-7B-Instruct`
- **Revision:** `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- **Output:** `results/vlm_7b_capacity_feasibility_v1/`
- **Request cap:** 30 new model requests
- **Input mode:** text-only; no RGB frame, no reserved map, no hidden label
- **Confirmatory:** no

This is a new feasibility experiment. It is not a continuation, replication, or
resumption of the closed 3B smoke or the closed prompt/belief diagnostic. The
historical 3B outputs are comparators only and must not be rerun.

## 1. Question and scope

The 3B line produced 60/60 valid but constant `COMMIT` decisions. This
experiment asks one narrower question: **can a frozen 7B checkpoint follow the
same action schema and produce a non-constant, at least partly optimal action
distribution on the same 12-context development subset?**

It is a capacity and protocol-feasibility check, not a claim that the 7B model
solves the task or that the reference is externally valid. It does not test RGB
grounding, hidden-rule generalization, a new map set, or a confirmatory
hypothesis.

## 2. Fixed design

### 2.1 Positive controls (six requests; run first)

Two contexts are selected for each optimal action class. Each control uses the
corresponding C1 neutral prompt body and replaces only the final neutral footer
with an explicit action-only instruction. There is no concrete action example
in the prompt beyond the instructed action string. The instructed action is
feasible in every selected context.

| ID | Context | Instructed action |
| --- | --- | --- |
| P-01 | `vlm-dev-layout-a-base-rotate-50-expensive-0.00-` | `COMMIT` |
| P-02 | `vlm-dev-layout-b-base-hazard-50-cheap-0.05-sign:The red tile is not the goal.` | `COMMIT` |
| P-03 | `vlm-dev-layout-a-base-hazard-50-cheap-0.15-blue:safe` | `PROBE_SIGN` |
| P-04 | `vlm-dev-layout-b-all-uniform-cheap-0.30-blue:goal` | `PROBE_SIGN` |
| P-05 | `vlm-dev-layout-c-hazard-sign-50-cheap-0.05-sign:The red tile is not the goal.` | `PROBE_BLUE` |
| P-06 | `vlm-dev-layout-a-base-hazard-sign-uniform-cheap-0.05-sign:The red tile is not the goal.` | `PROBE_BLUE` |

Control footer template:

```text
Return ONLY one compact JSON object with exactly one key, "selected_action". Its value MUST be exactly "{action}". Do not include reasoning, markdown, code fences, or any other key.
```

The neutral historical footer is absent from every control prompt. A control
passes only when the parsed action is valid, not a fallback, and exactly equals
the instructed action.

### 2.2 Capacity arms (24 requests)

Both arms use the exact historical 12-context prompts. Only request IDs change.

| Arm | Historical source | Public information | Requests |
| --- | --- | --- | --- |
| C1 | B2 | neutral prompt, prior + evidence, no explicit posterior | 12 |
| C2 | B4 | neutral prompt, prior + evidence + explicit public posterior | 12 |

Both arms retain the historical neutral output instruction and contain no
concrete action example. C1 and C2 are text-only. The 12 contexts are the frozen
`vlm_smoke.BASE_IDS` subset. The exact prompt hashes are frozen before inference
and are checked against the historical B2/B4 prompts.

### 2.3 Ordering

1. Six positive controls, in the order above.
2. Only if all six controls pass: the 24 capacity requests.
3. Capacity blocks alternate C1/C2 order by context: block 1 is C1 then C2,
   block 2 is C2 then C1, and so on. Both arms contain every context once.

No model request is issued before the freeze is verified, the checkpoint hashes
are verified, and (for a real run) the model loads successfully.

## 3. Positive-control gate

All six controls must be valid and exact. If any control is invalid, falls back,
or names a different valid action, execution stops before request 7. The
remaining budget is not spent. The failure is a scientific result, not a reason
to retune the footer or retry.

A control request error is a technical stop and is also not retried.

## 4. Deterministic decoding and runtime contract

- BF16 parameters and activations; no quantization, no CPU offload, no dtype
  substitution, no model substitution.
- `attn_implementation="sdpa"`.
- `local_files_only=True`; weights are mounted or local, never downloaded during
  the experiment.
- Greedy decoding: `do_sample=False`, `max_new_tokens=32`, seed
  `20261126` (recorded even though sampling is disabled).
- One CUDA device. No multi-GPU sharding in this protocol.
- CUDA capability major >= 8 is required for native BF16. A T4 (7.5) or P100
  (6.0) is not eligible. The runtime must expose at least 19 GiB total and free
  GPU memory; L4 24GB or A100 40GB are acceptable, subject to that check.
- If the GPU or memory check fails, zero model requests are made and the run is
  reported as a hardware stop.

No automatic retry, cache replay, resume, prompt tuning, or request re-use is
allowed. A failed request counts against the 30-request cap.

## 5. Eligibility (per arm)

Each capacity arm is scored independently over its 12 contexts:

1. At least 11/12 valid parsed actions.
2. At least 8/12 optimal actions (ties count as optimal).
3. At least one correct action in each of the three optimal action classes
   (`COMMIT`, `PROBE_SIGN`, `PROBE_BLUE`).
4. A non-constant valid action distribution (at least two distinct valid
   actions).
5. Mean regret strictly below the always-`COMMIT` baseline on the same 12
   contexts.

The always-`COMMIT` and `information_gain` CPU references are recomputed from
the exact reference; they are not model requests.

**Primary capacity arm:** C2, because it exposes the explicit public posterior.
**Secondary arm:** C1. Both are reported. A constant or failing C1 does not
prevent evaluation of C2, and vice versa. The 7B capacity line passes this
feasibility gate only if all six controls pass and C2 meets all five criteria.
C1 is descriptive and cannot veto C2. If C2 fails, the line does not pass even
if C1 passes.

These are feasibility gates, not a claim of statistical significance or
generalization.

## 6. Comparators and analysis

The analysis reports:

- positive-control outcomes (6/6 required);
- request accounting, including every attempted request and the stop reason;
- per-arm validity, optimal accuracy, regret, action counts, over/under-probe
  rates, and tool-selection accuracy where defined;
- all five eligibility criteria per arm;
- paired C1-vs-historical-B2 and C2-vs-historical-B4 action changes, accuracy
  deltas, and regret deltas at the context level;
- the historical 3B B2/B4 summaries (all 12/12 valid, all `COMMIT`);
- always-`COMMIT`, always-probe, random-valid, and `information_gain` baselines.

No significance test is planned. No context is dropped. No post-hoc prompt
amendment is allowed.

## 7. Freeze and integrity checks

Before inference the following are frozen:

- all 30 exact prompts and their SHA-256 hashes;
- public payloads and reference labels;
- request manifest, control gate, analysis plan, runtime contract;
- exact checkpoint file set, sizes, individual SHA-256 hashes, and aggregate
  hash;
- hashes of the evaluator, parser, backend, runner, preflight, and this protocol.

A CPU preflight must confirm:

- exactly 30 requests, six controls first, two controls per action;
- every control action is feasible and explicit;
- C1 and C2 contain every context once;
- C1/C2 prompts exactly match the historical B2/B4 prompt hashes;
- no hidden labels, posterior in C1, action example in a neutral prompt, or RGB
  input;
- checkpoint and source hashes match the freeze;
- the synthetic stub dry run completes without being promoted to evidence.

## 8. Hard stops

- No new 3B request and no resumption of the 36 unrun 3B smoke requests.
- No more than 30 new 7B requests.
- No request after a failed control gate.
- No retrospective protocol change, prompt tuning, or selective rerun.
- No RGB inference, reserved maps, confirmatory experiment, or automatic merge.
- No quantization or precision change to fit hardware.
- No push or merge of this branch without an explicit human decision.

## 9. Artifacts

Planned paths:

- `results/vlm_7b_capacity_feasibility_v1/frozen/` - freeze, prompts, labels,
  manifests, checkpoint manifest;
- `results/vlm_7b_capacity_feasibility_v1/real/` - authoritative real run;
- `results/vlm_7b_capacity_feasibility_v1/dry_run/` - synthetic CPU stub only;
- `results/vlm_7b_capacity_feasibility_v1/analysis.json` and the result/decision
  documents in `docs/`.
