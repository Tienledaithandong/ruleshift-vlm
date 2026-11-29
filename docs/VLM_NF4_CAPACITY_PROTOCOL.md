# VLM NF4 capacity feasibility protocol (v1)

Protocol ID: `vlm_nf4_capacity_feasibility_v1`  
Branch: `research/vlm-nf4-capacity`  
Status: frozen before execution  
Protocol date: 2026-11-26  

## 0. Scope and relationship to prior work

This is a **new, separately preregistered experiment**. It is not a modification,
continuation, or repair of the BF16 3B/7B experiments.

- The closed BF16 3B evidence is historical negative development evidence only.
- The 60 historical BF16 3B responses are not rerun, relabelled, or counted as
  NF4 requests.
- The BF16 7B experiment remains hardware-blocked and scientifically untested.
  Its 30-request budget remains untouched and unused.
- No BF16 protocol is edited. No BF16 gate is lowered. Quantization is not
  introduced into the BF16 line.
- No historical response is reused as an NF4 response. The cache namespace and
  request identity include checkpoint identity and the NF4 configuration.
- This experiment is development capacity evidence, not confirmatory evidence,
  and it makes no population claim.

## 1. Question

Can either exact Qwen2.5-VL checkpoint, loaded with the prescribed NF4
configuration on a free Kaggle Tesla T4, produce eligible direct-action
behavior on the frozen 12-context development subset?

Two separate capacity blocks are run, one checkpoint per block:

| Block | Checkpoint | Arms | Requests |
| --- | --- | --- | --- |
| 3B | `Qwen/Qwen2.5-VL-3B-Instruct` | Q1, Q2 | 6 controls + 12 + 12 = 30 |
| 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | Q3, Q4 | 6 controls + 12 + 12 = 30 |

Q1 and Q3 use the historical B2 neutral prompt verbatim. Q2 and Q4 use the
historical B4 posterior prompt verbatim. No prompt is tuned in this experiment.

## 2. Fixed checkpoints

Only the original model repositories and revisions are permitted. No
third-party quantized checkpoint, merge, alternative family, or unverified
revision may be substituted.

| Model | Revision | Files | Bytes | Aggregate SHA-256 |
| --- | --- | ---: | ---: | --- |
| `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` | 11 | 7,520,892,432 | `sha256:02bdb4ccb82eb3aceaed1608e1e7c55a81ab3e6125a20f6cccc690bbf1254c75` |
| `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 16 | 16,595,981,281 | `sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d` |

Every file hash and the aggregate file-list hash are verified before load. A
mismatch stops that block without changing the checkpoint or precision.

## 3. Quantization contract

Both checkpoints use exactly:

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

Additional fixed requirements:

- non-quantized floating weights: FP16;
- one GPU only, `device_map={"": 0}`;
- SDPA attention where compatible;
- `local_files_only=True`;
- deterministic decoding: `do_sample=False`, `max_new_tokens=32`, seed
  `20261126`, batch size one;
- no training, fine-tuning, QLoRA, adapter, reward model, or
  quantization-aware training;
- no CPU offload, no fallback precision, no alternate quant type, no model
  substitution.

### 3.1 Quantization audit

The run records the actual module classes and parameter dtypes after load:

- count and list of `bitsandbytes.nn.Linear4bit` modules;
- number of quantized parameter elements;
- leaf `Linear`, `Embedding`, `LayerNorm`, and convolution inventory with
  class, dtype, device, and precision label;
- counts of all parameter dtypes and non-quantized parameter dtypes.

Required interpretation: **NF4 storage applies to `Linear4bit` weights and
computation uses FP16, while other parameters remain FP16 or their native dtype.
This experiment does not claim that every parameter or every floating-point
operation is 4-bit.**

If no `Linear4bit` module is found, or no FP16 non-quantized parameters are
found, the block stops as a load/configuration failure. It does not fall back.

## 4. Dependency gate

The Kaggle T4 environment must match this lock exactly:

| Component | Required |
| --- | --- |
| Python | 3.13.x |
| torch | `2.11.0+cu130` |
| torch CUDA | `13.0` |
| transformers | `4.57.6` |
| bitsandbytes | `0.50.2` |
| accelerate | `1.10.1` |

If any pin differs, the run stops before model load with
`dependency_unsupported`, zero model calls, and preserved logs. No ad-hoc
dependency upgrade or downgrade is permitted inside an authorized run.

## 5. Hardware and memory gates

Free Kaggle **Tesla T4** only. No paid GPU, no L4/A100 assumption, no CPU
fallback. A GPU named without `T4`, compute capability below 7.0, more than one
CUDA device, or unsupported FP16 stops the block before load.

Per-model gates (binary GiB):

| Gate | 3B | 7B |
| --- | ---: | ---: |
| Total GPU memory | >= 14 GiB | >= 14 GiB |
| Free GPU before load | >= 12 GiB | >= 12 GiB |
| Host RAM | >= 24 GiB | >= 24 GiB |
| Host RAM available | >= 18 GiB | >= 18 GiB |
| Working disk | >= 8 GiB | >= 12 GiB |
| Free GPU after load | >= 2 GiB | >= 2 GiB |

The post-load gate is checked again after the model is resident; failing it
stops the block before any request.

These are **NF4-specific gates**. The old BF16 19 GiB/native-BF16 floor remains
only in the BF16 protocol and is not used here as an NF4 acceptance criterion.

## 6. Positive controls

Controls are six **independent synthetic text inputs per checkpoint**, not
benchmark contexts, not images, and not scored as benchmark accuracy. They are
two each for `COMMIT`, `PROBE_SIGN`, and `PROBE_BLUE`.

- The six controls run first, before any benchmark arm.
- A control is passed only if the parser returns exactly the instructed action,
  with `valid=True` and `fallback=False`.
- The block requires 6/6 before its arms. A failed control gate stops that
  checkpoint and its arm results are reported as incomplete/not scored.
- The other checkpoint may still run.
- A model producing only one action is not a technical failure; it is recorded
  as an observed behavior and scored against the eligibility criteria.

Controls have their own prompt version and explicitly state their synthetic
calibration status. They do not contain the neutral benchmark footer.

## 7. Request budget and stopping rules

- Maximum **60 real model requests total**, including failed requests.
- Maximum **30 per checkpoint** (6 controls + 12 + 12).
- No automatic retry. A failed request consumes its slot and stops the block.
- No request is issued outside the frozen manifest.
- One checkpoint per process; both checkpoints are never resident together.
- A load or hardware failure stops the block before any model call.
- If a checkpoint fails its control gate, its arms are not run.
- If both checkpoints fail, the directed NF4 feasibility approach is closed.

This protocol does not consume any BF16 request budget.

## 8. Frozen evaluation subset

Exactly the 12 historical development contexts in
`vlm_smoke.BASE_IDS`, each once per arm. Reference labels come from the
existing exact finite-horizon cost-aware development reference, with ties
preferring `COMMIT`. Labels are never placed in prompts.

No context, payload, map, symbol, or label is altered. No reserved map 210-239
is used. No new environment or nine-arm experiment is introduced.

## 9. Outcomes and eligibility

Arm results are scored on all 12 planned contexts. A valid response is a
non-fallback parsed action from a completed request.

An arm is **eligible** only if all five hold:

1. at least 11 of 12 responses are valid;
2. at least 8 of 12 are optimal;
3. at least one correct decision in each optimal-action class;
4. the valid actions are not constant;
5. mean valid regret is strictly below `always_commit`.

The gap to `information_gain` is reported, not used to rescue a failing arm.

A model capacity pass requires 6/6 controls and every planned arm in that
checkpoint to be complete and at least one arm to satisfy all five criteria.
This remains a descriptive development result.

## 10. Comparisons and uncertainty

Primary descriptive comparisons:

- `Q3` vs `Q1` (7B posterior vs 7B neutral);
- `Q4` vs `Q2` (7B posterior vs 7B neutral, alternate arm numbering).

Belief-conditioning comparisons:

- `Q2` vs `Q1` (3B posterior vs 3B neutral);
- `Q4` vs `Q3` (7B posterior vs 7B neutral).

Secondary historical comparisons, confounded by quantization, compute
precision, and runtime:

- `Q1` vs historical `B2`;
- `Q2` vs historical `B4`.

These historical comparisons are **not isolated quantization effects**.

Baselines: `always_commit`, `always_probe`, `random_valid`,
`information_gain`, `exact`. Paired reporting uses `context_id` as the unit.
No confirmatory p-value and no population/generalization claim is made.

## 11. Decision rule

After both blocks:

- If at least one checkpoint has 6/6 controls, complete arms, and at least one
  eligible arm, prepare a **separate visual-feasibility proposal**. This
  protocol does not authorize that proposal or any visual run.
- If both checkpoints fail, close the NF4 direct-action feasibility approach.
- If a block has a technical stop, preserve partial outputs and report the
  experiment as incomplete; do **not** score missing requests or invent data.

In every case: no automatic prompt tuning, no automatic merge, no v0.6
symbolic candidate, no training, and no confirmatory evaluation.

## 12. Outputs and preservation

The run directory preserves, at minimum:

- frozen protocol and source hashes;
- prompt manifest and exact prompts; public payloads and reference labels;
- request manifest with model/revision/quantization cache keys;
- raw responses, parsed actions, controls, and request accounting;
- checkpoint manifests and quantization/runtime audit;
- memory measurements and checksums;
- per-arm scores, baseline table, paired descriptive comparisons, and the
  decision packet.

Historical BF16 artifacts named in `preservation_ledger.json` are read-only and
are hashed before and after. This experiment does not modify prior results,
including tracked historical `.tmp_*` directories.

## 13. Hard prohibitions

- No paid GPU.
- No training or fine-tuning of any kind.
- No RGB/image inference.
- No third-party quantized model.
- No model substitution or unverified revision.
- No CPU offload or fallback precision.
- No prompt tuning.
- No reserved maps 210-239.
- No nine-arm expansion.
- No resumption of the 3B smoke run.
- No consumption of the BF16 7B 30-request budget.
- No modification of historical BF16 protocols or results.
- No confirmatory claim, population claim, or p-value.
- No v0.6 symbolic candidate.
- No automatic merge.

