# Qwen2.5-VL-7B Capacity Feasibility: Results

**Status:** `HARDWARE_UNSUPPORTED` — stopped before any 7B model request.

- Experiment: `vlm_7b_capacity_feasibility_v1`
- Branch: `research/vlm-7b-feasibility`
- Protocol: `docs/VLM_7B_CAPACITY_FEASIBILITY_PROTOCOL.md`
- Kernel: https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-7b-capacity-feasibility-v1
- 7B model: `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- Frozen request budget: **30** (6 controls + 12 C1 + 12 C2)
- Requests attempted on hardware: **0**
- Requests completed: **0**
- Positive controls run: **0**
- C1/C2 run: **none**

This is a hardware feasibility stop, not evidence that the 7B model lacks
capacity. The model was never loaded.

## What was completed before hardware

| Check | Result |
| --- | --- |
| CPU regression suite | `504 passed`, exit 0 |
| Full CPU preflight | `PASS` |
| Planned requests | 30 |
| Positive controls | 6, first |
| C1 exact historical B2 bodies | verified |
| C2 exact historical B4 bodies | verified |
| Historical prompt hashes | verified |
| No RGB / no posterior in C1 | verified |
| Checkpoint files | 16 / 16 |
| Checkpoint bytes | 16,595,981,281 |
| Checkpoint aggregate | `sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d` |
| Freeze | `sha256:8f4793834bc0c9e5cb61539c70057f7e1084eaab6499efa1876fdc080edc426a` |
| Stub dry run | 30/30 attempted/completed, controls 6/6, synthetic only |

The stub dry run is a plumbing test. It is not scientific evidence and was
not used for eligibility.

## Hardware stop

Two Kaggle versions were launched. Both were assigned the same
`15,636,037,632`-byte GPU, below the preregistered **19 GiB** total/free floor
and below the CUDA capability requirement for native BF16.

| Kernel version | Requested accelerator | Observed GPU bytes | Model calls | Outcome |
| --- | --- | ---: | ---: | --- |
| 1 | `NvidiaL4` | 15,636,037,632 | 0 | setup stop |
| 2 | `NvidiaTeslaA100` | 15,636,037,632 | 0 | setup stop |

Both failures occurred in `setup`, before preflight, dependency setup, model
loading, or request construction. Each execution manifest records
`response_count: 0` and no commands. No control, C1, or C2 prompt was sent.

No fallback was used: no BF16-to-FP16 change, no quantization, no attention
implementation change, no CPU offload, no multi-GPU split, no alternate
checkpoint, and no public Kaggle model substitute.

## Request accounting

| Arm | Planned | Attempted | Completed | Valid |
| --- | ---: | ---: | ---: | ---: |
| Controls | 6 | 0 | 0 | 0 |
| C1 | 12 | 0 | 0 | 0 |
| C2 | 12 | 0 | 0 | 0 |
| **Total** | **30** | **0** | **0** | **0** |

The **30-request 7B budget remains untouched**. The 36 unrun A1 requests from
the closed 3B smoke also remain unrun.

## Preserved 3B result

The closed 3B line is unchanged: **60 genuine 3B responses**, all `COMMIT`,
zero probes. The authoritative 12-context B2/B4 diagnostic remains 12/12 valid
per arm, all `COMMIT`, accuracy `0.3333333333333333`, mean regret
`2.0928107724292278`. No 3B request was made in this experiment.

## Interpretation

The 7B capacity hypothesis is **untested**, not falsified. The experiment
cannot answer whether the 7B model would choose probes under neutral B2/B4
prompts because no model call occurred. The decision is a no-go for this
hardware/session, not a claim about the model.

## Evidence files

- `results/vlm_7b_capacity_feasibility_v1/hardware_stop.json`
- `results/kaggle_7b_output_v1/KAGGLE_FAILURE.json`
- `results/kaggle_7b_output_v1/KAGGLE_EXECUTION_MANIFEST.json`
- `results/kaggle_7b_output_v2/KAGGLE_FAILURE.json`
- `results/kaggle_7b_output_v2/KAGGLE_EXECUTION_MANIFEST.json`
- `results/vlm_7b_capacity_feasibility_v1/frozen/`

## Next gate

A future 7B capacity test requires **fresh authorization** and a verified
eligible GPU (CUDA capability major >= 8, at least 19 GiB total and free).
The existing freeze can be reused only if the source, protocol, prompts, and
checkpoint hashes remain identical. Do not lower the hardware floor or
quantize the model to force a result. No merge is authorized.
