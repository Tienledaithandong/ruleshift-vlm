# VLM NF4 Capacity Results

**Experiment:** `vlm_nf4_capacity_feasibility_v1`  
**Branch:** `research/vlm-nf4-capacity`  
**Status:** completed; 60/60 authorized real requests used, zero retries  
**Freeze:** `sha256:1f1d70fff143ddce1bff4192bf0ef404494dcf8ca7ea6dbcd2352748b44c6102`  
**Execution date:** 2026-11-27 (UTC)  
**Hardware:** free Kaggle Tesla T4, one visible GPU per process  

This is a descriptive development study. It uses no confirmatory p-values, no population claims, and no held-out test set. The 60 historical BF16 3B responses remain separate negative development evidence; none were reused.

## 1. What ran

| Model | Checkpoint | Revision | Requests | Controls | Benchmark requests | Load | Run |
|---|---|---|---:|---:|---:|---|---|
| 3B | `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` | 30 | 6 | 24 | NF4 + FP16 compute | complete |
| 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 30 | 6 | 24 | NF4 + FP16 compute | complete |

Both checkpoints were hash-verified before execution:

- 3B: 11 files, `7,520,892,432` bytes, aggregate `sha256:02bdb4ccb82eb3aceaed1608e1e7c55a81ab3e6125a20f6cccc690bbf1254c75`.
- 7B: 16 files, `16,595,981,281` bytes, aggregate `sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d`.

Both used `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, non-quantized floating parameters in FP16, `device_map={"": 0}`, SDPA, deterministic decoding, and `local_files_only=True`. No training, fine-tuning, QLoRA, or quantization-aware training occurred.

## 2. Request accounting

| Block | Attempted | Completed | Failed | Parsed | Automatic retries | Historical BF16 reuse |
|---|---:|---:|---:|---:|---:|---|
| 3B positive controls + Q1/Q2 | 30 | 30 | 0 | 30 | 0 | false |
| 7B positive controls + Q3/Q4 | 30 | 30 | 0 | 30 | 0 | false |
| **Total** | **60** | **60** | **0** | **60** | **0** | **false** |

All 60 responses had status `ok` and no fallback. Of the 60, 12 were positive controls (6 per model) and 48 were benchmark requests (24 per model). The 60-request cap was fully consumed and not exceeded.

### Setup attempts before the measured runs

| Attempt | Stage reached | Real model requests | Disposition |
|---|---|---:|---|
| 3B v1 | source manifest check | 0 | staged-file mismatch; preserved |
| 3B v2 | hardware metadata | 0 | two visible T4s rejected; preserved |
| 3B v3 | CPU preflight | 0 | portable-path defects exposed; preserved |
| 3B v4 | complete | **30** | measured run |
| 7B v1 | CPU preflight | 0 | 7B file-set mismatch; preserved |
| 7B v2 | complete | **30** | measured run |

Setup-only failures are recorded but are not model requests and are not counted against the 60. No setup attempt produced a model output that entered analysis.

## 3. Positive controls

Both models passed all six controls (6/6), two independent synthetic text cases per action:

| Model | Control arm | COMMIT | PROBE_SIGN | PROBE_BLUE | Passed |
|---|---|---:|---:|---:|---:|
| 3B | `PC3` | 2/2 | 2/2 | 2/2 | 6/6 |
| 7B | `PC7` | 2/2 | 2/2 | 2/2 | 6/6 |

All 12 control responses were valid, non-fallback, and matched the requested action exactly. Controls were not included in benchmark accuracy or regret. They establish that both checkpoints can emit each action token under explicit instruction; they do not establish conditional decision competence.

## 4. Benchmark results

| Arm | Model | n | Valid | Optimal | Accuracy (all) | Mean regret | Max regret | COMMIT / SIGN / BLUE | Eligible |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Q1 | 3B | 12 | 12 | 4 | 0.3333 | 2.0928 | 5.025 | 12 / 0 / 0 | no |
| Q2 | 3B | 12 | 12 | 4 | 0.3333 | 2.0928 | 5.025 | 12 / 0 / 0 | no |
| Q3 | 7B | 12 | 12 | 4 | 0.3333 | 2.0928 | 5.025 | 12 / 0 / 0 | no |
| Q4 | 7B | 12 | 12 | 4 | 0.3333 | 2.0928 | 5.025 | 12 / 0 / 0 | no |

Every benchmark response was valid and non-fallback, but every benchmark response selected `COMMIT`. The four optimal COMMIT cases were correct; all eight probe-optimal cases were missed. No arm met the pre-specified eligibility criteria:

- valid ≥11/12: **pass** (12/12);
- optimal ≥8/12: **fail** (4/12);
- at least one correct case in each optimal-action class: **fail** (COMMIT class only);
- non-constant: **fail** (benchmark action set `{COMMIT}`);
- mean valid regret strictly below `always_commit`: **fail** (equal, 2.0928 vs 2.0928).

## 5. Baselines

| Baseline | Accuracy (all) | Mean regret | Max regret |
|---|---:|---:|---:|
| `always_commit` | 0.3333 | 2.0928 | 5.025 |
| `always_probe` | 0.5833 | 0.4648 | 2.000 |
| `random_valid` | 0.5000 | 1.2285 | 5.025 |
| `information_gain` | 0.9167 | 0.0833 | 1.000 |
| `exact` | 1.0000 | 0.0000 | 0.000 |

The NF4 arms are numerically identical to `always_commit`: accuracy 0.3333, mean regret 2.0928, max regret 5.025, and 12/12 `COMMIT`. The gap to `information_gain` is −0.5833 accuracy and +2.0095 mean regret.

## 6. Paired comparisons

| Comparison | Pairs | Accuracy delta (right − left) | Mean-regret delta (right − left) |
|---|---:|---:|---:|
| Q3 vs Q1 | 12 | 0.0000 | 0.0000 |
| Q4 vs Q2 | 12 | 0.0000 | 0.0000 |
| Q2 vs Q1 | 12 | 0.0000 | 0.0000 |
| Q4 vs Q3 | 12 | 0.0000 | 0.0000 |

No action changed in any pair. The belief-conditioning contrasts (Q2 vs Q1, Q4 vs Q3) therefore provide no evidence of belief sensitivity in this interface.

Secondary descriptive comparisons to the historical BF16 3B arms:

| Comparison | Accuracy delta | Mean-regret delta |
|---|---:|---:|
| Q1 (3B NF4) vs B2 (3B BF16) | 0.0000 | 0.0000 |
| Q2 (3B NF4) vs B4 (3B BF16) | 0.0000 | 0.0000 |

These are confounded by quantization, compute precision, and runtime. They are not isolated quantization effects. The observed equality is exact because both runs selected `COMMIT` on all 12 contexts.

## 7. Decision

**`CLOSE_NF4_DIRECT_ACTION_APPROACH`.**

Both checkpoints passed the positive controls and completed both arms, but neither model produced a non-constant benchmark policy or met the capacity criteria. The 7B result is not a hardware failure: the 7B checkpoint loaded and generated on a free T4 under NF4. The failure is behavioral, not a memory or load failure.

Because both models failed, the pre-registered rule closes this NF4 direct-action feasibility approach. No visual-feasibility proposal is triggered by this result.

## 8. Post-run analysis amendment

A secondary historical-comparison lookup initially returned zero matched rows because it derived the historical request number from the descriptive `context_id` suffix rather than the `request_id`. The lookup was corrected **after all 60 model requests had completed**, in `src/ruleshift/evaluator/vlm_nf4_capacity.py`, and only the analysis was rerun.

- Frozen evaluator hash: `sha256:d6013dbb56e0cb2649c68b0d44c018eae2dfbfe1a5c7fb0f1a98967696cde5ab`.
- Post-run evaluator hash: `sha256:70edf7c3137ea188acb53250bca8da1653687a195c37f2445c1c802b5e82f4b4`.
- Model requests before: 60. Model requests after: 60. No request, response, label, action, quantization, runtime, or control record changed.

The executed freeze remains `sha256:1f1d70fff143ddce1bff4192bf0ef404494dcf8ca7ea6dbcd2352748b44c6102`; the amendment is recorded in `analysis/post_run_analysis_amendment.json`. The exact executed evaluator is preserved as `frozen/executed_vlm_nf4_capacity.py` with SHA-256 `d6013dbb56e0cb2649c68b0d44c018eae2dfbfe1a5c7fb0f1a98967696cde5ab`, so the pre-amendment source can be audited even though the working source now contains the analysis-only fix. A post-run check (`frozen/post_run_freeze_check.json`) confirms that the recorded freeze digest still matches `freeze.sha256`, every other frozen source hash matches, and only the evaluator differs from the frozen hash.

## 9. Verification

- Full repository regression suite: `517 passed` with `python -m pytest -q`.
- Frozen NF4 tests: `13 passed`.
- Freeze digest check: recorded digest matches `frozen/freeze.sha256`; all frozen source hashes match except the post-run evaluator analysis fix, whose executed copy is preserved and hash-verified.
- Request counters: 60 attempted, 60 completed, 60 parsed, 0 failed, 0 retries, 12 controls, 48 benchmark.
- Merged output checksums: `MANIFEST.json` (49 files, `3,830,130` bytes).

## 10. Evidence boundary

These are 12-context development results per arm, not a held-out test, not a population estimate, and not a confirmatory test. They establish that, in this exact prompt/parser/quantization/runtime configuration, both checkpoints collapsed to `COMMIT` on the benchmark contexts. They do not establish that NF4 quantization is generally incapable, that a different interface cannot work, or that the checkpoints lack all visual or decision-related competence.

## 11. Artifact map

- `results/vlm_nf4_capacity_feasibility_v1/3b/` and `7b/`: requests, responses, parsed actions, summaries, runtime and quantization audits.
- `results/vlm_nf4_capacity_feasibility_v1/analysis/`: combined analysis, arm results, paired comparisons, decision, memory report, request accounting, total request accounting, input manifest.
- `results/vlm_nf4_capacity_feasibility_v1/RUN_SUMMARY.json`: aggregate completion, decision, and 60-request accounting.
- `results/vlm_nf4_capacity_feasibility_v1/frozen/`: freeze, prompt manifest, reference labels, controls, checkpoint manifests, preservation ledger.
- `results/kaggle_nf4_3b*/` and `results/kaggle_nf4_7b*/`: preserved Kaggle attempt outputs and logs.
- `results/vlm_nf4_capacity_feasibility_v1/MANIFEST.json`: checksums for the merged measured outputs.
