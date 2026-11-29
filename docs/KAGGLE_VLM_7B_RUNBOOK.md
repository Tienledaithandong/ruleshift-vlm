# Kaggle Runbook: Qwen2.5-VL-7B Capacity Feasibility

- Experiment: `vlm_7b_capacity_feasibility_v1`
- Protocol: `docs/VLM_7B_CAPACITY_FEASIBILITY_PROTOCOL.md`
- Model revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- Request cap: 30 (6 controls first)
- Kernel: `tiennamlee/ruleshift-vlm-7b-capacity-feasibility-v1`
- Source dataset: `tiennamlee/ruleshift-vlm-7b-feasibility-source`
- Checkpoint dataset: `tiennamlee/ruleshift-qwen25-vl-7b-cc594898`
- Hardware: `NvidiaL4` requested; T4/P100 are rejected by the kernel before model load.

This run is **not** a continuation of the closed 3B smoke. It uses a fresh
30-request budget and only the frozen 7B checkpoint.

## 1. Local preconditions (already verified before staging)

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
python scripts/preflight_vlm_7b_feasibility.py
python scripts/run_vlm_7b_feasibility.py --mode dry_run --backend stub `
  --out results\vlm_7b_capacity_feasibility_v1\dry_run
```

Expected: 504 CPU tests pass, preflight PASS, dry run 30/30 with synthetic
`overall_capacity_pass=false`. The dry run is never evidence.

## 2. Frozen artifacts

Local freeze: `results/vlm_7b_capacity_feasibility_v1/frozen/`.

- `freeze.sha256`: `sha256:8f4793834bc0c9e5cb61539c70057f7e1084eaab6499efa1876fdc080edc426a`
- checkpoint aggregate: `sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d`
- checkpoint bytes: `16,595,981,281`

Do not edit any file under `src/ruleshift/evaluator/vlm_7b_feasibility.py`,
`src/ruleshift/agents/vlm_7b_backend.py`, the preflight, the runner, or the
protocol after the freeze. Any edit requires a new freeze and a new source
dataset version before inference.

## 3. Private datasets

Both datasets must be private. The model dataset is the byte-exact Hugging Face
snapshot; the public Kaggle Qwen model is not byte-identical and must not be
substituted.

```powershell
python -m kaggle datasets files tiennamlee/ruleshift-qwen25-vl-7b-cc594898 --format json
python -m kaggle datasets files tiennamlee/ruleshift-vlm-7b-feasibility-source --format json
```

The source dataset is the extracted archive containing `SOURCE_MANIFEST.json`,
`scripts/`, `src/`, `configs/`, the protocol, and the frozen request artifacts.

## 4. Kernel push

```powershell
python -m kaggle kernels push `
  -p kaggle_stage\vlm_7b_kernel `
  --accelerator NvidiaL4 `
  -t 10800
```

The kernel performs, in order:

1. locate and copy the frozen source;
2. verify `SOURCE_MANIFEST.json` for every staged file;
3. locate the exact 16-file checkpoint and symlink it under the revision path;
4. check CUDA capability major >= 8 and >= 19 GiB total and free GPU memory;
5. ensure a 4.x `transformers` and `accelerate`;
6. run the full CPU/integrity preflight;
7. run the 30-request synthetic dry run;
8. run the real 30-request test with zero retries.

If step 4 fails, **zero model requests are made**. Do not switch to T4, P100,
quantization, CPU offload, or a different checkpoint to force a run.

## 5. Stop conditions

- Hardware/preflight failure: no model request; report a hardware/setup stop.
- Any of six controls invalid, fallback, or wrong: stop before request 7.
- Request error: stop immediately; do not retry.
- 30 requests attempted: stop regardless of outcome.

A control failure is a scientific result and the kernel still writes artifacts.

## 6. Retrieve artifacts

```powershell
python -m kaggle kernels output `
  tiennamlee/ruleshift-vlm-7b-capacity-feasibility-v1 `
  -p results\kaggle_7b_output
```

Expected authoritative run:
`results/kaggle_7b_output/results/vlm_7b_capacity_feasibility_v1/real/`.

Then, locally:

```powershell
$env:PYTHONPATH="src"
python scripts/analyze_vlm_7b_feasibility.py `
  --run-dir results\kaggle_7b_output\results\vlm_7b_capacity_feasibility_v1\real `
  --out results\vlm_7b_capacity_feasibility_v1\analysis.json
```

## 7. Reporting

Report the actual request count, control outcomes, per-arm eligibility, paired
3B-vs-7B deltas, GPU/runtime metadata, checkpoint/freeze hashes, and the Kaggle
URL. Do not describe a control failure or a constant-action arm as a capacity
pass. Do not merge the branch automatically.

## 8. Actual v1 outcome (2026-11-27)

Both the `NvidiaL4` and `NvidiaTeslaA100` launches were assigned a
`15,636,037,632`-byte GPU, below the 19 GiB floor. Both stopped in `setup` with
zero commands and zero model calls. The 30-request budget is untouched. See
`docs/VLM_7B_CAPACITY_FEASIBILITY_RESULTS.md` and
`docs/VLM_7B_CAPACITY_FEASIBILITY_DECISION.md`. Do not rerun on the same
ineligible hardware or relax the floor.
