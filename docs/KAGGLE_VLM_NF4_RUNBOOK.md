# Kaggle VLM NF4 capacity runbook

Experiment: `vlm_nf4_capacity_feasibility_v1`

This is a new, separately preregistered NF4 feasibility experiment. It is not a
continuation or modification of the BF16 3B/7B work. It uses free Kaggle Tesla
T4 time only and makes at most 60 real model requests, including failures, with
no retries.

## Frozen inputs

- Protocol: `docs/VLM_NF4_CAPACITY_PROTOCOL.md`
- Freeze: `results/vlm_nf4_capacity_feasibility_v1/frozen/freeze.json`
- Freeze digest: `sha256:1f1d70fff143ddce1bff4192bf0ef404494dcf8ca7ea6dbcd2352748b44c6102`
- Private source dataset: `tiennamlee/ruleshift-vlm-nf4-capacity-source`
- 3B checkpoint dataset: `tiennamlee/ruleshift-qwen25vl3b-frozen`
- 7B checkpoint dataset: `tiennamlee/ruleshift-qwen25-vl-7b-cc594898`
- 3B kernel: `tiennamlee/ruleshift-vlm-nf4-capacity-3b-v1`
- 7B kernel: `tiennamlee/ruleshift-vlm-nf4-capacity-7b-v1`

The frozen source dataset contains the exact protocol, source files, tests,
frozen manifests, and the small historical preservation records needed by the
preflight gate. It does not contain either model checkpoint.

## Executed outcome (2026-11-27)

Both blocks completed and the 60-request budget is fully used. Both models
passed 6/6 controls, but every benchmark arm selected `COMMIT`, so no arm was
eligible. The combined decision is `CLOSE_NF4_DIRECT_ACTION_APPROACH`.

| Block | Kernel version | Real requests | Result |
| --- | ---: | ---: | --- |
| 3B | v4 | 30 | complete; controls 6/6; Q1/Q2 4/12 optimal, all `COMMIT` |
| 7B | v2 | 30 | complete; controls 6/6; Q3/Q4 4/12 optimal, all `COMMIT` |

Setup-only attempts made zero model requests and remain preserved:
3B v1 (staged source mismatch), 3B v2 (two visible T4s rejected), 3B v3
(portable-path/preflight defects), 7B v1 (missing `.gitattributes`/`README.md`
in the expected 7B file set). Those are execution records, not model results.

Results: `docs/VLM_NF4_CAPACITY_RESULTS.md`. Analysis:
`docs/VLM_NF4_CAPACITY_ANALYSIS.md`. Memory:
`docs/VLM_NF4_MEMORY_REPORT.md`. Closure:
`docs/VLM_NF4_NEXT_GATE.md`.

## Why two kernels

Run one model per Kaggle process. Loading 3B and 7B into the same process would
leave residual CUDA allocations and would invalidate the per-model memory
measurements. The 3B kernel must finish and be preserved before the 7B kernel
is interpreted; a 3B control failure does not authorize skipping 7B.

## Push and run: 3B first

```powershell
Set-Location "C:\Users\Lenovo\Documents\ChatGPT\Agentic VLM research"
python -m kaggle kernels push -p kaggle_stage/vlm_nf4_kernel_3b --accelerator NvidiaTeslaT4
python -m kaggle kernels status tiennamlee/ruleshift-vlm-nf4-capacity-3b-v1
```

Only after the 3B kernel is terminal and its output has been downloaded:

```powershell
python -m kaggle kernels push -p kaggle_stage/vlm_nf4_kernel_7b --accelerator NvidiaTeslaT4
python -m kaggle kernels status tiennamlee/ruleshift-vlm-nf4-capacity-7b-v1
```

Do not use `NvidiaL4`, `NvidiaTeslaA100`, or any paid accelerator. Kaggle has
silently mapped large-GPU requests to a T4 in this project before. The wrapper
checks the actual device name and stops before any model call if it is not a
T4 with compute capability >= 7.0, total GPU memory >= 14 GiB, and free GPU
memory >= 12 GiB. Kaggle may expose two T4s; the wrapper sets
`CUDA_VISIBLE_DEVICES=0` before importing torch so only one device is visible,
and records the physical inventory separately.

## What each kernel does

1. Locates and verifies the frozen source `SOURCE_MANIFEST.json`.
2. Locates the exact checkpoint file set and creates a symlinked snapshot.
3. Checks one CUDA device, device name contains `T4`, capability >= 7.0,
   total/free memory gates, and later the post-load free-memory gate.
4. Installs exactly `transformers==4.57.6`, `accelerate==1.10.1`, and
   `bitsandbytes==0.50.2`; it never upgrades or replaces torch.
5. Runs the frozen CPU preflight, including all checkpoint hashes.
6. Runs a 30-request synthetic stub dry run for plumbing only. This makes zero
   real model calls and cannot produce scientific eligibility.
7. Runs the six positive controls, then the 24 benchmark requests, in one
   process with NF4, double quantization, FP16 compute, SDPA, and
   `device_map={"": 0}`. Controls must be 6/6 before the arms.
8. Writes `summary.json`, `request_accounting.json`, `parsed.jsonl`,
   `runtime_audit.json`, `quantization_audit.json`, `arm_results` data in the
   summary, and checksums. No automatic retry is performed.

## Request accounting

| Block | Positive controls | Benchmark | Maximum |
| --- | ---: | ---: | ---: |
| 3B | 6 | 24 | 30 |
| 7B | 6 | 24 | 30 |
| Total | 12 | 48 | 60 |

The 60-request cap counts attempts, including failed or malformed responses.
Controls are scored separately and never enter benchmark accuracy.

## Stop behavior

- A checkpoint load or dependency failure stops that model before any real
  request and is preserved as a technical stop. Do not change quantization,
  precision, offload, device map, model revision, or prompt to recover it.
- A control failure stops that model before its arms. Preserve the six control
  attempts; do not retry them.
- A request error or invalid output is recorded. There is no retry.
- If one model fails controls or load, the other model may still run. Constant
  action behavior is a scientific outcome, not a reason to skip the other
  checkpoint.

## Retrieval

```powershell
python -m kaggle kernels output tiennamlee/ruleshift-vlm-nf4-capacity-3b-v1 -p results/kaggle_nf4_3b
python -m kaggle kernels output tiennamlee/ruleshift-vlm-nf4-capacity-7b-v1 -p results/kaggle_nf4_7b
```

Merge the per-model directories into the analysis root without editing the
raw outputs:

```powershell
$root = "results/vlm_nf4_capacity_feasibility_v1"
Copy-Item -LiteralPath "results/kaggle_nf4_3b/results/vlm_nf4_capacity_feasibility_v1/3b" -Destination "$root/3b" -Recurse -Force
Copy-Item -LiteralPath "results/kaggle_nf4_7b/results/vlm_nf4_capacity_feasibility_v1/7b" -Destination "$root/7b" -Recurse -Force
$env:PYTHONPATH="src"
python scripts/analyze_vlm_nf4_capacity.py --input $root
```

Keep the downloaded kernel directories and their checksums. Do not overwrite
the synthetic `stub_dry_run` output.

## Failure preservation

If a kernel fails, preserve `KAGGLE_SUMMARY.json`, `KAGGLE_FAILURE.json`,
`dependency_install.json`, the runner output directory, and the full console
log. A failed kernel is evidence of an execution stop, not a model result.

