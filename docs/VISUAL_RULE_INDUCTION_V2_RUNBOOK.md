# RuleShift-VLM v2: Execution Runbook

Status: HISTORICAL_PRE_EXECUTION (current result: POSITIVE_CONTROL_GATE_FAILED)
Visual review: 18 assets preserved; see the results report
Real model calls: 6 (all positive controls; 0 base; 0 nuisance)
Request cap: 36 (30 unused, not authorized for a replacement run)

> **Post-execution note (2026-11-27):** This file preserves the pre-execution
> runbook for the record. The authorized run has since executed and stopped at
> the positive-control gate. Do not relaunch it. Current results and accounting:
> `docs/VISUAL_RULE_INDUCTION_V2_RESULTS.md`; stop decision:
> `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md`.

This runbook is for the frozen visual rule induction v2 feasibility smoke. It
does not authorize inference. Do not push or launch the Kaggle kernel until the
human has inspected the 18 contact sheets (or `v2_contact_sheets.zip`) and
explicitly confirmed approval.

## 1. What is frozen

- Experiment: `vlm_visual_rule_induction_v2`
- Model: `Qwen/Qwen2.5-VL-7B-Instruct`
- Revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- Quantization: NF4, double quantization, FP16 compute, SDPA, one T4
- Base contexts: 12 pairs / 24 requests
- Positive controls: 6 requests
- Nuisance controls: 6 requests
- Total: 36 requests, no automatic retries, no repair, no training
- Frozen artifact digest:
  `6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b`

The runner verifies this digest before every run. It also verifies all 36 image,
prompt, and public-payload hashes, request IDs, cache keys, order, and the
no-leakage audit. A mismatch stops before the first model call.

## 2. Human visual gate

Review the 18 contact sheets in
`results/vlm_visual_rule_induction_v2/contact_sheets/` or the archive
`results/vlm_visual_rule_induction_v2/v2_contact_sheets.zip`. Each pair sheet
shows the A and B panels side by side with the public text, exact table, and
exact action. Each control sheet shows the positive and nuisance panels.

Check at minimum:

- the image contains meaningful visual evidence, not an answer table or action
  marker;
- the generic headers `QUERY`, `C1`-`C6` do not name hidden rules;
- the identical-text pair members differ visibly in slot binding;
- the positive controls visibly require a probe and the nuisance controls
  preserve the table while changing appearance;
- the 12 repeated image streams documented in the CPU audit are expected.

Record the approval in `docs/VISUAL_RULE_INDUCTION_V2_NEXT_GATE.md` or in the
handoff message. Without that record, the next step is a hard stop.

## 3. Preflight (CPU, no requests)

From the repository root:

    set PYTHONPATH=src
    python scripts/run_vlm_visual_rule_induction_v2.py --mode preflight

Expected: exit 0, `request_count` 36, all checks passed, zero leakage. This
does not load a model and does not send a request.

Pipeline-only synthetic check (never evidence):

    python scripts/run_vlm_visual_rule_induction_v2.py --mode synthetic --out results/vlm_visual_rule_induction_v2/synthetic_runner_dry_run

Expected: `status` COMPLETE, 36 attempted, all synthetic, `model_loaded` false,
36 exact tables/actions, 36 raw requests/responses/evaluations, 36 images, and
matching `checksums.sha256`. The output directory is intentionally separate from
any real run and must never be merged into results.

## 4. Kaggle artifacts

Source dataset (private): `tiennamlee/ruleshift-vlm-visual-v2-source`

Model dataset (private, unchanged):
`tiennamlee/ruleshift-qwen25-vl-7b-cc594898`

Kernel (private):
`tiennamlee/ruleshift-vlm-visual-rule-induction-v2`

Local staging:

    python scripts/stage_vlm_visual_rule_induction_v2.py
    python -m kaggle datasets create -p kaggle_stage/vlm_visual_v2_upload
    python -m kaggle datasets version -p kaggle_stage/vlm_visual_v2_upload -m "frozen v2 source"
    python -m kaggle kernels push -p kaggle_stage/vlm_visual_v2_kernel

The upload directory contains one archive and the dataset metadata, because the
Kaggle CLI otherwise skips nested directories. The kernel finds the archive,
extracts it, copies the source to writable storage, and re-verifies
`SOURCE_MANIFEST.json` before importing the runner.

The source stage excludes contact sheets, the privileged reference document,
and all synthetic outputs.

The kernel enforces all of the following before a request:

- Python 3.13.x;
- `torch==2.11.0+cu130`, CUDA 13.0;
- `transformers==4.57.6`, `accelerate==1.10.1`, `bitsandbytes==0.50.2`;
- exactly one visible T4, compute capability at least 7.0;
- at least 14 GiB total and 12 GiB free GPU memory before load;
- exact 7B file set and total checkpoint bytes 16,595,981,281;
- frozen source hashes and artifact digest;
- post-load NF4 audit and at least 2 GiB free headroom;
- first response must report `image_seen` and a non-empty vision tensor shape.

If any check fails, the kernel stops without entering the request loop. It does
not fall back to text-only or to another model.

## 5. Execution order and stops

1. Six positive controls (`vlm-v2-cp-01` through `cp-06`).
2. Gate: all six must parse, reproduce the exact table, and select the exact
   action. If not, stop before the base contexts.
3. Twenty-four base requests (`vlm-v2-q-001` through `q-024`). Incorrect
   structured predictions do not abort the base block.
4. Six nuisance controls (`vlm-v2-cn-01` through `cn-06`).

Technical failures, identity mismatches, missing image tensors, provenance
failures, leakage, or request-budget violations stop the run immediately. There
are no retries and no prompt changes.

The runner writes each request, raw response, evaluation, and image immediately
under:

    results/vlm_visual_rule_induction_v2/run/
      raw/requests.jsonl
      raw/responses.jsonl
      evaluations.jsonl
      images/
      preflight.json
      run_summary.json
      checksums.sha256

The kernel also writes `KAGGLE_SUMMARY.json`, `kaggle_hardware.json`,
`dependency_install.json`, and `dependency_install.log` at the working root.

## 6. Download and verification

After the kernel finishes:

    python -m kaggle kernels output tiennamlee/ruleshift-vlm-visual-rule-induction-v2 -p kaggle_stage/vlm_visual_v2_output

Verify:

- 36 request rows, 36 response rows, 36 evaluation rows, 36 images;
- all `checksums.sha256` entries match;
- `run_summary.json` request accounting equals 36 attempted and 0 remaining;
- `automatic_retries` is 0 and `cache_hits` is 0;
- `gates` includes positive 6/6, valid at least 22/24, optimal at least 18/24,
  both-correct at least 8/12, mean regret below 1.6228125, nuisance at least
  5/6, zero leakage;
- every response has token counts and runtime metadata;
- `image_seen` is true on every actual call;
- the kernel URL and exact request count are recorded in the final packet.

Do not edit its outputs by hand. Do not replace invalid predictions with the
reference. Do not treat the synthetic dry run as a real result.

## 7. After inference

Write the four requested documents:

- `docs/VISUAL_RULE_INDUCTION_V2_RESULTS.md`
- `docs/VISUAL_RULE_INDUCTION_V2_FAILURE_ANALYSIS.md`
- `docs/VISUAL_RULE_INDUCTION_V2_VLM_ABLATION.md`
- `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md`

Keep structured prediction quality separate from downstream planning quality.
Report the CV baseline honestly, including that it solves the current catalog
at 24/24, and do not claim that VLMs are necessary. If the run passes, propose a
harder visual generalization benchmark separately; if it fails, diagnose
perception, semantic extraction, structured generation, and planning separately.
Do not merge into the baseline branch.
