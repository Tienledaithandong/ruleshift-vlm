# RuleShift-VLM v2: Execution Results

Status: **POSITIVE_CONTROL_GATE_FAILED. STOPPED AFTER 6/36 REQUESTS. NO BASE OR NUISANCE INFERENCE. NO MERGE.**

Kernel: https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-visual-rule-induction-v2

Experiment: `vlm_visual_rule_induction_v2`

Branch: `research/visual-rule-induction-v2`

## 1. What was executed

Exactly one authorized real-inference launch was made: Kaggle kernel version 2,
on 2026-11-27 UTC. Version 1 failed at preflight without loading the model and
without any model call; version 2 is the first and only run that reached the
model.

| Item | Observed |
| --- | --- |
| Kernel status | `KernelWorkerStatus.COMPLETE` |
| Runner status | `POSITIVE_CONTROL_GATE_FAILED` |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Quantization | NF4, double quantization, FP16 compute |
| Hardware | one Tesla T4, CUDA 13.0, 15,526,068,224 free bytes |
| Python / torch / transformers | 3.13.16 / 2.11.0+cu130 / 4.57.6 |
| Started / finished | 2026-11-27T15:50:24.945516Z / 2026-11-27T15:57:16.760141Z |
| Wall time | 411.815 s |
| Model load | 78.058 s |
| Requests attempted | **6** |
| Requests remaining under the 36 cap | **30** |
| Automatic retries | **0** |
| Cache hits | **0** |
| Valid structured outputs | **0 / 6** |
| Exact positive tables | **0 / 6** |
| Exact positive actions | **0 / 6** |
| Base requests executed | **0 / 24** |
| Nuisance requests executed | **0 / 6** |

The runner returned exit code 0 because the gate was handled as a declared stop
condition, not a crash. The execution order was exactly:

```text
vlm-v2-cp-01, vlm-v2-cp-02, vlm-v2-cp-03,
vlm-v2-cp-04, vlm-v2-cp-05, vlm-v2-cp-06
```

The six positive controls ran first, failed the strict 6/6 requirement, and the
runner stopped before `vlm-v2-q-001`. No base or nuisance request was attempted.

## 2. Infrastructure and integrity checks

All 12 preflight checks passed, including:

- `frozen_artifact_digest`: `6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b`;
- 36 requests, 36 unique request ids, 36 unique cache keys;
- positive-first, base-next, nuisance-last ordering;
- every image and prompt hash;
- no authorized-manifest rows;
- zero evaluator leakage;
- all public rows query-only;
- reference isolation.

No training or fine-tuning was performed. The backend metadata records
`fine_tuning: false` and `quantization_aware_training: false`; the frozen NF4
checkpoint ran on a free Kaggle T4. The Kaggle-only portability shim was active
for the whole run. It loaded the exact frozen PNG bytes for 36 request images and
18 human-review contact sheets; it did not change prompts, references, or model
code. The local preflight and the Kaggle preflight both reproduced the frozen
digest.

Verification after download:

- the six request images emitted by the run are byte-identical to the six frozen
  positive-control images in the source packet;
- all 18 contact sheets are byte-identical to the frozen human-review sheets;
- `run/checksums.sha256` has 11 entries and all 11 verify;
- the source dataset reports 145 files verified;
- the checkpoint reports 16 files and 16,595,981,281 bytes verified.

Kaggle auto-extracted the review dataset's `v2_contact_sheets.zip`, so the
preserved-archive SHA-256 is `null` in the run record. This is not a content
failure: `contact_sheets.sha256.json` was present and every one of the 18 files
verified against its per-file hash. The expected archive hash remains
`4d868d18efce05d76873253edbeae8d01c2bc573d4a3e28be19d2df0baa8fde5`.

The model-input path is also verified: `build_model_request` used
`request.image` with `input_mode="rgb"`; contact sheets never entered the model
request. The request images are the raw 36-request images, not contact sheets.

## 3. Positive-control transcripts

Every one of the six responses was markdown-fenced JSON, beginning with
` ```json ` and ending with ` ``` `, despite the prompt's explicit instruction:
"Return only one JSON object, with no markdown and no commentary."

The strict parser calls `json.loads(raw_text)` without stripping fences or
repairing output. Every control therefore failed at character 0:

```text
JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

### Per-call accounting

| Call | Request | Reference action | Output tokens | Latency | Strict result |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `vlm-v2-cp-01` | `PROBE_SIGN` | 392 | 42.451 s | invalid: markdown fence |
| 2 | `vlm-v2-cp-02` | `PROBE_BLUE` | 386 | 38.024 s | invalid: markdown fence |
| 3 | `vlm-v2-cp-03` | `PROBE_SIGN` | 392 | 39.977 s | invalid: markdown fence |
| 4 | `vlm-v2-cp-04` | `PROBE_BLUE` | 392 | 39.395 s | invalid: markdown fence |
| 5 | `vlm-v2-cp-05` | `PROBE_SIGN` | 392 | 39.342 s | invalid: markdown fence |
| 6 | `vlm-v2-cp-06` | `PROBE_BLUE` | 392 | 39.307 s | invalid: markdown fence |

Input length was 2,666-2,676 tokens. Output length was 386-392 tokens against a
1,024-token limit, so this was not truncation. The model emitted an image tensor
with `image_seen: true` and `vision_tensor_shape` `[7200, 1176]` on every call.
Peak allocated GPU memory was about 8.25 GB. There was no infrastructure error.

All six outputs are preserved verbatim in
`run/raw/responses.jsonl` with their SHA-256 text hashes. `cp-03` and `cp-05`
produced identical text; `cp-04` and `cp-06` also produced identical text.

## 4. Non-scoring diagnostic: content inside the fences

This subsection is **post-hoc diagnosis only**. It is not an official score, it
was not used by the gate, and it did not repair or re-run any request. It is
reported so the failure is not misdescribed as purely cosmetic.

After removing only the outer markdown fences:

- 3 / 6 responses parse as `visual-rule-table-v1` (`cp-01`, `cp-03`, `cp-05`);
- 3 / 6 still fail the frozen schema (`cp-02`: duplicate safe roles; `cp-04` and
  `cp-06`: `goal_color` does not carry the goal role);
- all 3 parseable tables assign the **same row** to C1-C6; there is no
  candidate-specific inference;
- exact table matches: **0 / 6**;
- `cp-01` field accuracy: 12 / 36 = 0.3333;
- `cp-03` and `cp-05` field accuracy: 13 / 36 = 0.3611;
- the selector's action for all three parseable tables is `COMMIT`, not the
  required `PROBE_SIGN` or `PROBE_BLUE`;
- exact or optimal positive actions after fence removal: **0 / 6**.

The parseable tables are degenerate: `cp-01` says red=hazard, blue=safe,
green=goal, identity, A for every candidate; `cp-03` and `cp-05` say red=safe,
blue=hazard, green=goal, identity, A for every candidate. These are generic
tables, not six distinct readings of six candidate rows.

Consequently, a lenient fence-only parser would still fail the positive gate.
The primary failure is strict-format noncompliance; the diagnostic exposes an
additional table-grounding failure. The run cannot separate those causes.

## 5. Baselines and comparison

No VLM base score, VLM regret, VLM table accuracy, or VLM-control score exists.
The CPU baselines remain the pre-existing reference values and were not measured
on these six model outputs:

| Baseline | Paired/exact | Mean regret | Table accuracy |
| --- | ---: | ---: | ---: |
| Text-only blind | 0.5 | 1.6228125 | n/a |
| Random | 0.3333333333333333 | 1.4285677083333332 | 0.0 |
| CPU CV parser | 1.0 | 0.0 | 1.0 |
| Oracle | 1.0 | 0.0 | n/a |
| Oracle information gain | 1.0 | 0.0 | n/a |
| Public-only information gain | 0.5 | 1.6228125 | n/a |

No comparison to the text-only blind baseline is made. The runner records
`delta_regret_vs_text_only_blind: null`. The CV parser solves the base tables
24/24 and controls 12/12, so even a clean VLM pass could not establish VLM
superiority or necessity. The accepted framing remains
**development feasibility / visual perception and structured prediction sanity
benchmark**, not definitive complex visual rule induction.

## 6. Effective-stimulus limitation

An important packet-level limitation is visible in the frozen manifests and is
independent of the runtime:

- the 24 base requests use **6 unique image hashes** and 12 unique prompt
  hashes; each image is reused four times with different public facts;
- the 6 positive controls use **3 unique image hashes** and 6 unique prompt
  hashes: controls 01/02 share an image, 03/04 share an image, and 05/06 share
  an image.

Thus the design has 24 base request rows but only six independent visual
stimuli, and six positive rows but only three independent visual stimuli. This
does not invalidate the strict gate, but it limits any future visual-grounding
estimate. It is recorded as a limitation; the frozen v2 packet was not changed.

## 7. Artifacts

Local download: `kaggle_stage/vlm_visual_v2_output_v2/`

Key files and hashes:

| Path | SHA-256 |
| --- | --- |
| `KAGGLE_SUMMARY.json` | `bb98f9c164da3220c8aedf732b409f2995c8e668c2844da7db18cbe680754cd3` |
| `results/vlm_visual_rule_induction_v2/run/run_summary.json` | `32adf5fa09a804e9dd3b55d4cc39da7ab353750938a6ad72e94104cc5f861790` |
| `results/vlm_visual_rule_induction_v2/run/raw/requests.jsonl` | `71db88559ceef5eeaacc36e2616711c4eefc8e0c67c03a57dd411d41f9775ce9` |
| `results/vlm_visual_rule_induction_v2/run/raw/responses.jsonl` | `18b98fbec6bb972abd259778bc276f0882de41f79767a4b67f6ca0d18eb04179` |
| `results/vlm_visual_rule_induction_v2/run/preflight.json` | `88eab52e345baee053999b27c408e33b10633bcdc1a9d82ef1008745659aeeef` |
| `results/vlm_visual_rule_induction_v2/run/evaluations.jsonl` | `d0cb097aa0b418d7c8a36492a7c92f588c26fc866637338494159502984b6cc6` |
| `results/vlm_visual_rule_induction_v2/run/checksums.sha256` | `a668b43e8314f779a91e37232562a27403c17b315529cea35074451ce710e5c1` |
| `human_review/contact_sheets/` | 18 files, all byte-identical to frozen sheets |

The prior version-1 failure artifacts remain in
`kaggle_stage/vlm_visual_v2_output/`; they are not mixed into this result.

## 8. Conclusion

The positive-control gate did its job: it stopped a run that could not satisfy
the output contract, and it preserved 30 of the 36 authorized requests. The
observed result is **0/6 valid positive controls, 0/6 exact tables, 0/6 exact
actions**, with all six failures beginning at the markdown fence. A post-hoc
fence-only diagnostic still gives 0/6 exact tables and 0/6 positive actions, so
the result is not merely an artifact of one parser choice.

This is a negative development-feasibility signal, not a test of the 12 base
pairs and not evidence about VLM superiority, complex rule induction, or model
scaling. No merge was performed.
