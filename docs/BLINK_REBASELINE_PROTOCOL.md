# BLINK Re-Baseline Protocol

Status: **FROZEN BEFORE INFERENCE**

Experiment: `blink_qwen7b_nf4_rebaseline_v1`

Branch: `research/external-benchmark-rebaseline`

Packet digest: `66a0d3c9775c61a61fbb17920c4ed4a31b349ea1a32796e08ab5766681eca694`

Protocol date: 2026-11-28 (UTC). This protocol was written after the packet build and CPU preflight, and before any real model request.

## 1. Purpose and scope

This is a bounded, benchmark-first re-baseline on official BLINK validation examples. It asks three descriptive questions:

1. How accurately does the frozen Qwen2.5-VL-7B-Instruct NF4 checkpoint answer the selected BLINK questions when it receives the official images?
2. How often does it produce a valid, exact option label, and how does that compare with a matched text-only diagnostic condition using the same prompts and options but no pixels?
3. Which selected subtasks and examples account for failures, and how uncertain are the estimates when images/image sets are treated as clusters?

This is **not** a full BLINK reproduction, not a 14-task leaderboard result, and not a confirmatory test of a new method. The text-only arm is a diagnostic baseline, not an official BLINK condition.

## 2. Official inputs and pinned provenance

| Item | Frozen value |
| --- | --- |
| Dataset | `BLINK-Benchmark/BLINK` |
| Dataset revision | `a3666eb249237ba3d5eca8db21176cc47967e040` |
| Split | official `validation` |
| Tasks | `Object_Localization`, `Semantic_Correspondence`, `Spatial_Relation` |
| Source shards | `Object_Localization/val-00000-of-00001.parquet`, `Semantic_Correspondence/val-00000-of-00001.parquet`, `Spatial_Relation/val-00000-of-00001.parquet` |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Model revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Quantization | NF4, double quantization, FP16 compute, SDPA, one T4, no offload, no training |

Source shard hashes are in `public_manifest.json` and `selection_audit.json`. Original official image bytes are stored under `images/` and verified against the packet manifests.

## 3. Sampling rule (independent of model outputs)

For every official validation row, compute:

```text
sha256("blink-qwen7b-nf4-rebaseline-v1-2026-11-27" + "|" + official_source_idx)
```

Sort each task by this digest ascending, with the official source index as a tie-breaker, and take the first 20 rows. Do not replace, balance, or re-sample after seeing model outputs. The selected IDs and selection ranks are frozen in `public_manifest.json`.

| Task | Official validation rows | Selected | Choice counts | Selected gold-label counts |
| --- | ---: | ---: | --- | --- |
| Object_Localization | 122 | 20 | all 2-choice | (A) 8, (B) 12 |
| Semantic_Correspondence | 139 | 20 | all 4-choice | (A) 9, (B) 3, (C) 5, (D) 3 |
| Spatial_Relation | 143 | 20 | all 2-choice | (A) 11, (B) 9 |

Total: **60 official samples**, **120 planned requests**. The selection is a fixed hash sample, not a stratified or random draw with a new seed at run time.

### Selected source indices

Object_Localization: `val_Object_Localization_113`, `_73`, `_105`, `_115`, `_54`, `_98`, `_41`, `_38`, `_24`, `_18`, `_82`, `_61`, `_91`, `_88`, `_77`, `_76`, `_92`, `_69`, `_68`, `_90`.

Semantic_Correspondence: `val_Semantic_Correspondence_91`, `_20`, `_69`, `_122`, `_104`, `_93`, `_116`, `_40`, `_29`, `_60`, `_5`, `_50`, `_107`, `_52`, `_34`, `_90`, `_49`, `_100`, `_84`, `_63`.

Spatial_Relation: `val_Spatial_Relation_59`, `_22`, `_128`, `_101`, `_36`, `_120`, `_65`, `_24`, `_3`, `_26`, `_73`, `_114`, `_62`, `_56`, `_58`, `_143`, `_103`, `_63`, `_13`, `_102`.

## 4. Image and image-set duplication audit

For each selected sample, exact SHA-256 hashes are computed over every official image byte string. An image-set hash hashes the ordered image hashes. Samples are linked into an image cluster whenever they share any identical image. A cluster is therefore the unit used for uncertainty intervals, not an individual question when images are shared.

Findings frozen in the packet:

- 60 selected samples, 60 singleton image clusters. No selected samples share an image or an ordered image set.
- The full validation audit did find duplicate images outside the selected sample: one duplicate group in Semantic_Correspondence and two in Spatial_Relation. These groups are recorded in `selection_audit.json` and are not silently merged into the selected analysis.
- Because every selected cluster is a singleton, the cluster bootstrap below is numerically equivalent to a sample bootstrap for this particular sample. The clustering rule is still applied and the audit records why the distinction does not change the interval in this draw.
- Object_Localization and Spatial_Relation selected samples each contain one official image. Semantic_Correspondence selected samples each contain two official images. No custom collage, renderer, crop, annotation, or image augmentation is used.

`Semantic_Correspondence` uses the official image pair in one request. `Object_Localization` and `Spatial_Relation` use their official single image. The model adapter preserves each image as a separate image item; images are not concatenated.

## 5. Conditions and prompts

Each sample is asked under exactly two conditions:

| Condition | Input | Images |
| --- | --- | --- |
| A: visual | Official BLINK question/options plus the fixed answer-format instruction | Official image or image pair/set |
| B: matched text-only | Exactly the same model prompt and options | None |

The official `prompt` field is preserved verbatim as `official_prompt`. The model prompt is:

```text
official_prompt.rstrip("\n") + "\n\n" + ANSWER_INSTRUCTION
```

where `ANSWER_INSTRUCTION` is:

```text
Answer with exactly one option label in parentheses, for example (A). Do not include any other text.
```

No task-specific hint, chain-of-thought, few-shot example, answer cue, or post-inference prompt change is allowed. The same model prompt is used for A and B. The only difference is whether pixels are supplied. Condition B retains visual references in the official wording (for example, "the following two images"); this is intentional matched-text control, and it is a known limitation of text-only prompting.

Prompt construction is a recorded adaptation for offline exact scoring. The official evaluator expects an exact prediction string such as `(A)`. The model is therefore asked for exactly one canonical label. BLINK also ships an optional GPT-3.5 answer matcher; it is not used. No network-based evaluator or paid API is involved.

## 6. Decoding and request order

- Greedy decoding only: `do_sample=False`, decoding seed recorded as 0.
- `max_new_tokens=8` for every request; enough for one label and deliberately bounded.
- One call per request. No retries, no fallback prompt, no caching, no best-of-n.
- Order: Object_Localization rank 1-20, Semantic_Correspondence rank 1-20, Spatial_Relation rank 1-20; within each sample, visual then text-only.
- Request IDs are `blink-{ol|sc|sr}-{rank:02d}-{v|t}` and contain no answer label.
- The reference manifest is privileged and is not read by the model request builder. `public_manifest.json` and `request_manifest.json` contain no per-sample gold answer.

Total planned real requests: **120**. Any unused request is reported, not spent on replacements. A failed request is still an attempted request; it is not retried.

## 7. Primary measurements

For each condition and task report:

- `n`, valid response count, valid response rate, exact correct count, accuracy (denominator = all attempted requests).
- Accuracy among valid responses as a secondary descriptive quantity.
- Random-choice expected accuracy per sample: `1 / number_of_options`; report per task and the mean over the 60 samples. This is not a formal significance threshold.
- Overall visual and text-only accuracy, plus the paired difference at the sample level.
- Paired outcome counts: both correct, visual only, text-only only, both wrong; exact two-sided McNemar binomial p-value as a descriptive companion.

The official-format result is the exact-match, per-task score on the selected validation subset, with a macro average over the three selected tasks. BLINK official `evaluate.py` exact-matches prediction strings and macro-averages across all 14 tasks. Because only three tasks are selected here, the macro is over three tasks and is not comparable to a full leaderboard score.

## 8. Uncertainty and failure analysis

Uncertainty is estimated with a percentile cluster bootstrap: resample whole image clusters with replacement 10,000 times, retaining all samples in each selected cluster, and report 2.5th/97.5th percentiles for visual accuracy, text-only accuracy, and the paired visual-minus-text difference. Report overall and per-task intervals. With 60 singleton clusters in this draw, this is also the sample bootstrap; the method and cluster audit are retained so the assumption is visible.

Visual failures are listed with task, official source index, raw output, parsed label, gold label, choices, and question. Error summaries include invalid-format count, answer-label confusion counts by task, and a short qualitative read of object-localization, semantic-correspondence, and spatial-relation failures. Low accuracy alone is not a technical blocker and must not trigger prompt tuning, sample replacement, or retries.

## 9. Runtime, accounting, and stop rules

Execution is on the existing free Kaggle T4 path with the previously verified runtime pins:

- `transformers==4.57.6`, `accelerate==1.10.1`, `bitsandbytes==0.50.2`, torch `2.11.0+cu130`, CUDA `13.0`, Python `3.13.16`.
- One T4, one GPU, local frozen model snapshot, `local_files_only=True`, no internet at inference beyond the already staged source and model snapshots.
- Record load time, peak allocated and reserved VRAM, per-request latency, input tokens, output tokens, and visual token count from `image_grid_thw`.

Stop conditions: stop after the 120 planned attempts and the resulting scoring. A technical failure before inference is reported as a blocker. A failure during inference is recorded and the run continues to the fixed request cap; it is not repaired by extra calls. No new experiment may be launched to rescue a weak result.

Forbidden in this experiment: training or fine-tuning; paid GPU; model scaling; prompt tuning; sample replacement; custom renderer or game environment; reserved-map evaluation; VS-Bench inference; automatic merge. The previous v2 experiment remains closed with its 30 unused requests untouched.

## 10. Freeze record

Packet files and hashes at freeze:

| File | SHA-256 |
| --- | --- |
| `build_metadata.json` | `898848526aedf29e3bb645c62353c026725b4bb71a9d826f5fcb410f0346f810` |
| `public_manifest.json` | `f7546590d2160c6b1c86097c7c6c8b417daccc5de9bb01ecd2a7004e66eb5ccd` |
| `request_manifest.json` | `b8f3358c8d922c658d9ccbe67aacc5254f40b749b2aecd5e7818085fbc8e9676` |
| `reference_manifest.json` | `acc9913b4bdbff843e7799cabff8181c96fc8339c1be344224c30d9c8607e728` |
| `selection_audit.json` | `57fa0ab63f84bd1df6afd02e921f65e7b7f7872876e951fa659d0b77873b34fd` |
| `preflight.json` | `327d7bb06799c07615f43b9746800fe56847a106bf00964775686a15b507bad5` |
| `checksums.sha256` | `9dc6c1e655ef0519e129ce00f94bd47b8cfc536aa35c30ae6ee00ec083a3f802` |

CPU preflight at freeze: **30/30 checks passed**, status `CPU_READY_FOR_KAGGLE`. The synthetic dry run executed 120 synthetic requests, produced 60 valid visual and 60 valid text-only records, and recovered the intended 1.0 visual-minus-text separation without touching a real model. Synthetic findings are harness evidence only, not model evidence.

Any later change to samples, prompts, decoding, model revision, task set, labels, request order, or scoring convention invalidates this frozen protocol and must be documented as a new experiment rather than silently applied to this run.

## 11. Expected outputs

- `results/blink_qwen7b_nf4_rebaseline_v1/run/run_summary.json`
- `run/requests.jsonl`, `run/responses.jsonl`, `run/evaluations.jsonl`
- `run/scores.json`, `run/pairing.json`, `run/uncertainty.json`
- `run/official_predictions.json`, `run/official_answers.json`, `run/official_subset_scoring.json`
- `docs/BLINK_REBASELINE_RESULTS.md` and `docs/BLINK_FAILURE_ANALYSIS.md`
- A concise decision packet in `docs/RULESHIFT_RESEARCH_CLOSURE.md`

No result is a leaderboard claim. No result is a claim that the model cannot do visual reasoning; this is a small, fixed sample with a single checkpoint and one prompt format.
