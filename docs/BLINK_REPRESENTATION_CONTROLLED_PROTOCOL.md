# BLINK Representation-Controlled Protocol

Status: **DRAFT, NOT APPROVED FOR INFERENCE**. This document preregisters a CPU-frozen pilot. It does not authorize model calls, GPU tool execution, or a Kaggle launch.

Experiment: `blink_representation_controlled_v1`
Branch: `research/blink-perception-programs`
Packet: `results/blink_representation_controlled_v1/`
Packet checksum file SHA-256: `0ca1628e35e58ac1a87da7b240f5a2fc84bb086c7b203e5fd16efbdbe6aaabee`
Authorized real requests at freeze: **0 of 192**.

## 1. Question and claim boundary

Primary question: for the same underlying specialist-tool output, does a compact P2-style perception program produce more correct answers than the dense raw tool visualization, when both are added to the original image and question?

The comparison is **R3 versus R2**, paired within sample. It is a representation contrast, not a tool-versus-no-tool contrast. R1 versus R0 estimates the value of the original image; R2 versus R1 estimates the value of the dense tool output; R3 versus R1 estimates the value of the compact program. R3 versus a tool-only policy tests whether the VLM adds anything beyond copying a solved tool answer.

This is a 48-sample pilot. It is **not powered for a confirmatory claim** and cannot reproduce the paper. All estimates are descriptive with paired confidence intervals. A null result is informative about this pilot, not about P2 in general.

## 2. Frozen identity

| Item | Frozen value |
| --- | --- |
| Dataset | `BLINK-Benchmark/BLINK` |
| Dataset revision | `a3666eb249237ba3d5eca8db21176cc47967e040` |
| Split | `validation` |
| Tasks | `Object_Localization`, `Semantic_Correspondence` |
| Samples | 48 (24 + 24) |
| Conditions | R0, R1, R2, R3 |
| Requests | 192 (48 x 4) |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Model revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Quantization | NF4 double quant, FP16 compute, SDPA |
| Backend | `TRANSFORMERS_FROZEN_QWEN25_VL_NF4` |
| Max new tokens | 8 |
| Decoding | greedy, one beam, no sampling |
| Sampling seed | `blink-representation-controlled-v1-2026-12-01` |
| Bootstrap seed | `20261201` |
| Bootstrap iterations | 10,000 |
| P2 repo revision | `887eb0b21ec8ba88954ce7624e26559e148f2336` |
| P2 generator SHA-256 | `651fb9ffe0fcfdbb48c77c2b52d8287ffd2c02fa6d1d25fec5d7d89101de3548` |

## 3. Sample frame

Source rows were read from the official parquet files:

- `Object_Localization/val-00000-of-00001.parquet`: 122 rows, SHA-256 `cce5f661cc5c6ddde12d37c2a70e4f7dc4f18e613a5e647d6f5ae35c05799532`.
- `Semantic_Correspondence/val-00000-of-00001.parquet`: 139 rows, SHA-256 `83b9882aca27f740e32d8973c2454e8b78203d3958d189cb5a5fe00a34b88e05`.

Exclusions are deterministic. All 40 prior OL/SC sample IDs from `blink_qwen7b_nf4_rebaseline_v1` were removed. The prior manifest contains 60 source IDs and 80 unique image hashes across its 120 requests; the other 20 IDs are from a task outside this pilot. Every prior image hash belongs to a prior OL/SC row, so exact-image-hash exclusion removes no additional candidate beyond the 40 IDs. The remaining candidate frame is 221 rows / 220 exact-image clusters: one SC duplicate cluster with two rows, all other clusters singleton. The duplicate cluster (`val_Semantic_Correspondence_42`, `val_Semantic_Correspondence_131`) is not selected.

Selection is stratified by task and native answer label, then chooses one row per image cluster. It is independent of model outputs. The selected frame has 48 singleton clusters and exact native-position balance:

| Task | Selected | Balance |
| --- | ---: | --- |
| Object Localization | 24 | 12 `(A)` / 12 `(B)` |
| Semantic Correspondence | 24 | 6 `(A)` / 6 `(B)` / 6 `(C)` / 6 `(D)` |
| Total | 48 | 18 A / 18 B / 6 C / 6 D |

Candidate-frame label counts before selection are 81 A / 90 B / 20 C / 30 D. The selected balance intentionally differs from the source prevalence; this is a design choice to prevent a constant-label policy from being favored. The option text and visual markers are unchanged.

### 3.1 Exact selected samples

| Sample | Source row | Native answer | Image cluster | Images |
| --- | --- | --- | --- | ---: |
| brc-ol-01 | val_Object_Localization_1 | (B) | imgcluster-3727cf5776a1 | 1 |
| brc-ol-02 | val_Object_Localization_9 | (A) | imgcluster-f4eeff5a6fab | 1 |
| brc-ol-03 | val_Object_Localization_11 | (B) | imgcluster-a604790c122e | 1 |
| brc-ol-04 | val_Object_Localization_16 | (A) | imgcluster-a5803d96c2d4 | 1 |
| brc-ol-05 | val_Object_Localization_28 | (A) | imgcluster-5edccd58be56 | 1 |
| brc-ol-06 | val_Object_Localization_29 | (A) | imgcluster-ac3a16eeeecc | 1 |
| brc-ol-07 | val_Object_Localization_35 | (B) | imgcluster-2f2fc38cd889 | 1 |
| brc-ol-08 | val_Object_Localization_50 | (A) | imgcluster-f3ae79368412 | 1 |
| brc-ol-09 | val_Object_Localization_51 | (B) | imgcluster-60d9735ace3a | 1 |
| brc-ol-10 | val_Object_Localization_56 | (A) | imgcluster-2a5de659407b | 1 |
| brc-ol-11 | val_Object_Localization_59 | (A) | imgcluster-814182d73b15 | 1 |
| brc-ol-12 | val_Object_Localization_62 | (B) | imgcluster-a16fddf46b3b | 1 |
| brc-ol-13 | val_Object_Localization_70 | (A) | imgcluster-d5fcdb16cb39 | 1 |
| brc-ol-14 | val_Object_Localization_71 | (B) | imgcluster-8aef9cc66d6c | 1 |
| brc-ol-15 | val_Object_Localization_81 | (B) | imgcluster-49df8c6f77bd | 1 |
| brc-ol-16 | val_Object_Localization_84 | (B) | imgcluster-bfffc05d17e4 | 1 |
| brc-ol-17 | val_Object_Localization_89 | (B) | imgcluster-56809f1c36b5 | 1 |
| brc-ol-18 | val_Object_Localization_93 | (B) | imgcluster-e5506b4f1a94 | 1 |
| brc-ol-19 | val_Object_Localization_96 | (B) | imgcluster-b5f0cf7654b0 | 1 |
| brc-ol-20 | val_Object_Localization_99 | (A) | imgcluster-99b21c33ab8a | 1 |
| brc-ol-21 | val_Object_Localization_107 | (B) | imgcluster-7852d59778f7 | 1 |
| brc-ol-22 | val_Object_Localization_109 | (A) | imgcluster-3f2db97ea7bc | 1 |
| brc-ol-23 | val_Object_Localization_117 | (A) | imgcluster-ea423082dd4d | 1 |
| brc-ol-24 | val_Object_Localization_119 | (A) | imgcluster-630d0539c9d3 | 1 |
| brc-sc-01 | val_Semantic_Correspondence_8 | (C) | imgcluster-c3730c919f16 | 2 |
| brc-sc-02 | val_Semantic_Correspondence_13 | (B) | imgcluster-ce1e1f260f98 | 2 |
| brc-sc-03 | val_Semantic_Correspondence_17 | (C) | imgcluster-706192269fa4 | 2 |
| brc-sc-04 | val_Semantic_Correspondence_18 | (D) | imgcluster-2e3fd81b532f | 2 |
| brc-sc-05 | val_Semantic_Correspondence_21 | (C) | imgcluster-86a68b0b187d | 2 |
| brc-sc-06 | val_Semantic_Correspondence_32 | (A) | imgcluster-e35c3ae942c2 | 2 |
| brc-sc-07 | val_Semantic_Correspondence_36 | (D) | imgcluster-4a5cdf81ae06 | 2 |
| brc-sc-08 | val_Semantic_Correspondence_38 | (C) | imgcluster-47ccf6269f31 | 2 |
| brc-sc-09 | val_Semantic_Correspondence_61 | (D) | imgcluster-33eb1686b40c | 2 |
| brc-sc-10 | val_Semantic_Correspondence_67 | (D) | imgcluster-621fc57a8608 | 2 |
| brc-sc-11 | val_Semantic_Correspondence_75 | (C) | imgcluster-294e4b9397a7 | 2 |
| brc-sc-12 | val_Semantic_Correspondence_87 | (A) | imgcluster-486b2ec70c54 | 2 |
| brc-sc-13 | val_Semantic_Correspondence_99 | (B) | imgcluster-2cfc03ffebbc | 2 |
| brc-sc-14 | val_Semantic_Correspondence_111 | (A) | imgcluster-3bb6256dcfff | 2 |
| brc-sc-15 | val_Semantic_Correspondence_114 | (B) | imgcluster-7f86b61df60c | 2 |
| brc-sc-16 | val_Semantic_Correspondence_115 | (A) | imgcluster-2dd2446445f8 | 2 |
| brc-sc-17 | val_Semantic_Correspondence_117 | (C) | imgcluster-314fe99300ba | 2 |
| brc-sc-18 | val_Semantic_Correspondence_118 | (B) | imgcluster-2e9d171887dc | 2 |
| brc-sc-19 | val_Semantic_Correspondence_120 | (A) | imgcluster-c00bbc20fc8d | 2 |
| brc-sc-20 | val_Semantic_Correspondence_128 | (A) | imgcluster-f029b2482fd6 | 2 |
| brc-sc-21 | val_Semantic_Correspondence_130 | (D) | imgcluster-f90a704d8662 | 2 |
| brc-sc-22 | val_Semantic_Correspondence_132 | (D) | imgcluster-f0f2b206ab9e | 2 |
| brc-sc-23 | val_Semantic_Correspondence_136 | (B) | imgcluster-0cac4a1a619e | 2 |
| brc-sc-24 | val_Semantic_Correspondence_139 | (B) | imgcluster-d57d959b88d7 | 2 |

`brc-ol-*` are protocol IDs, not source indices. `source_idx` is the official BLINK row ID. Answers are held only in `reference_manifest.json`; they are not present in the public manifest, request plan, or executable prompts.

## 4. Conditions

Each sample receives all four conditions. No condition is dropped after seeing outcomes.

| Arm | Input | Purpose |
| --- | --- | --- |
| R0 | Prompt only, no image, no tool output | Text/prior baseline |
| R1 | Original image(s) + prompt | Standard visual baseline |
| R2 | Original image(s) + prompt + dense raw tool visualization | Raw-tool arm |
| R3 | Original image(s) + prompt + compact perception program | P2 arm |

R0 uses the official task prompt even though it mentions an image. This is deliberate: the model sees no image and must answer from the text and its priors. The prompt is identical across arms except for the arm-specific evidence block.

For Object Localization, R2 adds one rendered detection overlay; R3 adds the object-detection program. For Semantic Correspondence, R2 adds one similarity-map image; R3 adds the semantic program. Original image counts are 1 for OL and 2 for SC; R2 adds one image, so its total is 2 and 3 respectively.

## 5. R2/R3 payload contract

The only legitimate R2/R3 pair is generated from **one immutable tool record per sample**. The final manifest must contain:

```text
tool_record_sha256        # hash of the canonical numeric record
raw_visual_sha256         # hash of the R2 raster rendering
perception_program_sha256 # hash of the R3 text
payload_sha256            # hash of the full request payload
prompt_sha256
image_sha256s[]
```

R2 and R3 must share `tool_record_sha256`. R3 may contain only fields derived deterministically from that record by the pinned official emitter. It may not use gold answers, option labels, evaluator ground truth, hidden boxes, oracle correspondence labels, or answer-dependent tool selection. If a candidate-box coordinate is transcribed from a public image marker, it must also appear in R2 or be justified as a public visual-marker transcription in the manifest; it cannot be a hidden annotation.

The current `request_plan.json` is a **position-only plan**, not an executable R2/R3 manifest. Its R2/R3 rows say `PENDING_AUTHORISED_TOOL_STAGE`. This is intentional. The final `requests.jsonl` must be generated only after authorized tool outputs exist and must be hash-frozen before the first VLM call.

### 5.1 Object-tool record

Minimum canonical fields: `sample_id`, `task=Object_Localization`, `query`, `image_sha256`, `detector` (`repo`, `commit`, `checkpoint`, `checkpoint_sha256`, `threshold`), `detections[]` with `label`, `score`, normalized `bbox` `[x0,y0,x1,y1]` in `[0,1000]^2`, and `runtime_s`. The R3 object program uses only `label`, `score`, `bbox`; the R2 overlay draws the same boxes. Candidate corners, if available, are a separate array and must be shared.

### 5.2 Semantic-tool record

Minimum canonical fields: `sample_id`, `task=Semantic_Correspondence`, `source_image_sha256`, `target_image_sha256`, `source_point` `[x,y]`, `candidates[]` with `id` A-D and `point` `[x,y]`, `scores[]`, `similarity_model` (`repo`, `commit`, `checkpoint`, `checkpoint_sha256`, prompt, timestep, feature layer, ensemble size, resize), and `runtime_s`. The R3 semantic program uses `id`, `point`, `score`; the R2 overlay uses the same scores and points. Coordinates are normalized `[0,1000]^2` at emission.

If these fields cannot be produced from an authorized source, the correct state is **pending**, not a fabricated record.

## 6. Prompt policy

All arms use the same system instruction: answer the multiple-choice question from the supplied information, do not rely on memorized answer patterns. The official BLINK `prompt` is copied verbatim; it already contains the task framing and option list. The pilot does not append the dataset `question` a second time, avoiding duplicate options.

The arm-specific block is neutral. R2 says the final image is raw auxiliary tool output. R3 says the following compact perception program is auxiliary tool output. The fixed answer instruction is last: output exactly one option label in parentheses, no other text. No one-shot example is used, because the official examples end in `(B)` and `(C)` and would confound native-position balance. This is an intentional adaptation.

The exact rendered prompts are in the frozen payloads. Any prompt edit invalidates the packet and requires a new freeze.

## 7. Generation and runtime

Greedy decoding, `do_sample=False`, `num_beams=1`, `max_new_tokens=8`, no temperature or top-p. Images are passed in the order listed in the payload. Model revision and runtime pins are checked before loading. One GPU, no offload, no training, `local_files_only=True`.

Request order is the frozen sample order, nested R0/R1/R2/R3. The order is recorded in `request_plan.json`. A deterministic order is used to keep the run auditable; because each request is independent, order is not a treatment variable.

The target runtime is the existing Kaggle T4-class 16 GB environment. Peak reserved memory must remain below 14.5 GB; any load failure, OOM, or revision mismatch is a technical stop.

## 8. Scoring

The official parser extracts the last valid parenthesized label, then compares exact strings with the native answer. The pilot follows this rule. `strict_format` is recorded when the whole response is exactly `(X)`; a correct label with prose is still correct under the official rule. `invalid` means no valid label was found. Invalid responses are scored incorrect and are not replaced.

The pilot also reports lenient/strict counts, prediction-label distribution, and paired transitions. A lenient last-label sensitivity analysis is descriptive only; it cannot change the primary result.

## 9. Non-VLM baselines

These require no model call and are reported for context:

| Baseline | OL | SC | Overall on 48 |
| --- | ---: | ---: | ---: |
| Uniform random expectation | 50.0% | 25.0% | 37.5% |
| Always A | 50.0% | 25.0% | 37.5% |
| Always B | 50.0% | 25.0% | 37.5% |
| Always C | 0.0% | 25.0% | 12.5% |
| Always D | 0.0% | 25.0% | 12.5% |
| Non-selected task-prior policy (OL B, SC A) | 50.0% | 25.0% | 37.5% |

The non-selected prior is computed from the 173 candidate rows left after removing the 48 selected samples: OL has 45 B / 33 A, SC has 30 A / 27 B / 24 D / 14 C. The policy chooses the modal label per task (B for OL, A for SC). This baseline uses public dataset labels only and never uses selected-sample answers.

The machine-readable report is `results/blink_representation_controlled_v1_baselines.json` (SHA-256 `aec91715ce1611d5d36ac6c4ef6f4a5e4f988cebc1fbb0528a655833400c183e`). It contains no model output.

Tool-only policy:

- **Semantic Correspondence**: choose the candidate with the maximum DIFT similarity. Ties break A, B, C, D. This is a direct readout of the tool and must be reported next to R3. If R3 matches tool-only, the VLM is largely copying.
- **Object Localization**: not estimable from the frozen packet. It needs candidate-box corners to compute detection-to-candidate overlap. The official annotations are absent. The protocol forbids inventing boxes or scoring a detection against a guessed option. If approved marker extraction or official annotations become available, preregister the overlap rule before use.

## 10. Statistical analysis

Primary: paired R3 minus R2 accuracy, exact two-sided McNemar test on discordant pairs, and a 10,000-resample paired bootstrap 95% confidence interval resampling image clusters. All selected clusters are singleton, so this is equivalent to sample resampling here; the cluster-aware code is retained for future non-singleton frames.

Secondary, exploratory: R1 - R0, R2 - R1, R3 - R1, R3 - tool-only where estimable, and the same contrasts within each task. Report paired effect sizes, transition counts (`both_correct`, `left_only`, `right_only`, `neither_correct`), and confidence intervals. Do not claim significance from a secondary contrast without labeling it exploratory.

Precision: with 48 paired samples, a 95% interval for a difference is typically about +/-14 to 20 percentage points, depending on discordance; with 24 per task it is wider, roughly +/-20 to 30 points. The pilot can detect only large effects. It cannot establish small or moderate effects, and a non-significant result is not evidence of no effect. A confirmatory study needs a sample-size calculation using observed discordance, not this pilot's point estimate alone.

## 11. Metrics

Report overall and per task: accuracy; correct count; invalid count; strict-format count; prediction-label distribution; native-answer distribution; paired transitions; McNemar p; bootstrap CI; input/output tokens; prompt characters; image count; model runtime; peak allocated/reserved GPU memory; tool runtime; tool peak memory; total wall time. Tool cost is part of the result and is not omitted.

## 12. Technical stopping rules

Stop before or during the run, with no partial claim, if any of the following occurs:

1. Packet checksum, image hash, prompt hash, or tool-record hash mismatch.
2. Request manifest is not exactly 192 unique sample x condition rows, or R2/R3 do not share a tool-record hash.
3. R3 contains a field not derivable from the tool record, or any gold/evaluator field appears in a payload.
4. Required tool artifact or provenance metadata is missing; do not substitute synthetic data.
5. More than 5 cumulative technical errors (OOM, CUDA error, image decode failure, backend crash) or any unrecoverable model-load failure.
6. Peak reserved GPU memory exceeds 14.5 GB, or the runtime cannot complete within the free-tier session.
7. More than 10% of responses in any arm have no valid label after the run, **and** inspection shows a parser/runtime defect. Genuine model refusal is not a parser defect; it is scored incorrect and reported.
8. Any prompt drift, answer leak, or post-hoc condition change.
9. The 192-request cap would be exceeded.

Technical reruns are allowed only for requests with no recorded response, at most 5 total, logged with reason. No selective rerun, no replacement of incorrect answers, no answer-dependent stopping. Low accuracy is not a technical stop.

## 13. Preregistration checklist

- [x] Dataset revision and file hashes.
- [x] Exact 48 sample IDs, source IDs, clusters, labels, and image hashes.
- [x] Native-position balance.
- [x] Four-arm request count and position plan.
- [x] Official emitter byte compatibility.
- [x] Official parser alignment and strict-format reporting.
- [x] CPU checksum/preflight test.
- [ ] Final official or approved tool artifacts for all 48 samples.
- [ ] Tool checkpoint revisions and SHA-256 values.
- [ ] Frozen executable R2/R3 payloads and 192-row `requests.jsonl`.
- [ ] Tool-stage resource measurement.
- [ ] Human GO for tool execution and VLM calls.

## 14. Known deviations from official P2

Two tasks only; 48 samples; Qwen2.5-VL-7B NF4 instead of Qwen3-VL-4B/InternVL3.5; no one-shot ICL; no official candidate-corner or source-point blocks; raw tool provenance pending; tool-only OL not estimable. The compact emitters themselves match the pinned official generator for the fields they emit. Every claim must carry the `partial/adapted` label.

## 15. Authorization

Current authorization: **zero real model requests, zero GPU inference, zero specialist-tool execution, zero Kaggle GPU launch**. This protocol becomes executable only after the next-gate review and a separate written human GO.
