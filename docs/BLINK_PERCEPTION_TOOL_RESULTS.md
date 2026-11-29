# BLINK Perception-Tool Results

Status: **HOLD at the human annotation gate. No GPU tool execution. No tool outputs.**
Experiment: blink_representation_controlled_v1
Authorized stage: G1 specialist tool stage
Authorized GPU budget: 2.0 hours total, free Kaggle GPU only
GPU used: **0.0 hours**
LLMDet executions: **0**
DIFT executions: **0**
Real VLM requests: **0**

> **SC-only amendment (2026-11-28):** G1 is narrowed to the 24 frozen Semantic
> Correspondence samples with a 96-request ceiling. Object Localization is
> deferred. This document remains the historical parent status; the current
> SC gate and execution contract are in
> `docs/BLINK_REPRESENTATION_CONTROLLED_SC_ONLY_AMENDMENT.md`. The human SC
> annotation gate has since passed; no DIFT or VLM call has been made under the
> amendment.

## 1. What was completed

- Official P2 repository, BLINK dataset, and public artifact surfaces were audited.
- The DIFT ensemble description was corrected against the pinned implementation.
- A minimal, answer-blind review interface was created at results/g1_annotations/review.html.
- Provisional SC geometry was transcribed for all 24 frozen pairs: 24 REF points and 96 candidate points.
- All 24 OL candidate-box pairs were reviewed and rejected as automatic suggestions; they remain unresolved.
- Review overlays and an annotation manifest were produced.
- The CPU-only annotation preflight passes 203/203 structural checks and reports BLOCKED_PENDING_HUMAN_REVIEW. It caught and documented a transposed width/height metadata bug in the first SC export; coordinates were unchanged.
- No specialist checkpoint was loaded. No CUDA device was requested.

## 2. Why execution did not start

The human decision requires annotation approval before GPU execution. The current state is:

| Requirement | State |
| --- | --- |
| SC marker geometry | Agent transcription complete; independent human review pending |
| OL candidate rectangles | Unresolved; 24/24 need manual entry |
| Annotation manifest approved | No |
| R2/R3 real tool records | None |
| Tool-only baselines | Not run |
| 192-row executable manifest | Not created |

Running DIFT or LLMDet now would either use unreviewed SC points or score OL against known-bad boxes. Both violate the annotation-integrity condition. The correct status is blocked, not failed.

## 3. DIFT specification that is ready to execute

| Item | Frozen value |
| --- | --- |
| Implementation | Tsingularity/dift commit 9421eb2034396c5b66f1aff37f03e540c264e52f |
| Backbone | SD 2.1 diffusers, public mirror revision 68d62ebd0e6d2cb9792299c284651a4b7c29f56e |
| Timestep | 261 |
| Feature layer | up_ft_index = 1 |
| Ensemble | 8 repeated images at the same timestep, independent noise per image |
| Prompt | empty |
| Preprocessing | 768x768 bicubic, tensor in [-1, 1] |
| Seeds | fixed per image and ensemble; recorded before execution |
| Target scoring | cosine similarity for each of A, B, C, D |
| Point sampling | single descriptor at the mapped pixel; no undocumented pooling |

The public mirror is not cryptographically proven identical to the gated official SD 2.1 checkpoint. This must be recorded with any score.

No DIFT command was executed, so there is no runtime, peak VRAM, feature file, or correspondence overlay to report.

## 4. LLMDet status

The official tiny checkpoint and the modern Hugging Face port both remain candidates. The implementation choice has not been frozen because no smoke test was authorized to start. The official mmcv/mmdet stack is incompatible with the validated Qwen environment; the HF port is an adaptation.

No LLMDet detection, score, box, or runtime exists. Substituting another detector is prohibited.

## 5. Raw outputs and visualizations

There are no raw tool outputs. The files under results/blink_representation_controlled_v1/synthetic/ are design fixtures, not results, and must not be analyzed as model outputs.

Available visualizations are annotation-review artifacts only:

- results/g1_annotations/overlays/sc/*.png: 48 SC source/target overlays.
- results/g1_annotations/overlays/ol/*.png: 24 OL unresolved-suggestion overlays.

## 6. Remaining blockers

1. Independent human review of 24 SC pairs, especially brc-sc-02, brc-sc-09, brc-sc-10, brc-sc-13, and brc-sc-23.
2. Manual entry of both candidate rectangles for all 24 OL images.
3. Approval record and new hashes in results/g1_annotations/annotation_manifest.json.
4. A Kaggle tool kernel with network enabled or a pre-staged source dataset.
5. A 4 SC + 4 OL smoke within the remaining 2.0 GPU hours.

## 7. Recommendation

Do not start the VLM experiment. Review the SC points, annotate the OL boxes, then authorize a bounded 4+4 tool smoke. If the geometry review cannot be completed, close this reproduction route rather than substituting a different benchmark or detector.
