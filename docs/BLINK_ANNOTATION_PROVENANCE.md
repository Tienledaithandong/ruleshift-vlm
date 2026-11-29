# BLINK Annotation Provenance

Status: **provisional agent transcription; independent human approval required; no tool run has started.**
Experiment: `blink_representation_controlled_v1`
Dataset: BLINK-Benchmark/BLINK, revision `a3666eb249237ba3d5eca8db21176cc47967e040`
Scope: manually recover **public candidate geometry** for the frozen 24 Semantic Correspondence (SC) pairs and 24 Object Localization (OL) images.

These values are **not ground-truth correspondence annotations** and **not ground-truth object bounding boxes**. They are transcriptions of visible task markers, made without access to the correct-answer field, evaluator outcomes, or tool predictions.

## 1. Integrity rules

1. The annotation interface displays only the public BLINK image and its visible markers.
2. It does not display BLINK answers, option correctness, evaluator outcomes, tool detections, DIFT scores, or LLMDet scores.
3. No sample was selected, dropped, or reassigned after inspecting a tool result.
4. Coordinates are transcribed in original-image pixel space, origin top-left, x right, y down.
5. SC points are the centers of the visible red marker rings. OL boxes are the visible axis-aligned candidate rectangles.
6. An unresolved sample stays unresolved. It is never replaced silently and no missing marker is invented.
7. The frozen sample manifest and the historical experiments are unchanged.

## 2. Artifacts

| Artifact | Role | SHA-256 |
| --- | --- | --- |
| `results/g1_annotations/sc_points.json` | 24 SC pairs, one REF point and four candidate points per pair | `459987ed8ad63f24de455b90deaeda865b588c7032e1d257629af5a0fe84e25d` |
| `results/g1_annotations/ol_candidate_boxes.json` | 24 OL images; auto suggestions retained only as unresolved editable proposals | `6425d5f41fd581fa165251541da24ebdd755814fe8b987b02db952cb1982928f` |
| `results/g1_annotations/annotation_manifest.json` | counts, statuses, hashes, review gate | `72260026b7f10cc421ff43e717a9bb7140cc08920de1d384417d5078b7fb184d` |
| `results/g1_annotations/review.html` | answer-blind click/drag review interface | `43ce33854d161db4e610a39c3acea220da2e38a194ccbd09630ef6c19d6b3d8a` |
| `results/g1_annotations/overlays/sc/*.png` | 48 source/target review overlays | aggregate `4129fd440f223183cf1c5dd2d02a567493a876a123699ddf73694e90c3627f5f` |
| `results/g1_annotations/overlays/ol/*.png` | 24 unresolved-suggestion overlays | aggregate `4129fd440f223183cf1c5dd2d02a567493a876a123699ddf73694e90c3627f5f` |

The overlay aggregate hashes the sorted file names and their individual SHA-256 digests, 72 files total.

Dimension metadata correction: the first SC export transposed width and height for all 24 records. The preflight compared every record with Pillow Image.size and corrected the metadata; the pixel coordinates were already in true image space and did not change. The corrected CPU preflight passes 203/203 structural checks and still reports BLOCKED_PENDING_HUMAN_REVIEW. The JSON now records this correction in dimension_verification.

Each SC record also stores the source and target paths, original dimensions, image SHA-256 values, coordinate convention, status, ambiguity text, and provenance string. Each OL record stores the image path, dimensions, hash, and the same fields.

## 3. Semantic Correspondence transcription

Procedure:

1. Open the public source and target images for one frozen sample.
2. Locate the white `REF` text and the single red ring directly below it on the source image; record the ring center.
3. On the target image, locate the four visible white candidate letters and their associated red rings; record each ring center under the visible letter.
4. Use the numbered review crops only to separate crowded rings.
5. Mark a sample ambiguous when a ring is clipped, occluded, or visually merged with a red object.
6. Do not consult the BLINK answer, the explanation, or any model output.

The automatic red-ring detector was used only to propose centers. Every accepted SC point was visually checked against the overlay. All 96 target points align with either a detected ring component or, for two manual-only points, a visibly partial marker. The 24 source points were reviewed individually, including four that the earlier automatic REF heuristic got wrong.

### 3.1 Frozen SC coordinates

Format: source `REF (x, y)`; target `A (x, y)`; `B`; `C`; `D`.

| Sample | REF | A | B | C | D | Ambiguity |
| --- | --- | --- | --- | --- | --- | --- |
| brc-sc-01 | (391, 500) | (860, 194) | (1431, 643) | (904, 275) | (1104, 254) | - |
| brc-sc-02 | (1080, 785) | (688, 615) | (237, 621) | (662, 566) | (264, 576) | B/D label-to-ring assignment inferred from crowded left pair; verify. |
| brc-sc-03 | (404, 245) | (428, 433) | (499, 504) | (820, 633) | (566, 614) | - |
| brc-sc-04 | (535, 474) | (1005, 206) | (380, 806) | (87, 311) | (713, 268) | - |
| brc-sc-05 | (168, 618) | (1058, 595) | (949, 150) | (878, 815) | (529, 608) | - |
| brc-sc-06 | (228, 496) | (753, 329) | (729, 92) | (505, 802) | (919, 808) | - |
| brc-sc-07 | (580, 505) | (692, 60) | (1257, 502) | (707, 838) | (210, 504) | - |
| brc-sc-08 | (427, 707) | (302, 474) | (581, 938) | (316, 936) | (575, 854) | - |
| brc-sc-09 | (658, 636) | (515, 173) | (925, 139) | (554, 264) | (877, 285) | D ring is partially occluded red-on-red; center estimated visually. |
| brc-sc-10 | (30, 617) | (94, 469) | (300, 390) | (280, 540) | (559, 625) | REF marker is clipped at left image edge; source center near boundary. |
| brc-sc-11 | (1179, 698) | (183, 297) | (309, 872) | (392, 927) | (316, 330) | - |
| brc-sc-12 | (466, 372) | (395, 295) | (850, 323) | (611, 767) | (774, 753) | - |
| brc-sc-13 | (195, 586) | (1133, 577) | (401, 585) | (299, 581) | (1277, 338) | REF ring close to red vehicle body; verify center. |
| brc-sc-14 | (876, 135) | (433, 399) | (661, 401) | (1302, 771) | (1451, 768) | - |
| brc-sc-15 | (711, 193) | (1085, 667) | (132, 615) | (1002, 678) | (264, 343) | - |
| brc-sc-16 | (236, 782) | (911, 389) | (1054, 719) | (1152, 535) | (886, 797) | - |
| brc-sc-17 | (823, 621) | (318, 824) | (225, 306) | (246, 705) | (324, 731) | - |
| brc-sc-18 | (1250, 936) | (292, 116) | (260, 140) | (177, 82) | (357, 120) | - |
| brc-sc-19 | (746, 150) | (491, 199) | (414, 302) | (750, 831) | (767, 796) | - |
| brc-sc-20 | (531, 305) | (785, 520) | (823, 229) | (813, 262) | (774, 288) | - |
| brc-sc-21 | (926, 265) | (468, 492) | (405, 579) | (405, 676) | (405, 560) | D marker is a partial red arc behind fur; center estimated, low confidence. |
| brc-sc-22 | (530, 908) | (291, 489) | (318, 297) | (385, 753) | (838, 954) | - |
| brc-sc-23 | (702, 392) | (766, 149) | (1167, 633) | (403, 692) | (769, 218) | REF over red background; ring detected by visual review. |
| brc-sc-24 | (222, 625) | (654, 695) | (687, 862) | (345, 960) | (313, 824) | - |

### 3.2 Known ambiguities

- `brc-sc-02`: the left pair is crowded; the B and D label-to-ring assignment is inferred from the visible label positions and must be confirmed in review.
- `brc-sc-09`: the D ring is red-on-red and partly occluded; its center is a visual estimate.
- `brc-sc-10`: the source REF ring is clipped at the left image boundary.
- `brc-sc-13`: the source ring lies close to the red vehicle body.
- `brc-sc-21`: D is a partial red arc behind fur, only about 19 px above the B ring; low confidence.
- `brc-sc-23`: the source REF is over a red background.

If human review rejects either of the two manual-only points, the affected sample is marked unresolved and is not silently replaced.

## 4. Object Localization status

All 24 OL samples are **unresolved**. The old HSV/component suggestions are retained in `ol_candidate_boxes.json` with `suggested: true`, but they are explicitly rejected as geometry: several cover large natural regions, image borders, or the wrong object.

The review interface supports dragging two corners for box A and box B, with numeric pixel coordinates and overlays. A human reviewer must replace both boxes for every OL sample. Until then:

- LLMDet may not be scored against candidate boxes;
- the OL tool-only baseline is `NOT_ESTIMABLE`;
- R3 for OL cannot be frozen;
- the 192-row executable manifest cannot be finalized.

## 5. Human review gate

Open `results/g1_annotations/review.html` from the workspace root, for example with a local static server:

    python -m http.server 8765 --bind 127.0.0.1

then open `http://127.0.0.1:8765/results/g1_annotations/review.html`.

Review procedure:

1. For each SC sample, confirm all five points and the visible letter assignment. Check the box only if every point is correct; otherwise record a note or mark unresolved.
2. For each OL sample, drag A and B to the visible candidate rectangles. Check the box only when both rectangles are complete and correctly labeled.
3. Export both JSON files and replace the provisional files only after checking the counts and hashes.
4. Update `annotation_manifest.json` with `sc_reviewed`, `ol_reviewed`, `approved_for_tool_execution`, reviewer identity, timestamp, and new hashes.
5. Re-run the CPU preflight that validates counts, hashes, and the 192-row position plan.

Approval record (currently unsigned):

    reviewer: PENDING
    reviewed_at_utc: PENDING
    sc_reviewed: false
    ol_reviewed: false
    approved_for_tool_execution: false
    notes: PENDING

No GPU work is permitted while this block is unsigned. The interface cannot self-approve a sample; its checkbox is a reviewer assertion, not an automatic check.

## 6. Freeze policy

Provisional annotation hashes are recorded above so that edits are detectable. They are not the final freeze. After human approval:

1. write the approved SC and OL files without changing the frozen sample IDs;
2. record the approved hashes and reviewer decision in the manifest;
3. freeze the overlay set and interface version;
4. run the tool stage with the approved geometry only;
5. generate R2 and R3 from the same tool record and hash both payloads.

If an approved annotation is later corrected for a genuine transcription error, the correction must be documented before any tool output is inspected. A correction made after seeing tool scores is answer-dependent annotation and is prohibited.

## 7. DIFT implementation correction

The earlier audit incorrectly described the DIFT ensemble as sweeping the timestep. The pinned official implementation at commit `9421eb2034396c5b66f1aff37f03e540c264e52f` repeats the same image `ensemble_size` times at a single fixed timestep, draws a fresh noise tensor for each repeated image in `OneStepSDPipeline`, and averages the extracted features.

Frozen DIFT settings, fixed before execution and not tuned on BLINK answers:

| Setting | Value |
| --- | --- |
| Implementation | `Tsingularity/dift` commit `9421eb2034396c5b66f1aff37f03e540c264e52f` |
| Backbone | Stable Diffusion 2.1 diffusers components, public mirror `nlightcho/stable-diffusion-2-1` revision `68d62ebd0e6d2cb9792299c284651a4b7c29f56e` |
| Timestep | 261 |
| Feature layer | `up_ft_index=1` |
| Ensemble size | 8 repeated images |
| Prompt | empty string |
| Preprocessing | 768x768 bicubic resize, tensor in [-1, 1] |
| Noise | fixed per-image and per-ensemble seed before each call; fresh independent Gaussian noise per repeated image |
| Similarity | cosine similarity between the source point descriptor and each of the four target candidate descriptors |
| Point sampling | single feature vector at the mapped pixel coordinate; bilinear feature sampling is explicitly not used unless separately documented |

The public mirror is not cryptographically proven identical to the gated official checkpoint. That provenance limitation must be reported with any DIFT result. The settings are infrastructure defaults, not a performance claim.

## 8. What these annotations cannot support

- They cannot be called official BLINK annotations.
- They cannot be called ground truth.
- They cannot support an exact P2 replication claim.
- They cannot support a tool-only baseline until the OL boxes are reviewed.
- They cannot justify starting the 192-request VLM experiment.
