# Atomic visual grounding v1 — protocol

**Experiment:** `vlm_atomic_visual_grounding_v1`  
**Branch:** `research/vlm-atomic-visual-grounding`  
**Status:** frozen before inference; CPU preflight passed.  
**Relationship to v2:** this is a separate, bounded diagnostic. It does not resume, repair, re-score, or spend the 30 unused requests of `vlm_visual_rule_induction_v2`. The official v2 outcome remains `POSITIVE_CONTROL_GATE_FAILED`.

## 1. Question

Can the frozen Qwen2.5-VL-7B-Instruct NF4 pipeline answer one directly visible, single-token visual question, with identical text across a semantic pair and with a matched masked control?

This is a format and grounding diagnostic, not a test of rule induction, planning, or compositional binding.

## 2. Fixed design

- Twelve visual requests in six semantic pairs; two pairs in each of three task families.
- Six matched masked controls, one per pair. Total new real model requests: **18**.
- Within a pair: identical prompt and public payload; different correct enum; different task-relevant visual evidence.
- Twelve distinct visual PNGs. All 18 request images are byte-distinct and use neutral filenames (`visual-01.png` ... `masked-06.png`).
- Canvas is exactly **840 × 560** RGB pixels. Both dimensions are multiples of 28, so the frozen processor does not need to resize them. Local processor audit observed `image_grid_thw=[[1,40,60]]` and 687–707 input tokens; the Kaggle run records the actual values.
- No answer is placed in a filename, request ID, context ID, public payload, or contact-sheet label. The reference map is a separate privileged file.

### Task A — object-role recognition (2 pairs, 4 visual requests)

Three coloured tiles, each with a white badge. A gold star means goal, a red X means hazard, and a green check means safe. The prompt asks which colour is the goal or hazard. Allowed outputs: `RED`, `BLUE`, `GREEN`.

- Pair A1 asks for the goal; the correct colour differs between the two images.
- Pair A2 asks for the hazard; the correct colour differs between the two images.
- The role-to-colour assignment changes between members. The order of tiles is fixed and is not an answer cue.

### Task B — movement direction (2 pairs, 4 visual requests)

Two labelled panels, BEFORE and AFTER, on the same 5×5 grid. The prompt fixes image-top as up. The cyan agent appears in both panels unless masked. No arrow is drawn. Allowed outputs: `UP`, `DOWN`, `LEFT`, `RIGHT`.

- Pair B1: vertical movement in opposite directions.
- Pair B2: horizontal movement in opposite directions.

### Task C — sign shape (2 pairs, 4 visual requests)

One signboard with the existing renderer's triangle/circle/square visual language. Allowed outputs: `TRIANGLE`, `CIRCLE`, `SQUARE`.

- Pair C1: triangle versus circle.
- Pair C2: square versus an inverted triangle (still a triangle). The inverted orientation keeps the two triangle images byte-distinct without changing the correct shape class.

## 3. Frozen prompt contract

One natural-language prompt per request, no multi-row JSON request, no table, no concrete correct-answer example, and one neutral instruction to return exactly one allowed enum value. The parser is deliberately strict:

1. Apply `str(raw_text).strip()` only.
2. Require the result to be exactly one uppercase member of the task's allowed enum.
3. Do not case-fold, remove punctuation, extract JSON, extract a markdown fence, repair, or retry.
4. Preserve the raw text even when parsing fails.

Generation is deterministic: `do_sample=False`, seed 0, `max_new_tokens=16`, one image, `input_mode="rgb"`, no cache, no automatic retry.

## 4. Matched masked controls

The mask is selected prospectively by position in the fixed pair order:

- alpha for a1, b1, c1;
- beta for a2, b2, c2.

The mask is generated from the selected source context with the decision-relevant evidence removed while the prompt and public payload stay identical:

- Task A: all role badges become blank neutral ovals.
- Task B: the AFTER-panel agent is removed; the grid and BEFORE panel remain.
- Task C: the signboard becomes blank.

Each mask records its source context ID, source prompt hash, source public-payload hash, and source reference. The visual-versus-masked comparison uses only each selected source and its own mask, never an unmatched visual request.

## 5. Frozen artifacts

Packet: `results/vlm_atomic_visual_grounding_v1/`

- `request_manifest.json`: 18 public request rows and prompt/image hashes.
- `public_manifest.json`: public-only context index.
- `reference_manifest.json`: privileged expected answers; never passed to the model.
- `config_manifest.json`: model, quantization, runtime, generation, parser, order, canvas.
- `images/`: 12 visual and 6 mask PNGs.
- `contact_sheets/`: six human-review-only sheets; not model input.
- `checksums.sha256`: artifact checksums.
- `preflight.json`: CPU preflight and synthetic dry-run report.

**Artifact digest:** `1d4d3b5d0435b264266bded8c8ace39c813a98dbff64bf45a77443350152cb73`

**Request order:** `atomic-v-01` … `atomic-v-12`, then `atomic-m-01` … `atomic-m-06`.

## 6. Model and runtime

- Model: `Qwen/Qwen2.5-VL-7B-Instruct`
- Revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- Existing verified NF4 configuration: 4-bit NF4, double quantization, FP16 compute, SDPA, one GPU, local files only, no offload, no training or fine-tuning.
- Target compute: free Kaggle NVIDIA T4.
- Runtime pins: `transformers==4.57.6`, `accelerate==1.10.1`, `bitsandbytes==0.50.2`; torch `2.11.0+cu130`; CUDA `13.0`.
- Internet is enabled only for installing the pinned runtime; model loading is offline and local.

## 7. Pre-inference gates

The CPU preflight checks the packet digest, 18 unique request identities, 12 unique visual images, 6 unique masks, pair invariants, prompt/public equality, mask-source equality, image dimensions, parser/config freeze, and absence of answers from public payloads and identifiers. It also runs a synthetic backend dry run that must produce 12/12 visual correct, 6/6 both-correct pairs, 0/6 masked correct, and positive matched improvement. Preflight status must be `CPU_READY_FOR_KAGGLE`.

## 8. Development gates (fixed before inference)

- At least 11/12 valid visual answers.
- At least 10/12 exact visual answers.
- At least 5/6 both-correct semantic pairs.
- At least 3/4 exact visual answers in every task family.
- Visual accuracy strictly greater than matched-mask accuracy on the six paired comparisons.
- All 18 requests attempted; zero automatic retries and zero cache hits.

Poor accuracy is a result, not a reason to stop. Only a genuine technical, provenance, leakage, or budget blocker may stop execution early; such a stop must be recorded with the requests already attempted.

## 9. Reporting

Report valid rate, exact accuracy, per-family accuracy, both-correct pair rate, matched visual-versus-masked accuracy, raw errors, observed visual/grid token counts, GPU memory, runtime, and exact request accounting. Separate format failures from semantic errors. Do not repair evaluator truth from raw outputs.

## 10. Decision boundary

If the atomic gates pass, recommend a separately authorized compositional-binding experiment that combines two or more grounded facts. If they fail, recommend closing this model-renderer approach and moving to a different perception architecture or an established visual reasoning benchmark. No follow-up experiment, tuning loop, merge, or extra model call is authorized by this protocol.
