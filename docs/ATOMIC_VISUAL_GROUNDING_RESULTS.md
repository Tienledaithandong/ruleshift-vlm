# Atomic visual grounding v1 — results

**Official status:** `ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED`  
**Kernel:** https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-atomic-visual-grounding-v1  
**Source dataset (private):** https://www.kaggle.com/datasets/tiennamlee/ruleshift-vlm-atomic-visual-v1-source  
**Run window:** 2026-11-27T16:49:47Z to 2026-11-27T16:52:41Z  
**Branch:** `research/vlm-atomic-visual-grounding`  
**Relationship to v2:** independent diagnostic only. The official v2 result remains `POSITIVE_CONTROL_GATE_FAILED`; v2 was not resumed, repaired, re-parsed, or charged its remaining 30 requests.

## Bottom line

The model followed the one-enum output contract perfectly and solved every sign-shape request, but failed the preregistered accuracy and pair-consistency gates. The failures are semantic: **object-role binding and one horizontal-movement case**, not JSON or token-format failure.

- Visual answers: **9/12 exact**, **12/12 valid**.
- Masked controls: **1/6 exact**, **6/6 valid**.
- Both-correct semantic pairs: **3/6**.
- Per family: object role **2/4**, movement **3/4**, sign **4/4**.
- Format failures: **0**. Visual semantic errors: **3**. Mask semantic errors: **5**.
- Matched selected visual vs own mask: **5/6 vs 1/6**, improvement **+4** (positive gate passed).
- Requests: **18/18 attempted**, **0 retries**, **0 cache hits**, **0 remaining**. No v2 request was spent.

## Gate evaluation

| Gate | Threshold | Observed | Result |
| --- | ---: | ---: | --- |
| Valid visual answers | >= 11/12 | 12/12 | PASS |
| Exact visual answers | >= 10/12 | 9/12 | FAIL |
| Both-correct semantic pairs | >= 5/6 | 3/6 | FAIL |
| Every family | >= 3/4 | 2/4, 3/4, 4/4 | FAIL |
| Positive matched-mask improvement | > 0 | +4 | PASS |
| All requests attempted | 18/18 | 18/18 | PASS |
| No evaluator leakage | true | true | PASS |

The official runner therefore reports gates failed. The kernel itself completed successfully; it did not stop early or retry.

## Task results

### Object-role recognition: 2/4

| Request | Target | Reference | Raw answer | Exact |
| --- | --- | --- | --- | --- |
| `atomic-v-01` | a1 alpha goal | RED | GREEN | no |
| `atomic-v-02` | a1 beta goal | BLUE | BLUE | yes |
| `atomic-v-03` | a2 alpha hazard | GREEN | RED | no |
| `atomic-v-04` | a2 beta hazard | BLUE | BLUE | yes |

Both alpha members failed; both beta members passed. The alpha errors are role/colour binding errors, not missing enum format: the model returned a legal colour from the same chart. The pair table shows this is layout/role-sensitive rather than a constant inability to name a colour.

### Movement direction: 3/4

| Request | Target | Reference | Raw answer | Exact |
| --- | --- | --- | --- | --- |
| `atomic-v-05` | b1 alpha vertical | UP | UP | yes |
| `atomic-v-06` | b1 beta vertical | DOWN | DOWN | yes |
| `atomic-v-07` | b2 alpha horizontal | LEFT | UP | no |
| `atomic-v-08` | b2 beta horizontal | RIGHT | RIGHT | yes |

Vertical movement was perfect. The one horizontal LEFT request was answered UP, despite a clear one-cell horizontal displacement. The matched RIGHT member passed, so the failure is not simply “horizontal is impossible”; it is a specific alpha-layout/localisation error.

### Sign shape: 4/4

| Request | Target | Reference | Raw answer | Exact |
| --- | --- | --- | --- | --- |
| `atomic-v-09` | c1 alpha | TRIANGLE | TRIANGLE | yes |
| `atomic-v-10` | c1 beta | CIRCLE | CIRCLE | yes |
| `atomic-v-11` | c2 alpha | SQUARE | SQUARE | yes |
| `atomic-v-12` | c2 beta | TRIANGLE | TRIANGLE | yes |

The model reliably read the large filled glyphs, including the inverted triangle.

## Masked controls

| Request | Source | Reference | Raw answer | Exact |
| --- | --- | --- | --- | --- |
| `atomic-m-01` | a1 alpha | RED | GREEN | no |
| `atomic-m-02` | a2 beta | BLUE | RED | no |
| `atomic-m-03` | b1 alpha | UP | UP | yes |
| `atomic-m-04` | b2 beta | RIGHT | DOWN | no |
| `atomic-m-05` | c1 alpha | TRIANGLE | SQUARE | no |
| `atomic-m-06` | c2 beta | TRIANGLE | SQUARE | no |

The matched comparison uses only each selected source and its own mask. Selected visual accuracy is 5/6; matched mask accuracy is 1/6. The one mask success (b1) is a plausible direction prior, not evidence of reading the removed AFTER-agent.

The controls are deliberately evidence-removal controls, not perfectly matched low-level images. In particular, the blank signboard remains a square outline, so the two sign masks retain a shape cue and the model answers SQUARE. This makes the sign mask a weak no-evidence baseline; it does not invalidate the visual result, but it limits causal interpretation of the +4 improvement.

## Failure decomposition

1. **Formatting is solved.** All 18 responses parsed as exactly one allowed uppercase enum after whitespace stripping. There were no fences, extra prose, JSON, or truncation.
2. **Sign shape is solved.** Four of four, both pairs, including two distinct shape pairs. This is strong evidence for basic visual categorisation under this renderer.
3. **Vertical movement is solved; horizontal LEFT is not.** 3/4 movement, with the sole error on the leftward alpha layout. This is a localisation/direction-binding failure, not an output-format failure.
4. **Object-role binding is the main failure.** 2/4, with both alpha layouts wrong and both beta layouts right. The model can name the chart's colours but does not consistently bind the star/X/check role to the requested colour. This is exactly the atomic grounding capability the experiment was designed to test.
5. **Pair consistency is weak.** Only b1, c1, and c2 are both-correct. a1, a2, and b2 each fail on their alpha member. A model with a stable visual rule would not show this one-sided pattern.
6. **The mask comparison is directionally positive but not a clean causal estimate.** Visual 5/6 versus matched mask 1/6. The sign mask's residual square board and the remaining colour tiles in the object-role masks mean the masks are evidence-removal probes, not statistically identical foils.

## Runtime and accounting

- Model: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- Quantization: NF4, double quant, FP16 compute, SDPA, one GPU, local files only, no offload, no training.
- GPU: Tesla T4, 15,636,037,632 bytes total (14.56 GiB); 7,189,889,024 bytes free at load.
- Peak allocated: 7,119,831,040 bytes (6.63 GiB); peak reserved: 8,382,316,544 bytes (7.81 GiB).
- Model load: 54.41 s. Generation for all 18 requests: 27.29 s. Kernel wall time: 173.9 s.
- Quantized modules: 358; quantized parameters: 3,600,470,272 of 4,692,257,792.
- Runtime: `transformers 4.57.6`, `accelerate 1.10.1`, `bitsandbytes 0.50.2`, `torch 2.11.0+cu130`, CUDA 13.0, Python 3.13.16.
- Images: all 840x560; processor grid `[[1,40,60]]`; 600 visual tokens; 687–707 input tokens; no resize. Local CPU audit matches the Kaggle observations.
- New real requests: **18** (12 visual + 6 masks). Automatic retries: **0**. Cache hits: **0**. Remaining in this diagnostic: **0**. v2's remaining 30: **untouched**.

## Provenance and artifacts

- Frozen packet digest: `1d4d3b5d0435b264266bded8c8ace39c813a98dbff64bf45a77443350152cb73`.
- Kaggle verified all **135** source files, **1,364,554** bytes, manifest SHA-256 `107d93ff340f273c77bcaf37b1b2dedba28d7936a4571239b57b4ea808bfb892`.
- The kernel loaded the exact frozen PNG bytes; no platform re-render and no portability shim were used.
- Raw inputs: `results/vlm_atomic_visual_grounding_v1/run/requests.jsonl`.
- Raw outputs: `results/vlm_atomic_visual_grounding_v1/run/responses.jsonl`.
- Evaluations: `results/vlm_atomic_visual_grounding_v1/run/evaluations.jsonl`.
- Run summary: `results/vlm_atomic_visual_grounding_v1/run/run_summary.json`.
- Kaggle wrapper summary and logs: `results/vlm_atomic_visual_grounding_v1/kaggle/`.
- Processor audit: `results/vlm_atomic_visual_grounding_v1/processor_audit.json`.
- Contact sheets: `results/vlm_atomic_visual_grounding_v1/contact_sheets/` (human review only, never model input).
- Raw run and Kaggle evidence hash manifest: `results/vlm_atomic_visual_grounding_v1/RUN_MANIFEST.json`.
- Verified final packet checksums: `results/vlm_atomic_visual_grounding_v1/checksums_corrected.sha256`.
- Checksum provenance note: `results/vlm_atomic_visual_grounding_v1/CHECKSUM_NOTES.md` (the original manifest predates the two derived metadata reports; the frozen digest is unaffected).
- Provenance record and source-manifest copies: `results/vlm_atomic_visual_grounding_v1/provenance/`.

## Limitations

This is 12 visual requests from one 7B NF4 checkpoint, one deterministic decode, one renderer, and one seed. It is not a general test of Qwen2.5-VL, of all VLMs, or of visual rule induction. The v2 result and this result cannot be pooled into a claim that “VLMs cannot do visual rule induction.” The experiment does establish that this particular model-renderer pipeline, at this scale and with this output contract, fails the preregistered threshold for atomic object-role and horizontal-direction grounding while succeeding on sign shape and vertical direction.
