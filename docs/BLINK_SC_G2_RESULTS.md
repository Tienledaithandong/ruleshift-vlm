# BLINK SC G2: 96-request controlled representation experiment

## Status

**TECHNICAL FAILURE AFTER 2 COMPLETED RESPONSES.** The authorized run stopped during the third generation attempt with CUDA out of memory on the free T4. No retry, resume, prompt change, image change, representation change, parser change, or post-start setting change was made. The primary R3-vs-R2 comparison is **not estimable** because no R2 or R3 response exists.

- Kernel: https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-g2-vlm-96-requests-v1
- Authorization: human decision approving the 96-request SC representation experiment.
- Request cap: 96.
- Generation attempts: 3 (R0, R1, failed R2).
- Completed responses: 2.
- Failed generation attempts: 1 (brc-sc-01-r2).
- Unstarted requests: 93.
- Automatic retries: 0.
- GPU budget: 2 allocated device-hours; actual kernel wall multiplied by two allocated devices was 0.1483 device-hours, within budget.

## What actually ran

The frozen manifest order is sample-major, with R0, R1, R2, and R3 for each sample. The first two requests completed and were durably written. The third request, brc-sc-01-r2, delivered three images (the two originals plus the adapted DIFT overlay) and failed before a response record was written.

| Request | Arm | Images delivered | Raw output | Parsed | Reference | Descriptive correctness |
|---|---|---|---|---|---|---|
| brc-sc-01-r0 | R0 | 0 | (B) | (B) | C | incorrect |
| brc-sc-01-r1 | R1 | 2 | (C) | (C) | C | correct |
| brc-sc-01-r2 | R2 | 3 attempted | none | none | C | not produced |
| brc-sc-01-r3 | R3 | 0 | none | none | C | not attempted |

The two completed responses are retained in responses.jsonl; the failed third attempt has no fabricated output. The one-sample descriptive outcomes above are not an accuracy estimate and are not used for a paired comparison.

## Primary and secondary analyses

No paired R3-vs-R2 estimate, exact McNemar test, paired confidence interval, transition count, answer-position comparison, DIFT correction/degradation decomposition, or margin analysis is reported as a G2 result. Those analyses require R2 and R3 responses on the same 24 samples; the run produced neither. Reporting a p-value or confidence interval from zero R2/R3 pairs would be misleading.

The planned analysis remains frozen and specified in BLINK_SC_G2_PAIRED_ANALYSIS.md; it was not executed.

## Integrity and provenance

- The frozen packet was the corrected G1 packet only: results/blink_representation_controlled_sc_only_v1/g1_dift_final/.
- Kaggle preflight returned 0 and passed all eight checks available without the privileged annotation: packet checksums, 96 payload hashes, request/image counts, R0 zero-image delivery, R1 two-image delivery, R2/R3 canonical record identity, R3 normalized coordinates, and leakage scan.
- The approved annotation was intentionally absent from the kernel source; the run did not read evaluator labels.
- The source dataset excluded the evaluator package and label files.
- Model: Qwen/Qwen2.5-VL-7B-Instruct at cc594898137f460bfe9f0759e9844b3ce807cfb5; all 16 model files hashed; NF4 double-quant, FP16 compute, SDPA, one visible T4.
- Runtime pins: transformers==4.57.6, accelerate==1.10.1, bitsandbytes==0.50.2.
- R0 response metadata has image_seen=false, no vision tensor, and no image grid. R1 has two image grids and a vision tensor. This confirms the first two arms received the intended pixel condition; it does not establish the R2/R3 conditions because they did not complete.
- The packet documents a material information-access asymmetry: R2 would expose a continuous similarity field, candidate rings, and a dense-peak crosshair across three images; R3 would expose four scalar scores and normalized coordinates as text across two images. Even a complete R3-vs-R2 result would not be a pure representation effect.

## Technical failure

The run summary records:

> OutOfMemoryError: CUDA out of memory. Tried to allocate 4.03 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.65 GiB is free. Including non-PyTorch memory, this process has 11.91 GiB memory in use.

The third request attempted three images. The first two requests completed with peaks of 6.13 GB (R0) and 11.02 GB (R1) allocated. The failed R2 request would have added the adapted overlay as a third image. No attempt was made to downscale, crop, drop, or replace an image, and no allocator or backend change was made after the failure.

## Artifacts

| Artifact | Path or SHA-256 |
|---|---|
| Failed-run packet | results/blink_representation_controlled_sc_only_v1/g2_technical_failure_oom/ |
| Raw responses (2 lines) | responses.jsonl; SHA-256 171626a604f320d6ebf8df7713fe54214368ad66d752e083e55fa6ca95fb9fa2 |
| Predictions (2) | predictions.json; SHA-256 6fa46514998973165c175605cad9f0593b68aab8a6c60896de2f490d1958c84d |
| Run summary | run_summary.json; SHA-256 04a89a4796966d70d68ebe84174a93c65fbe40fc3e9cb9ca4de17301cbcb8ae6 |
| Kernel summary | KAGGLE_SUMMARY.json; SHA-256 e879c12eed3d8311c790dba7cbcbd3d156a72fe515264a276b41066066c9a451 |
| Failure record | FAILURE_RECORD.json; SHA-256 e66a3bf5c1b3866e23753fdd2f882e5f509419e673b6e2667be5a2620da35a1b |
| Packet checksums | checksums.sha256; SHA-256 0f4fdd781b828ebc1516227c01ecabea693666507a0f9b24bc71b3f1e0945cb5 |
| Raw output archive | blink_sc_g2_v1_results.zip; SHA-256 291e68476a88fd0ccc5af7c53df7b31e7ab11f09634e6214c13f9a537ff389e3 |
| Kernel log | kernel.log; SHA-256 943091144d47d1b450a8730958074009f0bd2a01da5272f280535848a14e5707 |
| Request manifest | 646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab |
| Approved annotation | f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c |
| Final packet checksums | 928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286 |

## Bottom line

G2 did not produce the 96-request dataset. It produced two valid raw responses and one OOM failure. The correct disposition is to preserve those outputs, stop the run, and treat the G2 question as unanswered. No merge or representation claim follows from this execution.
