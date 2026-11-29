# BLINK SC G2: next decision

## Decision

**Stop. Do not merge. Do not claim an R3 or R2 representation effect.** The authorized G2 execution failed technically after two completed responses and one failed R2 generation attempt. There is no 96-request paired dataset and no R3 data. The G2 question remains unanswered.

## Why this is a stop, not a negative result

The failure occurred inside the frozen generation call for brc-sc-01-r2:

> OutOfMemoryError: CUDA out of memory. Tried to allocate 4.03 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.65 GiB is free.

The R2 condition delivers three images, including the adapted DIFT density overlay. The two-image R1 condition already reached 11.02 GB allocated and 12.17 GB reserved. The third image did not fit. This is a resource failure of the frozen packet/backend combination on the authorized T4, not a measured difference between representations.

No retry was performed. No image was downscaled, cropped, dropped, or reordered. No backend, allocator, parser, prompt, or representation was changed after starting. Those changes would require a new scientific protocol and separate authorization.

## What is preserved

- Two raw responses, with no fabricated replacement for the failed request.
- The failed-run summary, model audit, preflight report, kernel log, and OOM record.
- The frozen request manifest, packet checksums, approved annotation, and G1 DIFT artifacts.
- The actual kernel URL: https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-g2-vlm-96-requests-v1
- Artifact checksums in the failed-run packet.

## What a future authorization would have to decide

Any continuation requires a **new human authorization** with a new request cap and GPU budget. It should explicitly resolve the technical cause before any scored request. The choices are scientific, not merely operational:

1. Keep the three-image R2 condition and use a device or delivery method that fits it. A larger or paid GPU was not authorized, and changing hardware may change the comparison.
2. Change the R2 image delivery, for example by reducing image resolution, tiling, or dropping the overlay. That changes the information and representation and is a new experiment, not a retry.
3. Reduce the number of images or alter the prompt. That also changes the condition and requires a new protocol.
4. Keep the current packet and accept that this hardware configuration cannot execute R2. In that case the experiment is not feasible as frozen.

A small technical smoke test alone would not answer the scientific question, and it would still consume the VLM request cap. It should not be run without explicit authorization.

## What is not recommended

- Do not resume from request 3 under the same authorization.
- Do not retry the failed R2 request automatically or manually without a new authorization.
- Do not tune prompts, select samples, optimize a DIFT-margin threshold, or add selective routing based on these two responses.
- Do not train, fine-tune, or merge.
- Do not describe the two completed responses as evidence for R1 over R0, for R3 over R2, or for equivalence.

## Disposition

The current G2 line is closed at a technical failure. The next action is a human decision about whether to authorize a redesigned execution. Until then, preserve the frozen packet and the failure artifacts and make no new inference requests.
