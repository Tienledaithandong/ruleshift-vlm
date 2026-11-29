# BLINK SC G2: failure analysis

## Summary

The run failed for a technical reason before the R2 and R3 conditions could produce data. The failure is a CUDA out-of-memory error on the free T4 during the third frozen request, brc-sc-01-r2. There is no scientific failure analysis of R2 or R3, and the required brc-sc-03 and brc-sc-14 cases were not evaluated because execution stopped before reaching them.

## Execution sequence

The frozen manifest is sample-major: R0, R1, R2, R3 for each sample. The first two requests completed:

| Request | Arm | Images | Raw output | Parsed | Reference | Correct |
|---|---|---|---|---|---|---|
| brc-sc-01-r0 | R0 | 0 | (B) | (B) | C | no |
| brc-sc-01-r1 | R1 | 2 | (C) | (C) | C | yes |

The third request, brc-sc-01-r2, attempted the R2 condition with three images. It failed during generation with:

> OutOfMemoryError: CUDA out of memory. Tried to allocate 4.03 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.65 GiB is free. Including non-PyTorch memory, this process has 11.91 GiB memory in use.

No response record was written for the failed request. The fourth request, brc-sc-01-r3, was not attempted. The remaining 93 requests in the frozen order were not started.

## Cause and scope

The R2 condition adds the adapted DIFT density overlay to the two original images. The R1 condition, with two images, reached a peak of 11.02 GB allocated and 12.17 GB reserved on a 15.64 GB device. The R2 request would have required an additional image and additional vision-token activations. The requested 4.03 GiB allocation could not fit in the remaining 2.65 GiB. The error occurred inside the frozen generation call, not in source verification, model loading, checksum validation, or payload construction.

No attempt was made to reduce image resolution, change the image ordering, drop the overlay, use a different quantizer, offload the model, change attention, or resume with altered settings. Any such change would alter the frozen scientific condition and was not authorized. The failure is therefore a hard stop, not a result about the representation.

## Required cases

brc-sc-03 and brc-sc-14 were not reached. Their frozen DIFT records and prior G1 analysis remain available in the packet, but no G2 R2/R3 output exists for them. This report makes no claim about whether either arm would have corrected or preserved those DIFT outcomes.

Likewise, no R2/R3 unique errors, invalid generations, or answer-position patterns can be reported. The only invalid-output count is zero among the two completed responses.

## First-sample descriptive note

For brc-sc-01, the frozen reference is C and the frozen DIFT top-1 is C. R0 answered (B) and R1 answered (C). This is one sample and one image condition; it is not evidence that R1 is better than R0, that the tool is unnecessary, or that either tool representation would fail.

## Information-access context

The planned R3-vs-R2 contrast would not have been a pure representation effect even if it had completed. R2 exposes a continuous similarity field, candidate rings, and a dense-peak crosshair across three images; R3 exposes four scalar scores and normalized coordinates in text across two images. The packet documents this asymmetry. The technical failure prevents any empirical comparison, but it does not remove the design caveat.

## Disposition

Preserve the two raw responses, the failed-run logs, the model audit, and the frozen packet. Do not rerun, resume, or modify the packet without separate human authorization. There is no basis for a failure-rate, correction-rate, or degradation-rate claim from this execution.
