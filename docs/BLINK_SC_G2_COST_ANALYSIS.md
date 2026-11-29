# BLINK SC G2: cost analysis

## Scope

The authorized execution stopped with an out-of-memory error on the third generation attempt. This report accounts for what was actually consumed: 3 VLM generation attempts, 2 completed responses, one kernel invocation, and the free Kaggle T4 allocation. It does not present a full 96-request cost because the full run did not occur.

## Request accounting

| Quantity | Value |
|---|---|
| Authorized request cap | 96 |
| VLM generation attempts | 3 |
| Completed responses | 2 |
| Failed generation attempts | 1 |
| Unstarted requests | 93 |
| Automatic retries | 0 |
| Manual retry performed | no |
| R0 completed | 1 |
| R1 completed | 1 |
| R2 attempted | 1 (failed, no response) |
| R2 completed | 0 |
| R3 completed | 0 |

The third request, brc-sc-01-r2, failed before writing a response. Counting it as a completed request or as a scientific observation would be incorrect. The remaining 93 requests were not started.

## GPU and kernel accounting

| Quantity | Value |
|---|---|
| Kernel wall seconds | 267.000 |
| Allocated devices | 2 |
| Allocated device-seconds | 534.001 |
| Allocated device-hours | 0.148334 |
| G2 budget device-seconds | 7,200 |
| Within G2 budget | yes |
| Runner wall seconds | 73.480 |
| GPU active seconds | 15.148 |
| Model load seconds | 21.560 |
| Peak allocated bytes | 11,016,999,936 |
| Peak reserved bytes | 12,171,870,208 |
| Device total memory bytes | 15,636,037,632 |

The allocated device-hours are the kernel wall multiplied by the two allocated devices, as specified by the G2 authorization. The runner wall and GPU-active figures cover only the generation subprocess and are smaller because they exclude container setup, source extraction, model download/mount verification, runtime installation, and model loading. The peak memory figures are from the R1 request; the failed R2 request did not produce a completed response.

## Per-request model cost

| Request | Arm | Images | Input tokens | Output tokens | Visual tokens | Latency ms | GPU seconds | Peak allocated bytes |
|---|---|---|---|---|---|---|---|---|
| brc-sc-01-r0 | R0 | 0 | 235 | 3 | 0 | 2,081.4 | 2.064 | 6,130,601,472 |
| brc-sc-01-r1 | R1 | 2 | 4,124 | 3 | 3,885 | 13,613.5 | 13.084 | 11,016,999,936 |
| brc-sc-01-r2 | R2 | 3 attempted | none | none | none | none | none | no response |

The visual-token count is derived from the image grid dimensions and the processor merge size, not from a post-hoc estimate. The R0 request has no visual tokens and no image tensor. The R1 request has two image grids. The R2 request failed during vision/generation work and produced no token or latency record.

## Cached DIFT preprocessing

The G1 DIFT stage used 641.756 GPU wall seconds and 1,619.802 allocated device-seconds, with a 809.901-second Kaggle kernel wall. Those maps were cached offline before G2. The failed G2 execution did not complete an R2 or R3 generation, so there is no observed per-request tool-assisted cost to attribute and no basis for a 96-request end-to-end estimate.

A hypothetical recomputation for the 48 tool-assisted requests would reuse the 24 G1 maps at the observed 641.756 single-device GPU seconds for 24 maps, not 48 independent model inferences. That figure is a counterfactual accounting, not an observed G2 measurement. The 2 completed G2 requests did not consume DIFT preprocessing online.

## Budget and cost conclusion

The run consumed 0.148 allocated device-hours of the 2.000-hour G2 allowance and 3 of the 96 authorized generation attempts. It did not approach the GPU budget. The limiting resource was per-device VRAM, not wall time or request count. No paid GPU, training, or fine-tuning cost was incurred.

The failed run's artifacts and checksums are in results/blink_representation_controlled_sc_only_v1/g2_technical_failure_oom/. The raw responses are two lines; no cost or token value is imputed for the failed third request.
