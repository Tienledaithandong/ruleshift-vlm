# SC-Only G2 Decision Packet

**Experiment:** `blink_representation_controlled_sc_only_v1`  
**Status:** G1 DIFT TOOL EVIDENCE COMPLETE - VLM NOT EXECUTED  
**Decision requested:** separate authorization for, or rejection of, the frozen 96-request VLM manifest  
**Real VLM requests executed:** 0  
**LLMDet executions:** 0  
**Training or prompt tuning:** none

## 1. Decision summary

The approved SC annotation survived byte-for-byte, the strict SC preflight passed
322/322, and the authorized DIFT tool stage completed on all 24 samples. The
tool-only top-1 accuracy is **14/24 = 58.33%** against a 25% random expectation
(one-sided exact binomial p = 0.000523; Wilson 95% CI 38.83%-75.53%).

This is evidence that the frozen DIFT similarity is informative, not evidence
that R2 or R3 improves a VLM. The DIFT tool made 10 errors, including four
cases where the correct answer ranked last. No VLM request has been run, and
this packet does not authorize one.

**Recommendation:** close G1 as a completed tool-only result; keep the VLM
manifest frozen and unexecuted. A separate human G2 decision is required
before any of the 96 requests may run. Do not tune DIFT, prompts, geometry,
or the manifest on the basis of these results.

## 2. Frozen scientific inputs

| Item | Frozen value |
| --- | --- |
| Approved annotation | `results/g1_annotations/sc_points_reviewed.json` |
| Approved SHA-256 | `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c` |
| SC preflight | **PASS 322/322** (`fbf4cbfd0567049671d7c4e84192eb51bb7b55c37a09f8648f0c90b71680ea7b`) |
| Samples | 24 SC samples; answer balance A6/B6/C6/D6 |
| Points | 120 reviewed points |
| DIFT commit | `9421eb2034396c5b66f1aff37f03e540c264e52f` |
| DIFT settings | `t=261`, `up_ft_index=1`, ensemble 8, empty prompt, 768x768 BICUBIC, cosine |
| Mapping | `bilinear_align_corners_false_border_then_cosine` |
| R3 coordinate frame | normalized 0-1000; canonical records retain original pixels |
| Tie-break | A -> B -> C -> D |
| VLM model | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| VLM authorization | 0 requests |

The approved annotation was not rewritten, repaired, or re-exported. Historical
per-sample provenance strings that say review was pending remain inside the
approved bytes; the top-level review block and per-sample review checks are the
authoritative approval record.

## 3. DIFT execution and accounting

All GPU work used free Kaggle T4 x2 capacity. The failed setup attempt is
included, not hidden.

| Attempt | Status | Samples | Kernel wall (s) | Allocated devices | Device-s | DIFT GPU wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Smoke setup | failed before model load | 0 | 28.791 | 2 | 57.581 | 0 |
| Smoke | PASS | 4 | 207.141 | 2 | 414.281 | 108.209 |
| Remaining | PASS | 20 | 602.760 | 2 | 1,205.521 | 533.547 |
| **All attempts** |  | **24** | **838.691** | 2 | **1,677.383** | **641.756** |

Allocated device-time: **0.466 device-hours** (0.233 wall-hours). Of that,
641.756 s (0.178 h) is measured DIFT model GPU wall on one active CUDA device.
The 2-hour cap is **7,200 s of allocated device-time**; used 1,677.383 s leaves
**5,522.617 s (1.534 device-hours)**. No paid GPU was used.

Peak VRAM was **6,687,616,512 bytes allocated (6.228 GiB)** and
**7,669,284,864 bytes reserved (7.142 GiB)** per device. Each T4 exposes
15,636,037,632 bytes (14.56 GiB). The failed attempt loaded no model and
allocated no sample.

`gpu_accounting.json` and `resource_usage.json` retain the full audit trail.

## 4. Checkpoint and runtime provenance

| Field | Value |
| --- | --- |
| Checkpoint mirror | `nlightcho/stable-diffusion-2-1` |
| Revision | `68d62ebd0e6d2cb9792299c284651a4b7c29f56e` |
| UNet weights | 3,463,726,498 B, SHA-256 `1238522277c48923ff2751e238f2742c562e45643f3d50cc93d163cb30638b0c` |
| VAE weights | 334,643,276 B, SHA-256 `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815` |
| Text encoder | 1,361,597,018 B, SHA-256 `cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c` |
| Weight dtypes | F32 (UNet, VAE, text encoder) |
| DIFT source file | `src/models/dift_sd.py`, SHA-256 `ab3c2caac1e61d51d0bdbf1e9c14af7d00f1717d4bd4467ec5cf7decc5933e5e` |
| Runtime | Python 3.13.16, torch 2.11.0+cu130, diffusers 0.15.0 |
| Attention | `torch_scaled_dot_product_attention`; xformers absent |
| GPU | 2 x Tesla T4, compute capability 7.5 |

The checkpoint is a public mirror, not cryptographically proven identical to
the gated `stabilityai/stable-diffusion-2-1` repository. That provenance caveat
applies to every DIFT score in this packet.

## 5. Tool-only accuracy

| Metric | Value |
| --- | ---: |
| Correct / scored | **14 / 24** |
| Accuracy | **58.33%** |
| Random expectation | 25.00% |
| Accuracy minus random | +33.33 percentage points |
| One-sided exact binomial p | 0.000523 |
| Wilson 95% CI | 38.83%-75.53% |
| Mean top-2 margin, correct rows | 0.074430 |
| Mean top-2 margin, incorrect rows | 0.038586 |

By answer position: A 4/6, B 4/6, C 4/6, D 2/6. The small per-position
counts do not support a claim that DIFT is systematically biased against D,
but D is the only position below 50%.

Top-1 confusion (rows are the reviewed answer, columns are the DIFT top-1):

| Answer | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| A | 4 | 0 | 0 | 2 |
| B | 1 | 4 | 1 | 0 |
| C | 1 | 0 | 4 | 1 |
| D | 2 | 1 | 1 | 2 |

## 6. All four candidate similarities

Scores are the sampled DIFT cosine similarities at the original candidate
pixels. Higher is better; the tool's output is the highest score with the
deterministic A -> B -> C -> D tie-break.

| Sample | Answer | Top-1 | A | B | C | D | Top-2 margin | Correct |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| brc-sc-01 | C | C | 0.209833 | 0.013114 | 0.213916 | 0.207098 | 0.004084 | yes |
| brc-sc-02 | B | A | 0.404944 | 0.372257 | 0.212110 | 0.300862 | 0.032688 | no |
| brc-sc-03 | C | A | 0.380615 | 0.189197 | 0.081427 | 0.217412 | 0.163202 | no |
| brc-sc-04 | D | B | 0.384705 | 0.480037 | 0.400102 | 0.338995 | 0.079935 | no |
| brc-sc-05 | C | D | 0.215285 | 0.143158 | 0.260573 | 0.274606 | 0.014032 | no |
| brc-sc-06 | A | A | 0.218734 | 0.208335 | 0.067549 | 0.059377 | 0.010399 | yes |
| brc-sc-07 | D | D | 0.253334 | 0.275375 | 0.191521 | 0.296248 | 0.020873 | yes |
| brc-sc-08 | C | C | 0.309306 | 0.330766 | 0.446110 | 0.275297 | 0.115343 | yes |
| brc-sc-09 | D | D | 0.201005 | 0.158751 | 0.213232 | 0.229586 | 0.016354 | yes |
| brc-sc-10 | D | A | 0.337430 | 0.303895 | 0.302244 | 0.251661 | 0.033534 | no |
| brc-sc-11 | C | C | 0.125635 | 0.076066 | 0.234947 | 0.089029 | 0.109312 | yes |
| brc-sc-12 | A | A | 0.508130 | 0.377130 | 0.335135 | 0.279988 | 0.131000 | yes |
| brc-sc-13 | B | B | 0.185967 | 0.225046 | 0.146984 | 0.122914 | 0.039078 | yes |
| brc-sc-14 | A | D | 0.328399 | 0.251925 | 0.297688 | 0.328801 | 0.000402 | no |
| brc-sc-15 | B | B | 0.274745 | 0.389119 | 0.269540 | 0.333529 | 0.055590 | yes |
| brc-sc-16 | A | D | 0.144234 | 0.209073 | 0.229600 | 0.247979 | 0.018379 | no |
| brc-sc-17 | C | C | 0.186512 | 0.238596 | 0.266366 | 0.219137 | 0.027769 | yes |
| brc-sc-18 | B | C | 0.310944 | 0.354510 | 0.439693 | 0.421703 | 0.017991 | no |
| brc-sc-19 | A | A | 0.478104 | 0.169538 | 0.176599 | 0.136467 | 0.301505 | yes |
| brc-sc-20 | A | A | 0.395226 | 0.352083 | 0.223173 | 0.243790 | 0.043143 | yes |
| brc-sc-21 | D | A | 0.341288 | 0.290125 | 0.278859 | 0.335989 | 0.005300 | no |
| brc-sc-22 | D | C | 0.266510 | 0.183656 | 0.383329 | 0.362936 | 0.020393 | no |
| brc-sc-23 | B | B | 0.220889 | 0.341311 | 0.159614 | 0.272105 | 0.069205 | yes |
| brc-sc-24 | B | B | 0.232775 | 0.396116 | 0.169510 | 0.297757 | 0.098359 | yes |

## 7. Failure analysis

Ten samples failed. Five had the correct answer ranked second; one ranked it
third; four ranked it last. Thus half of the failures were close calls, while
four were large, qualitative errors that a margin-only account would hide.

| Sample | Answer | Pred | Correct rank | Top-2 margin | Correct minus top | Answer in top 2 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| brc-sc-02 | B | A | 2 | 0.032688 | -0.032688 | yes |
| brc-sc-03 | C | A | 4 | 0.163202 | -0.299188 | no |
| brc-sc-04 | D | B | 4 | 0.079935 | -0.141042 | no |
| brc-sc-05 | C | D | 2 | 0.014032 | -0.014032 | yes |
| brc-sc-10 | D | A | 4 | 0.033534 | -0.085769 | no |
| brc-sc-14 | A | D | 2 | 0.000402 | -0.000402 | yes |
| brc-sc-16 | A | D | 4 | 0.018379 | -0.103745 | no |
| brc-sc-18 | B | C | 3 | 0.017991 | -0.085184 | no |
| brc-sc-21 | D | A | 2 | 0.005300 | -0.005300 | yes |
| brc-sc-22 | D | C | 2 | 0.020393 | -0.020393 | yes |

Eight failures have a top-2 margin below 0.034; two are below 0.006. A
decision rule that only rejected near-ties would catch `brc-sc-14` and
`brc-sc-21`, but not the large `brc-sc-03` error.

### Orientation failure example: `brc-sc-03`

The source reference is the port stern corner of a beached boat. In the target,
C marks the corresponding stern corner and A marks the bow tip. DIFT gives A
0.380615 and C 0.081427, ranking C last (correct-minus-top = -0.299188). The
adapted density overlay shows a strong peak on the bow, the wrong end. This is
an object-orientation and end-symmetry failure, not a small numerical tie.

![R2 overlay for brc-sc-03](../results/blink_representation_controlled_sc_only_v1/g1_dift_final/r2/brc-sc-03.png)

The matched R3 program for the same canonical record is
`r3/brc-sc-03.txt` (SHA-256
`0a0f9adbe50e5d7656c073ecc6e33b4f890159fffad37b5f60963bb7ffb59f61`).
It contains the same four scores, with normalized coordinates; it does not
contain the answer.

The result is a tool failure, not an annotation failure. The reviewed
annotation was not changed after the score was observed.

## 8. Matched R2/R3 examples

R2 and R3 are constructed from the same canonical DIFT record. R2 uses the
adapted DIFT density overlay plus the two source images (three images total).
R3 uses the two source images plus a compact textual semantic program (two
images plus text). All 24 samples have both forms.

| Sample | Canonical record SHA-256 | R2 image SHA-256 | R3 program SHA-256 | R2 peak (x,y) | Result |
| --- | --- | --- | --- | --- | --- |
| brc-sc-01 | `fb1d69d64c96f3afed0219137f51dcf9a02fb6e5428b95c8c1fb6dae072cbb36` | `236ef8bf671a33e9c8b60f54dea502416b1194b142ef4a3f6d0302eae0419027` | `959c29697d0a10ab52c377b1815ffab07fd6499dd8ef4f2b21987e8e3ed4044f` | (974, 253) | correct, margin 0.004084 |
| brc-sc-03 | `2988ef76f77b48c5b3b8ab50d34067a01d2d8ac427e5070cc9818173a05c1356` | `6faee321a52d6585f6ce2a699308e40cbbcf91b6eb9af4cfdf7d49061f785f59` | `0a0f9adbe50e5d7656c073ecc6e33b4f890159fffad37b5f60963bb7ffb59f61` | (423, 403) | failure, margin 0.163202 |
| brc-sc-14 | `96f38da74279f4ab3e595ed7d7ce0105efa8d2a122c6a306d5bbebfeea0640b3` | `df74337b5f5cf52a8e592ba58163c36721ce8d5ddb60137039fd1aec676ff19f` | `73998cb95a7aebe51327e0ea3daf5bee945119520ac178bfb16f95735190d4c4` | (417, 383) | failure, margin 0.000402 |

Example R2 for `brc-sc-01`:

![R2 overlay for brc-sc-01](../results/blink_representation_controlled_sc_only_v1/g1_dift_final/r2/brc-sc-01.png)

Example R3 for `brc-sc-01` (the note field is omitted for brevity):

```text
<perceptionprogram>
modality: semantic
granularity: point
items:
  - p: "A"
    c: [548, 189]
    r: 0.209833
  - p: "B"
    c: [911, 628]
    r: 0.013114
  - p: "C"
    c: [576, 269]
    r: 0.213916
  - p: "D"
    c: [703, 248]
    r: 0.207098
</perceptionprogram>
```

The R3 coordinates above are normalized 0-1000; the canonical record retains
original-image pixels. This formatting correction was made before any VLM call,
and DIFT scores were unchanged by it. The prior packet with original-pixel R3
text is retained for audit at
`results/blink_representation_controlled_sc_only_v1/g1_dift_final_pre_r3norm/`;
it must not be executed.

R2 is an **adapted DIFT density visualization**, not a byte-exact reproduction
of an official DIFT demo artifact. R3 is the official compact semantic program
emitted from the canonical record, not a learned caption. Both are labeled as
adapted/derived representations.

## 9. Frozen executable VLM manifest

`request_manifest.json` is complete, frozen, and executable, but deliberately
unexecuted.

| Field | Value |
| --- | --- |
| Requests | **96** (24 samples x 4 conditions) |
| Conditions | R0 24, R1 24, R2 24, R3 24 |
| Executed | 0 |
| Authorized | 0 |
| `executable` | `true` |
| `execution_status` | `PENDING_SEPARATE_G2_AUTHORIZATION` |
| Manifest SHA-256 | `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab` |
| Position plan SHA-256 | `a1c51796bfc34012ba16de7af1a8386cffed5d79871395d6740da517bebcfa7c` |
| Approved annotation SHA-256 | `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c` |

Per-condition image counts: R0 0, R1 2, R2 3, R3 2. R2 and R3 carry the same
canonical record SHA-256 for every sample. R3 is the only condition with a
`perception_program_sha256`. All 96 rows have unique request IDs and
`executed: false`.

The earlier `request_plan_position_only.json` remains
`executable: false`; it reserves positions and is not the runnable manifest.

## 10. What is and is not established

Established:

- The approved SC geometry is frozen and verified.
- DIFT executed under the frozen deterministic settings on free T4 hardware.
- DIFT is above chance on this 24-sample SC-only slice (14/24).
- The exact 96-row VLM request set and both tool-derived representations exist.

Not established:

- That R2 or R3 improves VLM accuracy; no VLM was called.
- That 58.33% generalizes beyond these 24 samples; the CI is wide.
- That DIFT is a semantic verifier; four failures ranked the correct answer last.
- That the public checkpoint mirror is identical to the gated checkpoint.

## 11. G2 decision

**Current decision: DO NOT RUN VLM.** G1 is closed as a tool-only result. The
96-row manifest is ready for a later, explicit human authorization, but it is
not authorized by this packet.

If a future G2 authorizes execution, the permitted action is to run exactly
the frozen manifest once, preserving all responses and failures. Prohibited
without a new amendment: changing DIFT settings, sample selection, geometry,
prompts, model revision, or the 96-request cap; tuning on these results;
launching LLMDet; training; paid GPU; or automatically merging results.

## 12. Evidence index

| Artifact | SHA-256 |
| --- | --- |
| `g1_dift_final/request_manifest.json` | `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab` |
| `g1_dift_final/representations.json` | `2221f8e3079c9f42c2423585c99b6d71c554d2c99b210fde5dcdc2744088a3a8` |
| `g1_dift_final/resource_usage.json` | `8bc6cf2113cfe412ccd24031518451b04e75fc12e935599e2939e98ae9620302` |
| `g1_dift_final/gpu_accounting.json` | `43935d887f8d94c7845e0edba3dbd3de317d9d89e90c410b01d1c54bfdb0a4ae` |
| `g1_dift_final/checksums.sha256` | `928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286` |
| `g1_dift_final/evaluator_only/tool_only_results.json` | `1f49afadc9d4800d39ee6ffc8afaa7125f86fdc4184d9859a6fcf6c8c473228a` |
| `scripts/finalize_blink_sc_dift.py` | `dd781f5c1e85164771382ab9b97c5b91c851b123ecce8f43ab86fa1f65cc1e0f` |

All 148 public files in `g1_dift_final` verify against
`checksums.sha256`. The evaluator-only result is intentionally outside the
public checksum set because it contains labels and predictions.

No VLM request, LLMDet execution, training run, prompt-tuning run, paid GPU,
or automatic merge occurred.
