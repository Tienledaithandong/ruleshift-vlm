# SC-Only G1 Status Report

**Experiment:** `blink_representation_controlled_sc_only_v1`  
**Status:** DIFT_COMPLETE_TOOL_ONLY_AWAITING_G2  
**DIFT samples scored:** 24 / 24  
**Tool-only accuracy:** 14 / 24 (58.33%)  
**Real VLM requests:** 0  
**LLMDet executions:** 0  
**GPU time used:** 0.233 h wall / 0.466 allocated device-h of 2 h

## Result

The authorized DIFT stage completed on all 24 SC samples. All four candidate
similarities are preserved, the four smoke samples were not rerun, and the
remaining 20 were processed in a separate kernel. The tool-only top-1 result
is **14/24 = 58.33%** against a 25% random expectation (one-sided exact
binomial p = 0.000523; Wilson 95% CI 38.83%-75.53%).

This is a completed G1 tool-only result, not a VLM result. No VLM request was
launched. The frozen 96-row VLM manifest is ready but explicitly unexecuted.

## Approved gate

| Item | Value |
| --- | --- |
| Reviewer | Tien |
| Reviewed at (UTC) | 2026-11-28T07:21:13.145Z |
| Approved samples | 24 / 24 |
| Point checks | 120 / 120 |
| Approved annotation SHA-256 | `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c` |
| SC preflight | **PASS 322/322** |
| Preflight SHA-256 | `fbf4cbfd0567049671d7c4e84192eb51bb7b55c37a09f8648f0c90b71680ea7b` |

The approved export is preserved byte-for-byte at
`results/g1_annotations/sc_points_reviewed.json`. It was not rewritten after
the DIFT scores were observed. Historical per-sample provenance strings that
say review was pending remain inside the approved bytes; the top-level review
block and per-sample review fields are authoritative.

## DIFT execution

| Attempt | Status | Samples | Wall (s) | Device-s | DIFT GPU wall (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Smoke setup | failed before model load | 0 | 28.791 | 57.581 | 0 |
| Smoke | PASS | 4 | 207.141 | 414.281 | 108.209 |
| Remaining | PASS | 20 | 602.760 | 1,205.521 | 533.547 |
| **All attempts** |  | **24** | **838.691** | **1,677.383** | **641.756** |

The failed setup attempt is included in all-attempt accounting even though it
loaded no model and scored no sample. Peak VRAM was 6,687,616,512 B allocated
(6.228 GiB) and 7,669,284,864 B reserved (7.142 GiB) per T4. The 2-hour cap is
7,200 allocated device-seconds; 5,522.617 s (1.534 device-hours) remains.

The smoke and remaining stages matched on GPU, torch, diffusers, CUDA build,
and attention backend. The 20 remaining samples were not duplicated from the
smoke.

## Integrity checks

- All 24 canonical records are present; `brc-sc-01` through `brc-sc-24`.
- All 24 records carry approved hash
  `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c`.
- All 24 records carry DIFT commit
  `9421eb2034396c5b66f1aff37f03e540c264e52f`.
- Maximum direct-density vs sampled-descriptor delta: **2.235e-07** (limit
  2e-05).
- Answer balance is A6/B6/C6/D6.
- R2 and R3 use the same canonical record for every sample.
- All 148 public files verify against `g1_dift_final/checksums.sha256`.
- The annotation file hash is unchanged from the approved value.

## Failure summary

Ten samples failed. Five had the correct answer ranked second, one third, and
four last. The large `brc-sc-03` failure is an orientation/end-symmetry error:
the bow and stern of a boat receive the wrong correspondence, with the correct
answer ranked last. The result is a tool limitation, not an annotation change.

See `docs/BLINK_SC_ONLY_G2_DECISION_PACKET.md` for all scores, margins,
confusion, checkpoint metadata, matched R2/R3 examples, and the G2 decision.

## Artifacts

| Artifact | Path |
| --- | --- |
| Final public packet | `results/blink_representation_controlled_sc_only_v1/g1_dift_final/` |
| Canonical records | `g1_dift_final/records/` (24) |
| Similarity maps | `g1_dift_final/maps/` (24) |
| R2 overlays | `g1_dift_final/r2/` (24) |
| R3 programs | `g1_dift_final/r3/` (24) |
| Executable VLM manifest | `g1_dift_final/request_manifest.json` (96, unexecuted) |
| Tool-only evaluator result | `g1_dift_final/evaluator_only/tool_only_results.json` |
| GPU accounting | `g1_dift_final/gpu_accounting.json` |
| Smoke output | `g1_dift_runs/smoke_attempt_2/` |
| Remaining output | `g1_dift_runs/remaining_attempt_1/` |

## Counts

**DIFT samples: 24 · VLM: 0 · LLMDet: 0 · training: 0 · GPU: 0.466/2 allocated
device-hours.**
