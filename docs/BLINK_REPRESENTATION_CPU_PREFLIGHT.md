# BLINK Representation CPU Preflight

Status: **PASS for CPU packet only**. No model was loaded, no GPU kernel was launched, no specialist tool was executed, and no real request was made.

Experiment: `blink_representation_controlled_v1`
Packet: `results/blink_representation_controlled_v1/`
Preflight report: `results/blink_representation_controlled_v1_preflight.json`
Synthetic score report: `results/blink_representation_controlled_v1_synthetic_scores.json`

## 1. Result summary

| Check | Result |
| --- | --- |
| Samples | 48 (24 OL, 24 SC) |
| Conditions per sample | 4 |
| Planned requests | 192 |
| Executed requests | **0** |
| Exact native-position balance | PASS |
| Unique image clusters | PASS (48 singleton clusters) |
| Public manifest label leakage | PASS (no labels) |
| Request plan label leakage | PASS (no labels) |
| Image and JSON hashes | PASS |
| Checksums | 130 checked, 0 missing, 0 mismatched |
| Synthetic payloads / responses | 192 / 192 |
| R2 and R3 same tool-record hash | PASS |
| Official emitter compatibility | PASS for object and semantic text/JSON |
| Relevant tests | 10 passed |
| Dry-run gate | `DRY_RUN_OK`, 0 requests |

All 16 preflight checks are true. The packet is internally consistent. It is **not** an executable scientific packet yet: R2/R3 tool payloads are placeholders pending authorization.

## 2. How to reproduce the CPU preflight

From the repository root, with the package importable from `src`:

```text
python -B scripts/build_blink_representation_controlled.py
python -B scripts/preflight_blink_representation_controlled.py --out results/blink_representation_controlled_v1_preflight.json
python -B scripts/analyze_blink_representation_controlled.py --out results/blink_representation_controlled_v1_synthetic_scores.json
python -B scripts/run_blink_representation_controlled.py
python -B scripts/analyze_blink_representation_baselines.py
python -B -m pytest -q tests/test_blink_representation_controlled.py tests/test_blink_rebaseline.py
```

The builder refuses a non-empty packet root. Rebuilding requires an explicit, path-checked removal of `results/blink_representation_controlled_v1/`; do not remove any other results directory. On Windows, pytest and packet writes need workspace-write permission for temporary files; the denial is a host-sandbox issue, not a benchmark failure.

The run script has no model code. `--execute` returns exit code 2 with `BLOCKED`; there is no hidden fallback to inference.

## 3. Frozen packet artifacts

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `public_manifest.json` | 69,406 | `e108445f8aa839cfccecbb1b1f7739a171311041bca2272d4017a89e8fbe0ea1` |
| `reference_manifest.json` | 13,653 | `f6380b95fbcb14575962a9b0c3d659f34ff91efb0afaaca2ac2223fea60a42c4` |
| `selection_audit.json` | 12,832 | `6de3d354b5d1b893a80956190afc3cc9f738d7f10aeb724a69fda834bf23abce` |
| `request_plan.json` | 130,126 | `71190c9c41eb6c0749a460f6a86e7829eff9ef6a6bed1338d4c6cb163f9b178d` |
| `source_manifest.json` | 1,588 | `457bb581b0fd214912a25b3ffd59be7bed2a1923444741fffd8e12e399bc6a4c` |
| `build_summary.json` | 717 | `091bf78ca0b6852f386deee1bbc490043ce8bbdacc57e0e3b826e91cf5603683` |
| `checksums.sha256` | 13,933 | `0ca1628e35e58ac1a87da7b240f5a2fc84bb086c7b203e5fd16efbdbe6aaabee` |
| `synthetic/request_payloads.jsonl` | 366,871 | `215b1cf7c489d05b47c5f0beb7bb059e42a0c28dcad79d07c3ed3f39284fce43` |
| `synthetic/raw_tool_records.jsonl` | 26,159 | `903a4e4ce3076fe4b8ce648bb56d975a7e1754d2a514d709cd57bcf38a4f20ce` |
| `synthetic/perception_programs.jsonl` | 69,659 | `170c0ba664db23fea8c9496093a72279624268be9d0e0f0e061895bcce3d14d0` |
| `synthetic/responses.jsonl` | 52,992 | `1b7afaf81b1df48f676643abda1dfbd9959f65a0d51e2dbddbb09ba4b9eae277` |
| `synthetic/scores.json` | 63,636 | `0f45e679e5074a1a6a1ceaf78164aec8392b32c1da73926ac3f0ca625eb765f6` |

External reports:

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `blink_representation_controlled_v1_preflight.json` | 1,181 | `21a7074a6a91cc8bc5497202a2b4302bc756a8d74d07d54e590ae87f9eb78b8e` |
| `blink_representation_controlled_v1_synthetic_scores.json` | 63,722 | `823508d38e9fa48d2e9394c7e6f35ae6c5efb9a12919609266c0f28bd59808d5` |
| `blink_representation_controlled_v1_baselines.json` | 1,974 | `aec91715ce1611d5d36ac6c4ef6f4a5e4f988cebc1fbb0528a655833400c183e` |

The packet checksum file covers 130 entries: public/reference/plan/audit/source/build files, 72 original images, 48 synthetic previews, and synthetic records/programs/payloads/responses/scores. It does not cover the two external reports above.

## 4. Selection preflight

| Check | Observed |
| --- | --- |
| Task counts | 24 / 24 |
| OL native answers | `(A)` 12, `(B)` 12 |
| SC native answers | `(A)` 6, `(B)` 6, `(C)` 6, `(D)` 6 |
| Selected label totals | A 18, B 18, C 6, D 6 |
| Selected image clusters | 48 unique, all size 1 |
| OL images | 24 one-image samples |
| SC images | 24 two-image samples |
| Prior sample-ID exclusions | 40 |
| Additional prior-image-hash exclusions | 0 |
| Remaining candidate frame | 221 rows / 220 clusters |
| Unselected duplicate cluster | `{val_Semantic_Correspondence_42, val_Semantic_Correspondence_131}` |

The duplicate cluster is not selected. The selection audit records cluster membership for every selected row, fixing an earlier root-ID lookup bug. No selected image hash overlaps a prior image hash.

## 5. Synthetic pipeline test

The packet includes one synthetic tool record, one synthetic perception program, one 512x512 preview, and four payloads per sample. The previews carry a red banner: `SYNTHETIC TOOL PREVIEW - NOT REAL EVIDENCE`. Every synthetic row has `evidence_class=SYNTHETIC_PIPELINE_TEST_ONLY`.

Synthetic responses are deterministic pseudo-labels derived from the request ID, not model outputs. They test schema, pairing, scoring, and parser behavior. They are **not evidence** for or against P2.

| Arm | Correct / 48 | Accuracy | Invalid | Strict format |
| --- | ---: | ---: | ---: | ---: |
| R0 | 17 | 35.42% | 0 | 48 |
| R1 | 18 | 37.50% | 0 | 48 |
| R2 | 18 | 37.50% | 0 | 48 |
| R3 | 20 | 41.67% | 0 | 48 |

Synthetic primary R3 vs R2: +4.17 percentage points; exact McNemar p = 0.8388; bootstrap 95% CI [-16.67, +25.00]; transitions both correct 7, R2-only 11, R3-only 13, neither 17. These numbers are an artifact of the deterministic fake responses and have no scientific meaning.

## 6. Official compatibility checks

The object and semantic emitters were compared against the pinned official `generate_perception_program.py` at commit `887eb0b21ec8ba88954ce7624e26559e148f2336`. On synthetic records covering object detections and semantic candidate scores, both produced byte-identical text and equal parsed JSON. The test is skipped if the official checkout is absent; it passed in this workspace.

The official parser extracts the last valid parenthesized label and compares exact strings. The pilot parser now does the same, with `strict_format` recording whether the whole response was exactly `(X)`. A prose answer ending in a valid label is correct under the official rule; it is not invalid. This avoids misreporting official accuracy.

## 7. What is frozen and what is not

Frozen: sample IDs, source rows, image bytes and hashes, native answers, clusters, balance, position plan, prompts, max tokens, parser, scoring, seeds, official emitter text.

Not frozen: real tool records, R2 rasters, R3 programs for real samples, tool checkpoint provenance, executable `requests.jsonl`, runtime measurements, model outputs.

`request_plan.json` has 192 rows but explicitly marks R2/R3 as `PENDING_AUTHORISED_TOOL_STAGE` and every row as `executed=False`. It is a position plan, not a runnable manifest. The synthetic payloads demonstrate the contract; they must never be substituted for real tool outputs.

## 8. Known limitations

- The packet proves CPU consistency, not tool validity or model behavior.
- The synthetic previews are not real tool visualizations and are visibly bannered.
- Object R3 is detection-only, missing the official candidate-corner block.
- Semantic R3 is scores-only, missing the official source-point block.
- All selected clusters are singleton, so cluster-aware intervals reduce to sample intervals here.
- The 48-sample pilot is underpowered for confirmatory claims.
- No tool-only OL baseline is estimable without candidate boxes.

## 9. Preflight verdict

**CPU PASS.** The packet may be used for code review and dry-run plumbing. It may not be used for inference. The next action is a human gate decision, not a model call.
