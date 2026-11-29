# BLINK Representation Next Gate

Status: **HARD STOP**. CPU preparation is complete. No real VLM request, GPU inference, specialist-tool execution, or Kaggle launch is authorized. This document requests a separate human decision.

Experiment: `blink_representation_controlled_v1`
Branch: `research/blink-perception-programs`
Current request spend: **0 of 192**
Current tool spend: **0 GPU-seconds**
Current Kaggle launches: **0**.

## 1. What is ready

| Item | State |
| --- | --- |
| Official P2 code audit | Complete |
| Paper/implementation comparison | Complete, partial/adapted verdict |
| Fresh 48-sample frame | Frozen, disjoint from prior IDs, balanced |
| Four-arm protocol | Drafted, not approved |
| Official object/semantic emitters | Byte-identical at emitter level |
| CPU packet | Built and checksum-verified |
| Synthetic dry run | 192 payloads/responses, schema only |
| Tests | 10 passed |
| Tool provenance | **Missing** |
| Real R2/R3 payloads | **Missing** |
| Executable `requests.jsonl` | **Not frozen** |
| Real model requests | **0** |

The packet is suitable for review, not for science. The main blockers are official tool artifacts and point annotations, not code.

## 2. Decision requested

Choose exactly one option. Silence or ambiguity means HOLD.

| Option | Meaning | Authorizes | Does not authorize |
| --- | --- | --- | --- |
| **HOLD** (default) | Keep CPU-only state | Nothing | Any GPU/tool/model work |
| **G1: tool stage only** | Resolve artifacts and run tools; no VLM | Tool execution, artifact storage, tool-stage GPU time, within an approved budget | VLM calls, Kaggle VLM kernel, final 192-request run |
| **G2: tool + VLM** | After G1 artifacts are frozen, run the 192-request pilot | Up to 192 VLM requests in a separate authorized stage | More than 192, paid GPU, model scaling, training, prompt tuning |
| **G3: close** | Stop this line and archive the packet | Nothing further | Any execution |

Recommended: **G1**, because the tools and point annotations are the unresolved scientific risk. Running the VLM before those are frozen would produce a well-formatted but uninterpretable packet.

## 3. What a G1 approval must specify

A G1 approval is not a blank cheque. It should name:

1. **Annotation source.** Official candidate-corner and semantic point files, or an approved deterministic marker-extraction method with human review. No hidden labels, no guessed boxes.
2. **LLMDet implementation.** Official `tiny.pth` (2,262,911,558 bytes, SHA-256 `9f0eb4de246c9c8df7194a921a335f8c3f24c95d3c0dcb1afd22cf3db4cad042`) or the HF port (692 MB, different weights). The choice changes the reproduction label.
3. **DIFT access and settings.** Stable Diffusion 2.1 access, checkpoint hash, prompt, timestep, feature layer, ensemble size, resize, and similarity normalization. If memory forces a reduction from the official settings, record it as a deviation before running.
4. **GPU budget.** Maximum tool-stage GPU hours and Kaggle sessions. The resource audit estimates under one GPU-hour of active compute, but setup and retries can take longer.
5. **Object Localization scope.** If candidate corners remain unavailable, either drop OL from the confirmatory contrast or label its R3 as detection-only. Do not present a detection-only program as full official P2.
6. **Storage and export.** Where the immutable tool package lives, how it is hashed, and how it is attached to the VLM stage.

Approval must be written in the thread or a signed decision record. It must not be inferred from a request to inspect files or from the existence of this document.

## 4. What a G2 approval must specify

G2 is available only after G1 outputs exist and pass preflight. It must name:

- the exact 192-row `requests.jsonl` SHA-256;
- the tool package SHA-256 and per-sample R2/R3 hashes;
- the model revision and runtime pins;
- the 192-request cap and the no-retry/no-replacement rule;
- the VLM stage time and memory gates;
- the analysis script and primary contrast (R3 vs R2);
- the stopping rules in the protocol.

The final manifest must be generated from the frozen tool package, not hand-edited. Any change after the first VLM call is a protocol deviation and invalidates the confirmatory framing.

## 5. Gate criteria

### G1 exit criteria

- [ ] Every selected sample has one canonical tool record.
- [ ] Object and semantic records have complete provenance and hashes.
- [ ] R2 raster and R3 program are generated from the same record.
- [ ] R3 contains no field that is not derivable from the record.
- [ ] No gold answers, evaluator labels, or hidden annotations in any payload.
- [ ] R2/R3 tool-record hashes match for all 48 samples.
- [ ] Tool package checksum file verifies.
- [ ] Human spot-check of previews and programs finds no marker corruption.

### G2 exit criteria

- [ ] Executable 192-row manifest, 48 samples x 4 arms, no duplicates or omissions.
- [ ] Prompt and image hashes match the frozen values.
- [ ] Model revision and runtime pins match the prior validated environment.
- [ ] Tool-only baseline is computed where estimable and stored.
- [ ] A small smoke run (separate authorization) confirms load, memory, and parser before the full 192.
- [ ] Written G2 approval references the exact manifest hash.

## 6. Explicitly not authorized

- Any call to Qwen2.5-VL-7B or another VLM.
- Any Kaggle GPU kernel launch.
- Any LLMDet, DIFT, GroundingDINO, or other perception-tool execution.
- Downloading gated checkpoints or accepting licenses on the user's behalf.
- Modifying the historical `blink_qwen7b_nf4_rebaseline_v1` packet or its results.
- Resuming the closed custom RuleShift line or spending its remaining 30 requests.
- Training, fine-tuning, prompt tuning, model scaling, VS-Bench inference, custom rendering, or automatic merge.

## 7. Default next action

No action. The packet remains frozen and untracked until a human chooses an option. If no decision is received, the correct outcome is to leave the experiment at **CPU prepared, zero requests**.

## 8. Decision record

```text
Decision: HOLD | G1 | G2 | G3
Decided by:
Date (UTC):
Approved tool stage GPU hours:
Approved VLM request cap:
Annotation source:
LLMDet implementation:
DIFT settings / deviations:
Manifest SHA-256 (G2 only):
Notes:
```

Until this record is filled by a human, the answer to "can we run it?" is **no**.
