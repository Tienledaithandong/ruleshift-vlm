# RuleShift-VLM Project Closure

**Date:** 2026-11-29  
**Status:** completed exploratory research; project closed  
**Final scientific decision:** **NO-GO** for the investigated RuleShift-VLM and BLINK-SC compact-cue approach under the evaluated configurations  
**Archive tag:** `v1.0-research-archive`

## Decision

Close the current RuleShift-VLM and BLINK-SC compact-cue research line. Do not run further VLM requests, specialist-tool runs, GPU workloads, prompt tuning, training, model scaling, benchmark creation, or follow-up implementation under this project.

The decision is based on the final 24-sample paired study and the preceding stage evidence, not on an absence of engineering effort. The final run was technically complete: 72/72 authorized requests, 72/72 valid, zero retries, and zero failed generations. The scientific result did not support the intervention.

## Evidence in brief

| Comparison | Result |
|---|---:|
| R0 text-only | 6/24 (25.00%) |
| R1 raw images | 6/24 (25.00%) |
| R3 compact cue | 9/24 (37.50%) |
| DIFT tool-only | 14/24 (58.33%) |
| Retrospective oracle | 15/24 (62.50%) |
| R3 minus R1 | +3/24; p = 0.453125; 95% CI -8.33 to +33.33 points |
| R3 minus DIFT | -5/24; p = 0.125; 95% CI -41.67 to 0.00 points |
| DIFT errors corrected | 1/10 |
| DIFT-correct predictions corrupted | 6/14 |
| DIFT rank-3/4 recoveries | 0/5 |

Eight of R3's nine correct answers were exact DIFT top-1 copies. The oracle adds only 1/24 over DIFT and is retrospective. The result does not establish statistical equivalence, general model incapability, or general ineffectiveness of compact cues.

## What is preserved

- The authoritative [final research report](FINAL_RESEARCH_REPORT.md).
- The [research archive index](RESEARCH_ARCHIVE_INDEX.md) with branches, commits, artifact locations, checksums, and availability limits.
- Final protocol, feasibility, results, paired analysis, failure analysis, and cost analysis.
- BLINK re-baseline, DIFT G1, G2 OOM, NF4, atomic, v2, and earlier diagnostic reports.
- Source, scripts, tests, configs, and the final Kaggle kernel snapshot.
- Local-only raw packets and result trees, excluded from Git because of size, access, and licensing limits.

## What remains unanswered

- R3 versus R2: the dense-versus-compact representation question was not completed.
- The broad RuleShift closed-loop RGB question was not tested to completion.
- The causal effect of NF4 was not tested with a matched full-precision run.
- This is not an exact reproduction of P².

## What is not claimed

This archive does not claim a successful novel method, a deployable router, a trained system, statistical equivalence, a general VLM capability result, or a completed closed-loop RuleShift agent. Failed stages were not retried to manufacture a positive result, and historical evidence was not rewritten.

## Integrity notes

- The final packet checksum manifest has 21 entries; all verified. The run manifest has 14 entries; all verified.
- `AUTHORIZATION.json` contains an assistant-generated 63-character checksum literal that is not a valid SHA-256. The independently computed 64-character digest is recorded in the final report and archive index. The original record was not edited.
- The Kaggle wrapper's downloaded summary checksum is stale; the raw scientific records are unchanged, and the local packaging correction documents the mismatch.

## Governance

Any future work would require a new protocol, a new budget, fresh samples, and separate explicit human authorization. It should not reuse this project's closure as authorization, and it should not be presented as a continuation of the closed line.

**This project is concluded.**
