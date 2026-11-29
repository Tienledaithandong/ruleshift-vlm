# RuleShift Research Closure and Decision Packet

Status: **CUSTOM RENDERER LINE CLOSED. BLINK RE-BASELINE COMPLETE. NO MERGE. NO NEW MODEL CALLS AUTHORIZED.**

Date: 2026-11-28 (UTC)  
Branch: `research/external-benchmark-rebaseline`  
BLINK run: https://www.kaggle.com/code/tiennamlee/ruleshift-blink-qwen7b-nf4-rebaseline-v1

## 1. Decision in one page

| Item | Decision |
| --- | --- |
| Custom RuleShift renderer/model-feasibility line | **Closed.** Do not repair, prompt-tune, re-render, or launch another variant. |
| Atomic diagnostic | **Accepted** at `ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED`; preserve as negative evidence. |
| v2 experiment | **Remains closed** at `POSITIVE_CONTROL_GATE_FAILED`; 6 real calls, **30 unused requests untouched**. |
| BLINK re-baseline | **Complete**: 60 official validation samples, 120/120 real requests, exact accounting, official subset evaluator. |
| BLINK headline | Visual **32/60 (53.33%)**, text-only **25/60 (41.67%)**, difference **+7/60 (11.67 pp)**, 95% paired cluster interval **0 to +23.33 pp**, exact McNemar **p = 0.1185**. |
| Claim status | Descriptive only. **No full BLINK reproduction, no leaderboard claim, no confirmatory visual-reasoning claim.** |
| VS-Bench | **Preparation only. Zero model calls.** Released data has 8 environments; the paper lists 10; KAZ and MPE are missing. |
| Merge | **None.** The branch remains unmerged. |

## 2. What the evidence now says

### 2.1 Atomic diagnostic (accepted)

The one authorized atomic run attempted all 18 requests, produced 18/18 valid single-enum answers, and passed leakage and accounting checks. It failed the preregistered development gates:

- visual exact answers **9/12**, below 10/12;
- both-correct semantic pairs **3/6**, below 5/6;
- object-role accuracy **2/4**, below 3/4.

Masked accuracy was 1/6; matched visual was 5/6 versus mask 1/6. Movement was 3/4 and sign 4/4. The failure was semantic object-role binding on both alpha layouts and horizontal LEFT→UP, not a formatting failure. This rejects the **7B NF4 model + renderer + single-enum contract** as a dependable instrument for the compositional question. It does not show that Qwen2.5-VL or VLMs generally cannot reason visually.

### 2.2 BLINK re-baseline (new)

Sixty official validation samples, 20 each from Object_Localization, Semantic_Correspondence, and Spatial_Relation, were selected by a frozen hash rule independent of model outputs. Both official images and official prompts were preserved; labels never entered model requests. Each sample had one visual and one matched text-only request.

| Task | Visual | Text-only | Random expected | Visual − text |
| --- | ---: | ---: | ---: | ---: |
| Object_Localization | 12/20 (60%) | 12/20 (60%) | 50% | 0 |
| Semantic_Correspondence | 5/20 (25%) | 3/20 (15%) | 25% | +10 pp |
| Spatial_Relation | 15/20 (75%) | 10/20 (50%) | 50% | +25 pp |
| **Overall** | **32/60 (53.33%)** | **25/60 (41.67%)** | **41.67%** | **+11.67 pp** |

The released official BLINK evaluator, restricted to the three frozen tasks and the 60 selected rows, reports the same **53.33%** macro over three tasks. This is not a 14-task BLINK score.

The failure is not formatting: 60/60 responses were valid in each condition, all exactly 3 output tokens, with zero errors and zero retries. The dominant behavior is a **second-option prior**: text-only chose (B) in 59/60; visual chose (B) in 43/60. Object localization shows no net visual gain; semantic correspondence is at chance; the clearest task-level signal is spatial relation (6 visual-only correct versus 1 text-only, exact p = 0.125).

### 2.3 What this does not license

- It does not prove “the model cannot see” or “the model ignores images.” Its choices change on some samples.
- It does not prove NF4 caused the errors; no full-precision comparison was run.
- It does not prove the custom renderer was the only problem; BLINK uses official images and still shows weak object/correspondence performance.
- It does not show that region cropping, perception programs, or tool use would fix the failures. Those are hypotheses, not results.

## 3. Historical preservation and accounting

| Experiment | Real calls | Retries | Cache | Remaining | State |
| --- | ---: | ---: | ---: | ---: | --- |
| `vlm_visual_rule_induction_v2` | 6/36 | 0 | 0 | **30 untouched** | Closed at `POSITIVE_CONTROL_GATE_FAILED` |
| `vlm_atomic_visual_grounding_v1` | 18/18 | 0 | 0 | 0 | Accepted at `ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED` |
| `blink_qwen7b_nf4_rebaseline_v1` | **120/120** | **0** | **0** | **0** | `BLINK_REBASELINE_COMPLETED` |
| VS-Bench preparation | **0** | 0 | 0 | — | Inspection only |

Preserved without alteration:

- the six genuine v2 responses, frozen parser, post-hoc fence-removal diagnostic, and 30 unused requests;
- the atomic packet, 18 responses, masks, and negative result;
- the BLINK packet manifests, original official image bytes, selection audit, and checksums;
- all prior docs and raw outputs.

No historical artifact was re-scored, repaired, overwritten, or merged. No v2 request was spent. No training, fine-tuning, paid GPU, model scaling, or prompt tuning was performed.

## 4. VS-Bench preparation finding

The released VS-Bench artifact does **not** match the paper’s ten-environment claim:

- paper/repository/website: **10 environments**;
- Hugging Face dataset and actual parquet tree: **8 environments**;
- missing from the release: **Knights Archers Zombies** and **MPE**;
- no released `perception/` labels and no released `text_reasoning/` shards at the pinned revision;
- official offline scoring is next-action membership accuracy; random is the only directly compatible released baseline, while CFR/MCTS lack `predict`.

The low-compute candidate is **Kuhn poker** (400 rows, 2.3 MB, 2 actions, 5 unique image sets), but a Kuhn result would be VS-Bench-derived, not a full reproduction. See `docs/VS_BENCH_REPRODUCTION_PLAN.md`. **No VS-Bench model calls are authorized or were made.**

## 5. Literature position

The named paper is **“Don’t Show Pixels, Show Cues: Unlocking Visual Tool Reasoning in Language Models via Perception Programs”** (Janjua et al., arXiv:2604.12896, CVPR 2026). It argues that the bottleneck is how tool outputs are represented: dense pixel-level outputs are rewritten into compact, language-native summaries. It reports large BLINK gains across six perception tasks and smaller-model improvements without training.

This project must not claim novelty for region cropping, region-aware perception, visual prompting, or tool-assisted grounding. Those are established. The defensible open question is narrower: under a fixed request budget, when does extra visual evidence causally improve a strategic decision, and when does it only add cost or reinforce a language prior? See `docs/VISUAL_TOOL_REASONING_LITERATURE.md`.

## 6. Next research recommendation

**Recommendation: pause new model calls and require a perception/readout gate before any strategic-agent or tool-use experiment.**

The BLINK result does not support jumping to VS-Bench. Object localization and semantic correspondence are weak even with official images, and the text arm reveals a strong label prior. A strategic pilot would confound perception failure, prompt/label prior, and planning. The atomic result points in the same direction: the bottleneck is not fixed by another custom renderer.

If a human separately authorizes a next study, the highest-value direction is a **representation-controlled perception diagnostic**, not model scaling or a new game environment:

1. **Sample:** a new, label-balanced BLINK subset from Object_Localization and Semantic_Correspondence, frozen before inference; include a small Spatial_Relation control.
2. **Conditions:** matched no-image, raw-image, and compact language-native cue arms. The cue arm should use an established external tool or deterministic extractor and a fixed representation; it is a P²-style readout test, not a new renderer.
3. **Controls:** official labels unchanged; no option-order manipulation in the primary analysis; report the (B) prior explicitly; include image-swap or image-ablation requests if budget allows.
4. **Budget:** separately authorized, fixed, and recorded; no retries, no prompt tuning after inference, no sample replacement.
5. **Decision gate:** proceed to a strategic benchmark only if the cue/representation arm shows a preregistered, cluster-aware improvement over the no-image and raw-image arms. Otherwise stop the line.

A VS-Bench Kuhn pilot is a **second** option, not the first. It should use only the released eight-environment artifact, explicitly label itself VS-Bench-derived, and retain the 8-vs-10 limitation. It cannot repair the missing KAZ/MPE data or the missing text-only splits.

## 7. Host test-infrastructure note (separate from model results)

Prior local Windows pytest runs encountered `PermissionError: [WinError 5] Access is denied` for the system temp directory and `.pytest_tmp`. Targeted atomic tests passed **8/8** with `-p no:cacheprovider`. This is a **Windows host ACL/sandbox infrastructure issue**, not a model, benchmark, or inference failure, and it is not evidence for or against any result above. The Kaggle run itself completed without this issue. Do not conflate the two in future reports.

## 8. Artifact map

- Closure and decision packet: this document.
- BLINK protocol: `docs/BLINK_REBASELINE_PROTOCOL.md` (frozen before inference).
- BLINK results: `docs/BLINK_REBASELINE_RESULTS.md`.
- BLINK failure analysis: `docs/BLINK_FAILURE_ANALYSIS.md`.
- VS-Bench plan: `docs/VS_BENCH_REPRODUCTION_PLAN.md`.
- Literature audit: `docs/VISUAL_TOOL_REASONING_LITERATURE.md`.
- Atomic result: `docs/ATOMIC_VISUAL_GROUNDING_RESULTS.md` and `docs/ATOMIC_VISUAL_GROUNDING_NEXT_DECISION.md`.
- v2 result: `docs/VISUAL_RULE_INDUCTION_V2_RESULTS.md` and `docs/VISUAL_RULE_INDUCTION_V2_NEXT_DECISION.md`.
- Raw BLINK outputs: `results/blink_qwen7b_nf4_rebaseline_v1/run/`; official evaluator subset: `results/blink_qwen7b_nf4_rebaseline_v1/official_evaluator/`.
- Runnable notebook: `kaggle_stage/blink_qwen7b_nf4_rebaseline_v1_kernel/blink_qwen7b_nf4_rebaseline_v1.ipynb`.

## 9. Stop rule

Stop here. Do not resume v2, do not spend its 30 unused requests, do not launch another custom renderer, do not run VS-Bench inference, and do not merge automatically. Any next experiment requires a new protocol, a new budget, and explicit human authorization.

