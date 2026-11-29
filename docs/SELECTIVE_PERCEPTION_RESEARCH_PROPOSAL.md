# Selective Perception Research Proposal

Status: **proposal only**. No experiment in this document is authorized or executed. It is a follow-on design, contingent on the controlled representation pilot and a separate human GO.

Working title: **When Is a Perception Program Worth Calling? Uncertainty-Guided Selective Tool Use under a Matched Budget**

## 1. Motivation

P2 converts a dense perception-tool output into a compact text program, but it still assumes the tool is called. Always calling has three costs: specialist-tool compute, latency, and the risk of injecting wrong or irrelevant evidence. Never calling forgoes evidence on samples where the model is uncertain or visually under-specified. A useful system needs a **call policy**, not only a representation.

This proposal tests a deliberately simple policy: call the tool when the no-tool answer is uncertain. It does not introduce a learned router, a multi-step agent, reinforcement learning, or a new benchmark. The scientific question is whether a cheap uncertainty signal can allocate a fixed tool budget better than always, never, or random allocation.

## 2. Relationship to P2

The controlled pilot (`blink_representation_controlled_v1`) isolates the representation contrast R3 vs R2 at a fixed 192 requests. It deliberately does **not** test when to call. This proposal uses the same compact-program representation and treats invocation as the treatment.

If the pilot shows no R3 advantage over R2, selective invocation of R3 is still worth testing only if the tool itself helps on a subset. If the pilot shows R3 helps, selectivity asks whether the same gain can be obtained with fewer calls. Both paths require the tool-only baseline, because a program that already contains the answer makes VLM reasoning unidentifiable.

## 3. Hypotheses

- **H1 (efficiency):** at a matched average call budget, uncertainty-triggered invocation achieves higher accuracy than random invocation.
- **H2 (non-inferiority):** at 50% of the always-on budget, uncertainty-triggered invocation loses less than a preregistered margin (e.g. 3 percentage points) relative to always-on.
- **H3 (cost-adjusted):** uncertainty-triggered invocation has higher utility than always-on under a cost model that charges per tool call.
- **H4 (heterogeneity):** the benefit of invocation is larger on samples with low no-tool margin and on tasks where the tool is reliable; this is explanatory, not a new confirmatory claim.

Null outcomes are useful: if uncertainty is uninformative, a simple random or task-level policy may be preferable, and that is a practical finding.

## 4. Conditions

All conditions use the same base prompt, model, decoding, and compact-program representation. Only the invocation decision differs.

| Arm | Policy | Tool calls | Role |
| --- | --- | ---: | --- |
| N | Never call | 0 | Lower bound |
| A | Always call | 100% | P2-style upper baseline |
| R | Random call, rate matched to U | p | Allocation control |
| U | Uncertainty-triggered | p | Proposed policy |
| O | Oracle call | p or 100% | Non-deployable upper bound |

`p` is fixed before test evaluation (e.g. 25%, 50%, 75%) by calibrating the uncertainty threshold on a disjoint calibration split. R and U must have the same realized call count, not merely the same target rate. O may use gold labels to decide whether the tool would help; it is clearly labeled an upper bound and never compared as a deployable method.

No new agentic loop is introduced. The policy is a single pre-generation decision based on the no-tool answer distribution. There is no tool-selection menu, no iterative replanning, and no learned controller.

## 5. Uncertainty signals

Candidate signals, all computed from the no-tool forward pass only:

1. **Answer margin**: probability of the top label minus the second label, from the first generated label token or a constrained label scoring pass.
2. **Entropy** over the label distribution.
3. **Self-consistency**: disagreement across a small number of greedy or low-temperature samples. This costs extra VLM calls and must be charged to the budget; it is not free uncertainty.
4. **Prompt-level visual ambiguity**: image quality or marker visibility. This is not answer-dependent, but it risks becoming a proxy for task difficulty; treat it as a secondary signal only.

Primary signal: answer margin. It is cheap (one forward pass), deterministic, and does not require sampling. Self-consistency is a secondary comparison with its extra calls included in the cost accounting.

The threshold is chosen on a calibration split to achieve the target call rate, not tuned on test outcomes. If the margin distribution is poorly calibrated, report that as a result; do not switch signals after seeing test accuracy.

## 6. Data and split

Source: official BLINK validation, same revision `a3666eb249237ba3d5eca8db21176cc47967e040`. The current 48-sample packet is too small and already used for the representation pilot; it cannot serve as confirmatory evidence for selectivity.

Proposed split:

- **Calibration**: 40% of a fresh, cluster-disjoint frame, used only to fit the threshold and, if needed, a task-level prior.
- **Test**: 60%, untouched until the threshold and analysis plan are frozen.
- **Task coverage**: Object Localization and Semantic Correspondence first; add tasks only after tool provenance is stable and the per-task tool-only baseline is defined.

Sampling excludes every ID and image cluster used in the representation pilot and the earlier BLINK baseline. Exact native-position balance is maintained within task, or the imbalance is modeled explicitly. The split is by image cluster, not by row, to avoid near-duplicate leakage.

### 6.1 Sample size

The 48-sample pilot can estimate discordance and variance, not a confirmatory effect. For planning, a paired design detecting a 10-point difference with 20% discordance at 80% power needs roughly 160 pairs; detecting 5 points needs roughly 630. A realistic confirmatory target is **300-600 test pairs per task**, depending on the observed discordance and the smallest effect of interest. These are planning approximations, not promises; the final number must be computed from pilot variance and the chosen margin.

At 400 test pairs and five arms, the VLM request count is 2,000 plus calibration and any self-consistency calls. That is a separate budget, not part of the current 192-request cap. It requires explicit approval and cannot be inferred from this document.

## 7. Outcomes and metrics

Primary: accuracy on the test split at a matched call rate, U vs R; and U vs A non-inferiority at half budget.

Secondary:

- accuracy vs call rate curve for U and R;
- area under the accuracy-cost curve;
- calls per sample, total tool calls, tool runtime, VLM runtime;
- utility = accuracy - lambda x normalized cost, with lambda sensitivity;
- selective risk and coverage: accuracy on called vs not-called samples;
- per-task and per-signal breakdowns;
- invalid-response rate;
- tool-only accuracy and the fraction of cases where the tool answer equals the model answer.

Report paired transitions and cluster-aware bootstrap confidence intervals. Use exact McNemar for paired accuracy. For non-inferiority, preregister the margin and use a one-sided interval; do not reinterpret a non-significant difference as equivalence.

Cost must include tool forward passes, raster/program construction, and any extra VLM calls for uncertainty. A policy that spends two VLM calls to decide whether to spend one tool call is not free.

## 8. Leakage and validity threats

- Threshold fitted on calibration only; test labels never used for triggering.
- Random arm uses a precommitted seed and the same realized call count as U.
- Oracle is labeled non-deployable and excluded from deployable rankings.
- No answer-dependent tool selection, no per-sample prompt edits, no gold boxes or labels in the program.
- Image clusters, not rows, define the split; near-duplicate images are excluded across splits.
- Tool outputs are cached by image hash, but cache hits are still charged as calls in the accounting (or the cost model explicitly distinguishes cache hits).
- If the tool is wrong, selective invocation can hurt. Report harm rate, not only mean accuracy.
- The uncertainty signal may correlate with answer position or option count. Check calibration by task and native label; do not let a constant-label prior drive the trigger.

## 9. Related-literature audit

No novelty claim is made until a systematic audit is complete. The audit must cover:

- perception-program and visual-tool reasoning work, including P2 and its cited baselines;
- selective prediction, abstention, and uncertainty-guided computation;
- adaptive tool use and budgeted visual reasoning;
- cost-aware evaluation and accuracy-cost curves;
- BLINK task-specific tool pipelines and their failure modes.

Search sources: arXiv, CVF Open Access, ACL Anthology, NeurIPS/ICLR/ICML proceedings, and the cited-reference graph of P2. Keywords: perception programs, visual tool reasoning, selective tool invocation, uncertainty-guided tool use, budgeted visual reasoning, adaptive computation, cost-aware VLM evaluation. Inclusion criteria: peer-reviewed or arXiv work with a measurable accuracy/cost trade-off; exclusion: pure prompt engineering without a budget. The output is a matrix of method, signal, budget, tasks, and evidence, plus an explicit list of what this proposal does **not** claim.

If the audit finds a paper that already tests uncertainty-triggered P2 invocation on BLINK, this proposal becomes a replication or an extension, not a novel contribution.

## 10. Risks

| Risk | Mitigation |
| --- | --- |
| Uncertainty is uninformative | Report the call-rate curve and random control; a null is a result |
| Tool errors dominate | Report tool-only accuracy and harm rate; do not hide them in the average |
| Threshold overfits calibration | Freeze threshold, use cluster-disjoint test, report sensitivity |
| Cost model is arbitrary | Report raw accuracy, calls, runtime, and a lambda sensitivity curve |
| Too many requests | Stage gates; cap each stage; no paid GPU |
| Task imbalance | Stratify by task and native label; report per task |
| Novelty already exists | Literature audit before any claim |

## 11. Staged plan

1. **CPU literature and design audit** (no GPU): finalize signals, split, cost model, and power calculation.
2. **Tool provenance gate**: reuse the controlled pilot package; no new tool execution without approval.
3. **Calibration run**: fresh calibration split, fit threshold, freeze analysis code.
4. **Pilot selectivity run**: small test subset to estimate discordance and runtime; no confirmatory claim.
5. **Confirmatory run**: only after a written GO, with a frozen manifest and request cap.
6. **Analysis and release**: code, manifests, per-sample outputs, cost table, negative results included.

Each stage stops for human review. No stage automatically launches the next.

## 12. Non-goals

- No training, fine-tuning, RL, or learned router.
- No new agentic policy or multi-step tool loop.
- No custom renderer, model scaling, or prompt-tuning loop.
- No paid GPU, no VS-Bench inference, no modification of historical experiments.
- No claim that selective invocation is novel before the audit.

## 13. Deliverables if approved

- `docs/SELECTIVE_PERCEPTION_PROTOCOL.md` with frozen split and thresholds.
- A CPU packet with manifests, calibration code, and synthetic dry run.
- A tool-package provenance report.
- A staged Kaggle proposal marked `NOT_RUN` until approval.
- Final results with accuracy, calls, cost, CIs, and all negative outcomes.

## 14. Current status

**Not started.** No data split, threshold, model call, tool call, or GPU run exists for this proposal. It is included to separate the near-term representation pilot from the longer-term selectivity question, and to prevent the representation pilot from being overinterpreted as evidence about when to call a tool.
