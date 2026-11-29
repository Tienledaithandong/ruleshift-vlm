# RuleShift-VLM

**Completed exploratory research on adaptive vision-language agents, multimodal reasoning, and budget-constrained perception.**

> **Project Status: Completed and Closed**
>
> This repository archives a completed exploratory research project. The investigation is closed: no further experiments, feature development, or active maintenance are planned. The scientific outcome is a **NO-GO** for the investigated RuleShift-VLM and BLINK-SC compact-cue approach. The code and records are preserved for reproducibility and reference.

- **Repository:** https://github.com/Tienledaithandong/ruleshift-vlm
- **Final research report:** [`docs/FINAL_RESEARCH_REPORT.md`](docs/FINAL_RESEARCH_REPORT.md)
- **Archive index:** [`docs/RESEARCH_ARCHIVE_INDEX.md`](docs/RESEARCH_ARCHIVE_INDEX.md)
- **Closure notice:** [`docs/PROJECT_CLOSURE_2026-11-29.md`](docs/PROJECT_CLOSURE_2026-11-29.md)
- **Final archive tag:** `v1.0-research-archive`
- **Status:** completed exploratory research; negative/inconclusive result; archived

---

## 1. Overview

RuleShift-VLM began as an investigation of whether a frozen vision-language model (VLM) could act as an adaptive agent when hidden environment dynamics change without warning. The intended agent would decide when to spend perception budget on probes, when to commit to an action, and how to use structured counterfactual reasoning to reduce decision regret.

The project ultimately narrowed from that broad closed-loop question to a controlled, offline study on BLINK semantic correspondence. The final experiment asked whether a compact, frozen DIFT-derived text cue added to two original images improves a frozen Qwen2.5-VL-7B model's exact-answer accuracy relative to the same images without the cue.

The final experiment completed successfully as an engineering run: 72 of 72 authorized requests completed, with zero retries, zero failed generations, and 72 valid strict-format outputs. The scientific result was negative/inconclusive for the compact-cue intervention:

- The compact-cue arm (R3) scored **9/24 (37.50%)**.
- The matched image-only arm (R1) scored **6/24 (25.00%)**.
- The point difference was **+3/24 (+12.5 percentage points)**, but the exact two-sided McNemar test gave **p = 0.453125** and the paired 95% bootstrap interval was **-8.33 to +33.33 points**.
- The frozen DIFT tool-only baseline scored **14/24 (58.33%)**. R3 was **5/24 below DIFT** (p = 0.125, interval **-41.67 to 0.00 points**).
- A retrospective DIFT-or-R3 selection oracle reached **15/24 (62.50%)**, only **+1/24 (+4.17 points)** above DIFT alone.

The project therefore closes with a **NO-GO** decision for the investigated approach. This is not a claim that the model is incapable, that compact representations are generally ineffective, or that DIFT and VLMs are equivalent. The study was a 24-sample development design and does not support population-level or general-capability conclusions.

---

## 2. Research motivation

Frozen VLMs are attractive as perception-heavy agents because they can interpret images without task-specific training. In dynamic environments, however, perception itself has a cost: an agent may need to probe before committing, and the value of a probe depends on what the agent already believes about the hidden state.

The original research program combined three ideas:

1. **Belief-state planning:** maintain uncertainty over hidden dynamics and choose actions that are informative as well as rewarding.
2. **Budget-aware perception:** treat visual evidence acquisition as a resource-constrained decision rather than an unconditional preprocessing step.
3. **Structured counterfactual reasoning:** ask the model to compare candidate outcomes before committing, instead of emitting an immediate action.

The program tested several partial proxies for this agenda. None was a complete closed-loop RGB RuleShift experiment. The final compact-cue study isolated one narrower question: whether a specialist tool's output, compressed into a language-native cue, adds usable evidence beyond the original images.

---

## 3. Research questions

### 3.1 Program question

> When hidden environment dynamics change without warning, do frozen vision-language agents choose probes whose control value justifies their cost, and can structured counterfactual outcome reasoning reduce probe-decision regret and improve closed-loop return without access to the environment's generative model?

**Status:** not fully answered. No real closed-loop RGB RuleShift experiment with the frozen model was completed.

### 3.2 Final experiment question

> Among 24 approved BLINK semantic-correspondence samples, does adding a compact, frozen DIFT-derived text cue to the same two original images change the frozen model's exact-answer accuracy relative to the matched image-only arm?

**Status:** investigated and completed. The compact cue did not demonstrate a statistically reliable or practically sufficient advantage.

### 3.3 Secondary questions

| Question | Status |
|---|---|
| Does the image-only arm improve over text-only? | Tested; both scored 6/24, with opposite two-sample replacements. |
| Does the compact-cue arm improve over the frozen DIFT baseline? | Tested; R3 was 5/24 below DIFT in point accuracy. |
| Which DIFT errors does the cue correct, and which correct DIFT answers does it corrupt? | Tested; 1/10 corrected, 6/14 corrupted. |
| Does the cue recover answers DIFT ranked third or fourth? | Tested; 0/5 recovered. |
| Is the cue used for reasoning or merely top-1 copying? | Tested; 8 of 9 R3 correct answers were exact DIFT top-1 copies. |
| Does a compact cue justify its cost? | Analyzed; no demonstrated accuracy justification. |
| What about the original dense-versus-compact representation question? | Not answered; the R2/R3 G2 run failed technically. |
| Does the broad RuleShift closed-loop approach work? | Not tested to completion. |

---

## 4. Methodology

### 4.1 Final study design

| Component | Design |
|---|---|
| Task | BLINK semantic correspondence, 24 approved development samples |
| Samples | `brc-sc-01` through `brc-sc-24`; six correct answers at each of A, B, C, D |
| Arms | R0 text-only; R1 two original images; R3 two images plus compact DIFT cue |
| Excluded arm | R2 dense tool visualization; excluded after its three-image workload exceeded T4 memory |
| Model | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Quantization | NF4 double quantization, FP16 compute, SDPA, greedy decoding |
| Output contract | Exactly one option label in parentheses; `max_new_tokens=8` |
| Requests | One frozen 72-row sample-major manifest; 24 samples x 3 arms |
| Retries | None; every attempt recorded and fsynced before generation |
| Scoring | Exact match against frozen evaluator answers, used only after generation |

The primary estimand was the paired difference:

`Delta = (1/24) * sum_i (Y_R3_i - Y_R1_i)`

where `Y` is 1 only when the generated option exactly matches the frozen answer.

### 4.2 Analysis

- Per-arm accuracy with Wilson 95% score intervals.
- Exact two-sided McNemar tests for paired comparisons.
- Paired bootstrap with 100,000 percentile samples and seed `20261129`.
- Both-correct, arm-only, and both-wrong transition counts.
- DIFT correction, corruption, maintenance, top-1/top-2 agreement, and rank recovery.
- Answer-position distributions and per-position accuracy.
- Input, visual, and output token counts; latency; GPU active time; peak allocated and reserved VRAM.
- P95 latency uses the empirical order statistic, not interpolation.

### 4.3 Evidence discipline

- The runner did not read reference answers during generation.
- Prompts were inherited byte-for-byte from approved G1 records; no prompt tuning was performed.
- The final run used one frozen manifest and one model revision.
- No failed stage was retried to manufacture a positive result.
- Technical failures are reported separately from scientific failures.
- The DIFT baseline was preserved, not rerun or tuned against the final sample.

---

## 5. Research journey

The project moved through a sequence of narrowing feasibility and diagnostic stages. Earlier stages used different interfaces and are **not pooled** with the final accuracy estimate.

| # | Stage | What happened | Disposition |
|---:|---|---|---|
| 1 | Research framing and CPU harness | Consolidated the RuleShift problem, public-only selector, and CPU-first evaluation harness. | Completed foundation |
| 2 | Archived Qwen2.5-VL-3B P1 pilot | 27 requests produced 81 decisions through caching; all 81 selected `PROBE_RED`. | Historical pilot only |
| 3 | VLM decision smoke (A1) | 12 of 48 authorized requests; all 12 valid and all `COMMIT`; the non-constant-action gate failed. | Negative; stopped |
| 4 | Prompt/belief diagnostic | 48/48 requests across four arms; all valid and all `COMMIT`; visual-smoke gate failed. | Negative; stopped |
| 5 | 7B BF16 capacity feasibility | Two setup attempts found a 15.636 GB T4 below the preregistered 19 GiB floor; zero 7B requests. | Technical/resource stop |
| 6 | NF4 capacity feasibility | 60/60 requests across 3B and 7B; 12/12 controls passed; every benchmark response selected `COMMIT`. | Negative; direct-action line closed |
| 7 | Structured counterfactual | A deterministic public parser reached 12/12 on the proposed task before inference, leaving no decision role for a VLM arm. | Stopped before VLM inference |
| 8 | Visual rule induction v2 | 6/36 positive-control requests attempted; 0/6 valid structured outputs; 30 requests unused. | Scientific/interface gate failure |
| 9 | Atomic visual grounding | 18/18 requests valid; visual exact 9/12, both-correct pairs 3/6, object role 2/4. | Preregistered gates failed |
| 10 | BLINK re-baseline | 120/120 requests; visual 32/60 vs matched text-only 25/60; +7/60, p = 0.1185. | Completed; descriptive only |
| 11 | DIFT SC-only G1 | DIFT completed all 24 samples; tool-only 14/24; no VLM request. | Positive specialist-tool baseline |
| 12 | BLINK SC G2 representation run | 3 attempts, 2 completed; R2 hit CUDA OOM at the third request; 93 unstarted; no R2/R3 response. | Technical failure; question unanswered |
| 13 | Compact-cue final run | 72/72 requests; R0 6/24, R1 6/24, R3 9/24; primary result non-significant. | Negative/inconclusive; NO-GO |

### 5.1 What the journey established

- The harness can execute a frozen, auditable multi-arm VLM study with strict output validation and no retry path.
- The 3B direct-action interface repeatedly collapsed to a constant action; this was a behavioral result, not a parser failure.
- The 7B BF16 capacity question could not be tested on the available T4.
- NF4 made 7B inference feasible, but the direct-action benchmark still collapsed to `COMMIT`.
- Formatting validity is not semantic competence: the atomic study produced valid outputs while failing object-role and pair-consistency gates.
- BLINK's matched image-only advantage was positive but not confirmatory, and a strong answer-position prior was present.
- DIFT was a strong tool-only baseline on the 24 SC samples.
- The compact cue changed some answers but did not show incremental reasoning over DIFT; most of its correct answers copied DIFT's top-1.

---

## 6. Final experimental results

### 6.1 Headline accuracy

| Method | Correct / 24 | Accuracy |
|---|---:|---:|
| Text-only VLM | 6 | 25.00% |
| Raw-image VLM | 6 | 25.00% |
| Compact-cue VLM | 9 | 37.50% |
| DIFT specialist tool | 14 | 58.33% |
| Retrospective DIFT-VLM selection oracle | 15 | 62.50% |

The oracle is a **retrospective fixed-prediction upper bound** computed after seeing both methods' outcomes. It is not a deployable method, not a learned router, and not evidence that a selection policy can be trained from these data.

### 6.2 Primary comparison: compact cue vs raw images

| Quantity | Value |
|---|---:|
| R1 correct | 6/24 (25.00%) |
| R3 correct | 9/24 (37.50%) |
| Difference, R3 minus R1 | +3/24 = +12.50 percentage points |
| Both correct | 4 |
| R1-only correct | 2 (`brc-sc-01`, `brc-sc-22`) |
| R3-only correct | 5 (`brc-sc-02`, `brc-sc-07`, `brc-sc-08`, `brc-sc-11`, `brc-sc-23`) |
| Neither correct | 13 |
| Discordant pairs | 7 |
| Exact two-sided McNemar p | 0.453125 |
| Paired bootstrap 95% CI | -8.33 to +33.33 percentage points |

The point estimate is positive, but the p-value is not small and the interval includes zero. The result is **not statistically reliable** at this sample size, and it is **not evidence of equivalence**.

### 6.3 Compact cue vs DIFT

| Quantity | Value |
|---|---:|
| R3 correct | 9/24 (37.50%) |
| DIFT correct | 14/24 (58.33%) |
| Difference, R3 minus DIFT | -5/24 = -20.83 percentage points |
| Exact two-sided McNemar p | 0.125 |
| Paired bootstrap 95% CI | -41.67 to 0.00 percentage points |
| DIFT errors corrected by R3 | 1/10 |
| DIFT-correct predictions corrupted by R3 | 6/14 |
| DIFT rank-3/4 answers recovered by R3 | 0/5 |
| Agreement with DIFT top-1 | 14/24 (58.33%) |
| Agreement with DIFT top-2 | 19/24 (79.17%) |

The interval reaches zero, so the data do not establish an inferiority effect. The point estimate is nevertheless below DIFT, and the reasoning decomposition is unfavorable: the cue corrects one DIFT error while corrupting six correct DIFT predictions, and it recovers none of the five answers DIFT ranked third or fourth.

### 6.4 DIFT and VLM complementarity

| DIFT | R3 | Count | Interpretation |
|---|---|---|---:|
| Correct | Correct | 8 | shared successes |
| Correct | Wrong | 6 | DIFT-only successes; R3 corrupted them |
| Wrong | Correct | 1 | R3-only success (`brc-sc-02`) |
| Wrong | Wrong | 9 | shared failures |

Eight of R3's nine correct answers are exact DIFT top-1 copies. One is the candidate DIFT ranked second. **No R3 correct answer required rejecting DIFT's top-1 and recovering a rank-3 or rank-4 candidate.** Agreement is recorded as agreement, not as additional reasoning.

### 6.5 Answer-position behavior

No VLM arm predicted A on any of the six A-correct samples. This is a descriptive property of this 24-sample run; it is not a general claim about the model's position bias.

### 6.6 Execution validity and cost

| Item | Result |
|---|---:|
| Authorized / attempted / completed | 72 / 72 / 72 |
| Failed generation attempts | 0 |
| Automatic retries | 0 |
| Valid outputs | 72/72 |
| Strict-format outputs | 72/72 |
| Output tokens per response | 3 for every response |
| Truncated responses | 0 |
| R2 executed | No |
| DIFT rerun | No |

Compute for the final run: **456.76020915 GPU-active seconds**; **558.837767676 runner wall seconds**; **712.920079438 kernel wall seconds**; **1,425.840158876 dual-host bound seconds**. The frozen budget was **7,200 device-seconds**, corresponding to **7.76% / 9.90% / 19.80%** shares for the three accounting views. Full accounting is in the [final report](docs/FINAL_RESEARCH_REPORT.md).

---

## 7. Key findings

1. **Direct-action VLM behavior collapsed to a constant action.** Across A1 (12/12), prompt/belief (48/48), and NF4 benchmark responses (48/48), the 3B model selected `COMMIT`. This is a scientific/behavioral result, not a load or parser failure.
2. **Valid formatting does not imply semantic grounding.** The atomic diagnostic achieved 18/18 valid outputs but failed exact-answer, pair-consistency, and object-role gates.
3. **The 7B BF16 capacity hypothesis was not testable on the available hardware.** The T4 was below the preregistered memory floor, so zero 7B BF16 requests were made.
4. **NF4 enabled 7B inference but did not rescue the direct-action interface.** Controls passed, but every benchmark response still selected `COMMIT`.
5. **BLINK re-baseline showed a positive but non-confirmatory visual advantage.** Visual 32/60 vs text-only 25/60; +11.67 points; 95% interval 0 to +23.33; p = 0.1185. A strong second-option prior was present.
6. **DIFT was a strong tool-only baseline on the final sample.** 14/24 (58.33%), one-sided binomial p = 0.000523 against 0.25 chance.
7. **The compact cue produced a positive point estimate but no reliable gain.** +3/24 over raw images, p = 0.453125, interval crossing zero.
8. **The compact cue did not demonstrate incremental reasoning over DIFT.** 1/10 errors corrected, 6/14 correct predictions corrupted, 0/5 rank-3/4 recoveries, and 8/9 correct answers copied DIFT top-1.
9. **The selection oracle offers no practical basis for a router.** It improves only 1/24 over DIFT and is retrospective.
10. **The dense-versus-compact question remains unanswered.** R2/R3 G2 failed technically; no R2 or R3 response exists from that run.
11. **The broad RuleShift closed-loop question remains unanswered.** No real RGB closed-loop experiment with the frozen model was completed.

---

## 8. Technical contributions

This project did **not** produce a successful novel method. Its reusable contributions are infrastructure, evidence, and process:

- A frozen, hash-verified request manifest and one-shot runner with pre-generation attempt logging.
- A no-retry execution path that distinguishes authorized, attempted, completed, and failed requests.
- Strict output-contract validation and token accounting for multi-arm VLM studies.
- A paired analysis implementation covering Wilson intervals, exact McNemar tests, paired bootstrap intervals, transition decomposition, and DIFT rank analysis.
- A checksum and packaging-correction pattern that separates downloaded metadata from corrected local records.
- A documented negative result with preserved raw responses, attempt records, predictions, and execution summaries.
- A reproducible CPU test suite for the non-GPU portions of the harness.

The code is a research harness, not a production router, not a trained system, and not an authorization for another run.

---

## 9. Repository structure

```text
.
├── configs/                  Frozen model and experiment configurations
├── data/                     Small documentation only; external/public data are not committed
├── docs/                     Protocols, reports, analyses, closure, and archive index
│   ├── FINAL_RESEARCH_REPORT.md
│   ├── RESEARCH_ARCHIVE_INDEX.md
│   └── PROJECT_CLOSURE_2026-11-29.md
├── kaggle/                   Legacy kernels and the final compact-cue kernel snapshot
│   └── final_blink_sc_compact_cue/
├── notebooks/                Kaggle notebook skeleton
├── prototypes/               Early prototype code
├── reports/                  Small reference/generated artifacts
├── research/                 Literature matrix and research references
├── scripts/                  Builders, preflights, runners, and analyses
├── src/ruleshift/            Python package: agents, evaluators, environment, selectors
├── tests/                    CPU regression tests
├── pyproject.toml            Package metadata and test configuration
├── requirements.lock         Frozen runtime requirements
└── uv.lock                   Resolved development environment
```

Large run packets, datasets, model weights, and generated outputs are intentionally kept out of Git. They remain in the local workspace and are described, with hashes and availability limits, in the [archive index](docs/RESEARCH_ARCHIVE_INDEX.md).

---

## 10. Reproducibility

### 10.1 Environment

- Python **3.11 to 3.13**
- CPU-first harness; no GPU is required for the core tests
- VLM runtime pins (historical final run): Transformers 4.57.6, bitsandbytes 0.50.2, Accelerate 1.10.1, torch 2.11.0+cu130, CUDA 13.0

Install the development environment:

```bash
python -m pip install -e ".[dev]"
```

Run the CPU regression suite from the repository root:

```bash
python -m pytest -q
```

Run the historical preflight (CPU only; it prints `NO-GO` and is not an invitation to launch a run):

```bash
python scripts/preflight.py
```

### 10.2 Evidence to inspect

- [Final research report](docs/FINAL_RESEARCH_REPORT.md) — authoritative conclusions, chronology, results, provenance audit, compute ledger.
- [Final compact-cue results](docs/BLINK_SC_COMPACT_CUE_RESULTS.md) — execution and accuracy.
- [Paired analysis](docs/BLINK_SC_COMPACT_CUE_PAIRED_ANALYSIS.md) — exact tests and intervals.
- [Failure analysis](docs/BLINK_SC_COMPACT_CUE_FAILURE_ANALYSIS.md) — per-sample failures and copying behavior.
- [Cost analysis](docs/BLINK_SC_COMPACT_CUE_COST_ANALYSIS.md) — token, latency, GPU, and cost accounting.
- [Protocol](docs/BLINK_SC_COMPACT_CUE_PROTOCOL.md) and [feasibility](docs/BLINK_SC_COMPACT_CUE_FEASIBILITY.md) — frozen design and prerequisites.
- [BLINK re-baseline results](docs/BLINK_REBASELINE_RESULTS.md) — 60-sample visual/text comparison.
- [DIFT and VLM complementarity](docs/FINAL_RESEARCH_REPORT.md#7-dift-and-vlm-complementarity).
- [Artifact index](docs/RESEARCH_ARCHIVE_INDEX.md) — local and remote artifact locations, checksums, branches, and licensing.

### 10.3 What can and cannot be reproduced

**Can be reproduced locally:** the CPU test suite, the analysis code on preserved prediction records, checksum verification of the frozen packet, and inspection of the final reports.

**Cannot be reproduced end-to-end from this repository alone:** the final GPU run requires the BLINK images, the frozen model checkpoint, Kaggle's T4 environment, and the preserved 72-row packet. Those large or restricted artifacts are not committed. No rerun is authorized under the project's hard stop.

**Historical run URL:** https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1

### 10.4 Known integrity notes

- The final packet checksum manifest is 1,971 bytes with 21 entries; all 21 verified at archival time.
- The run checksum manifest has 14 entries; all 14 verified.
- `AUTHORIZATION.json` contains an assistant-generated 63-character checksum literal that is not a valid SHA-256. The independently computed 64-character digest of the manifest is recorded in the final report and archive index. The original record was **not edited**.
- The Kaggle wrapper wrote checksums before finalizing `KAGGLE_SUMMARY.json`; the downloaded metadata is stale, while the raw scientific records are unchanged. A local `PACKAGING_CORRECTION.json` documents the mismatch.

---

## 11. Limitations

1. **Small development sample.** The final study used 24 BLINK semantic-correspondence samples. It is not powered for a confirmatory claim and cannot support population-level estimates.
2. **Single model and quantization.** The study used one Qwen2.5-VL-7B checkpoint under NF4. It does not establish general VLM behavior.
3. **No full-precision comparison.** The causal effect of NF4 was not tested.
4. **Bundled manipulation.** R3 changes the evidence supplied to the model, not merely the serialization of a dense map. The study cannot isolate a compact-versus-dense representation effect.
5. **R3 versus R2 unanswered.** The G2 run failed technically; no R2 or R3 response exists from it.
6. **DIFT baseline limitations.** The baseline was cached and not rerun. Its public checkpoint mirror is not cryptographically proven identical to the gated official checkpoint.
7. **Oracle is retrospective.** The 15/24 selection result is a fixed-prediction upper bound, not a deployable method.
8. **No closed-loop RGB test.** The broad RuleShift program question remains unanswered.
9. **Technical failures remain.** The 7B BF16 hardware stop and the G2 CUDA OOM explain missing evidence; neither is converted into a positive result.
10. **Provenance is not cryptographically human-signed.** Authorization records are assistant-generated; the audit records that limitation.
11. **No exact P² reproduction.** The compact-cue work is a partial/adapted representation contrast, not an exact reproduction of the P² paper.
12. **No causal claim about compact cues generally.** A null/inconclusive result on this sample does not establish equivalence or general ineffectiveness.
13. **Windows test limitation.** Some tests that rely on pytest's `tmp_path` can be blocked by a local Windows ACL issue; the final archive reports the observed result rather than claiming an unverified pass.

---

## 12. Final decision

**Decision: NO-GO. Close the current RuleShift-VLM and BLINK-SC compact-cue research line.**

Reasons:

1. The compact cue's primary gain over the matched image-only arm is not statistically reliable at n = 24.
2. The compact cue is below the frozen DIFT tool-only baseline in point accuracy and does not repair DIFT's errors at a useful rate.
3. The reasoning decomposition is unfavorable: 1/10 DIFT errors corrected, 6/14 correct DIFT predictions corrupted, and 0/5 rank-3/4 recoveries.
4. Eight of nine R3 correct answers are exact DIFT top-1 copies, so the experiment does not demonstrate incremental reasoning.
5. The perfect-selection oracle offers only 1/24 over DIFT on this fixed sample; there is no basis for an arbitration policy.
6. Earlier direct-action, v2, atomic, and G2 stages already failed their technical or scientific gates; the compact cue does not reverse that pattern.

The original dense-versus-compact representation question remains unanswered because R2/R3 did not complete. The broad RuleShift closed-loop question also remains unanswered. Neither gap is a reason to run another experiment under the current line.

**Hard stop:** no further VLM requests, specialist-tool runs, GPU usage, benchmark creation, model scaling, prompt tuning, training, routing policy, credential creation, automatic merge, or follow-up implementation. Any future work would require a new protocol, a new budget, fresh samples, and separate explicit human authorization.

### 12.1 How to read this archive

| Category | Examples |
|---|---|
| **Completed experiments** | Final 72/72 compact-cue run; BLINK re-baseline 120/120; DIFT G1 14/24; NF4 60/60; atomic 18/18 |
| **Negative results** | Direct-action collapse to `COMMIT`; v2 positive-control failure; compact cue failing to show incremental utility |
| **Inconclusive results** | R3 vs R1; R3 vs DIFT; BLINK visual vs text; broad RuleShift utility |
| **Technical failures** | 7B BF16 hardware stop; G2 R2 CUDA OOM; packaging failures; checksum metadata mismatch |
| **Never tested** | Real closed-loop RGB RuleShift; R3 vs R2; full-precision NF4 comparison; exact P² reproduction |

---

## 13. Acknowledgments and citations

This archive builds on public research and tooling. The project does not redistribute model weights or benchmark images; upstream licenses and access conditions continue to apply.

### BLINK

> Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A. Smith, Wei-Chiu Ma, and Ranjay Krishna. **BLINK: Multimodal Large Language Models Can See but Not Perceive.** ECCV 2024. [arXiv:2404.12390](https://arxiv.org/abs/2404.12390)

Dataset revision used in this project: `a3666eb249237ba3d5eca8db21176cc47967e040`. The BLINK dataset is distributed under Apache-2.0 terms; images remain subject to the upstream release.

### DIFT

> Luming Tang, Menglin Jia, Qianqian Wang, Cheng Perng Phoo, and Bharath Hariharan. **Emergent Correspondence from Image Diffusion.** NeurIPS 2023. [arXiv:2306.03881](https://arxiv.org/abs/2306.03881)

Implementation: [`Tsingularity/dift`](https://github.com/Tsingularity/dift), commit `9421eb2034396c5b66f1aff37f03e540c264e52f`, MIT license. The project used a public Stable Diffusion 2.1 component mirror; that mirror is not cryptographically proven identical to the gated official checkpoint.

### Qwen2.5-VL

> Qwen Team. **Qwen2.5-VL Technical Report.** 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)

Model: [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, Apache-2.0 license.

### P²

> Muhammad Kamran Janjua, Hugo Silva, Di Niu, and Bahador Rashidi. **Don't Show Pixels, Show Cues: Unlocking Visual Tool Reasoning in Language Models via Perception Programs.** CVPR 2026. [arXiv:2604.12896](https://arxiv.org/abs/2604.12896)

Reference implementation: [`AISmartPerception/perception-programs`](https://github.com/AISmartPerception/perception-programs), commit `887eb0b21ec8ba88954ce7624e26559e148f2336`, MIT license. This project is a partial/adapted representation contrast, **not** an exact P² reproduction.

### Infrastructure

Kaggle provided the Tesla T4 execution environment used for the historical GPU runs. No external funding is reported. All scientific reports in this archive are in English.

---

## 14. Project status and closing statement

**Status:** completed exploratory research; archived; no active maintenance.

**Scientific outcome:** NO-GO for the investigated RuleShift-VLM and BLINK-SC compact-cue approach under the evaluated configurations.

**What is preserved:** code, tests, protocols, reports, raw response records, attempt logs, predictions, checksum manifests, and the final research report.

**What is not claimed:** a successful novel method, a general model incapability result, statistical equivalence, a deployable router, or a completed closed-loop RuleShift system.

**What remains open:** the dense-versus-compact representation question and the broad RuleShift closed-loop question. Neither is authorized for follow-up under this project.

> RuleShift-VLM represents a completed chapter of my research journey. Although the investigated approaches did not produce the intended methodological improvement, the project provided valuable experience in hypothesis-driven experimentation, multimodal reasoning, reproducibility, and evidence-based research decisions.
>
> The repository is preserved as a research archive, including its positive findings, negative results, technical failures, and unresolved questions.
>
> Future research will continue in separate repositories.
>
> **This project is concluded.**
