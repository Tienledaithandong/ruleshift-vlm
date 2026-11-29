# RuleShift-VLM Research Archive Index

**Status:** completed exploratory research; project closed.  
**Final scientific decision:** **NO-GO** for the investigated RuleShift-VLM and BLINK-SC compact-cue approach under the evaluated configurations.  
**Archive tag:** `v1.0-research-archive`  
**Authoritative report:** [`FINAL_RESEARCH_REPORT.md`](FINAL_RESEARCH_REPORT.md)  
**Closure notice:** [`PROJECT_CLOSURE_2026-11-29.md`](PROJECT_CLOSURE_2026-11-29.md)

This index records what was completed, what failed, what remains unanswered, where the evidence lives, and what was not published. It does not convert a negative or inconclusive result into a positive one.

---

## 1. Final decision

The final 24-sample BLINK semantic-correspondence study compared text-only (R0), two-image (R1), and two-image-plus-compact-DIFT-cue (R3) arms of a frozen Qwen2.5-VL-7B-Instruct model under NF4.

| Method | Correct / 24 | Accuracy |
|---|---:|---:|
| Text-only VLM (R0) | 6 | 25.00% |
| Raw-image VLM (R1) | 6 | 25.00% |
| Compact-cue VLM (R3) | 9 | 37.50% |
| DIFT specialist tool | 14 | 58.33% |
| Retrospective DIFT–VLM selection oracle | 15 | 62.50% |

Primary comparison, R3 vs R1: **+3/24 = +12.50 percentage points**, exact two-sided McNemar **p = 0.453125**, paired 95% bootstrap CI **-8.33 to +33.33 points**. The result is not statistically reliable and is not evidence of equivalence.

R3 vs DIFT: **-5/24 = -20.83 points**, **p = 0.125**, CI **-41.67 to 0.00 points**. R3 corrected **1/10** DIFT errors, corrupted **6/14** correct DIFT predictions, recovered **0/5** rank-3/4 answers, and copied DIFT top-1 on **8 of its 9** correct answers. The oracle is retrospective and adds only **1/24** over DIFT.

**Decision:** close the line. No further VLM requests, specialist-tool runs, GPU usage, prompt tuning, training, benchmark creation, model scaling, or follow-up implementation under this project.

---

## 2. Status by category

### 2.1 Completed experiments

| Experiment | Result | Report |
|---|---|---|
| Final compact-cue scientific run | 72/72 completed; R0 6/24, R1 6/24, R3 9/24 | [`BLINK_SC_COMPACT_CUE_RESULTS.md`](BLINK_SC_COMPACT_CUE_RESULTS.md) |
| Final paired analysis | p = 0.453125; CI -8.33 to +33.33 | [`BLINK_SC_COMPACT_CUE_PAIRED_ANALYSIS.md`](BLINK_SC_COMPACT_CUE_PAIRED_ANALYSIS.md) |
| Final failure analysis | 1/10 corrected; 6/14 corrupted; 0/5 rank-3/4 | [`BLINK_SC_COMPACT_CUE_FAILURE_ANALYSIS.md`](BLINK_SC_COMPACT_CUE_FAILURE_ANALYSIS.md) |
| Final cost analysis | 456.76020915 GPU-active seconds; 7,200 s budget | [`BLINK_SC_COMPACT_CUE_COST_ANALYSIS.md`](BLINK_SC_COMPACT_CUE_COST_ANALYSIS.md) |
| BLINK re-baseline | 120/120; visual 32/60, text 25/60, p = 0.1185 | [`BLINK_REBASELINE_RESULTS.md`](BLINK_REBASELINE_RESULTS.md) |
| DIFT SC-only G1 | 24 DIFT records; tool-only 14/24; zero VLM requests | [`BLINK_SC_ONLY_G1_STATUS.md`](BLINK_SC_ONLY_G1_STATUS.md) |
| NF4 capacity feasibility | 60/60; controls 12/12; all benchmark responses `COMMIT` | [`VLM_NF4_CAPACITY_RESULTS.md`](VLM_NF4_CAPACITY_RESULTS.md) |
| Atomic visual grounding | 18/18 valid; exact 9/12; pairs 3/6; object role 2/4 | [`ATOMIC_VISUAL_GROUNDING_RESULTS.md`](ATOMIC_VISUAL_GROUNDING_RESULTS.md) |
| VLM decision smoke (A1) | 12/48; all valid; all `COMMIT` | [`VLM_DECISION_SMOKE_RESULTS.md`](VLM_DECISION_SMOKE_RESULTS.md) |
| Prompt/belief diagnostic | 48/48; all valid; all `COMMIT` | [`VLM_PROMPT_BELIEF_DIAGNOSTIC_RESULTS.md`](VLM_PROMPT_BELIEF_DIAGNOSTIC_RESULTS.md) |
| Visual rule induction v2 | 6/36 attempted; 0/6 valid positive controls; 30 unused | [`VISUAL_RULE_INDUCTION_V2_RESULTS.md`](VISUAL_RULE_INDUCTION_V2_RESULTS.md) |

### 2.2 Negative results

- 3B direct-action diagnostics collapsed to `COMMIT`: A1 12/12, prompt/belief 48/48, NF4 benchmark 48/48.
- Visual rule induction v2 failed its positive-control gate: 0/6 valid structured outputs.
- Atomic visual grounding failed exact-answer, both-correct pair, and object-role gates despite 18/18 valid formatting.
- The compact cue did not demonstrate incremental reasoning utility over DIFT.
- No VLM arm predicted A on any of the six A-correct samples.

### 2.3 Inconclusive results

- R3 vs R1: the +12.5-point estimate is compatible with zero and with large positive effects.
- R3 vs DIFT: the -20.833-point estimate is not established inferiority; the interval reaches zero.
- BLINK visual vs matched text-only: +11.67 points, interval 0 to +23.33, p = 0.1185; descriptive only.
- Broad RuleShift closed-loop utility: no completed RGB closed-loop experiment.

### 2.4 Technical failures

| Event | Classification | Consequence |
|---|---|---|
| 7B BF16 capacity stop | Technical/resource | 15.636 GB T4 below the preregistered 19 GiB floor; zero 7B requests |
| G2 R2 CUDA OOM | Technical | Third request tried 4.03 GiB with 2.65 GiB free; two responses; 93 unstarted; no R2/R3 estimate |
| Compact-cue preflight v1 packaging failure | Technical/packaging | 14.559 s, zero scored attempts |
| G1 DIFT smoke setup failure | Technical | 28.791 s, zero samples; included in all-attempt accounting |
| Checksum packaging mismatch | Technical/metadata | Downloaded summary hash stale; raw scientific records unchanged |
| 63-character authorization checksum literal | Provenance/clerical | Invalid SHA-256 literal preserved; computed 64-character digest recorded; original not edited |

Technical failure explains missing evidence. It does not turn a failed scientific gate into a positive result.

### 2.5 Never tested / unanswered

- **R3 vs R2:** the dense-versus-compact representation question was not executed to completion.
- **Real closed-loop RGB RuleShift:** no frozen-model closed-loop experiment was completed.
- **Full-precision NF4 comparison:** no matched full-precision run.
- **Exact P² reproduction:** the work is an adapted representation contrast, not an exact replication.
- **General model capability:** 24 development samples and one checkpoint cannot support a general claim.

---

## 3. Experiment register and commit map

Commit hashes refer to the local research history at archival time. The final source/docs snapshot is carried by the archive commit tagged `v1.0-research-archive` on `main`. Several local experimental branches contain tracked machine-temp directories; they were **not merged wholesale** into the archive commit, and their temporary files are not part of the published archive.

| Stage / line | Branch | Commit | Primary evidence |
|---|---|---|---|
| CPU harness / main base | `main` / `origin/main` | `57dbeab` | Harness, tests, configs |
| VLM decision microbenchmark | `research/vlm-decision-microbenchmark` | `d412dba` | [`VLM_DECISION_SMOKE_RESULTS.md`](VLM_DECISION_SMOKE_RESULTS.md) |
| 7B BF16 feasibility | `research/vlm-7b-feasibility` | `d412dba` | [`VLM_7B_CAPACITY_FEASIBILITY_RESULTS.md`](VLM_7B_CAPACITY_FEASIBILITY_RESULTS.md) |
| NF4 capacity feasibility | `research/vlm-nf4-capacity` | `173701e` | [`VLM_NF4_CAPACITY_RESULTS.md`](VLM_NF4_CAPACITY_RESULTS.md) |
| Structured counterfactual | `research/vlm-structured-counterfactual` | `28eb78d` | [`VLM_STRUCTURED_COUNTERFACTUAL_RESULTS.md`](VLM_STRUCTURED_COUNTERFACTUAL_RESULTS.md) |
| BLINK re-baseline | `research/external-benchmark-rebaseline` | `3b08658` | [`BLINK_REBASELINE_RESULTS.md`](BLINK_REBASELINE_RESULTS.md) |
| Visual rule induction v2 | `research/visual-rule-induction-v2` | `3b08658` | [`VISUAL_RULE_INDUCTION_V2_RESULTS.md`](VISUAL_RULE_INDUCTION_V2_RESULTS.md) |
| Atomic visual grounding | `research/vlm-atomic-visual-grounding` | `3b08658` | [`ATOMIC_VISUAL_GROUNDING_RESULTS.md`](ATOMIC_VISUAL_GROUNDING_RESULTS.md) |
| BLINK representation / G2 | `research/blink-perception-programs` | `797c663` | [`BLINK_SC_G2_RESULTS.md`](BLINK_SC_G2_RESULTS.md), [`BLINK_SC_G2_OOM_ROOT_CAUSE.md`](BLINK_SC_G2_OOM_ROOT_CAUSE.md) |
| DIFT SC-only G1 | `research/blink-perception-programs` | `797c663` | [`BLINK_SC_ONLY_G1_STATUS.md`](BLINK_SC_ONLY_G1_STATUS.md) |
| Final compact cue | `research/blink-sc-compact-cue-utility` | `797c663` | [`FINAL_RESEARCH_REPORT.md`](FINAL_RESEARCH_REPORT.md) |
| G2 memory recovery (local) | `research/blink-sc-g2-memory-recovery` | `797c663` | [`BLINK_SC_G2_OOM_ROOT_CAUSE.md`](BLINK_SC_G2_OOM_ROOT_CAUSE.md) |
| v0.5 / identification lines | local and remote refs | see `git for-each-ref` | Historical protocols, not part of the final result |

### 3.1 Remote refs preserved

At archival time, the remote retained `origin/main` (`57dbeab`) and the research/feature refs created before the closure, including:

- `origin/research/vlm-decision-microbenchmark` — `d412dba`
- `origin/research/v05-protocol-and-candidate` — `0478851`
- `origin/research/v05-separated-epistemic` — `bc79ce1`
- `origin/research/identification-protocol-v1` — `a3e614b`
- `origin/research/v04-base-policy` — `92c78bb`
- `origin/research/base-stress` — `e86c4e2`
- `origin/research/belief-state` — `3fbebf0`
- `origin/feat/grid-p0-p1-p2` — `7fe5b47`
- `origin/feat/cpu-pilot-h1-rgb` — `19f5cba`
- `origin/docs-final-smoke` — `236b180`

Older refs `origin/arena/*`, `origin/fix/*`, and `origin/feat/*` are also retained. No historical branch was rewritten, force-pushed, or deleted.

### 3.2 Local-only refs

The final experimental lines `research/blink-sc-compact-cue-utility`, `research/blink-sc-g2-memory-recovery`, and `research/blink-perception-programs` all point to `797c663` in the local clone. They are preserved locally but were not uploaded as-is because their tree includes machine-temp test directories. The legitimate final source and reports are published on the default branch.

Other local branches include `research/declaration-mechanism-diagnosis` (`0146684`), `codex/local-prompt-repair` (`184569d`), and `integration/check` (`68dd6f5`). The local `main` was fast-forwarded to the archive commit.

---

## 4. Artifact locations

### 4.1 Published in Git

| Artifact | Path |
|---|---|
| Authoritative final report | `docs/FINAL_RESEARCH_REPORT.md` |
| Closure notice | `docs/PROJECT_CLOSURE_2026-11-29.md` |
| This index | `docs/RESEARCH_ARCHIVE_INDEX.md` |
| Final results / paired / failure / cost | `docs/BLINK_SC_COMPACT_CUE_*.md` |
| Final protocol / feasibility | `docs/BLINK_SC_COMPACT_CUE_PROTOCOL.md`, `..._FEASIBILITY.md` |
| Historical next-decision record (superseded) | `docs/BLINK_SC_COMPACT_CUE_NEXT_DECISION.md` |
| BLINK re-baseline reports | `docs/BLINK_REBASELINE_RESULTS.md`, `..._PROTOCOL.md`, `docs/BLINK_FAILURE_ANALYSIS.md` |
| DIFT G1 status | `docs/BLINK_SC_ONLY_G1_STATUS.md` |
| G2 results / OOM analysis | `docs/BLINK_SC_G2_RESULTS.md`, `docs/BLINK_SC_G2_OOM_ROOT_CAUSE.md` |
| P² audit | `docs/P2_REPRODUCTION_AUDIT.md` |
| Final Kaggle kernel snapshot | `kaggle/final_blink_sc_compact_cue/` |
| Final runner | `scripts/run_blink_sc_compact_cue.py` |
| Final analysis | `scripts/analyze_blink_sc_compact_cue.py` |
| Freeze / audit utilities | `scripts/freeze_blink_sc_compact_cue.py`, `scripts/audit_blink_sc_compact_cue.py` |
| Harness source | `src/ruleshift/` |
| CPU tests | `tests/` |

### 4.2 Local-only result packets (not committed)

| Artifact | Local path | Approximate size / status |
|---|---|---|
| Final frozen packet | `results/blink_sc_compact_cue_utility_v1/` | 21-file manifest; small |
| Final raw run packet | `results/blink_sc_compact_cue_utility_v1_execution/kaggle_output/results/blink_sc_compact_cue_utility_v1/run1/` | 72 responses / 72 attempts; small |
| Corrected delivery packet | `results/blink_sc_compact_cue_utility_v1_execution/deliverables/` | 4-file manifest |
| DIFT G1 packet | `results/blink_representation_controlled_sc_only_v1/g1_dift_final/` | 148 immutable files |
| BLINK external data | `data/external/` | ≈74.6 MB |
| Full results tree | `results/` | ≈817 MB |
| Kaggle staging / outputs | `kaggle_stage/`, `results/kaggle_*` | not published |

The `results/`, `data/external/`, `kaggle_stage/`, and `kaggle_outputs/` trees are ignored by Git. They remain in the local workspace for preservation and checksum verification. They are not required to read the reports, but they are required for full packet-level reproduction.

### 4.3 External run URLs

| Run | URL |
|---|---|
| Final compact-cue scientific kernel | https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-compact-cue-scientific-v1 |
| BLINK Qwen2.5-VL-7B NF4 re-baseline | https://www.kaggle.com/code/tiennamlee/ruleshift-blink-qwen7b-nf4-rebaseline-v1 |
| BLINK SC G2 96-request representation run | https://www.kaggle.com/code/tiennamlee/ruleshift-blink-sc-g2-vlm-96-requests-v1 |
| VLM visual rule induction v2 | https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-visual-rule-induction-v2 |
| Atomic visual grounding | https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-atomic-visual-grounding-v1 |
| 7B capacity feasibility | https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-7b-capacity-feasibility-v1 |
| Prompt/belief diagnostic | https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-prompt-belief-diagnostic |
| Frozen VLM smoke (A1) | https://www.kaggle.com/code/tiennamlee/ruleshift-frozen-vlm-smoke-48 |
| Archived offline pilot | https://www.kaggle.com/code/tiennamlee/ruleshift-offline-pilot |

Kaggle notebook versions can change independently of this repository. The hashes and reports in this archive describe the preserved local records, not a guarantee that a Kaggle notebook remains byte-identical.

---

## 5. Checksums and integrity

The final report contains the full direct checksum audit. Key values:

| Object | SHA-256 / count |
|---|---|
| Request manifest | `3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125` |
| Backend configuration | `a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47` |
| Technical gate | `86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca` |
| Packet checksum manifest, computed file digest | `27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0` |
| Packet manifest entries | 21/21 verified |
| Run checksum manifest | `4b432d26806fa60ac4bd3d9e565ac4f370baf578547a5ade29dcb59a1d800f1c` |
| Run manifest entries | 14/14 verified |
| Raw responses | `cc713a8f4c2710f1773602fbc1a61fa0a7231f252e09df2ea217c4940e168d7d` |
| Predictions JSON | `720c59f131c345d4e65930745244d3639c2728b0de98fcd81fcb10bfdba091e2` |
| Analysis summary | `acacd83f79759bfba66cf5a87f1226adccf4bb0967f1069dbe119165dff3ab43` |
| Per-sample analysis | `b5c476dc866a89ae4236bfa395ac76363a9dbc51323cb1b291e52323e4cc6153` |
| DIFT G1 parent manifest | `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab` |
| DIFT G1 checksum manifest | `928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286` |
| Corrected final zip | `f812b284dd6cf727ae8345de6c2fe47a06a35acc70b00e15de4651bf4ce5e40c` (70,367 bytes) |
| Original Kaggle zip | `c226882b47b0ce88fbd231e17a25d065c6c1b65920c114eac5c9756a9e0941fd` (69,954 bytes) |
| Delivery manifest | `f479d3f8d71724cc24ec11a63d1bc3e6ac2eca53267eede280690b41b8836374` (4/4 verified) |

### 5.1 Authorization provenance note

`AUTHORIZATION.json` contains a 63-character literal:

`27097535216d498e530cc052de989bdab4fe6560ebf081fffb437255d393ca0`

The manifest's actual 64-character digest is:

`27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0`

The strings agree through zero-based index 25; at index 26 the computed digest has `e` and the literal has `9`. The preserved literal is invalid as SHA-256. `AUTHORIZATION_CORRECTION.json` is assistant-generated and internally inconsistent about the literal's origin. The original record was **not edited**, and this archive does not treat the correction as human-signed provenance.

### 5.2 Packaging note

The Kaggle wrapper wrote checksums before finalizing `KAGGLE_SUMMARY.json`. The downloaded manifest listed `b4c518b5d16fc09a5aae66505ea948635758b52cdce550b2441b6a0ede8df3fc`; the actual summary digest is `5b43d120f98b7457715f2851c7bd2601e516dc4e77a3c1589403ec3e9ad784e2`. The raw scientific records are unchanged; the local `PACKAGING_CORRECTION.json` records the discrepancy.

### 5.3 Verify locally

From the repository root, verify the frozen packet (if the local packet is present):

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path
p = Path("results/blink_sc_compact_cue_utility_v1/checksums.sha256")
print(len(p.read_bytes()))
print(sha256(p.read_bytes()).hexdigest())
PY
```

Expected: 1,971 bytes and digest `27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0`.

On Windows PowerShell:

```powershell
(Get-Item results\blink_sc_compact_cue_utility_v1\checksums.sha256).Length
(Get-FileHash results\blink_sc_compact_cue_utility_v1\checksums.sha256 -Algorithm SHA256).Hash
```

---

## 6. Licensing and availability

| Material | Availability | Terms / limits |
|---|---|---|
| Repository code and reports | Public GitHub repository | Code: MIT (`LICENSE`). Reports are research documentation; no separate warranty. |
| BLINK dataset and images | Not redistributed here | Apache-2.0 dataset terms; images and annotations remain subject to the upstream release. |
| DIFT code/checkpoints | Not redistributed here | DIFT repository MIT; public checkpoint mirror provenance is not cryptographically proven identical to the gated official checkpoint. |
| Qwen2.5-VL weights | Not redistributed here | Apache-2.0 model terms; access and use subject to the upstream model card. |
| P² code | Not redistributed here | MIT per the pinned repository audit; no P² artifacts or exact reproduction claimed. |
| Full results and raw packets | Local workspace only | ≈817 MB results tree; not uploaded. Preservation copy, not a public redistribution. |
| External BLINK data | Local workspace only | ≈74.6 MB; upstream terms apply. |

The absence of a dataset or model from Git is intentional. It is not a claim that the material is unlicensed or unavailable upstream.

---

## 7. News and historical context

- [`RULESHIFT_RESEARCH_CLOSURE.md`](RULESHIFT_RESEARCH_CLOSURE.md) is a **historical closure packet dated 2026-11-28**. It predates the final compact-cue run and should not be read as the final decision. It is preserved unchanged.
- [`BLINK_SC_COMPACT_CUE_NEXT_DECISION.md`](BLINK_SC_COMPACT_CUE_NEXT_DECISION.md) recommended a HOLD before the final report; it is **superseded by the NO-GO** in the final report.
- [`BLINK_SC_G2_NEXT_DECISION.md`](BLINK_SC_G2_NEXT_DECISION.md) and related G2 relaunch proposals are historical planning records; the G2 run was not completed.
- No historical report was rewritten to match the final conclusion. Superseded documents retain their original dates and recommendations.

---

## 8. Contact and maintenance

This is an archived research repository. There is no active maintenance, issue triage, feature roadmap, or planned experiment line. The appropriate use of the repository is inspection, citation, and reproduction of the preserved CPU/analysis artifacts.

If the archive is cited, cite the final report and the archive tag:

```text
RuleShift-VLM research archive. Completed exploratory research on adaptive
vision-language agents, multimodal reasoning, and budget-constrained perception.
Tag: v1.0-research-archive. https://github.com/Tienledaithandong/ruleshift-vlm
```

**Final status: completed and closed. Scientific decision: NO-GO for the investigated approach.**
