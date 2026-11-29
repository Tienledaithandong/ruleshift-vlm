# VLM NF4 Next Gate

**Decision:** `CLOSE_NF4_DIRECT_ACTION_APPROACH`  
**Basis:** both 3B and 7B completed their 30-request blocks, passed 6/6 controls, and failed every capacity arm; no arm was eligible.  
**Effective:** 2026-11-27  

## 1. What is closed

This experiment closes the specific question:

> Can Qwen2.5-VL-3B-Instruct or Qwen2.5-VL-7B-Instruct, loaded in NF4 with FP16 compute on a free T4, select among `COMMIT`, `PROBE_SIGN`, and `PROBE_BLUE` from the frozen text-only B2/B4-style benchmark contexts well enough to meet the pre-specified capacity criteria?

**Answer: no, for both checkpoints.** Both collapsed to `COMMIT` on all 24 benchmark requests each, with 4/12 optimal, 2.0928 mean regret, and no belief-conditioned action change. The 7B model was not hardware-blocked; it loaded and ran. The failure is behavioral under this interface.

The direct-action NF4 feasibility approach is therefore closed. Do not continue it by:

- tuning the prompt on the 12 development contexts;
- rerunning with sampling until a non-constant output appears;
- adding arms, contexts, or models under the same question;
- treating the successful 7B load as evidence that a larger NF4 model would pass;
- reusing the 60-request budget or the historical BF16 3B responses as if they were new evidence.

## 2. What remains unchanged

- **BF16 7B:** remains hardware-blocked, never model-loaded, and its 30-request budget remains untouched. This NF4 run does not validate, consume, or unblock it.
- **Historical BF16 3B:** the 60 historical responses remain valid negative development evidence. They were not reused.
- **Old 3B smoke:** 12/48 used, 36 unrun; it is not resumed.
- **Training:** no training, fine-tuning, QLoRA, or quantization-aware training is authorized or performed.
- **Merge:** no automatic merge. The branch remains unmerged.
- **Visual feasibility:** no separate proposal is triggered, because neither model passed. A future visual question requires its own preregistration.

## 3. Why the gate failed

The preregistered arm criteria were:

1. ≥11/12 valid outputs;
2. ≥8/12 optimal actions;
3. at least one correct case in each optimal-action class;
4. a non-constant benchmark policy;
5. mean valid regret strictly below `always_commit`.

All arms passed only criterion 1. They failed 2–5. The controls passed because they explicitly named the requested action; the benchmark required a context-dependent choice. The result is a clean dissociation between action-token compliance and decision behavior.

## 4. What would justify a new experiment

A new experiment is justified only if it asks a **different question** and is preregistered before any real request. Acceptable directions include:

- **Visual feasibility:** supply the map/image that the decision context refers to and test whether grounded visual input changes action selection. This must use fresh contexts and a new experiment ID.
- **Interface feasibility:** compare how probe value, belief, and outcomes are expressed, with a factorial or matched design and fresh contexts. This is a prompt/interface study, not a rescue of this one.
- **Model-capacity feasibility:** test a different checkpoint family or scale with its own hardware and request budget.

Each would need: a new ID and branch, a frozen protocol before execution, fresh non-overlapping contexts, a positive-control block that does not enter accuracy, an explicit hardware/memory gate, a request cap including failures and no retries, and a pre-specified decision rule.

The 12 contexts used here must not be used to select a winning prompt or checkpoint for a later confirmatory run. That would make the later result development-contaminated.

## 5. Immediate operational state

- Real NF4 requests used: **60/60**. Do not issue more under this experiment.
- 3B and 7B outputs are merged under `results/vlm_nf4_capacity_feasibility_v1/{3b,7b}`.
- Combined analysis and decision: `results/vlm_nf4_capacity_feasibility_v1/analysis/`.
- Attempts and logs: `results/kaggle_nf4_3b*`, `results/kaggle_nf4_7b*`.
- Freeze and checkpoint manifests: `results/vlm_nf4_capacity_feasibility_v1/frozen/`.
- Post-run analysis amendment: `results/vlm_nf4_capacity_feasibility_v1/analysis/post_run_analysis_amendment.json`.

## 6. Bottom line

NF4 solved the memory problem for 7B on a free T4, but it did not solve the decision problem. The correct next state is **stop**, preserve the negative result, and require a separately preregistered question before any new VLM decision experiment. No follow-on is authorized by this gate.
