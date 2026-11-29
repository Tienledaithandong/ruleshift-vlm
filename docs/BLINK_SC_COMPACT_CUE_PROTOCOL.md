# BLINK-SC Compact Cue Utility Protocol

**Experiment ID:** `blink_sc_compact_cue_utility_v1`  
**Branch:** `research/blink-sc-compact-cue-utility`  
**Status:** frozen executable manifest prepared; scientific execution **not authorized**  
**Authorized scored requests at freeze:** **0 of 72**  
**Frozen manifest SHA256:** `3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125`

## 1. Purpose and scope

This is a separately versioned development experiment. It asks whether a compact, frozen
DIFT-derived perception program improves a multimodal model's answer accuracy relative to the
same model with the two original images and question. It does **not** continue the failed dual-T4
G2-v1 run and does **not** reopen attention/kernel engineering.

The experiment is deliberately small (24 samples). It is exploratory development evidence, not a
confirmatory benchmark. No result from it may be merged with the two completed G2-v1 responses.

## 2. Frozen scientific question

**Primary question:** among the 24 approved semantic-correspondence samples, does R3 change
answer accuracy relative to R1?

**Primary estimand:** the paired difference

`Delta = (1/24) * sum_i (Y_R3_i - Y_R1_i)`

where `Y` is 1 for the frozen evaluator's exact answer and 0 otherwise. R1 and R3 use the same
sample, the same two original images, and the same frozen model and evaluator.

**Secondary questions:**

1. Does R1 improve over the text-only R0 arm?
2. Does R3 improve over the preserved DIFT tool-only baseline (14/24)?
3. Which DIFT errors does R3 correct, and which correct DIFT predictions does R3 corrupt?
4. How often does R3 agree with the DIFT top-1 answer?
5. Does R3 recover answers that DIFT ranked third or fourth?
6. What are the answer-position distributions and per-position accuracies?
7. What are the latency and end-to-end computational costs?

The primary comparison is **R3 versus R1**. It is a bundled-manipulation comparison: R3 changes
the visual evidence supplied to the model, not merely the serialization of a dense map. This
experiment cannot isolate a compact-versus-dense representation effect, and no such claim is
permitted.

## 3. Frozen sample set

- 24 approved BLINK semantic-correspondence samples (`brc-sc-01` through `brc-sc-24`).
- Two original images per sample; no downscaling, cropping, re-encoding, or substitution.
- Answer positions are balanced: six samples each with the correct answer at A, B, C, and D.
- The approved annotation master is
  `results/g1_annotations/approved/sc_points_reviewed.json`, SHA256
  `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c`.
- The approved input-hash record is
  `results/g1_annotations/approved/sc_approved_input_hashes.json`, SHA256
  `e3bcb36db9ee1e42322bec184722d76aee12ea991127d9b3685410c98c746722`.
- The G1 source packet remains immutable at
  `results/blink_representation_controlled_sc_only_v1/g1_dift_final/`.

All image bytes, question text, option order, and answer positions are inherited from the G1
packet. They are not regenerated for this experiment.

## 4. Retained arms

| Arm | Visual input | Frozen prompt/text budget | Requests |
|---|---|---|---:|
| R0 | none | text-only prompt; maximum 235 total tokens | 24 |
| R1 | two original images + question | maximum 4,124 total tokens; 3,885 visual tokens | 24 |
| R3 | two original images + frozen compact DIFT perception program | maximum 4,393 total tokens; 3,885 visual tokens, 508 text tokens | 24 |

R2 is **not** an arm in this experiment. Its three-image workload exceeded the feasible memory
envelope of the available T4 environment. Removing R2 is a technical-design decision, not evidence
about R2's scientific value.

The R0, R1, and R3 prompt payloads are inherited byte-for-byte from the approved G1 source
records. No prompt tuning, formatting changes, coordinate changes, or image preprocessing changes
are permitted.

## 5. Frozen model and evaluator

- Model: `Qwen/Qwen2.5-VL-7B-Instruct`.
- Checkpoint revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5` (local snapshot, no remote
  download).
- Quantization: bitsandbytes NF4, double quantization, FP16 compute.
- Attention: Transformers SDPA, unchanged. No custom kernel, no forced efficient-attention
  backend, no GQA rewrite.
- Generation: greedy (`do_sample=false`), `max_new_tokens=8`, `use_cache=true`.
- Processor: frozen `Qwen2_5_VLProcessor` / `Qwen2VLImageProcessor`, merge size 2, patch size 14,
  temporal patch size 2.
- Runtime pins: Transformers `4.57.6`, bitsandbytes `0.50.2`, Accelerate `1.10.1`.
- Evaluator: the frozen exact-letter evaluator; parsing follows the approved official-last-label
  policy. The evaluator is read only after all responses are frozen.

The exact frozen backend snapshot is `results/blink_sc_compact_cue_utility_v1/backend_config.json`,
SHA256 `a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47`.

## 6. Execution budget and schedule

- Exactly **72 scored requests**: 24 samples x 3 retained arms, in sample-major order
  R0, R1, R3.
- No R2 request, no DIFT rerun, no additional prompt variant, no model scaling.
- No adaptive stopping, early stopping, or optional continuation based on accuracy or
  significance.
- The 72-row executable manifest is
  `results/blink_sc_compact_cue_utility_v1/request_manifest.json`; it preserves every proposed
  row and records `authorized_scored_requests: 0`.
- The manifest is executable in the technical sense, but a separate, explicit written
  authorization is required before any scored request is sent. The freeze itself is not
  authorization.
- The preflight GPU cap is not a scientific-run budget. Unspent preflight device time cannot be
  used as authorization or as a claim on a scored run.

If a scored request fails technically (OOM, malformed multimodal envelope, missing response), the
run stops and is preserved as a technical failure. Requests are not silently substituted, and no
partial accuracy claim is made. A replacement run would require separate authorization.

## 7. Analysis plan (fixed before scoring)

The prepared implementation is `scripts/analyze_blink_sc_compact_cue.py`. It refuses to run unless
all 72 responses are present and the frozen manifest is unchanged.

### 7.1 Per-arm description

For each arm: number completed, number correct, accuracy, Wilson 95% interval, valid/invalid
parse counts, strict-format count, predicted-label distribution, and accuracy by true answer
position (A/B/C/D).

### 7.2 Primary paired comparison

- Paired R3 minus R1 difference over the same 24 samples.
- Exact two-sided McNemar test on discordant pairs.
- Percentile paired bootstrap 95% interval for the difference (fixed seed and iteration count
  from the frozen analysis helper; no resampling of labels).
- Full transition table: both correct, R1 only, R3 only, neither.

### 7.3 Secondary paired comparisons

- R1 minus R0, with the same exact McNemar and paired-bootstrap machinery.
- R3 versus the frozen DIFT tool-only predictions (14/24), paired by sample. This is a
  descriptive comparison to a fixed baseline, not a rerun of DIFT.

### 7.4 DIFT correction and degradation

For R3:

- `corrected_dift_errors`: DIFT incorrect and R3 correct.
- `corrupted_dift_correct_predictions`: DIFT correct and R3 incorrect.
- `net_correction`: corrected minus corrupted.
- `agreement_with_dift_top1`: R3's parsed answer equals DIFT's top-1 prediction.
- `recovered_answers_ranked_third_or_fourth`: R3 correct where the true answer's DIFT score rank
  is 3 or 4.
- Per-DIFT-rank sample counts and R3 accuracy.

These are descriptive counts. They do not license a causal claim that the compact cue alone
caused a correction.

### 7.5 Latency and cost

- Per-request wall latency: mean, median, p95 by arm.
- Per-request model GPU time and peak allocated memory.
- Cached DIFT preprocessing cost is amortized per sample from the frozen G1
  `resource_usage.json`; it is not rerun and is not included in R3 request latency.
- Report model-only GPU seconds, R3 plus amortized cached DIFT, and a clearly labeled hypothetical
  online-DIFT recomputation figure. The hypothetical figure is not an experimental condition.

### 7.6 Uncertainty and interpretation

- The 24-sample experiment is exploratory. Confidence intervals describe this sample; they are
  not a claim about the full BLINK population.
- No accuracy threshold, p-value threshold, or interval width may stop a future scientific run
  before all 72 requests are completed.
- The original DIFT tool-only baseline remains 14/24 = 0.5833333333333334 (Wilson 95%
  interval 0.3883466586522876 to 0.7553239739018824; one-sided binomial p = 0.0005230927809023456).
  It is preserved, not rerun and not merged.

## 8. What this experiment cannot establish

- It cannot isolate compact versus dense representation effects.
- It cannot establish that R3 is better than R2; R2 is absent for technical reasons.
- It cannot validate the failed dual-T4 attention route.
- It cannot turn the 24 samples into a population-level benchmark.
- It cannot combine its responses with the two G2-v1 responses.

## 9. Authorization and change control

1. The frozen rows are the 72 rows in `request_manifest.json`; any row change invalidates the
   freeze.
2. Scored execution requires a separate dated written authorization that explicitly names
   `blink_sc_compact_cue_utility_v1` and the 72-request manifest hash.
3. The authorization must not rely on unused preflight requests, the preflight GPU cap, or any
   earlier experiment's budget.
4. No historical packet, prompt, image, annotation, DIFT record, coordinate mapping, checkpoint,
   quantization setting, or evaluator may be modified.
5. No automatic merge, no automatic promotion to a benchmark result, and no significance-based
   early stop.

## 10. Frozen artifact index

| Artifact | SHA256 |
|---|---|
| `request_manifest.json` | `3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125` |
| `request_manifest.proposed.json` | `1ada1b4468e641454edb9cebeaf7a42fac621da53a8c207b2d1ca3a0176d1103` |
| `backend_config.json` | `a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47` |
| `technical_gate.json` | `86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca` |
| `workload_audit.json` | `3e954085456d1a3a9f3c5cf36631973c804922e17c2723c1109f15484029b6cd` |
| G1 parent request manifest | `646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab` |
| G1 annotation master | `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c` |
| G1 approved input hashes | `e3bcb36db9ee1e42322bec184722d76aee12ea991127d9b3685410c98c746722` |

All paths are relative to the repository root. The manifest and backend config are frozen; the
technical gate and audit are supporting evidence.

## 11. Current authorization state

**Scored requests sent: 0. Synthetic preflight generations: 2 (not scored). DIFT reruns: 0.**

The experiment may be launched only after separate written authorization. Until then, this
protocol is a frozen plan and a feasibility record, not a completed scientific result.
