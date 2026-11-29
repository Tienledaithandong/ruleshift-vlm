# BLINK-SC Compact Cue Feasibility

**Experiment ID:** `blink_sc_compact_cue_utility_v1`  
**Decision:** technical gate **PASSED** on one Tesla T4  
**Scored requests:** **0**  
**Synthetic generation attempts:** **2 of 2**  
**Allocated GPU device time:** **249.976759237 s = 0.069437988677 h** of the 0.25 h
preflight cap  
**Frozen manifest:** `results/blink_sc_compact_cue_utility_v1/request_manifest.json`, SHA256
`3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125`

## 1. What was tested, and what was not

The CPU audit covered all **72 retained requests** without inference. It recomputed the exact
processor tokenization and image grids for R0, R1, and R3 and estimated the largest attention,
logits, KV-cache, and total allocation envelopes.

The GPU preflight then ran exactly **two synthetic generation attempts**, in this order:

1. the worst retained **R3** workload (`brc-sc-01-r3`, 4,393 tokens);
2. the worst retained **R1** workload (`brc-sc-01-r1`, 4,124 tokens).

R3 was tested first and independently. R1 success is not treated as evidence that R3 fits. The
attempts reused the frozen request payload for exact tensor-shape fidelity, but were explicitly
marked synthetic and were not scored. The evaluator and reference answers were not read.

Not tested: R2 (removed), DIFT (not rerun), any scored request, any second model, any
custom attention kernel, any image modification, and any prompt variant.

## 2. CPU audit

### 2.1 Environment and checks

- Frozen Transformers `4.57.6` tokenizer/processor in a disposable CPU-only environment; system
  PyTorch was not used for the audit.
- 72 records audited: 24 R0, 24 R1, 24 R3.
- The 48 R0/R1 records exactly matched the prior G2 R0/R1 audit: **0 mismatches**.
- The audit did not read annotations or reference answers.
- Sample-major order was verified explicitly as R0, R1, R3 per sample.

### 2.2 Envelope formula

The conservative allocation estimator, in bytes, is:

`base_weights + 28 * S^2 * 4 + S * 152064 * 4 + 2 * 28 * 4 * 128 * 2 * S + 1 GiB reserve`

where:

- `base_weights = 5,937,458,688` bytes (measured loaded NF4 model).
- `28 * S^2 * 4` is an FP32 attention-score allocation for 28 query heads.
- `S * 152064 * 4` is an FP32 logits allocation over the 152,064-token vocabulary.
- `2 * 28 * 4 * 128 * 2 * S` is FP16 KV cache for 28 layers, 4 KV heads, head dimension 128.
- The final `1 GiB` is an activation/reserve term.

This is a deliberately conservative envelope, not a measured allocator trace. The GPU preflight
provides the empirical check.

### 2.3 Audit results

| Arm | Requests | Max total tokens | Max visual tokens | Max text tokens | Max FP32 attention estimate (bytes) | Max estimated peak (bytes) | Worst request |
|---|---:|---:|---:|---:|---:|---:|---|
| R0 | 24 | 235 | 0 | 235 | 6,185,200 | 7,173,801,712 | `brc-sc-24-r0` |
| R1 | 24 | 4,124 | 3,885 | 239 | 1,904,826,112 | 11,660,961,024 | `brc-sc-01-r1` |
| R3 | 24 | 4,393 | 3,885 | 508 | 2,161,426,288 | 12,096,607,600 | `brc-sc-01-r3` |

The largest retained workload is R3 at **4,393 tokens**. Its estimated peak is
**12,096,607,600 bytes = 11.265843734 GiB**, leaving an estimated **3,539,430,032 bytes =
3.296351090 GiB** on the 15,636,037,632-byte T4.

The R3 worst case has two image grids `[1, 74, 98]` and `[1, 74, 112]`, processed dimensions
1,036 x 1,372 and 1,036 x 1,568, and a combined visual tensor shape `[15540, 1176]`. The R1 worst
case uses the same images and grid, with a different text payload.

### 2.4 Worst-case identification

Worst cases were selected by technical properties only: total sequence length, visual-token count,
image grid area, and estimated attention/logit allocation. No accuracy, label, or evaluator
information was used. Both R1 and R3 worst cases happen to be `brc-sc-01`, but that is a shape
fact, not a scientific selection.

## 3. Single-T4 technical preflight

### 3.1 Backend

- One visible Tesla T4, 15,636,037,632 bytes total.
- `device_map={"": 0}`, no offload, no dual-GPU placement.
- NF4 double quantization, FP16 compute, SDPA attention, unchanged.
- `max_new_tokens=8`, greedy, `use_cache=true`.
- Loaded parameters: 4,692,257,792; all parameter devices `cuda:0`.
- Load time: 22.138790839 s.
- Model load peak: 7,119,831,040 allocated / 8,319,401,984 reserved bytes.

The CPU audit said single-GPU support was possible; the preflight confirms it empirically. No
attention implementation change was made.

### 3.2 Attempts

| # | Fixture | Tokens | Grid | Peak allocated (bytes) | Peak headroom (bytes) | Free after (bytes) | Latency (ms) | GPU time (s) | Output tokens |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | R3 worst | 4,393 | `[[1,74,98],[1,74,112]]` | 11,645,663,232 | 3,990,374,400 | 2,808,938,496 | 16,073.734 | 15.506 | 3 |
| 2 | R1 worst | 4,124 | `[[1,74,98],[1,74,112]]` | 11,018,167,296 | 4,617,870,336 | 3,320,643,584 | 9,763.456 | 9.250 | 3 |

Measured R3 peak is **450,944,368 bytes below** the conservative CPU estimate. R3 consumes
**627,495,936 bytes more** than R1 at peak, which is why R1 success alone would not have been
sufficient evidence.

R3 peak reserved was 12,683,575,296 bytes, leaving 2,952,462,336 bytes of reserved headroom. The
reported peak-headroom gate uses allocated memory; both allocated and reserved margins are
positive.

Both attempts produced a complete three-token generation. The raw text is not retained in the
preflight packet; only its SHA256 and character count are recorded. This is intentional: the
preflight is a memory/delivery test, not a score.

### 3.3 Gate checklist

| Requirement | Result | Evidence |
|---|---|---|
| Complete generation | PASS | `complete_generation: true`; 3 output tokens each |
| Correct multimodal delivery | PASS | two image grids, visual tensor `[15540, 1176]`, image SHA256s, `multimodal_ok: true` |
| No OOM | PASS | both attempts `SUCCESS`; no allocator error |
| Documented per-device headroom | PASS | minimum 3,990,374,400 allocated bytes after R3 |
| Scientific inputs unchanged | PASS | exact token counts 4,393/4,124 and frozen image hashes |
| Single consistent backend | PASS | one T4, SDPA, NF4, no offload |
| At most 2 synthetic attempts | PASS | exactly 2 |
| At most 0.25 GPU device-hours | PASS | 0.069437988677 h total |
| Zero scored requests | PASS | 0 scored; evaluator not read |

## 4. GPU accounting

| Item | Device seconds |
|---|---:|
| Kernel v1: packaging failure, 0 attempts | 14.558798618 |
| Kernel v2: full preflight run | 235.417960619 |
| **Total** | **249.976759237** |
| Total device hours | **0.069437988677** |
| Preflight cap | 900.000 (0.25 h) |
| Used fraction of cap | 27.775% |
| Remaining cap | 650.023240763 s |

Within kernel v2, the two generation attempts used 25.837934871 allocated device-seconds
(16.074102733 R3 + 9.763832138 R1); the rest was model verification, loading, tokenization,
memory checks, and artifact writing. The runner's own measured GPU time was 77.659195950 s.

**Kernel v1 is counted in the GPU budget even though it made no generation attempt.** It failed
during packaging because an expected manifest `.sha256` sidecar was omitted from the Kaggle mount.
The failure was fixed by pinning the proposed-manifest hash and tolerating the absent sidecar. Its
14.558798618 device-seconds are real and are not discarded.

All device time is single-device time; there is no multi-GPU multiplier.

## 5. Artifacts

The complete preflight packet is `results/blink_sc_compact_cue_utility_v1/preflight/`, containing:

- `run_summary.json`, `KAGGLE_SUMMARY.json`;
- `attempts.jsonl` (written before each `backend.generate()` call);
- `attempt_results.jsonl`;
- `backend_config.json`, `input_contract.json`, `fixtures.json`;
- `memory_after_load.json`, `gpu_accounting.json`;
- `kernel_v2.log`.

The packaging failure is preserved at
`results/blink_sc_compact_cue_utility_v1/packaging_failure_v1/` with its summary and kernel log.

The technical gate record is `results/blink_sc_compact_cue_utility_v1/technical_gate.json`, SHA256
`86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca`.

## 6. Limitations

- Only the two worst retained requests were generated. The other 70 are supported by the CPU
  envelope, not by individual GPU runs.
- One run per fixture; run-to-run allocator and latency variance is not measured.
- The preflight generated only three tokens per attempt. It proves complete generation and
  multimodal delivery, not answer quality or long-decode stability.
- The preflight did not read the evaluator. It cannot provide any accuracy estimate.
- The free Kaggle T4 environment is shared/virtualized; the measured margins are specific to this
  run.
- The result supports the frozen **single-GPU** backend for this workload. It does not rehabilitate
  the failed dual-T4 R2 workload or the GQA kernel route.

## 7. Feasibility conclusion

**The retained 72-request R0/R1/R3 experiment is technically feasible on one free Tesla T4 with
the frozen Qwen2.5-VL-7B-Instruct NF4 backend.** The worst retained R3 workload completed with
3.99 GB of allocated headroom, no OOM, exact multimodal token delivery, and 249.98 total device-
seconds including the packaging failure.

This conclusion is technical only. It does not authorize the 72 scored requests.
