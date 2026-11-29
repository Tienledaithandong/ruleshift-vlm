# BLINK SC G2 — OOM Root-Cause Audit

**Status:** technical root-cause report for the closed G2-v1 failure. The scientific R3-vs-R2 question remains unanswered. This document records evidence, not a representation result.

## 1. Failure boundary

- G2-v1 ran on one allocated free Kaggle Tesla T4 (14.56 GiB usable, 15,636,037,632 bytes).
- Frozen request order: `brc-sc-01-r0` (text-only, 0 images), `brc-sc-01-r1` (2 images), `brc-sc-01-r2` (3 images: two originals plus the adapted DIFT density overlay).
- Requests 1 and 2 completed. Request 3, `brc-sc-01-r2`, entered generation and failed before a response record was written.
- Exact failure: `OutOfMemoryError: CUDA out of memory. Tried to allocate 4.03 GiB. GPU 0 ... 2.65 GiB free; 11.91 GiB in use; 10.36 GiB allocated by PyTorch; 1.42 GiB reserved but unallocated.`
- No retry, no post-start runtime change, and no additional request were made. The failure packet preserves 2 response records, 3 generation attempts, and the OOM string.
- `run_summary.attempted = 2` counts response rows, not generation attempts. `FAILURE_RECORD.json` and `KAGGLE_SUMMARY.json` correctly record `vlm_generation_attempts = 3`; the fourth frozen request (`brc-sc-01-r3`) was never started.

## 2. Frozen G2-v1 runtime

| Property | Value |
|---|---|
| Model | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Loader | Transformers `4.57.6` |
| Quantization | bitsandbytes NF4, double quant, FP16 compute |
| Attention setting | `attn_implementation="sdpa"` |
| Device map | `{"": 0}` (whole model on one T4) |
| Offload | none |
| Loader-allocated after load | 5,937,458,688 bytes |
| Load-time peak allocated | 7,119,831,040 bytes |
| R1 generation peak allocated | 11,016,999,936 bytes |
| R1 peak reserved | 12,171,870,208 bytes |

The R1 result already used 11.02 GiB of 14.56 GiB for a 4,124-token request. A 6,218-token request had only 3.54 GiB of headroom before its own attention and vocabulary tensors.

## 3. CPU-only workload audit (no generation, no labels)

The audit processed all 96 frozen requests through the same frozen `Qwen2_5_VLProcessor` on CPU. It did not read the approved annotation, evaluator-only files, or any reference answer, and it performed no model generation.

| Condition | n | Max total tokens | Max visual tokens | Max text tokens | Worst request |
|---|---:|---:|---:|---:|---|
| R0 | 24 | 235 | 0 | 235 | technical-only text request |
| R1 | 24 | 4,124 | 3,885 | 239 | `brc-sc-01-r1` |
| R2 | 24 | 6,218 | 5,957 | 261 | `brc-sc-01-r2` |
| R3 | 24 | 4,393 | 3,885 | 508 | `brc-sc-01-r3` |

Both image-bearing arms use two originals. R2 adds the adapted DIFT overlay as a third image; R3 keeps two images and adds text. The worst-case R2 grid is `[[1,74,98],[1,74,112],[1,74,112]]`; `pixel_values` is `[23828,1176]` float32. The processor settings are `Qwen2_5_VLProcessor` / `Qwen2VLImageProcessor`, merge size 2, patch size 14, temporal patch size 2, resize/normalize/rescale enabled, bicubic resampling. No image was resized down, dropped, cropped, or reordered in this audit; the audit itself only preprocesses.

The longest sequence is `brc-sc-01-r2`, not an outlier artificially introduced by the feasibility runner. It is a frozen request.

## 4. Arithmetic identification of the 4.03-GiB allocation

The Qwen2.5-VL-7B language model uses 28 attention heads. For sequence length `S = 6218`:

```text
28 heads × 6218² × 4 bytes = 4,330,314,688 bytes
                              = 4.032919824 GiB
```

The OOM says `Tried to allocate 4.03 GiB`. The match is exact to the reported precision. The same formula at the other audited lengths gives:

| Request | Sequence | FP32 LM attention tensor | FP16 equivalent |
|---|---:|---:|---:|
| `brc-sc-01-r1` | 4,124 | 1.774 GiB | 0.887 GiB |
| `brc-sc-01-r3` | 4,393 | 2.013 GiB | 1.006 GiB |
| `brc-sc-01-r2` | 6,218 | **4.033 GiB** | 2.016 GiB |

Two other large allocations were also present and are part of the memory failure:

```text
full-vocabulary logits, 6218 × 152064 × 4 bytes = 3.522 GiB (FP32)
KV cache, approximately 28 layers × 2 × 4 KV heads × 128 × 2 bytes × 6218
             ≈ 0.33 GiB (FP16)
```

The 4.03-GiB tensor is therefore one attention-score/softmax tensor for the language model, not a vision tensor. The vision encoder processes each image separately. The largest audited image is 2,072 visual tokens with 16 vision heads:

```text
16 × 2072² × 4 bytes = 0.256 GiB per image
```

Even three simultaneous vision tensors would be 0.768 GiB, not 4.03 GiB. The vision encoder also completed R1 on the same runtime and was not the incremental 3-image failure.

## 5. Why the LM attention tensor was materialized

G2-v1 configured `attn_implementation="sdpa"`, but a setting is not a promise that a fused kernel is used. In the Qwen2.5-VL source, `Qwen2_5_VLAttention` resolves through `ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)`. The checkpoint uses grouped-query attention (GQA): the language model has 28 query heads but only 4 key/value heads. The Transformers 4.57.6 SDPA wrapper forwards the dense query/key/value tensors without expanding the KV heads and without `enable_gqa=True`. On the T4, PyTorch rejected the memory-efficient and flash kernels for exactly that shape mismatch:

```text
Memory efficient kernel not used because:
For dense input, both fused kernels require query, key and value to have the same num_heads.
Query.sizes(): [1, 28, 6218, 128]
Key sizes():   [1, 4, 6218, 128]
Value sizes(): [1, 4, 6218, 128]

Flash attention kernel not used because: Flash attention has been runtime disabled.
cuDNN attention kernel not used because: cuDNN attention has been runtime disabled.
```

The SDPA call therefore fell back to the math path, which materialized the 28-head score matrix in FP32. The exact 4.03-GiB request is the signature of that fallback. This is a GQA/head-shape issue, not a tokenizer bug and not a malformed prompt.

The processor produced the intended 5,957 visual tokens for three images. The model's own attention path then asked for a 4.03-GiB temporary on top of:

```text
5.94 GiB NF4 model
+ 3.52 GiB full-vocabulary logits
+ 0.33 GiB KV cache
+ vision embeddings and layer activations
+ 4.03 GiB attention tensor
≈ 14.5+ GiB on a 14.56-GiB T4
```

R1 survived because its attention tensor is 1.77 GiB and its logits tensor is 2.34 GiB, not because three images are inherently impossible for the model.

## 6. Causal conclusion

1. **Primary trigger:** full-length materialized FP32 language-model attention, exactly 4.03 GiB at the 6,218-token R2 sequence, caused by the 28-query/4-KV-head GQA shape falling back from fused SDPA to the math path.
2. **Co-contributors:** full-vocabulary FP32 logits (3.52 GiB) and the NF4 model weights (5.94 GiB), plus KV cache and activations.
3. **Not the cause:** image count alone, the R2 overlay file, the DIFT program, the prompt, the processor resize, or a 7B parameter count that cannot fit NF4. The same model loaded and ran a 2-image 4,124-token request.
4. **Not a negative scientific result:** the R3-vs-R2 comparison was never reached. G2-v1 is a closed technical failure.

## 7. Required runtime response

Sharding is necessary but not sufficient. The observed runtime response was:

- **Shard the model across two T4s with Accelerate:** visual encoder on GPU 0; language model and `lm_head` on GPU 1. NF4 double quant, FP16 compute, SDPA, local checkpoint, no offload, no CPU/disk fallback. This succeeded: the actual map is `model.visual → 0`, `model.language_model → 1`, `lm_head → 1`, with 390 parameters on GPU 0 and 339 on GPU 1.
- **Forcing `EFFICIENT_ATTENTION` alone is not a remedy.** With the unexpanded 28-query/4-KV-head tensors, PyTorch returned `RuntimeError: No available kernel. Aborting execution.` No fused backend accepts that dense shape. The default SDPA attempt still requested the same 4.03-GiB tensor and OOMed on GPU 1 with 3.65 GiB free.
- **A GQA-aware attention path** (expand/repeat KV heads before SDPA, or use a fused GQA kernel) and **last-token-only logits** are plausible lower-memory directions, but they were not tested here. They are runtime changes requiring separate review; they are not authorized as part of this feasibility run.

Two synthetic attempts were made, not four: the default-SDPA worst 3-image request and the forced-efficient worst 3-image request. Both failed; the run stopped rather than consuming further device budget on another debugging cycle. No request was scored, and no reference answer was read.

## 8. Confirmation status

CPU evidence and the independent dual-T4 run agree.

- The dual-T4 default-SDPA worst-case attempt, on `brc-sc-01-r2` with 6,218 tokens and three images, failed with `CUDA out of memory. Tried to allocate 4.03 GiB. GPU 1 ... 3.65 GiB free ... 9.94 GiB allocated by PyTorch.`
- The actual device map was verified: visual encoder on GPU 0, language model and `lm_head` on GPU 1; no CPU, disk, or FP32 parameter fallback.
- PyTorch's own warnings named the GQA shape mismatch: query `[1,28,6218,128]` versus key/value `[1,4,6218,128]`; the memory-efficient and flash kernels were not used. The forced-efficient attempt failed with `No available kernel`.
- Therefore the 4.03-GiB allocation is confirmed on GPU as the LM attention math tensor, and simple sharding plus `EFFICIENT_ATTENTION` is not a feasible remedy. The full feasibility outcome, memory table, and stop decision are in `docs/BLINK_SC_G2_DUAL_GPU_FEASIBILITY.md`.
- The scientific comparison was never reached. G2 remains a closed technical failure; this root-cause report is not a negative representation result.
