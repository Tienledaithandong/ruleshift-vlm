# BLINK SC G2 — Dual-T4 Feasibility Report

**Decision:** **NOT FEASIBLE** under the authorized G2 recovery constraints. G2-v2 is not proposed for launch. G2 remains a closed technical failure; the R3-vs-R2 scientific question is unanswered.

## 1. Scope and authorization

- Recovery stage: `blink_sc_g2_memory_feasibility_v1`.
- Platform: free Kaggle dual Tesla T4 (2 × 15,636,037,632 bytes usable).
- Model: existing frozen `Qwen/Qwen2.5-VL-7B-Instruct` revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, NF4 double quant, FP16 compute, Transformers `4.57.6`, bitsandbytes `0.50.2`, Accelerate `1.10.1`, torch `2.11.0+cu130`.
- Scientific requests: **0**. Synthetic technical generation only.
- Synthetic attempt cap: **4**. Attempts used: **2**. Successful generations: **0**.
- GPU budget: **900 device-seconds = 0.25 device-hours**.
- No annotation, reference-answer, evaluator, or BLINK scoring access. No image resizing, image dropping, overlay cropping, prompt shortening, model change, or DIFT rerun.

## 2. Actual device map and load placement

Accelerate received the explicit map and `max_memory` of 14 GiB per GPU (15,032,385,536 bytes):

```json
{
  "model.visual": 0,
  "model.language_model": 1,
  "lm_head": 1
}
```

Verified after loading:

| Check | Observed |
|---|---|
| `hf_device_map` | `lm_head: "1"`, `model.language_model: "1"`, `model.visual: "0"` |
| Parameters on GPU 0 | 390 |
| Parameters on GPU 1 | 339 |
| Parameter elements on GPU 0 | 339,285,504 |
| Parameter elements on GPU 1 | 4,352,972,288 |
| Quantized `Linear4bit` modules | 604 total; 324 on GPU 0, 280 on GPU 1 |
| Parameter dtypes | `torch.float16` 371; `torch.uint8` 358 |
| CPU/disk/FP32 parameter fallback | none observed |
| Vision attention | `sdpa` |
| Language attention | `sdpa` (default); forced-efficient attempted and failed |
| Whole-model `.to("cuda:0")` after dispatch | not performed |

**Load memory:**

| Device | Allocated | Reserved | Peak allocated | Peak reserved | Free after load |
|---|---:|---:|---:|---:|---:|
| GPU 0 (vision) | 352,443,392 B (0.328 GiB) | 717,225,984 B (0.668 GiB) | 677,380,096 B (0.631 GiB) | 717,225,984 B (0.668 GiB) | 14,685,110,272 B (13.678 GiB) |
| GPU 1 (LM + `lm_head`) | 5,555,896,832 B (5.174 GiB) | 7,136,608,256 B (6.646 GiB) | 7,065,311,744 B (6.580 GiB) | 7,136,608,256 B (6.646 GiB) | 8,265,728,000 B (7.698 GiB) |

Model load time was **17.498 s**. The visual encoder and language model were on separate devices, and the model’s multimodal forward moved image embeddings to the language-model embedding device internally. No device-placement error occurred.

## 3. Worst-case synthetic fixtures

These are shape-equivalent synthetic technical fixtures, not scored scientific requests.

| Fixture | Source request | Images | Total tokens | Visual tokens | Text tokens | Grids |
|---|---|---:|---:|---:|---:|---|
| `three_image_worst` | `brc-sc-01-r2` | 3 | 6,218 | 5,957 | 261 | `[[1,74,98],[1,74,112],[1,74,112]]` |
| `two_image_worst` | `brc-sc-01-r3` | 2 | 4,393 | 3,885 | 508 | `[[1,74,98],[1,74,112]]` |

Fixture hashes and prompt hashes are in `fixtures.json` and `attempts.jsonl`. The 3-image fixture is the global 96-request worst case by total tokens. The 2-image fixture is the global 2-image worst case. No reference answer was read.

## 4. Generation attempts and outcomes

Every attempt was written to `attempts.jsonl` as `STARTED` before `backend.generate()`.

| # | Fixture | Attention policy | Wall (s) | Allocated device-s | Outcome |
|---:|---|---|---:|---:|---|
| 1 | `three_image_worst` | default SDPA | 15.106 | 30.211 | **OOM** requesting 4.03 GiB on GPU 1 |
| 2 | `three_image_worst` | forced `EFFICIENT_ATTENTION` | 4.210 | 8.420 | **`RuntimeError: No available kernel`** |

Attempt 1 error, verbatim in relevant part:

```text
CUDA out of memory. Tried to allocate 4.03 GiB.
GPU 1 has a total capacity of 14.56 GiB of which 3.65 GiB is free.
Including non-PyTorch memory, this process has 10.81 GiB memory in use.
Of the allocated memory 9.94 GiB is allocated by PyTorch,
and 755.87 MiB is reserved by PyTorch but unallocated.
```

Attempt 2 failed before any generation with `No available kernel. Aborting execution.` The Torch warnings identify the reason:

```text
Memory efficient kernel not used because:
For dense input, both fused kernels require query, key and value
to have the same num_heads.
Query.sizes(): [1, 28, 6218, 128]
Key sizes():   [1, 4, 6218, 128]
Value sizes(): [1, 4, 6218, 128]
Flash attention kernel not used because: Flash attention has been runtime disabled.
cuDNN attention kernel not used because: cuDNN attention has been runtime disabled.
```

The language model uses 28 query heads and 4 KV heads. The Transformers SDPA wrapper does not expand KV heads and does not request GQA-aware SDPA; the T4 fused kernels reject the dense shape. Default SDPA therefore falls to the math path and materializes a 28-head FP32 score tensor. The arithmetic is exact:

```text
28 × 6218² × 4 bytes = 4,330,314,688 bytes = 4.032919824 GiB
```

**No 2-image generation was run.** After the worst-case 3-image request failed both default and forced-efficient paths, continuing to the 2-image fixture would not establish worst-case feasibility, would consume the remaining device budget, and would constitute another debugging cycle. The run stopped.

## 5. Memory at failure

Attempt 1 had these per-device values (before generation / after failure):

| Device | Before allocated | Before free | Post-failure allocated | Peak allocated | Peak reserved | Post-failure free |
|---|---:|---:|---:|---:|---:|---:|
| GPU 0 (vision) | 352,443,392 B | 14,685,110,272 B | 474,448,896 B | 1,594,418,176 B | 2,195,718,144 B | 13,191,938,048 B |
| GPU 1 (LM) | 5,555,896,832 B | 8,265,728,000 B | 5,809,434,624 B | 10,765,882,880 B | 11,469,324,288 B | 3,920,429,056 B |

GPU 1 had only **3.65 GiB free at the OOM point** and the next tensor requested **4.03 GiB**. The peak allocated of 10.77 GiB excludes the failed 4.03-GiB allocation and is consistent with model (5.17 GiB allocated), logits, KV cache, and pre-attention activations. GPU 0 was not the failing device; the 4.03-GiB request was on GPU 1.

## 6. Budget and accounting

| Item | Value |
|---|---:|
| Allocated devices | 2 |
| Kernel wall | 296.482 s |
| Allocated device-seconds | 592.964 s |
| Allocated device-hours | 0.164712 h |
| Recovery budget | 900 s / 0.25 h |
| Remaining recovery budget | 307.036 s / 0.085288 h |
| Synthetic attempts | 2 of 4 |
| Successful synthetic generations | 0 |
| Scored requests | 0 |

The device-seconds are the kernel wall multiplied by two allocated devices. The runner’s own slice was 191.935 device-seconds; the remainder was setup, code/model/packet verification, runtime installation, boot, and teardown. The **unspent 307.036 device-seconds were not used** because feasibility failed.

## 7. Differences from G2-v1

| Dimension | G2-v1 | Recovery run |
|---|---|---|
| Devices | 1 T4 | 2 T4 |
| Model placement | whole model on GPU 0 | visual on GPU 0; LM + `lm_head` on GPU 1 |
| Dispatch | `device_map={"":0}` | explicit `model.visual` / `model.language_model` / `lm_head` map |
| NF4 double quant | yes | yes |
| FP16 compute | yes | yes |
| Attention setting | `sdpa` | `sdpa`; forced `EFFICIENT_ATTENTION` diagnostic |
| Offload | none | none |
| Images, prompts, preprocessing, order | frozen | unchanged |
| Generation settings | greedy, 8 new tokens, cache | unchanged |
| Scientific scoring | 2 responses, no R3 | 0 requests, synthetic only |

The recovery run did not change the scientific inputs. It changed only runtime placement and requested an attention-kernel diagnostic.

## 8. Feasibility conclusion

**Dual-T4 sharding is operationally valid; dual-T4 inference of the frozen worst-case G2 request is not feasible with the authorized runtime.** The model loads on two GPUs with the intended map and no fallback, but the 6,218-token R2 request still needs a 4.03-GiB LM attention tensor on GPU 1. Forcing the efficient kernel fails because the 28-query/4-KV-head GQA shape is unsupported by the available fused kernels. With 3.65 GiB free and no successful generation, there is **no documented safety margin**.

Because the condition requires “successful worst-case generation with documented safety margin,” the correct result is **INFEASIBLE**, not a conditional launch. No G2-v2 run is proposed.

## 9. Evidence

- Packet: `results/blink_representation_controlled_sc_only_v1/g2_memory_feasibility_failure/`
- `attempts.jsonl`, `attempt_results.jsonl`, `run_summary.json`, `device_map.json`, `memory_after_load.json`, `gpu_accounting_kernel.json`.
- `kernel_log_utf8.txt` with the Torch GQA warnings and both errors.
- Root-cause analysis: `docs/BLINK_SC_G2_OOM_ROOT_CAUSE.md`.
- Decision: `docs/BLINK_SC_G2_RELAUNCH_PROPOSAL.md` (no relaunch; separately reviewed lower-memory protocol required).
