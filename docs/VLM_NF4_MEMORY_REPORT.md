# VLM NF4 Memory Report

**Experiment:** `vlm_nf4_capacity_feasibility_v1`  
**Hardware:** Kaggle Tesla T4 (physical host exposed two T4s; each measured process exposed only GPU 0)  
**Runtime:** Python 3.13, torch `2.11.0+cu130`, CUDA 13.0, transformers `4.57.6`, bitsandbytes `0.50.2`, accelerate `1.10.1`  
**Freeze:** `sha256:1f1d70fff143ddce1bff4192bf0ef404494dcf8ca7ea6dbcd2352748b44c6102`  

## 1. Memory gate outcomes

| Gate | Requirement | 3B actual | 7B actual | Result |
|---|---:|---:|---:|---|
| Visible GPUs | exactly 1 | 1 | 1 | pass |
| Device name | contains `T4` | Tesla T4 | Tesla T4 | pass |
| Compute capability major | ≥7 | 7.5 | 7.5 | pass |
| Total GPU memory | ≥14 GiB | 14.56 GiB | 14.56 GiB | pass |
| Free GPU before load | ≥12 GiB | 14.36 GiB | 14.36 GiB | pass |
| Free GPU after load | ≥2 GiB | 10.75 GiB | 6.64 GiB | pass |
| Host RAM total | ≥24 GiB | 31.35 GiB | 31.35 GiB | pass |
| Host RAM available | ≥18 GiB | 29.29 GiB | 29.21 GiB | pass |
| Working disk free | ≥8 GiB (3B), ≥12 GiB (7B) | 19.50 GiB | 19.50 GiB | pass |

Exact bytes: total GPU `15,636,037,632`; free before load `15,419,113,472`; post-load free `11,541,479,424` (3B) and `7,135,363,072` (7B); host total `33,658,159,104`; host available `31,454,351,360` (3B) and `31,362,854,912` (7B); working disk free `20,937,551,872` (3B) and `20,937,531,392` (7B).

The physical host listed two T4s (`nvidia-smi -L`: GPU 0 and GPU 1). The wrapper set `CUDA_VISIBLE_DEVICES=0` before any torch import, `torch.cuda.device_count()` reported 1, and only GPU 0 was used. The second GPU was not loaded with a model. This satisfies the frozen single-GPU contract; it is not a two-GPU run.

## 2. Load and allocator measurements

| Metric | 3B | 7B |
|---|---:|---:|
| Model load time | 11.19 s | 21.32 s |
| Parameters | 2,034,024,448 | 4,692,257,792 |
| CUDA allocated after load | 2,407,297,536 B (2.24 GiB) | 5,937,458,688 B (5.53 GiB) |
| CUDA reserved after load | 3,860,856,832 B (3.60 GiB) | 8,266,973,184 B (7.70 GiB) |
| Peak CUDA allocated | 3,754,622,976 B (3.50 GiB) | 7,065,311,744 B (6.58 GiB) |
| Peak CUDA reserved | 3,860,856,832 B (3.60 GiB) | 8,266,973,184 B (7.70 GiB) |
| Free GPU after load | 11,541,479,424 B (10.75 GiB) | 7,135,363,072 B (6.64 GiB) |
| Both models resident | false | false |

The T4 baseline already used about 105 MiB (CUDA context / host process), so the pre-load free figure is slightly below the nominal 15,360 MiB. All measurements are post-load, before the measured requests, from `torch.cuda.mem_get_info()` and the PyTorch allocator.

Peak reserved is the high-water mark across loading and generation. The 3B run peaked at 3.60 GiB reserved; the 7B run peaked at 7.70 GiB reserved. Neither run approached the 14 GiB total, and neither run needed CPU offload, a smaller batch, a different precision, or a fallback device.

## 3. Actual module precision

NF4 was applied through `BitsAndBytesConfig` with `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, and `bnb_4bit_compute_dtype=torch.float16`. Non-quantized floating parameters were loaded in FP16. The audit inspected every leaf module after load; it did not infer precision from the configuration.

| Audit item | 3B | 7B |
|---|---:|---:|
| Quantized `Linear4bit` modules | 414 | 358 |
| Quantized parameter elements | 1,721,121,536 | 3,600,470,272 |
| Total parameter elements | 2,034,024,448 | 4,692,257,792 |
| Quantized share of parameters | 84.6% | 76.7% |
| Non-quantized floating dtypes | FP16 only (410 tensors) | FP16 only (371 tensors) |
| Quantized tensor dtypes | FP16 + uint8 (414) | FP16 + uint8 (358) |
| Leaf-class inventory | 414 `Linear4bit`, 1 `Conv3d`, 1 `Embedding`, 1 `Linear`, 138 `Qwen2RMSNorm` | 358 `Linear4bit`, 1 `Conv3d`, 1 `Embedding`, 1 `Linear`, 122 `Qwen2RMSNorm` |
| Attention implementation | SDPA | SDPA |
| `device_map` | `{"": 0}` | `{"": 0}` |
| `local_files_only` | true | true |

The correct description is: **Linear4bit weights are stored in NF4 with FP16 quantization scales (double quant) and FP16 compute; the remaining floating modules are FP16.** This is not a claim that all parameters, all modules, or all computation are 4-bit. The 414/358 `Linear4bit` modules cover 84.6%/76.7% of parameter elements. Embeddings, the patch-embedding convolution, the language-model head (`Linear`), and RMSNorm layers remain FP16 or their native storage.

The vision tower was quantized along with the language model, but no RGB or image input was supplied. Its memory behavior is therefore measured, while its visual computation was not exercised by the benchmark.

## 4. What this means for feasibility

- **3B:** large headroom. The model, KV cache, and generation fit comfortably; post-load free memory is 10.75 GiB. There is no memory reason to avoid this configuration on a free T4.
- **7B:** the model fits with 6.64 GiB free after load and 7.70 GiB peak reserved. This is sufficient for the frozen 12-context, 32-new-token, single-request decoding regime. It is not evidence that 7B NF4 would fit a larger batch, longer context, image inputs, or concurrent models. Those were not tested.
- **Both:** the measured failure is behavioral, not a memory-gate failure. The models loaded, generated, and returned valid JSON. No out-of-memory event, no CPU offload, and no precision fallback occurred.

## 5. Caveats

- The two physical T4s were visible to the host but not to the measured process; only one device was used. Do not describe this as multi-GPU utilization.
- `cuda_allocated` and `cuda_reserved` are PyTorch allocator values, not total board usage. `nvidia-smi` baseline and CUDA context account for the difference from nominal 15,360 MiB.
- The post-load gate was 2 GiB. Actual headroom was much larger, so the gate was not the binding constraint. The 7B run would still need re-measurement for any larger workload.
- Memory feasibility does not imply decision feasibility. The behavioral result is reported separately and closes this approach.
- No BF16 7B model was loaded. The BF16 7B hardware block and its untouched 30-request budget remain in force.

## 6. Artifacts

- `results/vlm_nf4_capacity_feasibility_v1/3b/runtime_audit.json`, `quantization_audit.json`.
- `results/vlm_nf4_capacity_feasibility_v1/7b/runtime_audit.json`, `quantization_audit.json`.
- `results/vlm_nf4_capacity_feasibility_v1/analysis/memory_report.json`.
- `results/kaggle_nf4_3b/KAGGLE_SUMMARY.json`, `results/kaggle_nf4_7b/KAGGLE_SUMMARY.json` (hardware and command logs).
- `results/vlm_nf4_capacity_feasibility_v1/frozen/checkpoint_manifest_3b.json`, `checkpoint_manifest_7b.json` (pre-execution hashes).
