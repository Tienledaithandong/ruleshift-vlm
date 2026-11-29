# BLINK Perception-Tool Resource Audit

Status: **Pre-execution audit**. No specialist tool has been downloaded, loaded, or run on GPU. G1 tool execution is authorized but remains gated on human approval of recovered annotation geometry. Sizes and hashes below are from public metadata where stated; memory and runtime figures are estimates unless marked as measured.

Experiment: `blink_representation_controlled_v1`
Target platform: free Kaggle GPU, one 16 GB T4/P100-class device
Paid GPU: prohibited
Real model requests authorized: **0**.

## 1. Bottom line

The pilot is resource-feasible on the free tier **only if the tool stage and the VLM stage are separate**. The two tool stacks have old, mutually incompatible environments and together would risk the 20 GB working disk and the 16 GB GPU. The recommended sequence is:

1. Run the authorized specialist tools once, in an isolated environment, and export one immutable tool record per sample plus R2 rasters.
2. Release the tool models and environment.
3. Load the frozen Qwen2.5-VL-7B NF4 packet and run 192 requests.

The VLM stage alone is small: the prior 120-request BLINK run used 323.81 s after a 77.2 s load and peaked at 8.32 GB reserved. Scaling by requests gives roughly 9-13 minutes of VLM work for 192 requests, before image-count overhead. The tool stage is the uncertainty: official LLMDet uses an old mmcv/mmdet stack, and DIFT pins Python 3.10, torch 1.13.1, CUDA 11.7, and diffusers 0.15.0. Neither stack is compatible with the validated Qwen runtime (Python 3.13, torch 2.11, transformers 4.57.6).

G1 tool execution is authorized within the two-hour cap, but no run has started; none of these estimates is a measurement.

## 2. Tool inventory

| Tool | Official source | Candidate revision | Checkpoint | Size | Verification |
| --- | --- | --- | --- | ---: | --- |
| LLMDet Swin-T | https://github.com/iSEE-Laboratory/LLMDet | GitHub `53366243fba758ad3d7a042c0c1457dee91a02b2` (2026-02-04) | `tiny.pth` from HF `fushh7/LLMDet` | 2,262,911,558 bytes | LFS SHA-256 `9f0eb4de246c9c8df7194a921a335f8c3f24c95d3c0dcb1afd22cf3db4cad042`; HF commit `51aea9d9598ea8136ddcc2842c58480a33d09e9c` |
| DIFT | https://github.com/Tsingularity/dift | GitHub `9421eb2034396c5b66f1aff37f03e540c264e52f` (2024-05-14) | Stable Diffusion 2.1; public diffusers mirror `nlightcho/stable-diffusion-2-1` revision `68d62ebd0e6d2cb9792299c284651a4b7c29f56e` | approx. 5 GB class | Text encoder 1,361,597,018 B; UNet 3,463,726,498 B; VAE 334,643,276 B. The gated official repo was not fetched. Public-mirror weight equivalence to the gated checkpoint is not cryptographically proven. |

LLMDet also has a Hugging Face port, `iSEE-Laboratory/llmdet_tiny` (HF commit `d05199165a19320a9236396e20fca0a5e065189c`, 692,015,412-byte `model.safetensors`, SHA-256 `f0e476be3d65c7c50e13029b0adc4bb5d4e05f3eb6d7bb04856578095e6ad92f`). That port is smaller and works with modern `transformers`, but it is not the 2.26 GB `tiny.pth` used by the official P2 scripts. Using it is an adaptation and must be validated on a small set before the pilot.

DIFT environment pins: Python 3.10.9, PyTorch 1.13.1, torchvision 0.14.1, CUDA 11.7, xformers 0.0.20, diffusers 0.15.0. **Correction (2026-11-28):** the official ensemble does not sweep the timestep. `SDFeaturizer.forward` repeats the same image `ensemble_size` times at one fixed `t`, and `OneStepSDPipeline` draws a fresh `torch.randn_like(latents)` noise for each repeated image before `scheduler.add_noise`; the features are averaged over the ensemble. Frozen settings for this experiment are `t=261`, `up_ft_index=1`, `ensemble_size=8`, empty prompt, 768x768 bicubic resize, and a fixed per-image seed before the call. These settings are fixed from the official defaults; they are not selected on BLINK accuracy. LLMDet pins: PyTorch 2.2.1+cu121, transformers 4.37.2, numpy < 1.24, mmcv 2.2.0, mmengine 0.10.5. These are both incompatible with the Qwen runtime pins: Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.6, accelerate 1.10.1, bitsandbytes 0.50.2.

## 3. Why a single combined kernel is a bad idea

- Dependency conflict: installing mmcv/mmdet and old diffusers in the Qwen environment risks breaking transformers, torch, and bitsandbytes. Reinstalling between stages wastes the session and makes the run non-reproducible.
- Disk pressure: two model checkpoints (~7.5 GB), Qwen NF4 (~5 GB), two environments, and caches can approach the free-tier working disk.
- Memory pressure: DIFT with the official `img_size=768`, `ensemble_size=8` can use most of a 16 GB card; Qwen NF4 needs 8.3 GB reserved. They must not be resident together.
- Failure isolation: a tool crash should not invalidate VLM results, and a VLM crash should not force a tool rerun.

## 4. Stage A: specialist tools

### 4.1 Object Localization (24 images)

Input: one image per selected OL sample. Query: the object phrase from the official question (e.g. `tank top (clothing)`). Tool: LLMDet Swin-T with `tiny.pth`, open-vocabulary detection, score threshold recorded before the run.

Estimated load: 2.26 GB weights plus mmdet/processor overhead. Estimated peak GPU: 5-7 GB. Estimated inference: under 1 s/image after load on a T4, so 24 images is negligible; rendering 24 overlays is seconds. The real cost is environment setup and checkpoint download, not compute.

Missing input: the official candidate-corner annotations. A manual review interface now exists and all 24 OL box pairs are explicitly unresolved; automatic suggestions are not accepted geometry. Until human review is complete, the object tool cannot produce a defensible candidate mapping, the object tool-only baseline is not estimable, and R3 lacks the candidate-box block.

### 4.2 Semantic Correspondence (24 pairs, 48 images)

Input: source and target image per sample, source reference point, four target candidate points. Tool: DIFT features and cosine similarity at the candidate points.

Estimated weights: SD 2.1 UNet, VAE, and text encoder; roughly 5 GB class. Estimated peak GPU at 768x768, ensemble 8: 8-14 GB depending on implementation and precision. The official demo explicitly says to reduce `ensemble_size` or `img_size` on memory errors. Any reduction is a protocol deviation and must be recorded.

Estimated inference: 1-3 s per image after load on a T4, so 48 images is a few minutes; model load and feature extraction dominate. If the environment cannot fit the official settings, the stage stops for review rather than silently changing them.

Missing input: official point annotations and DIFT outputs. Public BLINK images show the markers, so SC source/target centers have been transcribed into a provisional review file; they are not ground truth and remain pending independent human review. The OL equivalent is unresolved. Neither task may be scored before that gate.

### 4.3 Tool output package

The tool stage should export a single immutable package containing:

- `tool_records.jsonl`: one canonical record per sample, with hashes and all numeric fields;
- `raw_tool_images/*.png`: one R2 raster per sample, named by sample ID;
- `perception_programs.jsonl`: R3 text emitted by the pinned official emitter;
- `tool_manifest.json`: tool repo commits, checkpoint hashes, thresholds, timestep, feature layer, ensemble size, resize, runtime, peak memory;
- `checksums.sha256`: every file.

R2 and R3 must be generated from the same record in one pass, then never regenerated independently. If a rerun is needed, regenerate both and re-freeze hashes.

## 5. Stage B: frozen VLM

Measured prior run (`blink_qwen7b_nf4_rebaseline_v1`, 120 requests):

| Metric | Measured |
| --- | ---: |
| Model load | 77.2 s |
| 120 requests | 323.81 s |
| Effective per request | 2.698 s |
| Retries / errors | 0 / 0 |
| Peak allocated | 7,119,831,040 bytes |
| Peak reserved | 8,319,401,984 bytes |
| Post-load free | 7,189,889,024 bytes |
| Total device memory | 15,636,037,632 bytes |

Scaling only by request count: 192 x 2.698 s = 518.1 s, plus 77.2 s load = 595.3 s (9.9 min). R2 has 2 images for OL and 3 for SC, versus 1 and 2 in R1, so vision-token overhead will add time. A 30-50% buffer gives 13-15 minutes. A conservative planning envelope is **15-25 minutes** for the VLM stage, including startup and writes.

Memory: Qwen NF4 reserved 8.32 GB decimal (7.75 GiB) with one image. R2 adds one or two images. A conservative peak envelope is 10-12 GB, below the 14.5 GB gate but not measured for this packet. If peak reserved exceeds 14.5 GB, stop; do not reduce image resolution or change the prompt after seeing results.

Disk: selected packet is 10,296,755 bytes total, of which 9,196,805 bytes are images. The Qwen NF4 snapshot is attached read-only from `/kaggle/input` in the prior setup, so it does not consume a second working copy. Output JSONL, logs, and manifests are under 100 MB.

## 6. End-to-end budget

| Stage | GPU active | Wall time, planning | Cash cost |
| --- | ---: | ---: | ---: |
| Tool setup + LLMDet | 5-15 min | 30-60 min including installs | 0 |
| Tool setup + DIFT | 10-30 min | 30-90 min including gated checkpoint | 0 |
| VLM 192 requests | 15-25 min | 25-40 min | 0 |
| Analysis | 0 | < 5 min CPU | 0 |

Total GPU active is under one hour; total session wall time is dominated by environment setup. Free Kaggle limits are sufficient, but the exact weekly quota and session cap must be confirmed at launch. No paid GPU, no model scaling, no training.

The research cost is not zero even when cash cost is zero: tool outputs, failed setup attempts, and human review time must be reported. Tool runtime and peak memory belong in the results table.

## 7. Feasibility verdict

**Conditionally feasible, not yet executable.** The VLM stage is comfortably within the free tier. The tool stage is feasible only after:

1. a pinned, reproducible LLMDet environment or the validated HF port is chosen;
2. Stable Diffusion 2.1 access and checkpoint hash are resolved;
3. the manually recovered SC points and OL candidate boxes are approved by a human reviewer;
4. a smoke test confirms the fixed DIFT settings fit 16 GB, or a documented reduced setting is separately approved;
5. the tool package is frozen and matches R2/R3 hashes.

Until then, the honest status is **resource plan, not resource validation**.

## 8. Authorization checklist

- [ ] Approve tool-stage execution separately from VLM execution.
- [ ] Approve the exact LLMDet implementation (official `tiny.pth` vs HF port).
- [ ] Approve DIFT model access and any reduced-memory settings.
- [ ] Approve the recovered SC points and OL candidate boxes after human review.
- [ ] Confirm Kaggle free-tier session and disk at launch.
- [ ] Re-run the CPU preflight after the tool package is attached.
- [ ] Freeze `requests.jsonl` and its SHA-256 before loading the VLM.

No item above is authorized by this document.
