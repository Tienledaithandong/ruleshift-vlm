# P2 Reproduction Audit

Status: **CPU audit complete; execution blocked**. No VLM request, GPU inference, tool execution, or Kaggle launch has been performed.

Experiment identity: `blink_representation_controlled_v1`
Branch: `research/blink-perception-programs`
Packet: `results/blink_representation_controlled_v1/`
Audit date: 2026-12-01 (packet build date).

## 1. Executive verdict

The official P2 repository was read at commit `887eb0b21ec8ba88954ce7624e26559e148f2336` (2026-08-13, MIT). The paper is *Don't Show Pixels, Show Cues: Unlocking Visual Tool Reasoning in Language Models via Perception Programs* (CVPR 2026), [arXiv:2604.12896](https://arxiv.org/abs/2604.12896).

An **exact reproduction is not currently feasible** from public artifacts. The repository contains the perception-program generator, prompts, and model-runner scripts, but it does **not** release:

- the object-localization candidate point/corner annotations;
- the LLMDet `detections.jsonl` or rendered detection visualizations;
- the semantic-correspondence source/target point annotations;
- the DIFT `raw_pp_outputs_2.jsonl` or similarity-map images;
- the tool checkpoints, environment lockfile, or output artifacts used in the paper;
- the paper's exact model weights and decoding outputs.

All runnable scripts reference absolute paths under `/data00/`, `/home/perception-programs/`, or `/Object_Localization_val_annotations.jsonl`; those paths do not exist in the release. The InternVL package initializer also imports a class (`RelativeReflectancePromptGenerator`) that is absent from `pp_tools/eval_blink.py`, so the package import is broken as released.

The defensible label is therefore **partial/adapted reproduction of the P2 representation contrast**, not an exact P2 replication. The controlled pilot can test whether a compact perception program carries more usable evidence than a matched dense tool visualization for a frozen VLM, on a fresh BLINK subset. It cannot claim to reproduce the paper's numbers or its full six-task result.

## 2. What the paper and code establish

P2 is training-free and model-agnostic. A dense specialist-tool output is converted into a compact text block:

```text
<perceptionprogram>
modality: ...
granularity: ...
note: "..."
items:
  - p: 1
    c: [...]
    r: ...
    b: "..."
</perceptionprogram>
```

The released evaluation compares three modes: **Standard** (image only), **Tool** (raw tool output), and **PP** (perception program). On BLINK, the paper reports gains across Multi-View Reasoning, Visual Correspondence, Relative Depth, Jigsaw, Semantic Correspondence, and Object Localization. The repository provides Qwen3-VL-4B and InternVL3 runners. The paper's headline models are not Qwen2.5-VL-7B.

The repo README says Tool mode uses raw tool output "as text", but the actual configs and Qwen tool scripts use **multimodal raw outputs**: object-localization detection images and semantic-correspondence similarity-map images. The paper describes dense pixel outputs. For this pilot, R2 uses the multimodal official style, not a text dump.

## 3. Official implementation inventory

Pinned release facts:

| Item | Value |
| --- | --- |
| Repo | `AISmartPerception/perception-programs` |
| Commit | `887eb0b21ec8ba88954ce7624e26559e148f2336` |
| Commit date | 2026-08-13 15:09:35 -0600 |
| License | MIT |
| Generator | `generate_perception_program.py`, 493 lines |
| Generator SHA-256 | `651fb9ffe0fcfdbb48c77c2b52d8287ffd2c02fa6d1d25fec5d7d89101de3548` |
| Supported BLINK tasks | 6 |
| Paper models | Qwen3-VL-4B, InternVL3/InternVL3.5 class |
| Local paper copy | `data/external/p2_paper.pdf`, 1,630,337 bytes |

Key files inspected:

- `generate_perception_program.py`: object-detection and semantic emitters, plus the other task formats.
- `qwen3vl/icl_qwen4b_pp_obj_loc.py`: object PP construction and prompting.
- `qwen3vl/icl_qwen4b_pp_semantic_correspondence.py`: semantic PP construction and prompting.
- `qwen3vl/icl_qwen4b_tool_obj_loc.py` and `..._tool_semantic_correspondence.py`: raw-tool visual prompting.
- `internvl/eval_config/{raw_tool_config,pp_config}/...`: input templates and artifact paths.
- `internvl/icl_internvl3_blink.py`: parser and exact-match scoring.
- `internvl/prompts/...`: system prompts and one-shot ICL examples.

## 4. Object Localization: official path and gaps

Official P2 object input concatenates two blocks:

1. a **point-detection** block for the candidate bounding-box corners (labels such as `A_upper_left`, `A_lower_right`, `B_upper_left`, `B_lower_right`);
2. an **object-detection** block from LLMDet, with `label`, `confidence`, and normalized `bbox` in `[0,1000]^2`.

The Qwen script reads:

```text
annotations = /data00/hugo/blink_annotations/Object_Localization_val_annotations.jsonl
detections  = /home/perception-programs/object_loc/detections.jsonl
```

Neither file is in the release. The annotations are not part of the public BLINK parquet rows. Without them, the candidate-corner block cannot be reconstructed faithfully. The object-detection block alone does not identify which visible box is A or B; the model must rely on the image markers. This is a material deviation from official P2.

The official prompt includes a one-shot example whose final answer is `(B)`. That example is a potential answer-position confound. The controlled pilot removes it and uses a fixed neutral instruction instead. This is an intentional adaptation, not an exact prompt reproduction.

## 5. Semantic Correspondence: official path and gaps

Official P2 semantic input concatenates:

1. a point-detection block containing the source reference coordinate;
2. a semantic block with candidate IDs `A`-`D`, normalized target coordinates `c`, and similarity scores `r`.

The Qwen script reads:

```text
pp_outputs = /data00/semantic_correspondence/raw_pp_outputs_2.jsonl
```

That file is not released. Public BLINK rows contain the two images, question, choices, and answer, but not the source/target point annotations or DIFT scores. The official `raw_tool_config` also expects a directory of pre-rendered similarity maps (`tool_out_imgs/`), absent from the release.

The official semantic ICL example ends in `(C)` and warns the model not to use coordinates, only similarity scores. The controlled pilot removes the example and uses a neutral instruction. Task semantics are preserved; the prompt is adapted.

## 6. Representation audit: dense versus compact

The intended contrast is information-matched: R2 and R3 must come from **the same tool execution**. R2 gives the model a raster visualization; R3 gives it the compact text derived from the same numeric record. R3 must not receive extra detections, labels, candidate coordinates, or ground truth.

The object and semantic emitters in `src/ruleshift/evaluator/blink_representation_controlled.py` were implemented against the pinned official generator. For both emitters, direct comparison against the official function produced byte-identical text and equal parsed JSON (`text_equal=True`, `json_equal=True`) on synthetic records. The emitters preserve the official note whitespace, quoting, field order, and decimal formatting.

Two caveats remain:

- The official object program includes the point block; the pilot's R3 object program is **detection-only** because official candidate corners are unavailable. It is a partial representation.
- The official semantic program includes the source point block; the pilot's R3 semantic program contains only the candidate scores/coordinates. It is a partial representation.

Therefore R3 is byte-identical **at the emitter level**, not a full copy of the official prompt payload. The packet must call it an adapted compact program.

## 7. Model and evaluation audit

Frozen pilot model: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, NF4 double-quantized, FP16 compute, SDPA, one GPU, `local_files_only=True`. This is the already-validated local/Kaggle runtime. It is **not** the paper's Qwen3-VL-4B or InternVL3.5, so no exact numerical comparison is possible.

Official scoring uses a last-parenthesized-label extractor (`extract_choice`) followed by exact string equality with the dataset answer, e.g. `(A)`. The controlled implementation now follows that behavior: any final valid `(X)` is scored; a separate `strict_format` flag records whether the response was purely `(X)` as requested. This avoids over-penalizing a correct label embedded in prose, while still reporting answer-only compliance.

The pilot prompt is: common neutral system instruction, the official BLINK task prompt (which already contains the option list), arm-specific evidence instruction, and a fixed answer-only instruction last. The dataset `prompt` is used directly; the pilot does not append `question` again, because that would duplicate the official option list. The official Qwen scripts do append it, a quirk documented here and not copied.

## 8. Exactness matrix

| Component | Paper/official | Pilot | Verdict |
| --- | --- | --- | --- |
| Tasks | 6 BLINK tasks | 2 tasks, 24 each | partial |
| Samples | BLINK val, full | 48 fresh val samples | partial, disjoint from prior IDs |
| Object PP | point block + LLMDet | LLMDet-style object block only | adapted, missing point block |
| Semantic PP | source point + scores | scores/coords only | adapted, missing source point |
| PP text format | official generator | same emitters, verified | exact at emitter level |
| Raw tool | visual detection/similarity image | same representation plan | partial until tool provenance frozen |
| Tool implementations | LLMDet, DIFT | not executed | pending authorization |
| Model | Qwen3-VL-4B / InternVL3.5 | Qwen2.5-VL-7B NF4 | different |
| Prompts | task prompts + one-shot ICL | task prompt + neutral instruction, no ICL | adapted |
| Parser | last `(X)`, exact match | same, plus strict-format flag | aligned |
| Compute | paper-scale | 192-request pilot | not comparable |

## 9. Blocking missing artifacts

The following must be resolved before any real R2/R3 payload can be frozen:

1. **Object candidate corners**: official annotation file, or a separately approved deterministic extraction from public image markers. No fabrication.
2. **Object detections**: official `detections.jsonl`, or an authorized LLMDet run with checkpoint/revision/hash and threshold recorded.
3. **Semantic source/target points**: official annotation file, or an approved marker-coordinate extraction with human review.
4. **DIFT scores/maps**: official `raw_pp_outputs_2.jsonl` and `tool_out_imgs/`, or an authorized DIFT run with model revision, prompt, timestep, feature layer, ensemble size, resize, and normalization recorded.
5. **Matched R2/R3 provenance**: one tool record per sample, hashed, with both raster and text derived from it; no extra fields in R3.

Until these exist, the packet contains only **synthetic schema tests**. The synthetic images are red-bannered and must never be used as evidence.

## 10. What this audit does not establish

- It does not show that P2 works or fails on BLINK.
- It does not reproduce any paper number.
- It does not validate the specialist tools on this dataset.
- It does not establish that compact programs beat raw visualizations for Qwen2.5-VL-7B.
- It does not establish tool-only performance for Object Localization.

It establishes only that the official representation contract is understood, the two emitters match the pinned release, the fresh sample frame is balanced and disjoint, and the CPU packet is internally consistent. The scientific contrast remains untested.

## 11. References

- Paper: https://arxiv.org/abs/2604.12896
- Official code: https://github.com/AISmartPerception/perception-programs
- BLINK dataset: https://huggingface.co/datasets/BLINK-Benchmark/BLINK
- Dataset revision: `a3666eb249237ba3d5eca8db21176cc47967e040`
- Local repo: `data/external/perception_programs_repo/`
- Local paper text: `data/external/p2_paper.txt`
