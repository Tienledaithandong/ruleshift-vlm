# BLINK Tool-Only Baselines

Status: **definitions frozen; no tool scores exist.**
Experiment: blink_representation_controlled_v1
Frozen sample: 24 Object Localization + 24 Semantic Correspondence

## 1. Purpose

The tool-only baseline estimates how much of each task is solved by the specialist tool before any language model is involved. It prevents attributing copied tool output to VLM reasoning.

A strong tool-only result is a valid finding. A tool-only result is not evidence that the VLM used a compact representation.

## 2. Semantic Correspondence

Preregistered policy:

1. Run DIFT once per source/target pair with the frozen settings in docs/BLINK_ANNOTATION_PROVENANCE.md.
2. Sample one descriptor at the approved source REF point in the source feature map.
3. Sample one descriptor at each approved target candidate center in the target feature map.
4. L2-normalize all five descriptors.
5. Compute cosine similarity between REF and A, B, C, D.
6. Predict the argmax candidate.
7. Break exact ties by A, then B, then C, then D.
8. Do not use BLINK answers to choose the feature layer, timestep, ensemble, pooling, or tie-break.

Reported fields, once executed:

- all four similarities per sample;
- argmax and margin;
- correct/incorrect against the official answer, kept separate from the score file;
- invalid or non-finite feature count;
- source/target feature shape and runtime;
- peak VRAM.

Current state: **NOT RUN**. No scores are available.

## 3. Object Localization

The candidate-matching policy cannot be frozen until the visible A and B rectangles are manually recovered. A valid policy must compare LLMDet detections to both candidate boxes without using the correct answer.

A prospective policy, to be written before scoring:

1. Run LLMDet on the public image with the object phrase and frozen thresholds.
2. Keep all detections above a fixed score threshold.
3. Match each candidate box to its best detection by IoU, with a documented fallback for empty detection sets.
4. Predict the candidate with the higher match score, or abstain when neither candidate has a valid match.
5. Record every box, score, IoU, threshold, and abstention.

This policy is not executable while 24/24 OL box pairs are unresolved. Current state: **NOT_ESTIMABLE**.

## 4. Non-VLM reference baselines

The frozen 48-sample selection has 18 A, 18 B, 6 C, and 6 D labels:

| Policy | Expected correct | Accuracy |
| --- | ---: | ---: |
| Uniform random over the native option set | 12.0 / 48 | 25.0% (task-weighted expectation 37.5%) |
| Always A | 18 / 48 | 37.5% |
| Always B | 18 / 48 | 37.5% |
| Always C | 6 / 48 | 12.5% |
| Always D | 6 / 48 | 12.5% |

The task-weighted random expectation is 37.5% because OL has two options and SC has four. These are selection properties, not model results.

## 5. Comparison rules

- Tool-only SC is compared on the same 24 SC samples.
- A tool-only OL policy is compared only after its boxes and matching rule are frozen.
- Report paired transitions between tool-only and each VLM arm, not just aggregate accuracy.
- Do not call a VLM answer reasoning if it copies the tool argmax or the matched box.
- Report tool runtime and peak memory alongside accuracy.
