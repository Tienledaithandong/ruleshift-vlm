# BLINK Re-Baseline Failure Analysis

Status: **DESCRIPTIVE ANALYSIS OF A COMPLETED 60-SAMPLE SUBSET. NO RETRIES, NO PROMPT TUNING, NO NEW MODEL CALLS.**

Experiment: `blink_qwen7b_nf4_rebaseline_v1`  
Run: https://www.kaggle.com/code/tiennamlee/ruleshift-blink-qwen7b-nf4-rebaseline-v1  
Primary results: `docs/BLINK_REBASELINE_RESULTS.md`

## 1. The run did not fail technically

All 120 planned requests completed: 60 visual, 60 text-only, 60 complete pairs. There were zero response errors, zero invalid labels, zero retries, and zero cache hits. Every answer was a single canonical label and exactly 3 output tokens. The failures below are **semantic choice errors**, not parser, format, timeout, or infrastructure failures.

| Condition | Correct | Errors | Valid |
| --- | ---: | ---: | ---: |
| Visual | 32/60 | 28 | 60/60 |
| Text-only | 25/60 | 35 | 60/60 |

The visual condition is 7/60 above text-only, but the paired 95% interval includes zero (0.0 to +23.3 pp) and exact McNemar p = 0.1185. The correct summary is “small, uncertain descriptive difference,” not “visual reasoning works.”

## 2. The dominant failure is a label/position prior, not random guessing

| Condition | (A) | (B) | (C) | (D) |
| --- | ---: | ---: | ---: | ---: |
| Visual | 16 | 43 | 0 | 1 |
| Text-only | 1 | 59 | 0 | 0 |
| Gold | 28 | 24 | 5 | 3 |

The text-only arm emits **(B) in 59 of 60** requests. Its 25 correct answers are exactly the random-choice expectation for this mixed 2-/4-choice sample (25/60 = 41.67%), but that equality is coincidental: the model is not producing a calibrated random policy. It is collapsing to the second option label.

The visual arm still emits **(B) in 43 of 60** requests. The images change some choices, but not enough to produce broad option discrimination. This makes aggregate accuracy alone a weak diagnostic: a constant-(B) baseline would already score 24/60 (40%) because 24 of the 60 gold labels are (B).

## 3. Task-level failure patterns

### Object_Localization: no net gain from pixels

- Visual 12/20, text-only 12/20; paired outcomes 9 both-correct, 3 visual-only, 3 text-only, 5 both-wrong.
- Visual errors split in both directions: 5 gold-(A) boxes answered (B), and 3 gold-(B) boxes answered (A).
- The text arm answers (B) for all 20; that alone gets 12/20 because 12 gold labels are (B).
- Example `blink-ol-01` (lamp, gold B): visual answered **(A)**, text answered **(B)**. The image changed the answer in the wrong direction.
- Example `blink-ol-03` (bird, gold A): both answered **(B)**. The image did not recover the correct box.

Interpretation: on this sample, the model does not reliably compare the two annotated bounding boxes by their outer edges. The visual signal is present (the image tensor and image tokens are non-empty), but the choice is still dominated by the label prior, with errors in both directions.

### Semantic_Correspondence: at chance, dominated by (B)

- Visual 5/20; text-only 3/20; random expectation for four options is 25%.
- Visual predictions: 17×(B), 2×(A), 1×(D), 0×(C).
- The 5 visual correct are 3 gold-(B) plus 2 gold-(A). **No gold-(C) or gold-(D) sample is answered correctly.**
- Example `blink-sc-01` (gold C): visual and text both answered **(B)**.
- Example `blink-sc-03` (gold D): visual and text both answered **(B)**.
- The two visual-only correct examples (`blink-sc-12`, `blink-sc-17`) are both gold-(A), answered (A) only in the visual condition. That is a very narrow exception, not evidence of general correspondence.

Interpretation: the model is not matching the referenced point to the correct red-circled point across the two images. Supplying both images in the correct order is not sufficient. This is consistent with a correspondence/readout failure, but the run does not isolate whether the cause is visual encoding, spatial referencing, option prior, or the fixed prompt.

### Spatial_Relation: the largest visible gain, still uncertain

- Visual 15/20; text-only 10/20; random expectation 50%.
- Paired outcomes: 9 both-correct, 6 visual-only, 1 text-only, 4 both-wrong; exact p = 0.125.
- Visual predictions: 8×(A), 12×(B). Gold: 11×(A), 9×(B).
- The gain is concentrated in gold-(A) “yes” answers: visual gets 7/11, text gets 1/11. Visual gets 8/9 gold-(B) “no”; text gets 9/9.
- Example `blink-sr-02` (“Is the pizza touching the person?”, gold A): visual answered **(B)**, text answered **(B)**.
- Example `blink-sr-13` (gold A): visual answered **(A)**, text answered **(B)**.
- Example `blink-sr-20` (“Is the couch under the suitcase?”, gold A): both answered **(B)**.

Interpretation: there is a real descriptive signal that pixels help some spatial yes/no decisions, especially detecting a positive relation. It is not statistically conclusive at n = 20, and the model still misses four gold-(A) relations and one gold-(B) relation. A task-specific gain of +5 cannot be generalized to “spatial reasoning works.”

## 4. Error taxonomy

| Failure mode | Evidence | Scope |
| --- | --- | --- |
| Second-option collapse | Text 59/60 (B); visual 43/60 (B); no (C) at all | Dominant across all tasks |
| Object-box comparison failure | 5 A→B and 3 B→A errors; no net visual gain | Object_Localization |
| Cross-image correspondence failure | 15/20 visual errors; all C/D gold wrong | Semantic_Correspondence |
| Partial spatial yes-detection | 6 visual-only vs 1 text-only; 4 A→B errors remain | Spatial_Relation |
| Format/parser failure | None: 120/120 valid, 3 output tokens each | None |
| Infrastructure failure | None: 0 errors, 0 retries, 0 cache hits | None |

## 5. What the evidence does and does not isolate

Supported hypotheses:

1. **Option-label prior.** Strongly supported. The model frequently emits (B) even when the official image and question are present. This can mask or mimic perception effects.
2. **Task-dependent visual benefit.** Supported descriptively: Spatial_Relation improves; Object_Localization does not; Semantic_Correspondence remains at chance.
3. **Correspondence/readout bottleneck.** Consistent with the data, but not isolated. The model receives both images in the correct order and still fails; the cause could be visual encoding, the red-circle references, the option mapping, or language prior.

Not established:

1. **“The model cannot see.”** It receives images, and its choices change on some samples. The claim is too broad.
2. **“The model ignores images.”** False as stated: 11 visual-only correct and several visual-only errors show image-dependent behavior.
3. **“NF4 quantization caused the errors.”** No full-precision or alternative-quantization comparison was run. This is a hypothesis, not a finding.
4. **“The prompt caused the errors.”** The fixed answer-format instruction is an adaptation, but no prompt ablation was authorized after inference. The text-only collapse suggests a label prior independent of pixels.
5. **“The custom RuleShift renderer was the only problem.”** BLINK uses official images, yet object localization and semantic correspondence remain weak. The renderer is not exonerated or indicted by this result; the benchmark changes the task and the readout demands.
6. **“Region cropping/tool use would fix this.”** Not tested. Region-aware methods exist; this run provides no causal evidence that cropping or perception programs would help.

## 6. Why the text-only arm is not a clean language baseline

The text-only prompt preserves the official visual wording (for example, “Given the two bounding boxes on the image” and “Given the following two images”) but receives no pixels. It is deliberately a **matched diagnostic**, not an official BLINK condition and not a fair test of language-only reasoning. The model cannot resolve the referents, so its near-constant (B) output is expected to reflect label/position priors. The fact that its accuracy equals the random expectation is therefore not evidence that the questions are “language-solvable” or that the model is guessing uniformly.

## 7. Statistical and design limits

- n = 20 per task; exact paired tests have little power. The overall interval includes zero.
- The sample is fixed-hash selected, not stratified by gold label. Gold (B) is 24/60, which interacts with the observed (B) prior.
- All selected image clusters are singletons, so cluster bootstrap equals sample bootstrap. The audit cannot rule out semantic near-duplicates or shared source photographs that exact hashing misses.
- One checkpoint, one quantization, one prompt adaptation, one greedy decode. No model scaling, no training, no prompt search.
- Semantic items are all 4-choice; the other two tasks are all 2-choice. Chance levels differ, so raw overall accuracy mixes task difficulties.
- Visual-token counts are derived from the recorded image grids (Qwen2.5-VL `spatial_merge_size=2`): 1,351.25 mean, 4,070 max overall; the 20 two-image Semantic requests average 3,291.15. These are exact input-allocation counts, not an attention or evidence-use measure.

## 8. What a follow-up would need to test (not authorized here)

A useful follow-up would have to separate at least four factors:

1. **Option prior:** a label-balanced sample or an explicit option-order control, without changing official labels in the primary analysis.
2. **Visual evidence use:** paired no-image and image conditions with the same questions, plus image-swap or image-ablation controls that preserve format.
3. **Representation/readout:** raw image versus a compact, language-native cue (for example a perception-program-style summary), with the same model and budget. This is the P²-style hypothesis, not a new renderer.
4. **Region/tool budget:** if cropping or region tools are introduced, a fixed, preregistered call budget, a no-tool arm, and a cost-normalized outcome. Region cropping alone is established and is not a novelty claim.

Do not tune this prompt on the 60 observed failures and call the result a re-baseline. Any such follow-up is a new experiment with a new freeze and a new budget.

## 9. Bottom line

The run is technically clean and semantically negative for the strong claim. The model produces valid labels but is dominated by a second-option prior; visual input yields a small, uncertain overall gain, with the clearest task-level signal in Spatial_Relation. Object_Localization shows no net gain, and Semantic_Correspondence is at chance. This supports stopping the custom-renderer route and treating perception/readout as unresolved, not solving it by another prompt iteration.

