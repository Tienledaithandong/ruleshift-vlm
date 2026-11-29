# Atomic visual grounding v1 — next decision

**Decision status:** close the current model-renderer route for the v2 question.  
**Do not** resume v2, spend its remaining 30 requests, prompt-tune this renderer, or launch a follow-up experiment automatically.

## Why

The one authorized run completed, attempted all 18 requests, produced 18/18 valid single-enum answers, and passed the leakage and accounting checks. It nevertheless failed three preregistered development gates:

- 9/12 exact visual answers, below 10/12;
- 3/6 both-correct semantic pairs, below 5/6;
- object role at 2/4, below the required 3/4 per family.

The failures are not formatting failures. They are exactly the target capability:

- object-role binding failed on both alpha layouts;
- horizontal LEFT failed while vertical directions and the matched RIGHT case passed;
- only the sign family was perfect.

A model that could reliably perform atomic visual grounding would not show this one-sided pair pattern. The result is sufficient to reject this **7B NF4 model + renderer + single-enum contract** as a dependable instrument for the compositional rule-induction question. It is not evidence that Qwen2.5-VL or VLMs generally cannot perform visual reasoning.

## What is closed

1. **v2 remains officially closed** at `POSITIVE_CONTROL_GATE_FAILED`. Its frozen parser, six genuine responses, post-hoc fence-removal diagnostic, and 30 unused requests stay untouched.
2. **This renderer line is closed as a path to a compositional experiment.** No prompt iteration, no new renderer variant, no “one more seed,” and no use of the failed masks to tune the model.
3. **No compositional-binding experiment is authorized** because the atomic prerequisite failed.
4. **No merge.** The branch stays unmerged and the evidence stays in `results/vlm_atomic_visual_grounding_v1/`.

## Recommended next move (separate authorization required)

**Benchmark-first re-baseline, not another custom renderer.**

Use an established visual reasoning / visual grounding benchmark to test whether the frozen model has the atomic capabilities under a validated, externally comparable protocol. The benchmark should include object-attribute binding, spatial relations, and at least one compositional split. This separates “the renderer is the problem” from “the model lacks the capability” before any new architecture investment.

Only if that benchmark shows intact atomic grounding and a specific binding bottleneck should a **region-aware perception architecture** be considered — for example, explicit object/region extraction followed by a small symbolic binding layer. That would be a new project with its own preregistered budget, not a continuation of v2 or this diagnostic.

A benchmark-first result would also give a defensible stopping rule: if the model fails established atomic grounding, stop the model-renderer programme rather than rebuilding the renderer; if it passes, the next question is compositional binding, not basic perception.

## What would reverse this decision

This decision should be revisited only with new, independently authorized evidence, such as:

- a validated benchmark showing this checkpoint has strong atomic object-role and spatial binding;
- a demonstrated renderer artifact that explains the alpha-only failures without changing the model or the frozen packet;
- a new model/quantization configuration that passes the same preregistered gates on unseen stimuli.

Anecdotes, prompt edits, or a larger sample from the same frozen packet would not reverse it.

## Accounting and provenance

- New real requests spent: **18/18**. No retries; no cache.
- v2 remaining requests: **30**, untouched.
- Run: https://www.kaggle.com/code/tiennamlee/ruleshift-vlm-atomic-visual-grounding-v1
- Results: `docs/ATOMIC_VISUAL_GROUNDING_RESULTS.md`
- Protocol: `docs/ATOMIC_VISUAL_GROUNDING_PROTOCOL.md`
- Raw evidence: `results/vlm_atomic_visual_grounding_v1/run/`
