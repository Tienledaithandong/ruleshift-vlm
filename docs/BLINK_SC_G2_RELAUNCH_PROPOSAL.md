# BLINK SC G2 — Relaunch Decision and Proposal

**Decision: NO G2-v2 LAUNCH.** The dual-T4 feasibility condition was not met. G2-v1 remains a closed technical failure, and the R3-vs-R2 scientific question remains unanswered. No 96-request run is proposed, prepared for automatic launch, or combined with G2-v1.

## 1. Why there is no G2-v2 proposal

The authorized feasibility gate required a successful worst-case 3-image generation with a documented safety margin. The dual-T4 run did not achieve it:

- The actual device map was correct: visual encoder on GPU 0, language model and `lm_head` on GPU 1.
- The worst-case `brc-sc-01-r2` fixture still requested **4.03 GiB** on GPU 1 with only **3.65 GiB free**, and failed with `CUDA out of memory`.
- Forcing `EFFICIENT_ATTENTION` did not remove the tensor; it failed with `No available kernel` because the language model uses 28 query heads and 4 KV heads, a GQA shape the available T4 fused kernels reject.
- Two synthetic attempts were used; both failed. No 2-image generation was attempted after the worst case failed.

Therefore the honest outcome is **infeasible under the authorized constraints**, not “conditionally feasible.” A 96-request G2-v2 run on this backend would be expected to fail on the same worst-case R2 requests.

## 2. What is preserved

All scientific inputs remain frozen and unchanged:

- 24 SC samples, annotation, evaluator, and frozen request order.
- R0, R1, R2, R3 prompts and representations.
- Original images, DIFT outputs, R2 overlays, image dimensions, preprocessing, and image counts.
- Qwen2.5-VL-7B-Instruct revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, NF4 double quant, FP16 compute.
- Generation settings: greedy, `max_new_tokens=8`, `use_cache=True`.

G2-v1’s completed responses, third-attempt OOM, and failure packet are preserved. The recovery run’s failed attempts and device map are preserved separately. The two runs are **not** merged scientifically.

## 3. What would require a separate human decision

The failed run narrows the problem to the language-model attention path. The following are technical directions, **not authorized changes**, and none is ready for automatic execution:

1. **GQA-aware fused attention.** Expand/repeat the 4 KV heads to the 28 query heads before SDPA, or use a fused GQA kernel that supports the ratio. This must be tested for numerical equivalence and memory, and would be a runtime change relative to G2-v1.
2. **Last-token-only logits.** `logits_to_keep=1` could remove the 3.52-GiB full-vocabulary logits tensor while preserving greedy next-token semantics. It is an optimization, but must be explicitly validated.
3. **Combined attention and logits change.** Even if the 4.03-GiB attention tensor is removed, the remaining model, KV cache, logits, and activations must fit with a measured safety margin; the failed run does not prove that.
4. **A genuinely different scientific protocol.** Reducing images, reducing resolution, shortening prompts, changing the model, or changing the quantization would alter the scientific question. Such a protocol requires separate preregistration, not a G2 backend tweak.

Paid GPU, larger hardware, CPU offload, disk offload, and a new model are outside the authorization and are not proposed.

## 4. Conditions for any future feasibility review

Any later review should require all of the following before a scientific run:

- A new, explicit budget and attempt cap; the remaining **307.036 device-seconds** from this recovery stage are not a mandate to spend.
- One backend for all four arms; no condition-specific runtime, no R2-only fallback, and no selection by correctness.
- The same frozen model, images, prompts, preprocessing, image order, quantization, generation settings, and evaluator.
- A worst-case 3-image synthetic success **and** a representative 2-image success, with per-device peak allocated/reserved/free VRAM, load memory, prefill memory, latency, and accumulation across consecutive calls.
- A documented safety margin, not merely “it fit once.”
- A separate decision that explicitly addresses the GQA/attention change and its numerical validation.

## 5. Scientific status

The R3-vs-R2 comparison is **not estimable** from G2. The two completed G2-v1 responses are technical records only. They do not answer whether the compact semantic program (R3) matches or differs from the DIFT density overlay (R2), and they must not be interpreted as a negative or positive representation result.

## 6. Required follow-up

1. Keep G2 closed as a technical failure.
2. Keep the R3-vs-R2 question unanswered.
3. Review a lower-memory protocol separately, including the GQA-aware attention direction, before authorizing any further GPU work.
4. Do not launch G2-v2 automatically and do not combine G2-v1 response rows with any future packet.

## 7. Evidence

- `docs/BLINK_SC_G2_OOM_ROOT_CAUSE.md`
- `docs/BLINK_SC_G2_DUAL_GPU_FEASIBILITY.md`
- `results/blink_representation_controlled_sc_only_v1/g2_memory_feasibility_failure/`
- `results/blink_representation_controlled_sc_only_v1/g2_technical_failure_oom/`
