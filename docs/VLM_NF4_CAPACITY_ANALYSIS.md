# VLM NF4 Capacity Analysis

**Decision:** `CLOSE_NF4_DIRECT_ACTION_APPROACH`  
**Evidence class:** descriptive 12-context development study; no confirmatory inference  
**Models:** Qwen2.5-VL-3B-Instruct and Qwen2.5-VL-7B-Instruct, both NF4 weight storage with FP16 compute  

## 1. One-sentence result

Both checkpoints loaded, passed 6/6 explicit action controls, and produced valid outputs, but on the 24 benchmark requests they selected `COMMIT` every time, exactly reproducing the `always_commit` baseline and failing every capacity criterion.

## 2. The important dissociation

The controls and the benchmark measure different things, and the models separated them cleanly:

- **Controls:** all 12 control cases (6 per model) were valid, non-fallback, and matched the explicitly requested action, including `PROBE_SIGN` and `PROBE_BLUE`. The models can emit all three action tokens.
- **Benchmark:** all 48 benchmark responses (24 per model) were valid, non-fallback, and selected `COMMIT`. The models did not condition the action on the decision context.

This is not a parser failure, a malformed-output failure, or an inability to produce the probe actions. It is a failure to map the benchmark context to a non-`COMMIT` action under this interface. The positive controls therefore do not support a claim of decision competence; they only establish action-token compliance.

## 3. Quantitative pattern

Every benchmark arm has the same profile:

| Quantity | Q1 (3B) | Q2 (3B) | Q3 (7B) | Q4 (7B) |
|---|---:|---:|---:|---:|
| Valid | 12/12 | 12/12 | 12/12 | 12/12 |
| Optimal | 4/12 | 4/12 | 4/12 | 4/12 |
| Accuracy | 0.3333 | 0.3333 | 0.3333 | 0.3333 |
| Mean regret | 2.0928 | 2.0928 | 2.0928 | 2.0928 |
| Max regret | 5.025 | 5.025 | 5.025 | 5.025 |
| Under-probe rate | 0.6667 | 0.6667 | 0.6667 | 0.6667 |
| Over-probe rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Correct COMMIT cases | 4 | 4 | 4 | 4 |
| Correct probe cases | 0 | 0 | 0 | 0 |

All four arms are numerically identical to `always_commit`. The eight probe-optimal cases per arm account for the entire regret: selecting `COMMIT` in those cases produces the maximum 5.025 regret. The four commit-optimal cases are correct by construction.

The gap to the strongest non-oracle baseline is large: `information_gain` reaches 0.9167 accuracy and 0.0833 mean regret, a difference of −0.5833 accuracy and +2.0095 regret relative to every NF4 arm. Even `always_probe` (0.5833, 0.4648) and `random_valid` (0.5000, 1.2285) are better than the learned arms. The result is a floor, not a near miss.

## 4. No belief sensitivity

The paired contrasts were exactly zero in both models:

- Q2 vs Q1: 0/12 actions changed, accuracy delta 0.0, regret delta 0.0.
- Q4 vs Q3: 0/12 actions changed, accuracy delta 0.0, regret delta 0.0.
- Q3 vs Q1 and Q4 vs Q2 also showed no differences.

The posterior-belief prompt manipulation therefore had no observable effect. This is consistent with a response strategy dominated by a `COMMIT` prior or a prompt-format floor, but the study cannot distinguish those explanations because prompt wording was frozen and not varied.

## 5. Relationship to the historical BF16 3B result

The historical BF16 3B run also produced 12/12 `COMMIT`, accuracy 0.3333, mean regret 2.0928, and max regret 5.025. The NF4 3B arms reproduce those aggregate values exactly, and the secondary comparisons show zero deltas for both Q1 vs B2 and Q2 vs B4.

Two interpretations are compatible with the data:

1. **Behavioral floor independent of precision.** The exact match is what one expects if the limiting factor is the prompt/interface/prior, not numerical precision. This is the more parsimonious reading.
2. **Quantization preserves the same failure.** NF4 did not rescue the behavior, but the experiment cannot separate a quantization effect from the interface effect because there is no 3B BF16 run under a different interface and no 7B BF16 comparator.

The historical comparison is explicitly confounded by quantization, compute precision, and runtime. It must not be reported as an isolated quantization effect.

## 6. What the 7B result does and does not show

The 7B NF4 model loaded successfully on the free T4, used about 5.94 GB allocated / 8.27 GB reserved, and left about 7.14 GB free after load. It generated 30 valid responses with no errors. This is a real feasibility result for **loading and running** the 7B checkpoint under NF4 on this hardware.

It does **not** show that the 7B model has no decision capacity. It shows that this frozen text-only prompt, parser, three-action interface, and NF4 runtime did not elicit a non-constant policy from this checkpoint. A different interface, visual input, prompt, or decoding regime is a different experiment and was not tested here.

It also does not consume or validate the BF16 7B budget. The BF16 7B experiment remains hardware-blocked, never model-loaded, with its 30-request budget untouched. NF4 feasibility is not a substitute for that experiment.

## 7. Why the controls passed but the benchmark failed

The control prompts explicitly state the desired action and are synthetic; the benchmark prompts present a decision context with belief information and ask for a decision. A model can learn the surface instruction "return the named action" without implementing the context-to-action mapping. The observed pattern is exactly that dissociation.

Several non-exclusive explanations remain:

- **Prompt/interface floor:** the benchmark prompt may not make the action consequences or the probe target sufficiently operational for these checkpoints.
- **Action prior:** `COMMIT` may be the dominant continuation under the JSON action schema, especially when the model is uncertain.
- **Belief representation:** the B2/B4 belief text may not be used as a posterior over the hidden tile; the model may treat it as narrative context.
- **Probe semantics:** the model may not connect `PROBE_SIGN`/`PROBE_BLUE` to the information-gathering value described in the prompt.
- **Quantization/runtime:** possible but not necessary to explain the result; the exact match to the BF16 3B aggregate weakens a quantization-specific explanation.

The study was not designed to adjudicate among these. Doing so would require a new preregistration with prompt/interface manipulations or a visual-input manipulation, not post-hoc prompt tuning on these 12 contexts.

## 8. Decision logic

The preregistered eligibility rule required, per arm: ≥11/12 valid, ≥8/12 optimal, at least one correct case in each optimal-action class, a non-constant policy, and mean valid regret strictly below `always_commit`. Every arm failed at least four of the five criteria; all failed optimal count, class coverage, non-constancy, and the strict regret inequality. Validity passed only because the parser accepted `COMMIT` on every case.

Both models therefore fail the capacity gate. Under the preregistered rule, this closes the NF4 direct-action feasibility approach. It does not trigger a visual-feasibility proposal, because neither model passed. No automatic prompt tuning, no follow-on arm, and no merge are authorized by this result.

## 9. Limitations

- 12 development contexts per arm; no held-out test and no population claim.
- Text-only prompts; no RGB or visual input was supplied. The vision towers were quantized but not exercised by benchmark images.
- One deterministic decode per request; no sampling or repeated-measure variance.
- One quantization recipe (NF4, double quant, FP16 compute) and one runtime stack.
- The historical BF16 comparison is confounded and is not a causal quantization estimate.
- The benchmark prompt and action schema were frozen before execution; no prompt tuning was allowed, so the study cannot separate interface weakness from model capacity.
- The post-run analysis amendment corrected a historical ID lookup only; it did not change any model data.

## 10. What would count as new evidence

A future experiment would need a new preregistration and a genuinely different manipulation, for example:

- a visual-input feasibility study that supplies the map/image the model is asked about;
- a prompt/interface study that varies how probe value and belief are expressed, with fresh contexts;
- a capacity study at a larger scale or different checkpoint family, with its own budget and hardware gate.

None of these is authorized or started here. Reusing these 12 contexts to tune a prompt would convert a development result into a contaminated one and is explicitly out of scope.

## 11. Bottom line

NF4 made the 7B checkpoint runnable on a free T4, but neither 3B nor 7B converted that feasibility into conditional decision behavior. The observed policy is exactly `always_commit`, with no belief sensitivity and no probe-class success. The correct conclusion is to close this direct-action NF4 approach, preserve the negative result, and require a separately preregistered question before any further VLM decision experiment.
