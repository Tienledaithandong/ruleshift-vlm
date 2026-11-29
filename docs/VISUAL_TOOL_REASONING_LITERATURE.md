# Visual Tool Reasoning: Literature Audit

Status: **AUDIT COMPLETE. NO NOVELTY CLAIM FOR REGION CROPPING OR TOOL-ASSISTED PERCEPTION.**

This audit positions the closed RuleShift renderer line and the benchmark-first re-baseline against established work. It is deliberately conservative: a paper’s abstract is not treated as proof of a mechanism, and 2026 preprints are labeled as such.

## 1. Anchor paper: perception programs, not more pixels

**Muhammad Kamran Janjua, Hugo Silva, Di Niu, Bahador Rashidi. “Don’t Show Pixels, Show Cues: Unlocking Visual Tool Reasoning in Language Models via Perception Programs.” arXiv:2604.12896, CVPR 2026.**

- URL: https://arxiv.org/abs/2604.12896
- Code: https://github.com/AISmartPerception/perception-programs

The paper’s argument, in its own terms: multimodal models are increasingly paired with vision tools such as depth, flow, and correspondence, but feeding raw, dense tool outputs into an LLM is misaligned with language-native reasoning. The authors introduce **Perception Programs (P²)**, a training-free, model-agnostic method that rewrites tool outputs into compact, structured, language-native summaries. Across six perception-centric BLINK tasks, P² improves over base models and raw tool-augmented baselines; the abstract reports a 22% average gain, with GPT-5 Mini rising from 41.35% to 86.47% on multi-view reasoning and from 52.42% to 81.45% on relative depth, and 15–40% absolute gains on smaller models such as InternVL3.5-4B and Qwen3VL-4B.

Implications for this project:

1. The paper explicitly challenges the assumption that the bottleneck is “more tool calls or larger MLLMs.” It locates a bottleneck in **how tool outputs are represented** and read out by the language model.
2. This is consistent with the atomic diagnostic’s pattern: valid outputs and some correct signs/directions, but unstable object-role binding. It does **not** prove that representation was the cause; our diagnostic did not manipulate tool-output representation.
3. It is a direct reason not to build another custom pixel renderer as the next move. A representation/readout intervention is a different hypothesis and would need its own preregistration.
4. The paper’s evidence is perception-centric. It does not establish that perception programs solve strategic belief updates, opponent modeling, or multi-agent planning.

## 2. Visual grounding and region-aware perception are established

| Work | What it establishes | Consequence for our claims |
| --- | --- | --- |
| **BLINK** (Fu et al., arXiv:2404.12390) | 14 classic CV tasks reformatted into 3,807 multiple-choice questions with single or multiple images; humans 95.70%, GPT-4V 51.26%, Gemini 45.72%. The benchmark targets perception that “resists mediation through natural language.” | Our 60-sample, 3-task subset is a bounded re-baseline, not a BLINK reproduction or leaderboard result. |
| **LocateBench** (arXiv:2410.19808) | Dedicated evaluation of instruction-conditioned locating; multiple prompting approaches. | Object localization is an established measured capability, not a new problem. |
| **GroundingME** (groundingme.github.io) | Multi-dimensional grounding evaluation; reports failures including rejection/hallucination behavior. | “The model can see” is not the same as “the model grounds the referred region.” |
| **Grasp Any Region (GAR)** (arXiv:2510.18876) | Region-level MLLM with RoI-aligned feature replay and global context; GAR-Bench measures single-region and multi-region interactions. | Region-aware architectures and region benchmarks already exist. Cropping a region and feeding it back is not novel by itself. |
| **Point-It-Out** (arXiv:2509.25794) | Multi-stage visual grounding benchmark for embodied reasoning with multiple-choice annotations. | Grounding failures are a recognized benchmark dimension, not a gap we can claim. |

**Claim boundary:** this project may claim a *specific measurement* of one frozen checkpoint on a fixed BLINK subset. It may not claim to invent region cropping, region-aware perception, visual prompting, or tool-assisted grounding.

## 3. Visual correspondence and multi-image matching

| Work | What it establishes | Consequence |
| --- | --- | --- |
| **BLINK Semantic Correspondence** | Official BLINK subtask; asks which point in one image corresponds to a marked point in another. | Our selected semantic samples are official two-image questions; we preserve both images as separate model inputs. |
| **MMVM 150K / CoLVA** (Zhou et al., arXiv:2501.04670; ICCV 2025) | Large benchmark and training data targeting visual correspondence shortcomings of MLLMs; reports poor visual matching across many models. | Correspondence is a known weakness with an existing benchmark and intervention literature. We cannot present a two-image failure as a new discovery. |
| **SOCO** (Dünkel et al., arXiv:2605.31597, 2026 preprint) | Separates semantic object correspondence into local part semantics and spatial configuration; 100 categories, 4,000 images, 20k intra-category and 20k cross-category pairs. | Correspondence has a richer evaluation space than a single BLINK subtask. A small BLINK subset cannot adjudicate the construct. |

Implication: the selected Semantic Correspondence arm is a diagnostic of multi-image correspondence, not a comprehensive correspondence study. It preserves the official image pair and does not concatenate images or add marks.

## 4. Visual tool use and information acquisition

| Work | What it establishes | Consequence |
| --- | --- | --- |
| **VisualToolBench** (arXiv:2510.12712) | 1,204 open-ended visual tool-use tasks (603 single-turn, 601 multi-turn) across five domains, with rubrics; argues that models struggle to transform visual content and integrate tools. | Tool use is already benchmarked; “using a crop tool” is not a novel contribution. |
| **VTC-Bench** (arXiv:2603.15030, 2026 preprint) | Compositional visual tool chaining; argues tool execution/composition is a bottleneck. | If we later study tool chains, we must compare against this line rather than claim a new tool-use paradigm. |
| **AdaTurn** (arXiv:2607.14547, 2026 preprint) | Budget-aware test-time scaling for active visual perception; conditions the policy on allowed turns and trains boundary behavior to avoid catastrophic truncation. | Budget-aware visual interaction is an active research topic. A fixed request cap is necessary but not itself novel. |
| **Starve to Perceive** (arXiv:2605.18603, 2026 preprint) | Constrains visual bandwidth so a single view cannot suffice, forcing active perception; argues models can mimic tool operations without functionally depending on them (“lazy perception”). | This is a sharper version of our concern: tool calls can be decorative. Any future tool-use experiment needs a no-tool and fixed-budget comparison, not just an accuracy gain. |

### What is genuinely open

The open question is not “can a VLM crop a region?” It is:

> Under an exact, preregistered budget of visual observations or tool calls, when does an additional observation produce a *causal* gain in a strategic decision, and when does it only add cost or reinforce a language prior?

That question combines:

- cost-normalized perception (BLINK-style tasks);
- representation/readout of visual evidence (P²-style programs);
- belief-sensitive action prediction in a multi-agent setting (VS-Bench-style reasoning);
- uncertainty-aware stopping (budget-aware active perception).

A credible future contribution would have to isolate these factors with matched no-tool, fixed-budget, and representation-controlled conditions. It cannot be “region cropping for VLMs.”

## 5. Strategic VLM planning and multi-agent reasoning

| Work | What it establishes | Consequence |
| --- | --- | --- |
| **VS-Bench** (arXiv:2506.02387, CVPR 2026 Oral) | Ten vision-grounded multi-agent environments; perception, next-action strategic reasoning, and normalized episode return; fifteen models in the paper. | The benchmark is the right family for strategic VLM work, but the released data is eight environments and lacks the perception/text-only splits. See `docs/VS_BENCH_REPRODUCTION_PLAN.md`. |
| **RTSGameBench** (arXiv:2606.18950, 2026 preprint) | Real-time-strategy benchmark for long-horizon planning, coordination, opponent modeling, and decision-making under uncertainty. | Long-horizon strategic VLM evaluation is already an active direction; a Kuhn-poker pilot is a low-compute probe, not a general strategic-reasoning solution. |

**Claim boundary:** a Kuhn-poker next-action result would be evidence about one small, released, partially duplicated environment. It would not establish general strategic reasoning, and it would not repair the missing VS-Bench environments.

## 6. How the closed renderer line fits

The accepted atomic result is `ATOMIC_DIAGNOSTIC_COMPLETED_GATES_FAILED`: 18/18 requests, 0 retries, visual 9/12 exact, masks 1/6, matched visual 5/6 versus mask 1/6, object role 2/4. The failure was semantic object-role binding, not invalid formatting.

What this supports:

- stopping the **7B NF4 + custom renderer + single-enum contract** as a dependable instrument for the compositional question;
- treating the next step as benchmark-first measurement, not another renderer iteration;
- taking representation/readout seriously, as P² argues, without claiming P² explains our result.

What this does **not** support:

- “Qwen2.5-VL cannot do visual reasoning.”
- “Region cropping is a new idea.”
- “Tool-assisted perception is the missing method.”
- “The atomic diagnostic proves a representation bottleneck.”

## 7. Research gap statement (defensible form)

A defensible gap statement is:

> Existing benchmarks measure visual perception, visual correspondence, or strategic next-action accuracy, and existing methods improve tool-output representation or active perception. What remains under-tested is a **cost-normalized, cluster-aware, paired evaluation of whether extra visual evidence causally improves strategic action prediction under a fixed request budget**, with explicit no-tool and representation controls.

This is narrower than “novel region-aware perception” and is consistent with the literature above. It also sets a high bar: a future experiment must preregister the budget, the stopping rule, the image-cluster unit, and the no-tool condition before inference.

## 8. Source list

Primary sources consulted:

- BLINK: https://arxiv.org/abs/2404.12390
- BLINK repository: https://github.com/zeyofu/BLINK_Benchmark
- BLINK dataset: https://huggingface.co/datasets/BLINK-Benchmark/BLINK
- P²: https://arxiv.org/abs/2604.12896
- P² code: https://github.com/AISmartPerception/perception-programs
- VS-Bench: https://arxiv.org/abs/2506.02387
- VS-Bench repository: https://github.com/zelaix/VS-Bench
- VS-Bench dataset: https://huggingface.co/datasets/zelaix/VS-Bench
- MMVM/CoLVA: https://arxiv.org/abs/2501.04670
- SOCO: https://arxiv.org/abs/2605.31597
- LocateBench: https://arxiv.org/abs/2410.19808
- GAR: https://arxiv.org/abs/2510.18876
- Point-It-Out: https://arxiv.org/abs/2509.25794
- VisualToolBench: https://arxiv.org/abs/2510.12712
- VTC-Bench: https://arxiv.org/abs/2603.15030
- AdaTurn: https://arxiv.org/abs/2607.14547
- Starve to Perceive: https://arxiv.org/abs/2605.18603
- RTSGameBench: https://arxiv.org/abs/2606.18950

The 2026 preprints are cited as related work, not as settled consensus. The named P² paper is included exactly as requested; its claims above are quoted or paraphrased from its abstract and are not extrapolated to strategic reasoning.
