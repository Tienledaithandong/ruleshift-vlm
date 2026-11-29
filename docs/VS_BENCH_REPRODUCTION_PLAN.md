# VS-Bench Reproduction Plan (Preparation Only)

Status: **PREPARATION COMPLETE. NO VS-BENCH MODEL CALLS. NO VS-BENCH REQUESTS SPENT.**

This document inspects the released VS-Bench repository and dataset for a possible future low-compute reproduction. It does not run a VLM, does not call an API, and does not authorize a VS-Bench experiment.

## 1. Pinned provenance and the released-vs-paper mismatch

| Item | Inspected value |
| --- | --- |
| Paper | *VS-Bench: Evaluating VLMs for Strategic Abilities in Multi-Agent Environments*, arXiv:2506.02387v3, CVPR 2026 (Oral) |
| Paper URL | https://arxiv.org/abs/2506.02387 |
| Code repository | https://github.com/zelaix/VS-Bench |
| Inspected commit | `2c3531cdf91d1b620b4a9015126a242eb305a4d0` (`main`) |
| Dataset repository | `zelaix/VS-Bench` on Hugging Face |
| Dataset revision | `68ea6462f506489ed03ff25352eca81faf58c7ec` |
| Dataset licence | MIT (per dataset card) |

The mismatch is real and must not be smoothed over:

- The paper abstract, repository README, and website describe **ten** vision-grounded environments.
- The Hugging Face dataset card and the actual released parquet tree contain **eight** environments.
- The paper lists: Hanabi, Overcooked, Knights Archers Zombies, Breakthrough, Kuhn poker, Atari Pong, MPE, Coin Dilemma, Monster Hunt, and Battle of the Colors.
- The released parquet files are: Atari Pong, Battle of the Colors, Breakthrough, Coin Dilemma, Hanabi, Kuhn poker, Monster Hunt, and Overcooked.
- **Knights Archers Zombies** and **MPE** are present in the paper list but absent from the released data. The repository has an environment config for Knights Archers Zombies but no MPE config; it also contains extra configs for Simple Push, Tic-Tac-Toe, and a multi-player Atari Pong variant that are not in the paper’s ten.
- The dataset card also says fourteen models, while the paper and website say fifteen. This secondary count drift is another reason to pin claims to a specific artifact.

Consequence: a Kuhn-poker pilot can be an honest **VS-Bench-derived** offline strategic-reasoning study, but it cannot be called a full VS-Bench reproduction, a ten-environment result, or a leaderboard comparison.

## 2. What the released data actually contains

Every released parquet shard has 400 rows and three columns:

```text
next_action: list<int64>
prompt: struct<action: string, image_path: list<string>, observation: string, system: string>
next_legal_actions: string  # JSON object mapping action id -> action token
```

The `image_path` field is a list of base64-encoded PNG strings, not filesystem paths. The model wrapper decodes them in memory. There is no separate answer label, no perception `label` field, and no released `perception/` or `text_reasoning/` directory at the pinned revision. The official code expects those directories for the perception and text-only branches, so those branches are **not directly runnable from this release**.

The strategic-reasoning evaluator is simple and exact:

```python
choose_action, agent_info = await agent.predict(dataset_i, env.regex_patterns)
target_actions = dataset_i["next_action"]
reward = 1 if choose_action in target_actions else 0
```

It selects the first 400 rows returned by the loader, loads `next_legal_actions` as JSON, and evaluates one next-action prediction per sample. There is no retry loop in the evaluator. The repository’s `load_reasoning_config` chooses the image parquet when the agent is a random agent or has `visual_obs: true`; otherwise it tries `data/text_reasoning/<env>.parquet`.

## 3. Candidate environment: Kuhn poker

**Recommendation: use `kuhn_poker` for the first low-compute VS-Bench-derived pilot.**

| Property | Kuhn poker | Why it matters |
| --- | --- | --- |
| Released rows | 400 | Full small split fits a bounded budget; no need to invent a split. |
| Parquet size | 2,286,748 bytes | Small download and cache footprint. |
| Images per sample | 1 | Avoids multi-image harness complexity. |
| Legal actions | 2 (`<PASS>`, `<BET>`) | Low branching; action confusion is interpretable. |
| Unique image sets | 5 across 400 rows | Very low visual diversity; cluster-aware uncertainty will be weak. |
| Official metric | Next-action exact membership accuracy | Directly supported by the released evaluator. |
| Random baseline | Uniform over the two legal actions = 0.5 expected | Cheap, official-code-compatible reference. |
| Strategic content | Private card, pot/bet history, opponent action prediction | Tests a genuine belief-sensitive decision, not only object naming. |

The low image diversity is a limitation, not a convenience to hide. With five unique image sets, image-cluster bootstrap intervals are coarse and can be dominated by a handful of layouts. Report sample-level and image-set-level descriptions, and do not present a narrow interval as strong evidence.

Alternative candidates, ranked for a later stage:

1. **Atari Pong**: 400 rows, 4 chronological frames per sample, 3 legal actions. Better for temporal perception and ball/paddle tracking, but the model must integrate four images and the frames are near-duplicates. Use only after the single-image Kuhn path is stable.
2. **Coin Dilemma**: 400 rows, one image, 5 legal actions, grid/coin/event-table perception. Better for spatial strategy and action confusion, but the image is denser and the action space is larger.
3. **Hanabi / Overcooked**: cooperative, larger files, longer horizons, and more environment machinery. Not first-pilot material on a free T4.
4. **Knights Archers Zombies / MPE**: cannot be recommended from the released dataset because their data is missing at the pinned revision.

## 4. Baselines and what is actually official

| Baseline | Status in this release | Use in a future pilot |
| --- | --- | --- |
| Uniform random legal action | `RandomAgent.predict` is implemented and uses `next_legal_actions` | Directly runnable; report expected accuracy (0.5 for Kuhn) and an empirical seeded estimate. |
| Always `<PASS>` / always `<BET>` | Not an official agent | Descriptive only; label it as a heuristic, not a benchmark baseline. |
| CFR | `CFRAgent` implements `_act`, not `predict`; a Kuhn checkpoint is included | Not directly compatible with the official offline evaluator. A CFR next-action predictor would be a new adapter and must be reported as such. |
| MCTS | `MCTSAgent` implements `_act`, not `predict` | Same limitation; not an official offline-reasoning baseline here. |
| Human / optimal | Paper reports human experiments; no row-level human labels in the release | Do not invent an optimal-action label. |

The only clean traditional baseline for the released offline task is the random legal-action agent. That is a low bar, but it is honest.

## 5. Proposed future pilot (not authorized here)

If a human separately authorizes VS-Bench-derived work, use this bounded design:

- Environment: `kuhn_poker`, pinned HF revision `68ea6462f506489ed03ff25352eca81faf58c7ec`.
- Sample: deterministic hash-ranked 100 of the 400 released rows, independent of model outputs; preserve the official prompt, images, legal-action map, and `next_action`.
- Condition: official visual strategic reasoning only, one greedy request per sample, no retries. Do not create a text-only condition until an official text shard is obtained and pinned; stripping images from the visual prompt is a new adaptation, not the official VS-Bench text condition.
- Request cap: **100 real requests** for the pilot, with a hard stop; no replacement samples, no prompt tuning after inference begins.
- Baselines: seeded random legal-action agent on the same 100 rows; descriptive always-PASS and always-BET rates. Do not call CFR/MCTS “official” offline baselines without an adapter.
- Metrics: exact next-action accuracy, valid-response rate, per-action confusion, random-choice expectation, image-set-cluster-aware intervals (with the five-cluster caveat), request accounting, tokens, latency, and VRAM.
- Claims: “VS-Bench-derived Kuhn poker pilot,” not “VS-Bench reproduction.” The missing two environments and missing perception/text-only splits remain explicit limitations.

Do not start this pilot as part of the current BLINK experiment. It requires a separate authorization and a separate packet freeze.

## 6. Reproduction blockers and stop rules

- **Provenance blocker for full reproduction:** released data has eight environments, the paper claims ten; KAZ and MPE are absent.
- **Condition blocker:** no released perception labels or text-only shards at the pinned revision; those branches cannot be claimed as official.
- **Baseline blocker:** CFR and MCTS are not implemented for `predict`; only random is directly runnable for offline next-action scoring.
- **Statistical blocker:** Kuhn’s five unique image sets make cluster-level uncertainty weak; do not overstate precision.
- **No model calls were made for VS-Bench.** New VS-Bench requests spent: **0**. No API key, paid GPU, or model download was used for this inspection.

## 7. Recommendation

Proceed with **Kuhn poker** only as a future, separately authorized 100-request pilot. First resolve the 8-vs-10 environment mismatch in writing and decide whether the target is (a) a VS-Bench-derived single-environment study or (b) a full ten-environment reproduction that currently lacks two datasets. Do not blur those goals.

## 8. Inspection record

- Downloaded and schema-inspected: `kuhn_poker.parquet` (2,286,748 bytes, SHA-256 `ebe5d99a155be35ff83c2e6a75e6fe6ff389890763799526ccd4f5ef4cb22f72`), `atari_pong.parquet` (474,568 bytes, SHA-256 `9252e63594e4270694da665a595efa54a7f2e81ae34bd2632382cae6bb7f9fd6`), and `coin_dilemma.parquet` (8,765,352 bytes, SHA-256 `625795a0afe43c49520a946aaa139f9f3a4df737219f6feb4a1506271181fca1`).
- The remaining five shards were inventoried from the pinned HF tree but not downloaded, to avoid unnecessary multi-gigabyte transfer.
- Repository files were read directly from the pinned git objects; checkout on Windows failed only because tracked filenames contain `:` characters. This is a host filesystem limitation, not a VS-Bench defect.
- No environment was executed, no agent was instantiated, and no image was sent to a model.
