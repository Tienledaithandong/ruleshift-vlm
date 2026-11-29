# BLINK Representation-Controlled Study — SC-Only Amendment v1

**Amendment ID:** `blink_representation_controlled_sc_only_v1`  
**Parent experiment:** `blink_representation_controlled_v1`  
**Status:** DIFT EXECUTED; VLM NOT AUTHORIZED  
**Prepared:** 2026-11-28  
**Authorized real VLM requests:** 0  
**Executed DIFT samples:** 24 / 24 (one setup failure, then 24/24 pass)  
**GPU time used:** 0.233 wall-hours / 0.466 allocated device-hours of 2 h

## 1. Decision being implemented

The human decision narrows G1 to **Semantic Correspondence (SC)** before any
specialist-tool accuracy is observed. The purpose is to satisfy the mandatory
human annotation gate without asking it to approve unresolved Object
Localization geometry, and without executing LLMDet.

This amendment is separate from the parent protocol. The parent 48-sample,
192-request protocol remains an unchanged historical artifact. This file does
not amend, overwrite, or reinterpret it.

## 2. Preserved invariants

| Item | Preserved value |
| --- | --- |
| Parent experiment ID | `blink_representation_controlled_v1` |
| Parent protocol | `docs/BLINK_REPRESENTATION_CONTROLLED_PROTOCOL.md` |
| Parent protocol SHA-256 | `2dc5a3a7b336bb24f4715f874e5d38925285710639774c1cceea4da2398dc8f3` |
| Parent sample count | 48 |
| Parent request cap | 192 |
| Parent request plan SHA-256 | `71190c9c41eb6c0749a460f6a86e7829eff9ef6a6bed1338d4c6cb163f9b178d` |
| Parent public manifest SHA-256 | `e108445f8aa839cfccecbb1b1f7739a171311041bca2272d4017a89e8fbe0ea1` |
| Frozen SC sample IDs | `brc-sc-01` … `brc-sc-24` |
| Native SC answer balance | A6 / B6 / C6 / D6 |
| DIFT settings | pinned below; unchanged from the pre-registered choice |
| GPU cap | 2 h, free Kaggle GPU only |
| VLM cap for this amendment | 96 proposed; **0 currently authorized** |

The parent public manifest, reference manifest, selection audit, request plan,
and checksums are not modified by this amendment.

## 3. Scope

- 24 frozen Semantic Correspondence samples, no replacement, no re-sampling.
- All 24 are retained exactly as selected in the parent packet.
- Object Localization is deferred, not deleted. Its 24 unresolved candidates
  remain in the historical parent packet.
- LLMDet is not executed and does not participate in this amendment.
- No training, no fine-tuning, no prompt tuning, no automatic answer search.

The SC-only sample list and hashes are in
`results/blink_representation_controlled_sc_only_v1/sample_manifest.json`.

## 4. Conditions: 96 request positions

Each sample contributes four positions. No position is executed by this
amendment until the gate and a later explicit VLM authorization are satisfied.

| ID | Input | Purpose |
| --- | --- | --- |
| R0 | Question and options only, no image | Text-only floor |
| R1 | Source and target images, question and options | Image-only baseline |
| R2 | R1 plus the DIFT raw-tool visualization | Dense specialist output |
| R3 | R1 plus the compact DIFT perception program | Compact cue representation |

R2 and R3 must be derived from the **same canonical DIFT tool record**. The
record must be byte-identical before either representation is rendered. R3 must
not contain an image, a mask, an answer label, an evaluator outcome, or any
annotation not present in the shared record.

### Shared record contract

Every SC sample must have one canonical JSON record with at least:

```json
{
  "sample_id": "brc-sc-XX",
  "source_image_sha256": "...",
  "target_image_sha256": "...",
  "source_ref": {"x": 0, "y": 0},
  "target_candidates": {"A": {"x": 0, "y": 0}, "B": {}, "C": {}, "D": {}},
  "scores": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0},
  "dift": {"commit": "9421eb2...", "t": 261, "up_ft_index": 1, "ensemble_size": 8, "prompt": "", "seeds": {}},
  "feature": {"dim": 0, "source_vector_sha256": "...", "target_map_sha256": "..."}
}
```

The record must contain no answer, choice label, evaluator outcome, or
tool-correctness flag. R2 renders its similarity-density overlay and
correspondence visualization from that record. R3 renders the official compact
semantic form from the same record:

```text
<perceptionprogram>
modality: semantic
granularity: point
note: "..."
items:
  - p: "A"
    c: [x, y]
    r: 0.123456
...
</perceptionprogram>
```

The official semantic emitter writes the supplied pixel coordinates unchanged,
formats the similarity to six decimals, and emits no `b` field. The upstream
note's "normalized 0–1000" wording is inconsistent with that emitter; the
record must state which convention it used, and all four candidates must use it
consistently.

The canonical record SHA-256 is the equality contract. R2 and R3 may render
different bytes, but their underlying record hash must be identical.


The position-only plan fixes 96 request slots:

`results/blink_representation_controlled_sc_only_v1/request_plan_position_only.json`

That file is deliberately **not executable**. It contains no real R2/R3
payloads and is not a licence to call the VLM.

## 5. DIFT tool stage, frozen before execution

Official code: `https://github.com/Tsingularity/dift`  
Pinned commit: `9421eb2034396c5b66f1aff37f03e540c264e52f`  
Backbone: Stable Diffusion 2.1, public mirror
`nlightcho/stable-diffusion-2-1` revision
`68d62ebd0e6d2cb9792299c284651a4b7c29f56e`.

Frozen settings:

- timestep `t = 261`
- `up_ft_index = 1`
- `ensemble_size = 8`
- empty prompt `''`
- preprocessing: PIL to tensor, bicubic resize to 768×768,
  normalize `(x / 255 - 0.5) * 2`
- one feature vector at the source REF pixel; cosine similarity against the
  target feature map at each candidate pixel
- ensemble: repeat the **same image at the same timestep**, drawing a fresh
  independent VAE latent sample and fresh `torch.randn_like` noise for each of
  the 8 members, then average the features
- frozen per-image and per-ensemble seeds, recorded in the run manifest before
  execution
- deterministic tie-break for tool-only argmax: A → B → C → D
- no parameter selection using BLINK answers

The public SD2.1 mirror is not cryptographically proven identical to the gated
checkpoint. This is a disclosed limitation of the reproduction, not a licence
to tune against the benchmark.

The exact tool output artifact is missing from the public P² repository. The
official Qwen SC script expects a single auxiliary tool image on the target:
a similarity-density overlay with correspondence visualization. The original
generator is not published. This amendment therefore labels R2 as an
**adapted DIFT raw-tool visualization** and R3 as the official compact semantic
program format. Neither is described as an exact artifact-level reproduction.

## 6. Mandatory human annotation gate

The initial `sc_points.json` was an agent visual transcription, and the
agent-audited intermediate `sc_points_agent_audited.json` remained explicitly
pending human review. The recorded human approval supersedes both.

The reviewer interface used for approval was:

`results/g1_annotations/review_sc_agent_audited.html?scope=sc`

It shows all 24 SC samples and no OL samples. It does not display correct
answers, evaluator outcomes, or tool predictions. For every sample the reviewer
must verify the visible REF marker and all four visible candidate markers, then
check five point assertions. A sample counts as reviewed only when all five are
asserted and it is not marked unresolved.

The reviewer must enter a genuine identity, a genuine UTC timestamp, and the
explicit approval checkbox. The interface never fabricates these values.

The gate passes only after:

1. the human exports `sc_points_reviewed.json`;
2. coordinates and marker identities are checked against the original images;
3. the reviewer identity, UTC timestamp, approval flag, and per-sample point
   assertions are present and genuine;
4. approved annotation hashes are frozen;
5. the SC-specific preflight reports `PASS`.

Recorded approval:

- reviewer: **Tien**;
- reviewed at: **2026-11-28T07:21:13.145Z**;
- approved annotation:
  `results/g1_annotations/sc_points_reviewed.json`;
- approved SHA-256:
  `f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c`;
- SC preflight: **PASS 322/322**.

The approved export is preserved byte-for-byte. Per-sample provenance strings
retain the agent-audit wording; the authoritative approval is the top-level
`review` object in that export.

The SC gate has no OL dependency. Unresolved OL geometry cannot block it, and
SC approval cannot approve OL.

## 7. Tool-only evaluation, before any VLM call

The tool-only endpoint is pre-registered:

- score each of A–D by DIFT cosine similarity to the REF feature;
- choose the argmax with deterministic tie-break A → B → C → D;
- compare accuracy with the 25% random expectation;
- report accuracy by answer position A/B/C/D;
- report all four similarity scores, the top–second margin, and the
  correct–incorrect margin distribution;
- report per-sample failures and coordinate-mapping checks;
- report GPU wall time and peak VRAM.

No VLM request is made merely because DIFT finishes. A separate G2
authorization is required after the G1 report.

## 8. Execution order after approval

1. Validate the human export against the original images.
2. Freeze the approved SC annotation hash.
3. Run the SC-specific preflight with `--strict`.
4. Run DIFT on 4 SC samples as a smoke test on the free Kaggle GPU.
5. If preprocessing, coordinate mapping, four-score extraction, and resource
   checks pass, process the remaining 20 without re-running successful samples.
6. Freeze the real tool records and render R2/R3 from the same records.
7. Prepare the executable 96-row request manifest and hash-freeze it.
8. Stop. Do not call the VLM without a separate explicit authorization.

No smoke result is promoted to a final result. No failed sample is silently
replaced.

## 8.1 Execution record

The authorized DIFT stage completed on all 24 samples. The four-sample smoke
passed, then the remaining 20 passed without rerunning the smoke samples. The
tool-only top-1 result is **14/24 = 58.33%** against 25% random (one-sided exact
binomial p = 0.000523; Wilson 95% CI 38.83%-75.53%). Ten samples failed; five
had the correct answer ranked second and four ranked it last.

The failed setup attempt is included in GPU accounting: 28.79 s wall, 2 T4
devices, no model loaded. All attempts total 838.69 s wall and 1,677.38
allocated device-seconds; peak VRAM was 6,687,616,512 B allocated. The 2-hour
device budget was not exceeded.

R3 programs use the official normalized 0-1000 candidate coordinates; the
canonical records retain original-image pixels. This formatting correction was
made before any VLM call and did not change any DIFT score.

All 24 canonical records, 24 similarity maps, 24 R2 overlays, 24 R3 programs,
and the frozen executable 96-row VLM manifest are in
`results/blink_representation_controlled_sc_only_v1/g1_dift_final/`. The
manifest has `executed_vlm_requests: 0`; no VLM was called.

See `docs/BLINK_SC_ONLY_G2_DECISION_PACKET.md` for all scores, margins, failure
analysis, checkpoint metadata, and matched R2/R3 examples.

## 9. Analysis limits

The SC-only sample is 24. Even a perfect observed difference is a small-sample
observation. Report exact paired counts, paired confidence intervals, and
per-position counts; do not claim a population effect. R3−R2 is the primary
representation contrast; R2−R1 and R3−R1 are secondary. All comparisons are
paired by sample.

## 10. Hard stops

- 0 real VLM requests in this amendment until separately authorized.
- 0 LLMDet executions.
- 0 paid GPU hours.
- No training or fine-tuning.
- No new automatic annotation framework.
- No automatic prompt tuning.
- No modification of the parent 48/192 protocol or its frozen hashes.
- No automatic merge of this amendment into the parent.
- No claim of exact P² reproduction.
