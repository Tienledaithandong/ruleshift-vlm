# BLINK Representation G2 Decision Packet

Status: **G1 blocked at annotation review; G2 not authorized.**
Experiment: blink_representation_controlled_v1
Date: 2026-11-28

## 1. Decision requested

Choose one:

- **A. Approve annotations and resume G1.** A human reviewer validates the 24 SC pairs and enters the 48 OL boxes, then authorizes the 4+4 tool smoke.
- **B. Narrow the scope with a written amendment.** Run SC only, with a separately reviewed plan and no OL claims.
- **C. Close the reproduction route.** Do not build another benchmark or detector stack.

## 2. Evidence

Completed:

- official P2 audit and exactness classification;
- 48-sample frozen selection with balanced native labels;
- 192-row position-only request plan;
- answer-blind annotation interface;
- 24 SC pairs with provisional geometry and review overlays;
- corrected DIFT specification.

Not completed:

- independent human approval of SC geometry;
- 24 OL candidate-box pairs;
- any specialist tool execution;
- any tool-only score;
- any real R2/R3 record;
- executable 192-row manifest.

## 3. Resource accounting

| Item | Used | Limit |
| --- | ---: | ---: |
| Free Kaggle GPU time | 0.0 h | 2.0 h |
| Paid GPU time | 0.0 h | 0 |
| LLMDet runs | 0 | 4 smoke then 24 |
| DIFT runs | 0 | 4 smoke then 24 |
| Real VLM requests | 0 | 0 |
| Training/fine-tuning | 0 | 0 |

No Kaggle kernel was launched for G1. No checkpoint was downloaded to a GPU runtime.

## 4. Why the annotation gate matters

The paper supplies candidate point or box coordinates as part of the perception program. BLINK does not publish those coordinates as dataset columns. Recovering them from visible markers is an adaptation.

If the geometry is wrong, R3 contains wrong candidate evidence and the tool-only baseline is meaningless. A VLM comparison would then measure annotation error, not representation quality.

The current SC values are agent transcriptions, not human-approved ground truth. The OL values are rejected automatic suggestions. Proceeding would violate the human-review condition.

## 5. Recommended next action

1. Open results/g1_annotations/review.html with a local static server.
2. Check all 24 SC pairs; pay special attention to brc-sc-02, brc-sc-09, brc-sc-10, brc-sc-13, and brc-sc-23.
3. Enter both boxes for all 24 OL images.
4. Export and replace the provisional JSON only after the counts and hashes match.
5. Record reviewer identity, timestamp, and approval in annotation_manifest.json.
6. Authorize a 4 SC + 4 OL tool smoke, not the full run.

If this review is not completed, the correct decision is **C: close the route**. Do not substitute another detector, benchmark, or automatic annotation loop.

## 6. What G2 would require later

G2 remains a separate written GO after G1 tool results:

- approved annotation hashes;
- real DIFT and LLMDet records;
- tool-only scores with all candidate similarities;
- matched R2/R3 hashes;
- runtime and peak VRAM;
- no technical stop condition triggered;
- a resource plan below the remaining GPU budget.

No 192-request VLM experiment is authorized by this packet.
