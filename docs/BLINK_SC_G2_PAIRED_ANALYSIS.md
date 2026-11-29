# BLINK SC G2: paired analysis

## Status

**Not estimable.** The authorized run stopped after two completed responses (R0 and R1 for brc-sc-01) and a failed third generation attempt (R2 for brc-sc-01). No R3 response exists and no R2 response was written. Therefore there are zero R2/R3 paired observations, and no primary R3-vs-R2 dataset.

## Planned method (frozen before execution)

Had all 96 requests completed, the analysis would have used the 24 frozen sample identities and the following pre-specified procedure:

1. Score each raw generation with the frozen parser and compare the parsed option with the frozen reference answer. Retain invalid generations and count them as incorrect in the intention-to-treat analysis.
2. Primary comparison: R3 minus R2 accuracy over the same 24 samples. Report both-correct, R3-only, R2-only, and both-wrong counts; the exact two-sided McNemar test on discordant pairs; and a paired percentile bootstrap confidence interval over sample identities.
3. Secondary exploratory comparisons: R1 vs R0, R2 vs R1, R3 vs R1, R2 vs the frozen DIFT top-1, and R3 vs the frozen DIFT top-1. No equivalence claim from a non-significant result.
4. DIFT decomposition for R2 and R3: corrected DIFT errors out of 10, corrupted DIFT-correct predictions out of 14, net correction, agreement with DIFT top-1, selection of DIFT top-2, and recovery of answers ranked third or fourth.
5. Descriptive margin associations only, with no threshold selection or selective-routing proposal.

The pre-specified analysis script is scripts/analyze_blink_sc_g2.py. It was validated on a synthetic fixture but was not applied to a real 96-request dataset because none exists.

## Information-access asymmetry

Even with complete data, the primary R3-vs-R2 contrast would not be a pure representation effect. R2 delivers three images: the two originals, a continuous adapted-DIFT similarity field, candidate rings, and a dense-peak crosshair. R3 delivers two originals plus a compact text program with four scalar scores and four normalized coordinates. The shared canonical DIFT record does not make the projections information-equivalent. Any future R3-vs-R2 estimate must carry this caveat and must not be described as an isolated representation effect.

## Why no partial test is reported

The two completed rows are both from brc-sc-01 and belong to R0 and R1. They do not form an R3/R2 pair. Computing McNemar, a paired confidence interval, or a transition table from zero R2/R3 pairs would produce a degenerate and misleading result. The failure is technical, not evidence about either representation.

The observed first-sample rows are:

| Request | Arm | Raw output | Parsed | Reference | Correct |
|---|---|---|---|---|---|
| brc-sc-01-r0 | R0 | (B) | (B) | C | no |
| brc-sc-01-r1 | R1 | (C) | (C) | C | yes |

These two rows are descriptive only. They are not an accuracy estimate, not a pair, and not a test of R1 vs R0 or of any tool representation.

## Required quantities and their status

| Quantity | Status |
|---|---|
| R2 accuracy | not estimated; 0 R2 responses |
| R3 accuracy | not estimated; 0 R3 responses |
| R3 - R2 risk difference | not estimable |
| Exact two-sided McNemar | not estimable; no discordant R2/R3 pairs |
| Paired 95% CI | not estimable |
| Both-correct / R3-only / R2-only / both-wrong | not estimable |
| Valid-output rates by arm | only R0 = 1/1 and R1 = 1/1 observed; not a 24-sample rate |
| Answer-position distribution | only two requests; not reported as a G2 result |
| DIFT correction / degradation | not estimable for R2/R3 |
| Margin analysis | not estimable for R2/R3 |

## Integrity note

The failed run did not read the privileged annotation during generation. The preflight in the kernel passed without it. The two responses are preserved verbatim, including their raw text. No response was synthesized, no failed response was replaced, and no request was retried.

## Conclusion

The paired analysis is unanswered, not null. No claim of difference, equivalence, or representation effect can be made from this execution.
