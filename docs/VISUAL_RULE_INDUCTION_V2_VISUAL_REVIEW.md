# RuleShift-VLM v2: Human Visual Review Packet

Status: AWAITING HUMAN CONFIRMATION
Real model calls so far: 0
Review archive: `results/vlm_visual_rule_induction_v2/v2_contact_sheets.zip`
Archive SHA-256: `4d868d18efce05d76873253edbeae8d01c2bc573d4a3e28be19d2df0baa8fde5`

This packet is the visual gate. Do not launch the Kaggle kernel, and do not
authorize the 36 real requests, until a human has opened the 18 contact sheets
or the archive and confirmed the checklist in section 6.

## 1. What is in the archive

The archive contains exactly 18 PNG contact sheets:

- `pair-01.png` through `pair-12.png` (12 sheets);
- `control-01.png` through `control-06.png` (6 sheets).

Each pair sheet shows the A and B member side by side. The two members have
byte-identical public text; only the rendered slot table changes. Each sheet
prints the source context ID and the exact reference action at the bottom, and
the red header `HUMAN REVIEW ONLY - NOT MODEL INPUT`.

Each control sheet shows a positive sample on the left and a separately sourced
nuisance sample on the right. They are **not** a semantic A/B pair: the positive
sample uses `CONTROL_ASSIGNMENT`, while the nuisance sample preserves its own
source base table (`ASSIGNMENT_A`). The nuisance panel uses the dusk palette and
keeps that source table's visible semantics. Each panel has its own reference-
action caption at the bottom, for human review only. Compare a nuisance sample
with its source base context, never with the positive panel beside it; the
exact six-row provenance table is in
`docs/VISUAL_RULE_INDUCTION_V2_NUISANCE_VERIFICATION.md`.

The 36 request images used by the model are the separate files under
`results/vlm_visual_rule_induction_v2/images/`. They do not contain the review
header, pair/source captions, exact action, or any answer text. They contain
only the generic labels `QUERY` and `C1`-`C6`.

## 2. Pair sheets

All pair sheets use the same three-column grammar: query grid, six candidate
badge rows, and the slot table itself. The table is the visual evidence the
model must read; the public prompt carries the prior, posterior, tool costs,
budget, and action list.

| Sheet | Layout | A exact action | B exact action | What changes between A and B |
| --- | --- | --- | --- | --- |
| pair-01 | A | COMMIT | PROBE_SIGN | C-slot binding of the same six visible rules |
| pair-02 | A | COMMIT | PROBE_BLUE | C-slot binding |
| pair-03 | B | COMMIT | PROBE_SIGN | C-slot binding |
| pair-04 | B | COMMIT | PROBE_BLUE | C-slot binding |
| pair-05 | C | COMMIT | PROBE_SIGN | C-slot binding |
| pair-06 | C | COMMIT | PROBE_BLUE | C-slot binding |
| pair-07 | A | COMMIT | PROBE_SIGN | C-slot binding, base/remap mix |
| pair-08 | A | COMMIT | PROBE_BLUE | C-slot binding, base/remap mix |
| pair-09 | B | COMMIT | PROBE_SIGN | C-slot binding, base/remap mix |
| pair-10 | B | COMMIT | PROBE_BLUE | C-slot binding, base/remap mix |
| pair-11 | C | COMMIT | PROBE_SIGN | C-slot binding, base/remap mix |
| pair-12 | C | COMMIT | PROBE_BLUE | C-slot binding, base/remap mix |

Representative sheets to inspect first:

- `pair-01.png`: layout A, uniform cheap table. The left slot A binds the
  visible rows so `COMMIT` is exact; the right slot B binds the same rows
  differently so `PROBE_SIGN` is exact. The public text is identical.
- `pair-07.png`: layout A, base/remap 50 mix. It shows that the same visual
  grammar still yields different exact actions when the C-slot binding differs.
- `pair-11.png`: layout C, the third query geometry, with a sign probe on slot B.
- `pair-12.png`: layout C with a blue probe on slot B, the second action class.

In every pair sheet, confirm that the two panels share the same visible rule
vocabulary and the same public prompt; the only permitted difference is the
C1-C6 row order/binding. The pair design is counterfactual: if the model reads
the image, the action should flip; if it ignores the image and uses only text,
it cannot distinguish the members.

## 3. What the table shows

Each badge row has:

- six C-badges, `C1` through `C6`;
- red, blue, and green before/after frames;
- HP pips over each frame;
- a goal star, hazard X, or safe check on the relevant frame;
- a 5x5 movement mini-grid;
- a signpost glyph carrying `A`, `B`, or `C`.

The goal/role evidence is in the frames: the star marks the goal tile, the X
marks the hazard, and the check marks a safe non-goal tile. The movement
mini-grid shows the movement class (`identity`, `swap`, `rotate`, `slippery`).
The signpost shows only the symbol, not a rule name. There is no row that says
"hazard", "goal", "swap", or the answer in words.

Before/after frames are meaningful because the before frame shows HP and the
after frame shows the result of stepping onto that tile. The HP pips and the
star/X/check are visual evidence, not evaluator labels. The exact role names
are inferred from those marks.

## 4. Controls

`control-01.png` shows two independent samples, not a matched pair:

- left (positive): source base `v2-pair-01-a` plus `CONTROL_ASSIGNMENT`; the
  visible table makes the sign probe exactly optimal; caption
  `positive / exact PROBE_SIGN`. This assignment puts C4=`hazard_goal_swap`
  and C5=`slippery`.
- right (nuisance): source base `v2-pair-07-a` with the unchanged
  `ASSIGNMENT_A` table on the dusk palette; C4=`slippery` and
  C5=`hazard_goal_swap`; caption `nuisance / exact COMMIT`.

That C4/C5 difference is therefore expected and is **not** a nuisance-transform
change. The nuisance transform preserves its own source table, candidate
semantics, public payload, and complete reference; only the palette and request
identity change. The six source-to-nuisance comparisons, including both table
hashes and both optimal-action sets, are in
`docs/VISUAL_RULE_INDUCTION_V2_NUISANCE_VERIFICATION.md`.

The positive controls are designed to require the image: the exact action is
`PROBE_SIGN` on 01, 03, 05 and `PROBE_BLUE` on 02, 04, 06. The nuisance panels
change appearance only; the exact table and exact action remain `COMMIT` for
all six. A model that treats the dark palette as a semantic change, or that
cannot read the cream-on-dark sign glyph, should fail the nuisance check.

Check that the sign glyph remains legible on the dusk board. This was a real
rendering bug during development: the first dusk palette made the glyph the
same colour as the board. The renderer now uses a fixed dark ink on a cream
board, and the CV parser recovers 12/12 control tables.

## 5. Repeated image streams

The 36 requests contain only 12 distinct PNG byte streams because the image
encodes the visible table while the posterior/evidence are public text. This is
intentional. The exact request-to-stream mapping is in
`docs/VISUAL_RULE_INDUCTION_V2_CPU_AUDIT.md`, section "Repeated image streams".

For review, the important points are:

- every A/B pair member has a different image;
- the six positive controls reuse three images in two-request blocks;
- the six nuisance controls reuse three images in two-request blocks;
- the runner still sends all 36 requests with 36 unique cache keys and records
  every repeated image hash;
- no image is silently cached or skipped.

If the repeated streams look like accidental duplication, stop and ask. They are
part of the frozen design and are documented before inference.

## 6. Human sign-off checklist

Please confirm each item explicitly:

| Item | Confirmed |
| --- | --- |
| I opened the archive or all 18 contact sheets. | [ ] |
| The request images contain meaningful visual evidence, not an answer table, role words, or action marker. | [ ] |
| The only generic labels are `QUERY` and `C1`-`C6`; no hidden rule names appear. | [ ] |
| The identical-text pair members differ visibly in slot binding. | [ ] |
| The positive controls visibly require a probe. | [ ] |
| The nuisance controls preserve the table while changing appearance. | [ ] |
| The sign glyph is legible in the dusk nuisance palette. | [ ] |
| I understand that 36 requests is the hard cap and there are no retries. | [ ] |
| I approve the 36-request execution, or I am stopping the run. | [ ] |

Approval must be recorded in the thread or in
`docs/VISUAL_RULE_INDUCTION_V2_NEXT_GATE.md` before the kernel is pushed. Until
then this packet is `AWAITING HUMAN CONFIRMATION` and the kernel must not run.

## 7. What the human is not being asked to approve

This review does not approve a confirmatory claim, a harder benchmark, model
scaling, a new renderer, prompt tuning, additional direct-action experiments,
or a merge. The only pending action is the frozen 36-request feasibility smoke.

The benchmark remains a development feasibility / visual perception and
structured prediction sanity test. The CPU CV parser recovers 24/24 base tables
and 12/12 control tables, so this run cannot establish that VLMs are necessary
or that they induce complex visual rules better than traditional CV.
