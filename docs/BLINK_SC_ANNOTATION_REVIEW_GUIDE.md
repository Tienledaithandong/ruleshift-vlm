# SC Annotation Review Guide

**Scope:** 24 frozen Semantic Correspondence samples only.  
**Interface:** `results/g1_annotations/review_sc_agent_audited.html?scope=sc`  
**Status:** completed — human approved and preflight PASS.

Recorded approval: reviewer **Tien**, reviewed at
**2026-11-28T07:21:13.145Z**, approved annotation SHA-256
`f1104e624d88d82535f36838a39b318b4633af6aa84697a1cccd04977473cb0c`,
SC preflight **PASS 322/322**.

## Start the interface

From the workspace root:

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

Open:

```
http://127.0.0.1:8765/results/g1_annotations/review_sc_agent_audited.html?scope=sc
```

The SC-only mode hides Object Localization. It does not show answers, evaluator
outcomes, tool scores, or candidate correctness.

## What to verify for each of the 24 samples

1. The source image has one visible white **REF** label and its red ring.
2. The point labeled REF is at the ring center under that label.
3. The target image has four visible white labels **A**, **B**, **C**, **D**,
   each with its red ring.
4. Each point A–D is at the ring center under the matching label.
5. No label is missing, duplicated, or attached to the wrong ring.

Click the image to correct a point if needed. Use **REF** / **A–D** to choose
which point is being edited. A point must describe the visible marker identity,
not whether the candidate is semantically correct.

Then check **REF**, **A**, **B**, **C**, **D** in the five point assertions.
A sample is counted as reviewed only when all five are checked. Use **Mark
sample unresolved** if the marker cannot be verified; explain why in the note.

The six samples already flagged by the agent as ambiguous are
`brc-sc-02`, `brc-sc-09`, `brc-sc-10`, `brc-sc-13`, `brc-sc-21`, and
`brc-sc-23`. The two manually estimated points are `brc-sc-09:D` and
`brc-sc-21:D`. They require particular care, but every sample must be checked.

## Sign-off (completed)

After all 24 samples had five point assertions and no unresolved sample:

1. Enter your genuine reviewer name.
2. Click **Set current UTC** (or enter a genuine UTC timestamp).
3. Check **I approve the checked SC geometry for tool execution**.
4. Click **Export reviewed JSON**.

The export is `sc_points_reviewed.json`. Do not rename it to the canonical file
yourself unless asked. Tell the agent where the downloaded file is. The agent
will validate it against the original images, freeze its hash, and run the
SC-specific preflight. A failed check blocks DIFT; it does not get "fixed" by
changing the reviewer fields.

## What the agent must not do

- invent reviewer identity, timestamp, or approval;
- treat the agent transcription as human-approved;
- show answers or tool predictions in the interface;
- run DIFT before the gate passes;
- use Object Localization unresolved state to block or approve this SC gate;
- merge this amendment into the parent protocol automatically.
