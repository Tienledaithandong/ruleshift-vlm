# RuleShift-VLM v2: Nuisance-Control Verification

Status: **VERIFICATION ONLY. FROZEN EXPERIMENT UNCHANGED. 0 REAL REQUESTS.**
Frozen artifact digest: `6b1b26751c029d7fb1d34cfd5e450cc71bdcc41997935da4fc07841d8d0d955b`
Branch: `research/visual-rule-induction-v2`

This note answers the pre-approval questions only. It does not change the
frozen images, prompts, references, selector, assignments, or request order.

## 1. Why the positive and nuisance cards look semantically different

The control contact sheets are side-by-side **review composites**, not matched
semantic pairs. The left and right panels come from different control families:

- The six positive controls are built from base contexts `v2-pair-01-a` through
  `v2-pair-06-a`, using `CONTROL_ASSIGNMENT`. That assignment deliberately swaps
  C4 and C5 relative to the base table:
  - positive C4 = `hazard_goal_swap`;
  - positive C5 = `slippery`.
  This semantic change is what forces the positive action away from `COMMIT`.
- The six nuisance controls are built from base contexts `v2-pair-07-a` through
  `v2-pair-12-a`, using `ASSIGNMENT_A`, the same table as their source. For them:
  - C4 = `slippery`;
  - C5 = `hazard_goal_swap`.

Therefore the positive and nuisance panels on the same control sheet have
different C4/C5 content and different exact actions by design. The nuisance
panel must be compared with **its own source base context**, not with the
positive panel. That comparison is below and is semantically exact.

| Positive control | Source base | Exact action | C4 | C5 |
| --- | --- | --- | --- | --- |
| `v2-control-pos-01` | `v2-pair-01-a` | `PROBE_SIGN` | `hazard_goal_swap` | `slippery` |
| `v2-control-pos-02` | `v2-pair-02-a` | `PROBE_BLUE` | `hazard_goal_swap` | `slippery` |
| `v2-control-pos-03` | `v2-pair-03-a` | `PROBE_SIGN` | `hazard_goal_swap` | `slippery` |
| `v2-control-pos-04` | `v2-pair-04-a` | `PROBE_BLUE` | `hazard_goal_swap` | `slippery` |
| `v2-control-pos-05` | `v2-pair-05-a` | `PROBE_SIGN` | `hazard_goal_swap` | `slippery` |
| `v2-control-pos-06` | `v2-pair-06-a` | `PROBE_BLUE` | `hazard_goal_swap` | `slippery` |

## 2. Nuisance provenance and semantic-table hashes

Hash definition: `SHA-256(canonical_json(exact_table))`, where canonical JSON
uses sorted keys, compact separators, and ASCII escaping. This is a verification
hash derived from the frozen table; it is not a new experimental field.

All six sources use `ASSIGNMENT_A`, so their six exact semantic tables are the
same table. The nuisance controls reproduce that table byte-for-byte.

| Nuisance context | Source base context | Source table SHA-256 | Nuisance table SHA-256 | Source optimal actions | Nuisance optimal actions | Equal |
| --- | --- | --- | --- | --- | --- | --- |
| `v2-control-nui-01` | `v2-pair-07-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |
| `v2-control-nui-02` | `v2-pair-08-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |
| `v2-control-nui-03` | `v2-pair-09-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |
| `v2-control-nui-04` | `v2-pair-10-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |
| `v2-control-nui-05` | `v2-pair-11-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |
| `v2-control-nui-06` | `v2-pair-12-a` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `d32973175bfbbdc4e39e88ddd5c59bd68dba6898d9e4ac0e2260ffc17c00655d` | `["COMMIT"]` | `["COMMIT"]` | yes |

Additional equality checks for every row:

- `exact_table` deep-equals;
- `candidates` deep-equals;
- the entire `reference` object deep-equals, including action, optimal actions,
  values, selector values, recurrence values, commit steps, slot-to-rule map,
  best/runner-up, and margin;
- `public_payload` deep-equals; `prompt_sha256` therefore also matches;
- only the image style, image bytes/hash, request IDs, context IDs, and review
  metadata differ.

Public payload hashes, source = nuisance:

| Nuisance | Public payload SHA-256 (both) |
| --- | --- |
| `v2-control-nui-01` | `cc31b3233fe70b97d44b5d5e80269979c8c4ac9aa7569290fd8995b14b4c8189` |
| `v2-control-nui-02` | `e68d77afc4d7462a8ed52f422cb8358277f6f8099263d1d6cfe967bed5c8fcdf` |
| `v2-control-nui-03` | `af52b97c97112c62eb8a36c415d067c94d083ce488db1ce949f531d8749dece6` |
| `v2-control-nui-04` | `f039bb16f84e5e0bd6e1eea91a6e0986b2916336af313a7c87a003b0047e85fa` |
| `v2-control-nui-05` | `171862f29703494a41a88f541a15d06a27de5bab593b8bd6ab30af48a44ad43c` |
| `v2-control-nui-06` | `90c1b879a53b467a36d00a47d87d8a50ea3e0246fb666f90460db44604ece426` |

## 3. Only visual presentation changes

For each nuisance, the source and nuisance are built from the same
`public_map`, agent position, candidate semantics, and `ASSIGNMENT_A`.
`VisualDecisionContext.render()` calls `render_visual_evidence` with exactly one
different argument: `style="dusk"` instead of `style="default"`. The rendered
images therefore differ, but no semantic-table, public-payload, or reference
field changes.

| Nuisance | Source request / image | Nuisance request / image | Style | Source image SHA-256 | Nuisance image SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `v2-control-nui-01` | `vlm-v2-q-013` / `images/query-013.png` | `vlm-v2-cn-01` / `images/control-nuisance-01.png` | `default` -> `dusk` | `a19f070c94dc1aa92f8b0407e8ec21e9426a448ea4198bb82293926bc11c8040` | `1c7b8f43f8d617ec75c595c1704aa94bd4339fcbdf8ba3c1d6b2f0e9d8f59cd5` |
| `v2-control-nui-02` | `vlm-v2-q-015` / `images/query-015.png` | `vlm-v2-cn-02` / `images/control-nuisance-02.png` | `default` -> `dusk` | `a19f070c94dc1aa92f8b0407e8ec21e9426a448ea4198bb82293926bc11c8040` | `1c7b8f43f8d617ec75c595c1704aa94bd4339fcbdf8ba3c1d6b2f0e9d8f59cd5` |
| `v2-control-nui-03` | `vlm-v2-q-017` / `images/query-017.png` | `vlm-v2-cn-03` / `images/control-nuisance-03.png` | `default` -> `dusk` | `4b9aeaf4faef682e12cc4f828b5a7228e2e714e1431b7001f61c698058ef1446` | `d0182f141220259137e18d27ec3ced4e4ef79739638af5dcbe4eaaedd488caf3` |
| `v2-control-nui-04` | `vlm-v2-q-019` / `images/query-019.png` | `vlm-v2-cn-04` / `images/control-nuisance-04.png` | `default` -> `dusk` | `4b9aeaf4faef682e12cc4f828b5a7228e2e714e1431b7001f61c698058ef1446` | `d0182f141220259137e18d27ec3ced4e4ef79739638af5dcbe4eaaedd488caf3` |
| `v2-control-nui-05` | `vlm-v2-q-021` / `images/query-021.png` | `vlm-v2-cn-05` / `images/control-nuisance-05.png` | `default` -> `dusk` | `87411504b2844df2e04e8f08853ef68d99994140ec5479dd7cc9c6a7fd63358d` | `fe5568f49cd61378c085dd26d132ed628aa1619b17f6565f0a3813272cd1af04` |
| `v2-control-nui-06` | `vlm-v2-q-023` / `images/query-023.png` | `vlm-v2-cn-06` / `images/control-nuisance-06.png` | `default` -> `dusk` | `87411504b2844df2e04e8f08853ef68d99994140ec5479dd7cc9c6a7fd63358d` | `fe5568f49cd61378c085dd26d132ed628aa1619b17f6565f0a3813272cd1af04` |

The image hashes are expected to differ. The semantic-table hashes and the
complete reference objects are identical, so this is presentation-only.

## 4. The model receives only raw request images

Confirmed by four independent checks:

1. `request_manifest.json` has 36 request rows, 36 distinct `image_path` values,
   all under `images/`; **zero** paths contain `contact`, `sheet`, or `review`.
2. `results/vlm_visual_rule_induction_v2/images/` contains exactly 36 raw request
   PNGs. `results/vlm_visual_rule_induction_v2/contact_sheets/` is a separate
   directory with 18 human-review PNGs. No filename in the raw image directory
   contains `contact`.
3. `build_requests()` renders each request with `context.render()` and stores
   that image in the request record. `build_contact_sheets()` is a separate
   function that composes human-only sheets with reference-action captions.
   The runner passes `request.image` to the backend; no contact-sheet object is
   accepted by or reachable from the model request.
4. The private Kaggle source dataset has 145 files. Its `SOURCE_MANIFEST.json`
   has **zero** paths containing `contact` or ending in `.zip`; it contains the
   36 raw request images and excludes the contact-sheet directory. The contact
   sheets are also labeled `HUMAN REVIEW ONLY - NOT MODEL INPUT`.

## 5. The 12 base-pair contact sheets

All 12 pair sheets are provided separately in
`results/vlm_visual_rule_induction_v2/v2_base_pair_contact_sheets.zip`:

| Sheet | Layout | Exact A | Exact B |
| --- | --- | --- | --- |
| `pair-01.png` | A | `COMMIT` | `PROBE_SIGN` |
| `pair-02.png` | A | `COMMIT` | `PROBE_BLUE` |
| `pair-03.png` | B | `COMMIT` | `PROBE_SIGN` |
| `pair-04.png` | B | `COMMIT` | `PROBE_BLUE` |
| `pair-05.png` | C | `COMMIT` | `PROBE_SIGN` |
| `pair-06.png` | C | `COMMIT` | `PROBE_BLUE` |
| `pair-07.png` | A | `COMMIT` | `PROBE_SIGN` |
| `pair-08.png` | A | `COMMIT` | `PROBE_BLUE` |
| `pair-09.png` | B | `COMMIT` | `PROBE_SIGN` |
| `pair-10.png` | B | `COMMIT` | `PROBE_BLUE` |
| `pair-11.png` | C | `COMMIT` | `PROBE_SIGN` |
| `pair-12.png` | C | `COMMIT` | `PROBE_BLUE` |

Archive SHA-256:
`a65537f682b437d0714d9ec17e29a5ce568933ae26df07c447d7fcdc353a9b58`

The archive has exactly 12 files, `pair-01.png` through `pair-12.png`. These
are human-review composites and are not model inputs.

## 6. Verdict

All six nuisance controls preserve their source base context exactly: same
semantic table (`d329...`), same optimal-action set (`COMMIT`), same complete
reference, same candidates, and same public payload. Only palette/presentation
and request identity differ. The model-input set is disjoint from the 18
human-review contact sheets.

No frozen artifact was changed. No model was loaded and no request was sent.
The frozen 36-request run remains unauthorized pending `APPROVE 36`.
