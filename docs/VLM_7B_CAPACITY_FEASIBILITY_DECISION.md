# Decision Packet: Qwen2.5-VL-7B Capacity Feasibility v1

**Decision date:** 2026-11-27  
**Decision:** `NO-GO (HARDWARE_UNSUPPORTED)` — do not spend the 30-request 7B budget on this session.  
**Model evidence:** none; **0** 7B requests attempted.  
**3B line:** remains closed and unchanged.

## 1. Question

Under the same 12 development contexts and the neutral B2/B4 prompt schemas,
does a frozen `Qwen/Qwen2.5-VL-7B-Instruct` model produce non-degenerate
action selection that meets the preregistered capacity criteria?

Primary arm: **C2** (B4 posterior prompt). Secondary: **C1** (B2 prompt).

## 2. What was authorized

- A new, separate 7B feasibility experiment, not a continuation or replication
  of the closed 3B smoke.
- Six positive controls first, then C1 and C2, each 12 requests.
- Maximum 30 new model requests, no retries.
- Exact 7B checkpoint, BF16, SDPA, deterministic decoding, no quantization,
  no CPU offload, no multi-GPU.

## 3. What was actually done

| Step | Result |
| --- | --- |
| Frozen exact HF snapshot | 16 files, 16,595,981,281 bytes |
| CPU preflight | PASS |
| CPU regression suite | 504 passed |
| Stub dry run | 30/30 synthetic; controls 6/6; no scientific eligibility |
| Kaggle launch 1 (`NvidiaL4`) | setup stop, 0 model calls |
| Kaggle launch 2 (`NvidiaTeslaA100`) | setup stop, 0 model calls |
| Controls executed | 0 |
| C1 executed | 0 |
| C2 executed | 0 |

The two launches both received a `15,636,037,632`-byte GPU. The preregistered
floor is **19 GiB (20,401,094,656 bytes)** total and free, plus CUDA capability
major >= 8 for native BF16. The kernel failed closed in `setup`, before
preflight, model load, or prompt construction. Each manifest records
`response_count: 0`.

## 4. Request accounting

| Item | Budget | Used | Remaining |
| --- | ---: | ---: | ---: |
| 7B requests | 30 | **0** | **30** |
| 3B A1 requests | 48 | 12 | 36 (closed, do not resume) |

No control or capacity prompt was sent. The 30-request budget is not partially
consumed.

## 5. Why this is a stop, not a negative result

The model was never loaded. Therefore:

- no statement about 7B accuracy, regret, action diversity, or probe behavior;
- no C1/C2 comparison with the 3B B2/B4 diagnostic;
- no test of the capacity hypothesis;
- no prompt tuning, no re-freeze, no post-hoc arm substitution.

Calling this a 7B failure would be false. Calling it a capacity pass would also
be false.

## 6. Integrity checks

| Item | Value |
| --- | --- |
| Freeze | `sha256:8f4793834bc0c9e5cb61539c70057f7e1084eaab6499efa1876fdc080edc426a` |
| Checkpoint aggregate | `sha256:73dcec0bbcd7a1e80aea9929c99658a9bdf35480532a99ae1bd60ab8965b057d` |
| Checkpoint bytes | 16,595,981,281 |
| Source files in staged bundle | 111 |
| Exact requests planned | 30 |
| Positive controls planned | 6 |
| Historical B2/B4 prompts | exact; hashes verified |
| RGB requests | 0 |
| Posterior in C1 | none |
| Automatic retries | 0 |

The failed attempts are preserved at:

- `results/kaggle_7b_output_v1/` (requested L4)
- `results/kaggle_7b_output_v2/` (requested A100)
- `results/vlm_7b_capacity_feasibility_v1/hardware_stop.json`

## 7. Preserved 3B result

The closed 3B evidence remains **60 genuine responses** from 12 A1 requests and
48 B1-B4 diagnostic requests, all `COMMIT`, zero probes. The authoritative
12-context diagnostic remains 12/12 valid per arm, accuracy
`0.3333333333333333`, mean regret `2.0928107724292278`, exactly
`always_commit`. No new 3B request was made here.

## 8. Options considered

| Option | Decision | Reason |
| --- | --- | --- |
| Lower the floor / run on the 15.6GB device | Rejected | Would violate the native-BF16 and 19 GiB preregistration; T4-class hardware cannot support the frozen contract. |
| Quantize or switch dtype | Rejected | Explicitly unapproved; would change the object under test. |
| Use the public Kaggle Qwen model | Rejected | Byte-different from the frozen revision. |
| Substitute CPU/offload | Rejected | Not the authorized execution contract; no capacity evidence. |
| Keep retrying accelerators | Stopped | Two eligible requests both landed on the same ineligible device; no evidence another request will differ, and the protocol says stop on hardware failure. |
| Spend the 30 requests anyway | Rejected | Zero valid model calls would be possible without violating the contract. |

## 9. Required conditions for any future 7B attempt

1. Fresh human authorization for a new attempt (the current attempt is closed).
2. Verified GPU with CUDA capability major >= 8 and >= 19 GiB total and free.
3. The same frozen source, protocol, prompts, and checkpoint hashes; any change
   requires a new freeze and new source dataset version.
4. The six controls still run first; 6/6 required before C1/C2.
5. No retries, no quantization, no dtype fallback, no public-model substitution.

## 10. Final disposition

- **7B capacity feasibility:** `HARDWARE_UNSUPPORTED`; untested.
- **3B line:** closed; 60 responses preserved; no resumption.
- **30-request 7B budget:** untouched.
- **Merge:** not authorized; branch `research/vlm-7b-feasibility` remains unmerged.
- **Next action:** obtain an eligible GPU and fresh authorization, or stop the 7B
  line here. Do not silently downgrade the experiment.
