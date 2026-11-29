"""Compute deterministic non-VLM baselines for blink_representation_controlled_v1.

No model, GPU, or tool is invoked. Tool-only scoring is optional and is
reported per task; Object Localization remains not estimable without official
candidate-box annotations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ruleshift.evaluator.blink_representation_controlled import (  # noqa: E402
    baseline_report,
    load_source_rows,
    prior_exclusions,
    select_samples,
    TASKS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "external" / "blink" / "raw")
    parser.add_argument("--prior-manifest", type=Path, default=ROOT / "results" / "blink_qwen7b_nf4_rebaseline_v1" / "request_manifest.json")
    parser.add_argument("--tool-records", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "blink_representation_controlled_v1_baselines.json")
    return parser.parse_args()


def load_tool_records(path: Path | None) -> dict[str, dict] | None:
    if path is None:
        return None
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sample_id = record.get("sample_id")
        source_idx = record.get("source_idx")
        if not sample_id and not source_idx:
            raise ValueError("tool record has no sample_id/source_idx")
        if sample_id:
            records[str(sample_id)] = record
        if source_idx:
            records[str(source_idx)] = record
    return records


def main() -> int:
    args = parse_args()
    rows_by_task = load_source_rows(args.raw)
    excluded_ids, excluded_hashes = prior_exclusions(args.prior_manifest)
    selected, _audit = select_samples(rows_by_task, excluded_ids, excluded_hashes)
    candidates = []
    for task in TASKS:
        for row in rows_by_task[task]:
            if row.idx in excluded_ids:
                continue
            if any(digest in excluded_hashes for digest in row.image_hashes):
                continue
            candidates.append(row)
    report = baseline_report(selected, candidates, load_tool_records(args.tool_records))
    report["source_rows"] = {task: len(rows_by_task[task]) for task in TASKS}
    report["candidate_rows"] = len(candidates)
    report["selected_rows"] = len(selected)
    in_scope_ids = {row.idx for task in TASKS for row in rows_by_task[task] if row.idx in excluded_ids}
    report["prior_manifest_ids"] = len(excluded_ids)
    report["prior_task_ids"] = len(in_scope_ids)
    report["prior_image_hash_exclusions"] = len(excluded_hashes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
