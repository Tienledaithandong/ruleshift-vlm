"""Run the released BLINK evaluate.py on the frozen 60-sample subset."""
from __future__ import annotations
import contextlib
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "blink_qwen7b_nf4_rebaseline_v1" / "run"
EVAL = ROOT / "results" / "blink_qwen7b_nf4_rebaseline_v1" / "official_evaluator"
OFFICIAL = ROOT / "data" / "external" / "blink_official_eval" / "evaluate.py"

def main() -> int:
    answers = json.loads((RUN / "official_answers.json").read_text(encoding="utf-8"))
    predictions = json.loads((RUN / "official_predictions.json").read_text(encoding="utf-8"))
    if set(answers) != set(predictions):
        raise SystemExit("answer/prediction keys differ")
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "val_answers.json").write_text(json.dumps(answers, indent=4, sort_keys=True) + "\n", encoding="utf-8")
    pred_dir = EVAL / "val_predictions"
    pred_dir.mkdir(exist_ok=True)
    (pred_dir / "Qwen2.5-VL-7B-Instruct-NF4.json").write_text(json.dumps(predictions, indent=4, sort_keys=True) + "\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("blink_official_evaluate", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    subtasks = ["Object_Localization", "Semantic_Correspondence", "Spatial_Relation"]
    module.subtasks = subtasks
    cwd = Path.cwd()
    import os
    os.chdir(EVAL)
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            accuracy = module.eval_prediction("val", "Qwen2.5-VL-7B-Instruct-NF4")
    finally:
        os.chdir(cwd)
    out = {
        "evaluator": "zeyofu/BLINK_Benchmark eval/evaluate.py",
        "evaluator_selection": "subtasks restricted to the three frozen tasks; val_answers and val_predictions contain only the 60 selected rows",
        "official_evaluator_stdout": buf.getvalue(),
        "accuracy_by_task_and_macro_over_three": accuracy,
    }
    (EVAL / "official_evaluator_result.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
