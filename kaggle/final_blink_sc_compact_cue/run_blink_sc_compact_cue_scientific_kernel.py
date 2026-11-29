"""Kaggle wrapper for the separately authorized 72-request compact-cue run.

One private T4 kernel, one 72-row manifest, one attempt per row, no retries.
The wrapper verifies the frozen source packet, experiment manifest, backend,
technical gate, authorization, correction, model files, and runtime pins before
calling the runner. It never imports or parses an evaluator. Partial output is
always preserved.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

WORK = Path(os.environ.get("KAGGLE_WORKING_ROOT", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_ROOT", "/kaggle/input"))
EXPERIMENT = "blink_sc_compact_cue_utility_v1"
OUT = WORK / "results" / EXPERIMENT / "run1"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
RUNNER_REL = "scripts/run_blink_sc_compact_cue.py"
EXPERIMENT_REL = "results/blink_sc_compact_cue_utility_v1"
AUTHORIZATION_REL = "results/blink_sc_compact_cue_utility_v1_execution/AUTHORIZATION.json"
CORRECTION_REL = "results/blink_sc_compact_cue_utility_v1_execution/AUTHORIZATION_CORRECTION.json"
PINS = ("transformers==4.57.6", "accelerate==1.10.1", "bitsandbytes==0.50.2")
EXPECTED_RUNTIME = {"transformers": "4.57.6", "accelerate": "1.10.1", "bitsandbytes": "0.50.2"}
BUDGET_DEVICE_SECONDS = 7200.0
KERNEL_HARD_WALL_SECONDS = 6900.0
RUNNER_WALL_CAP_SECONDS = 6600.0
ATTEMPTS = 72

MANIFEST_SHA256 = "3c4c2d0882fd07332e779375b7fd5a3cb8b9f02efc5802d24a5eaa181a741125"
BACKEND_CONFIG_SHA256 = "a4a29d596d540edf74973a5c8536f1dfd31af037a64a2d01cd1f264937f78a47"
TECHNICAL_GATE_SHA256 = "86fdc64307bc823558068ed1c0cf02f71e15c5770df7940047905e87c9bacbca"
PACKET_CHECKSUMS_SHA256 = "27097535216d498e530cc052dee989bdab4fe6560ebf081fffb437255d393ca0"
SUPPLIED_PACKET_CHECKSUMS_SHA256 = "27097535216d498e530cc052de989bdab4fe6560ebf081fffb437255d393ca0"
AUTHORIZATION_SHA256 = "896df9c308b8fa2160e5b3eeeaf11e74be68df04226adebbc6e07e1501a715a1"
CORRECTION_SHA256 = "54b99411133383c396f47a696b9a72c5a267bcbd96b43c96f62471fadef3c594"
SOURCE_CHECKSUMS_SHA256 = "928aa00c06409ef03760005f4f7b7769cb46066bcd28ed1e7ea469656a0f4286"
PARENT_MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"

EXPECTED_MODEL_FILES = (
    ".gitattributes", "README.md", "chat_template.json", "config.json",
    "generation_config.json", "merges.txt", "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors", "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors", "model-00005-of-00005.safetensors",
    "model.safetensors.index.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")


def write_checksums(root):
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            entries.append(sha256_file(path) + "  " + path.relative_to(root).as_posix())
    (root / "checksums.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")


def verify_checksum_file(root, checksum_path, expected_file_hash, expected_entries):
    if sha256_file(checksum_path) != expected_file_hash:
        raise RuntimeError("checksum manifest hash mismatch: " + str(checksum_path))
    verified = 0
    seen = set()
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        relative = relative.strip()
        if relative in seen:
            raise RuntimeError("duplicate checksum entry: " + relative)
        seen.add(relative)
        path = (root / relative).resolve()
        if not str(path).startswith(str(root.resolve()) + os.sep):
            raise RuntimeError("unsafe checksum path: " + relative)
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError("checksum mismatch: " + relative)
        verified += 1
    if verified != expected_entries:
        raise RuntimeError(f"expected {expected_entries} checksum entries, got {verified}")
    return verified


def resolve_roots():
    code_root = None
    for script in INPUT_ROOT.rglob(RUNNER_REL):
        candidate = script.parent.parent
        if (candidate / "CODE_MANIFEST.json").is_file() and (candidate / "src/ruleshift/agents/vlm_nf4_backend.py").is_file():
            code_root = candidate
            break
    if code_root is None:
        for archive in INPUT_ROOT.rglob("scripts.bundle"):
            source = archive.parent
            if not (source / "CODE_MANIFEST.json").is_file() or not (source / "src.bundle").is_file():
                continue
            target = WORK / "compact_cue_scientific_code"
            target.mkdir(parents=True, exist_ok=True)
            for name in ("CODE_MANIFEST.json", "MODEL_MANIFEST.json", "README.md"):
                if (source / name).is_file():
                    shutil.copy2(source / name, target / name)
            for name in ("scripts", "src", "results"):
                archive_path = source / (name + ".bundle")
                if archive_path.is_file():
                    with zipfile.ZipFile(archive_path) as zf:
                        zf.extractall(target)
            if (target / RUNNER_REL).is_file() and (target / "src/ruleshift/agents/vlm_nf4_backend.py").is_file():
                code_root = target
                break
    if code_root is None:
        raise RuntimeError("compact-cue code root not found under /kaggle/input")
    packet_root = None
    for manifest in INPUT_ROOT.rglob("request_manifest.json"):
        candidate = manifest.parent
        if candidate.name == "g1_dift_final" and (candidate / "checksums.sha256").is_file():
            packet_root = candidate
            break
    if packet_root is None:
        raise RuntimeError("frozen G1 packet not found under /kaggle/input")
    experiment_root = None
    search_roots = (INPUT_ROOT, code_root)
    for root in search_roots:
        for manifest in root.rglob("request_manifest.json"):
            candidate = manifest.parent
            if candidate.name == EXPERIMENT and (candidate / "technical_gate.json").is_file() and (candidate / "checksums.sha256").is_file():
                experiment_root = candidate
                break
        if experiment_root is not None:
            break
    if experiment_root is None:
        raise RuntimeError("frozen experiment packet not found under /kaggle/input or extracted code")
    authorization = None
    correction = None
    for root in search_roots:
        for path in root.rglob("AUTHORIZATION.json"):
            if path.parent.name == EXPERIMENT + "_execution":
                authorization = path
                break
        for path in root.rglob("AUTHORIZATION_CORRECTION.json"):
            if path.parent.name == EXPERIMENT + "_execution":
                correction = path
                break
        if authorization is not None and correction is not None:
            break
    if authorization is None or correction is None:
        raise RuntimeError("authorization records not found under /kaggle/input")
    return code_root, packet_root, experiment_root, authorization, correction


def verify_code(code_root):
    manifest_path = code_root / "CODE_MANIFEST.json"
    if not manifest_path.is_file():
        raise RuntimeError("CODE_MANIFEST.json missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("CODE_MANIFEST.json has no files")
    for relative, expected in files.items():
        path = code_root / relative
        if not path.is_file():
            raise RuntimeError("code file missing: " + relative)
        if sha256_file(path) != expected:
            raise RuntimeError("code hash mismatch: " + relative)
    required = (RUNNER_REL, "src/ruleshift/agents/vlm_nf4_backend.py", EXPERIMENT_REL + "/request_manifest.json", AUTHORIZATION_REL)
    for relative in required:
        if not (code_root / relative).is_file():
            raise RuntimeError("required code input missing: " + relative)
    return manifest_path


def verify_source_packet(packet_root):
    if sha256_file(packet_root / "request_manifest.json") != PARENT_MANIFEST_SHA256:
        raise RuntimeError("frozen G1 request manifest changed")
    return verify_checksum_file(packet_root, packet_root / "checksums.sha256", SOURCE_CHECKSUMS_SHA256, 148)


def verify_experiment(experiment_root, authorization, correction):
    expected = {
        "request_manifest.json": MANIFEST_SHA256,
        "backend_config.json": BACKEND_CONFIG_SHA256,
        "technical_gate.json": TECHNICAL_GATE_SHA256,
        "checksums.sha256": PACKET_CHECKSUMS_SHA256,
    }
    for name, digest in expected.items():
        if sha256_file(experiment_root / name) != digest:
            raise RuntimeError("experiment artifact changed: " + name)
    if sha256_file(authorization) != AUTHORIZATION_SHA256:
        raise RuntimeError("authorization record changed")
    if sha256_file(correction) != CORRECTION_SHA256:
        raise RuntimeError("authorization correction changed")
    manifest = json.loads((experiment_root / "request_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("executable") is not True or manifest.get("request_cap") != ATTEMPTS:
        raise RuntimeError("manifest is not the frozen 72-row manifest")
    if len(manifest.get("requests", [])) != ATTEMPTS:
        raise RuntimeError("manifest request count changed")
    if manifest.get("authorized_scored_requests") != 0:
        raise RuntimeError("manifest authorization field changed")
    auth = json.loads(authorization.read_text(encoding="utf-8"))
    if auth.get("frozen_hashes", {}).get("packet_checksums_sha256") != SUPPLIED_PACKET_CHECKSUMS_SHA256:
        raise RuntimeError("authorization packet hash field changed")
    corr = json.loads(correction.read_text(encoding="utf-8"))
    if corr.get("original_authorization_sha256") != AUTHORIZATION_SHA256:
        raise RuntimeError("correction binds the wrong authorization")
    if corr.get("supplied_packet_checksums_sha256") != SUPPLIED_PACKET_CHECKSUMS_SHA256:
        raise RuntimeError("correction supplied hash changed")
    if corr.get("actual_frozen_packet_checksums_sha256") != PACKET_CHECKSUMS_SHA256:
        raise RuntimeError("correction actual hash changed")
    if corr.get("frozen_packet_bytes_modified") is not False:
        raise RuntimeError("correction reports packet modification")
    if corr.get("authorization_record_rewritten") is not False:
        raise RuntimeError("authorization record was rewritten")
    if corr.get("request_manifest_rewritten") is not False:
        raise RuntimeError("request manifest was rewritten")
    verified = verify_checksum_file(experiment_root, experiment_root / "checksums.sha256", PACKET_CHECKSUMS_SHA256, 21)
    return manifest, verified


def has_model_files(directory):
    return directory.is_dir() and all((directory / name).is_file() for name in EXPECTED_MODEL_FILES)


def find_model_root():
    candidates = []
    for marker in INPUT_ROOT.rglob("model.safetensors.index.json"):
        directory = marker.parent
        if has_model_files(directory):
            candidates.append(directory)
    if not candidates:
        raise RuntimeError("no complete frozen model directory found")
    candidates.sort(key=lambda path: (0 if "qwen25-vl-7b-cc594898" in str(path).lower() else 1, len(str(path))))
    model_root = candidates[0]
    model_manifest = None
    for path in INPUT_ROOT.rglob("MODEL_MANIFEST.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(value, dict):
            continue
        files = value.get("files") if isinstance(value.get("files"), dict) else value
        if not files or not all(isinstance(name, str) for name in files):
            continue
        if value.get("model_id") not in (None, "Qwen/Qwen2.5-VL-7B-Instruct"):
            continue
        if value.get("revision") not in (None, REVISION):
            continue
        model_manifest = (path, files)
        break
    if model_manifest is None:
        raise RuntimeError("model manifest not found")
    manifest_path, files = model_manifest
    for name, expected in files.items():
        if isinstance(expected, dict):
            expected = expected.get("sha256")
        if not isinstance(expected, str):
            raise RuntimeError("model manifest hash missing: " + name)
        path = model_root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError("model file hash mismatch: " + name)
    return model_root, manifest_path


def install_runtime():
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *PINS]
    log("installing pinned runtime: " + " ".join(PINS))
    subprocess.run(cmd, check=True)
    import transformers
    import accelerate
    import bitsandbytes
    actual = {"transformers": transformers.__version__, "accelerate": accelerate.__version__, "bitsandbytes": bitsandbytes.__version__}
    if actual != EXPECTED_RUNTIME:
        raise RuntimeError(f"runtime mismatch: {actual}")
    log("runtime verified: " + json.dumps(actual, sort_keys=True))


def main() -> int:
    started = time.perf_counter()
    summary = {
        "schema_version": "blink-sc-compact-cue-kaggle-scientific-v1",
        "experiment_id": EXPERIMENT,
        "status": "STARTED",
        "started_at": utc_now(),
        "attempts_authorized": ATTEMPTS,
        "attempts_started": 0,
        "completed": 0,
        "automatic_retries": 0,
        "allocated_devices": 1,
        "budget_device_seconds": BUDGET_DEVICE_SECONDS,
        "scored_requests": 0,
        "reference_answers_read": False,
        "evaluator_read": False,
        "dift_rerun": False,
        "authorization_sha256": AUTHORIZATION_SHA256,
        "authorization_correction_sha256": CORRECTION_SHA256,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "KAGGLE_SUMMARY.json", summary)
    try:
        code_root, packet_root, experiment_root, authorization, correction = resolve_roots()
        verify_code(code_root)
        source_files = verify_source_packet(packet_root)
        manifest, experiment_files = verify_experiment(experiment_root, authorization, correction)
        model_root, model_manifest = find_model_root()
        summary.update({
            "code_root": str(code_root),
            "packet_root": str(packet_root),
            "experiment_root": str(experiment_root),
            "model_root": str(model_root),
            "model_manifest": str(model_manifest),
            "verified_source_files": source_files,
            "verified_experiment_files": experiment_files,
            "manifest_sha256": MANIFEST_SHA256,
            "backend_config_sha256": BACKEND_CONFIG_SHA256,
            "technical_gate_sha256": TECHNICAL_GATE_SHA256,
            "packet_checksums_sha256": PACKET_CHECKSUMS_SHA256,
        })
        write_json(OUT / "KAGGLE_SUMMARY.json", summary)
        install_runtime()
        elapsed_before_runner = time.perf_counter() - started
        remaining = KERNEL_HARD_WALL_SECONDS - elapsed_before_runner
        if remaining < 120:
            raise RuntimeError(f"insufficient wall budget for scientific run: {remaining:.1f}s remaining")
        cmd = [
            sys.executable, "-B", str(code_root / RUNNER_REL),
            "--packet", str(packet_root),
            "--manifest", str(experiment_root / "request_manifest.json"),
            "--audit", str(experiment_root / "workload_audit.json"),
            "--backend-config", str(experiment_root / "backend_config.json"),
            "--technical-gate", str(experiment_root / "technical_gate.json"),
            "--packet-checksums", str(experiment_root / "checksums.sha256"),
            "--authorization", str(authorization),
            "--authorization-correction", str(correction),
            "--model-path", str(model_root),
            "--out", str(OUT),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(code_root / "src")
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        log("running 72-request scientific run once; no retries")
        completed = subprocess.run(cmd, check=False, env=env, timeout=min(remaining, RUNNER_WALL_CAP_SECONDS + 120.0))
        runner_summary_path = OUT / "run_summary.json"
        if not runner_summary_path.is_file():
            raise RuntimeError(f"runner did not write run_summary.json (exit={completed.returncode})")
        runner = json.loads(runner_summary_path.read_text(encoding="utf-8"))
        attempts = runner.get("attempts_started")
        responses = runner.get("completed")
        if attempts is None or attempts > ATTEMPTS:
            raise RuntimeError(f"attempt cap or accounting violation: {attempts!r}")
        if responses is None or responses > ATTEMPTS:
            raise RuntimeError(f"response cap violation: {responses!r}")
        if runner.get("automatic_retries") != 0:
            raise RuntimeError("runner reported automatic retries")
        if runner.get("reference_answers_read") is not False or runner.get("evaluator_read") is not False:
            raise RuntimeError("runner reported evaluator access")
        if completed.returncode not in (0, 2):
            raise RuntimeError(f"runner exited with {completed.returncode}")
        summary.update({
            "status": runner.get("status", "TECHNICAL_FAILURE"),
            "attempts_started": attempts,
            "completed": responses,
            "runner_exit_code": completed.returncode,
            "runner_wall_seconds": runner.get("wall_seconds"),
            "runner_accounting": runner.get("accounting"),
            "scored_requests": responses,
            "reference_answers_read": False,
            "evaluator_read": False,
        })
        if runner.get("status") != "COMPLETE" or responses != ATTEMPTS:
            raise RuntimeError(f"incomplete scientific run: {runner.get('status')} {responses}/{ATTEMPTS}")
        summary["status"] = "COMPLETE"
    except subprocess.TimeoutExpired as exc:
        summary.update({"status": "TECHNICAL_FAILURE", "error_type": "TimeoutExpired", "error": str(exc)})
    except Exception as exc:
        summary.update({"status": "TECHNICAL_FAILURE", "error_type": type(exc).__name__, "error": str(exc)})
    finally:
        wall = time.perf_counter() - started
        summary["finished_at"] = utc_now()
        summary["kernel_wall_seconds"] = wall
        summary["allocated_device_seconds"] = wall
        summary["allocated_device_hours"] = wall / 3600.0
        summary["within_gpu_budget"] = wall <= BUDGET_DEVICE_SECONDS
        write_json(OUT / "KAGGLE_SUMMARY.json", summary)
        write_checksums(OUT)
        zip_path = WORK / "blink_sc_compact_cue_scientific_run1.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in OUT.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(WORK))
        log(json.dumps({key: summary.get(key) for key in ("status", "attempts_started", "completed", "allocated_device_seconds", "within_gpu_budget", "error")}, sort_keys=True))
    return 0 if summary.get("status") == "COMPLETE" and summary.get("within_gpu_budget") else 2


if __name__ == "__main__":
    raise SystemExit(main())
