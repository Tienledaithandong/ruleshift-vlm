"""Stage the approved SC geometry and a private, tool-only Kaggle kernel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
APPROVED = ROOT / "results/g1_annotations/approved"
STAGED = ROOT / "kaggle_stage/blink_sc_dift"
PHASES = {"smoke": 1200, "remaining": 2400}
COORDINATES = ("source_ref", "target_candidates")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_frozen(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen stage file changed: {path}")
        return
    with path.open("xb") as file:
        file.write(data)


def load_inputs() -> tuple[str, dict, dict[str, Path], dict]:
    annotation = (APPROVED / "sc_points_reviewed.json").read_bytes()
    freeze = json.loads((APPROVED / "sc_approved_input_hashes.json").read_bytes())
    report_bytes = (APPROVED / "sc_preflight.json").read_bytes()
    report = json.loads(report_bytes)
    approved_hash = digest(annotation)
    if approved_hash != freeze["annotation_sha256"] or approved_hash != report["annotation_sha256"]:
        raise ValueError("approved annotation differs from freeze or strict preflight")
    if report["status"] != "PASS" or report["checks_passed"] != report["checks_total"]:
        raise ValueError("strict SC preflight did not pass")
    approved = json.loads(annotation)
    ids = [f"brc-sc-{i:02d}" for i in range(1, 25)]
    if approved["review"]["approved"] is not True or [row["sample_id"] for row in approved["samples"]] != ids:
        raise ValueError("approved SC sample IDs differ from the frozen sequence")

    rows = []
    files = {}
    all_seeds = set()
    for sample in approved["samples"]:
        sample_id = sample["sample_id"]
        row = {key: sample[key] for key in ("sample_id", *COORDINATES)}
        row["seeds"] = {}
        for side in ("source", "target"):
            original = (ROOT / sample[f"{side}_image"]).resolve()
            frozen_path = original.relative_to(ROOT).as_posix()
            checksum = sample[f"{side}_image_sha256"]
            if checksum != freeze["image_sha256s"][frozen_path] or checksum != digest(original.read_bytes()):
                raise ValueError(f"frozen {side} image changed for {sample_id}")
            relative = f"images/{sample_id}/{side}.jpg"
            files[relative] = original
            row[f"{side}_image"] = relative
            for field in ("image_sha256", "width", "height"):
                row[f"{side}_{field}"] = sample[f"{side}_{field}"]
            seeds = []
            for member in range(8):
                domain = f"ruleshift-blink-sc-dift-g1:{approved_hash}:{sample_id}:{side}:{member}"
                seed = int(digest(domain.encode())[:8], 16) & 0x7FFFFFFF
                if seed in all_seeds:
                    raise ValueError("seed collision in frozen member plan")
                seeds.append(seed)
                all_seeds.add(seed)
            row["seeds"][side] = seeds
        rows.append(row)

    geometry = {"approved_annotation_sha256": approved_hash, "samples": rows}
    plan = {
        "schema_version": "blink-sc-dift-g1-run-plan-v1",
        "approved_annotation_sha256": approved_hash,
        "strict_preflight_sha256": digest(report_bytes),
        "geometry_sha256": digest(json_bytes(geometry)),
        "seed_derivation": "SHA-256 of approved hash, sample ID, image role and ensemble member, reduced to 31 bits",
        "phases": {
            phase: {"sample_ids": ids[:4] if phase == "smoke" else ids[4:], "timeout_seconds": seconds}
            for phase, seconds in PHASES.items()
        },
        "accelerator": "NvidiaTeslaT4",
        "accelerator_device_count": 2,
        "total_gpu_device_second_cap": 2 * sum(PHASES.values()),
        "authorized_vlm_requests": 0,
    }
    return approved_hash, geometry, files, plan


def stage_dataset(stage: Path, dataset_id: str, geometry: dict, files: dict[str, Path]) -> None:
    dataset = stage / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    metadata = {"id": dataset_id, "title": "RuleShift BLINK SC DIFT Public Image Inputs", "licenses": [{"name": "other"}]}
    write_frozen(dataset / "dataset-metadata.json", json_bytes(metadata))
    archive_path = dataset / "sc_inputs.zip"
    archive_members = {"geometry.json": json_bytes(geometry), **{key: path.read_bytes() for key, path in files.items()}}
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_STORED) as archive:
            for name, data in archive_members.items():
                archive.writestr(zipfile.ZipInfo(name), data)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist() != list(archive_members) or any(archive.read(key) != data for key, data in archive_members.items()):
            raise ValueError("private Kaggle input archive does not match the frozen inputs")


def stage_kernel(stage: Path, phase: str, owner: str, dataset_id: str, plan: dict, timeout_seconds: int) -> Path:
    bootstrap = (ROOT / "scripts/bootstrap_blink_sc_dift_kaggle.py").read_bytes()
    runner = (ROOT / "scripts/run_blink_sc_dift_tool.py").read_bytes()
    request = plan["phases"][phase]
    slug = f"ruleshift-blink-sc-dift-{phase}-{plan['approved_annotation_sha256'][:8]}"
    metadata = {
        "id": f"{owner}/{slug}",
        "title": f"RuleShift BLINK SC DIFT {phase.title()} {plan['approved_annotation_sha256'][:8]}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [dataset_id],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    script = f'''from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile

WORKING = Path('/kaggle/working')
OUT = WORKING / 'dift_output'
WORK = Path('/tmp/ruleshift_sc_dift')
DEADLINE = {timeout_seconds - 30}
BOOTSTRAP = {bootstrap!r}
RUNNER = {runner!r}


def main():
    started = monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    info = {{'sample_ids': {request['sample_ids']!r}, 'phase': {phase!r}, 'status': 'ERROR',
             'server_timeout_seconds': {timeout_seconds},
             'accelerator': 'NvidiaTeslaT4', 'allocated_gpu_devices': 2, 'vlm_requests': 0,
             'geometry_sha256': {plan['geometry_sha256']!r},
             'runner_sha256': {digest(runner)!r}, 'bootstrap_sha256': {digest(bootstrap)!r}}}
    try:
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total',
                                             '--format=csv,noheader,nounits'], text=True)
        info['visible_gpu_inventory'] = [line.strip() for line in inventory.splitlines() if line.strip()]
        if not 1 <= len(info['visible_gpu_inventory']) <= 2 or any('T4' not in name for name in info['visible_gpu_inventory']):
            raise RuntimeError('Kaggle GPU allocation differs from the frozen T4 budget')
        mount = Path('/kaggle/input')
        unpacked = sorted(mount.rglob('geometry.json'))
        if len(unpacked) == 1:
            input_dir = unpacked[0].parent
        elif not unpacked:
            bundles = sorted(mount.rglob('sc_inputs.zip'))
            if len(bundles) != 1:
                raise RuntimeError(f'expected one approved SC input archive, found {{len(bundles)}}')
            input_dir = WORK / 'inputs'
            with zipfile.ZipFile(bundles[0]) as archive:
                payload = archive.read('geometry.json')
                if sha256(payload).hexdigest() != info['geometry_sha256']:
                    raise RuntimeError('Kaggle geometry does not match the approved input freeze')
                paths = {{'geometry.json'}}
                for sample in json.loads(payload)['samples']:
                    for side in ('source', 'target'):
                        paths.add(sample[f'{{side}}_image'])
                if set(archive.namelist()) != paths or len(archive.namelist()) != len(paths):
                    raise RuntimeError('unexpected Kaggle archive members')
                archive.extractall(input_dir)
        else:
            raise RuntimeError('more than one SC geometry payload is mounted')
        if sha256((input_dir / 'geometry.json').read_bytes()).hexdigest() != info['geometry_sha256']:
            raise RuntimeError('Kaggle geometry does not match the approved input freeze')
        bootstrap_file = WORK / 'bootstrap_blink_sc_dift_kaggle.py'
        bootstrap_file.write_bytes(BOOTSTRAP)
        runner_file = WORK / 'run_blink_sc_dift_tool.py'
        runner_file.write_bytes(RUNNER)
        sys.path.insert(0, str(WORK))
        from bootstrap_blink_sc_dift_kaggle import bootstrap
        python, code, checkpoint = bootstrap(WORK / 'runtime')
        shutil.copyfile(WORK / 'runtime' / 'bootstrap_provenance.json', OUT / 'bootstrap_provenance.json')
        seconds = int(DEADLINE - (monotonic() - started))
        if seconds <= 0:
            raise TimeoutError('runtime setup exhausted the technical run budget')
        command = [str(python), '-I', str(runner_file), '--input-dir', str(input_dir),
                   '--samples', ','.join(info['sample_ids']), '--out', str(OUT),
                   '--code-dir', str(code), '--checkpoint-dir', str(checkpoint),
                   '--deadline-seconds', str(seconds)]
        info['setup_seconds'] = monotonic() - started
        offline = {{**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'USE_TF': '0', 'USE_FLAX': '0'}}
        subprocess.run(command, check=True, timeout=seconds, env=offline)
        info['status'] = 'COMPLETE'
    except Exception as error:
        info['error'] = f'{{type(error).__name__}}: {{error}}'
        traceback.print_exc()
        raise
    finally:
        info['kernel_wall_seconds'] = monotonic() - started
        (WORKING / 'kernel_usage.json').write_text(json.dumps(info, indent=2) + '\\n')
        with zipfile.ZipFile(WORKING / 'dift_output.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for artifact in sorted(OUT.rglob('*')):
                if artifact.is_file():
                    archive.write(artifact, artifact.relative_to(OUT))
        for artifact in sorted(OUT.rglob('*'), reverse=True):
            if artifact.is_file():
                artifact.unlink()
            elif artifact.is_dir():
                artifact.rmdir()
        OUT.rmdir()


if __name__ == '__main__':
    main()
'''
    compile(script, "run.py", "exec")
    script_bytes = script.encode()
    kernel = stage / f"{phase}-{digest(script_bytes)[:12]}"
    kernel.mkdir(parents=True, exist_ok=True)
    write_frozen(kernel / "run.py", script_bytes)
    write_frozen(kernel / "kernel-metadata.json", json_bytes(metadata))
    return kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--phase", choices=("dataset", *PHASES), required=True)
    parser.add_argument("--timeout-seconds", type=int)
    args = parser.parse_args()
    approved_hash, geometry, files, plan = load_inputs()
    stage = STAGED / approved_hash[:8]
    stage.mkdir(parents=True, exist_ok=True)
    dataset_id = f"{args.owner}/ruleshift-blink-sc-dift-{approved_hash[:8]}-inputs"
    write_frozen(stage / "run_plan.json", json_bytes(plan))
    if args.phase == "dataset":
        if args.timeout_seconds is not None:
            parser.error("--timeout-seconds requires a kernel phase")
        stage_dataset(stage, dataset_id, geometry, files)
        staged = stage / "dataset"
    else:
        seconds = PHASES[args.phase] if args.timeout_seconds is None else args.timeout_seconds
        if not 30 < seconds <= PHASES[args.phase]:
            parser.error("timeout must exceed 30 seconds and fit the frozen phase cap")
        staged = stage_kernel(stage, args.phase, args.owner, dataset_id, plan, seconds)
    print(staged)


if __name__ == "__main__":
    main()
