"""Prepare the pinned public DIFT model and an isolated Kaggle Python runtime."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

DIFT_REVISION = "9421eb2034396c5b66f1aff37f03e540c264e52f"
DIFT_FILE = "src/models/dift_sd.py"
DIFT_SHA256 = "ab3c2caac1e61d51d0bdbf1e9c14af7d00f1717d4bd4467ec5cf7decc5933e5e"
DIFT_BASE_URL = f"https://raw.githubusercontent.com/Tsingularity/dift/{DIFT_REVISION}"
CHECKPOINT_ID = "nlightcho/stable-diffusion-2-1"
CHECKPOINT_REVISION = "68d62ebd0e6d2cb9792299c284651a4b7c29f56e"
CHECKPOINT_BASE_URL = f"https://huggingface.co/{CHECKPOINT_ID}/resolve/{CHECKPOINT_REVISION}"

# Diffusers is the upstream version. The CLIP stack pins support Kaggle's
# newer Python ABI while retaining the Kaggle image's CUDA Torch and torchvision.
PACKAGES = (
    "diffusers==0.15.0",
    "huggingface-hub==0.25.2",
    "transformers==4.48.3",
    "tokenizers==0.21.0",
    "safetensors==0.5.2",
    "accelerate==1.3.0",
)

# Weight hashes are the SHA-256 objects in the pinned HF LFS tree.
# The configuration and tokenizer hashes cover the exact raw revision bytes.
CHECKPOINT_FILES = {
    "unet/diffusion_pytorch_model.safetensors": (
        3463726498, "1238522277c48923ff2751e238f2742c562e45643f3d50cc93d163cb30638b0c",
    ),
    "text_encoder/model.safetensors": (
        1361597018, "cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c",
    ),
    "vae/diffusion_pytorch_model.safetensors": (
        334643276, "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    ),
    "model_index.json": (539, "243dba6586fc7fa923f53efba184b04593d6b4e37433919b286fa0ae5ec2e7c5"),
    "feature_extractor/preprocessor_config.json": (
        342, "2a1da83b5e1032aaeef397552ddb408dca0d8cd1dc58f61bf6abf38d6f33a0a2",
    ),
    "scheduler/scheduler_config.json": (
        345, "4cd9b9597ca64549df35016ca02bd3450ecbac70ccd8b0465b018be4ba54fe4b",
    ),
    "text_encoder/config.json": (633, "6b34b0bf6cff02e2afe88145740ef5e0316caf7add8307c8ec0b021a7923cc42"),
    "tokenizer/merges.txt": (524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    "tokenizer/special_tokens_map.json": (
        460, "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
    ),
    "tokenizer/tokenizer_config.json": (
        824, "87a3154f0990fd992fd59f9d42c39520155b3d77cd543efe3f2bf011726f379d",
    ),
    "tokenizer/vocab.json": (1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    "unet/config.json": (939, "dc987e214928b191cb832df4e19c376e862af1e4c4a5f36aac054a53ee251ccf"),
    "vae/config.json": (611, "d69281aa3f6a0f3c41aaf6778e35464fc6ee8a92e6ac8a8b1eb679f6df6423eb"),
}


def _verified_file(url: str, path: Path, size: int, expected_sha256: str) -> None:
    if path.exists():
        with path.open("rb") as existing:
            actual_sha256 = hashlib.file_digest(existing, "sha256").hexdigest()
        if path.stat().st_size != size or actual_sha256 != expected_sha256:
            raise ValueError(f"Existing pinned file failed integrity verification: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "RuleShift-SC-DIFT/1"})
    digest = hashlib.sha256()
    received = 0
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    received += len(block)
                    if received > size:
                        raise ValueError(f"Pinned file exceeds expected size: {path.name}")
                    digest.update(block)
                    output.write(block)
            if received != size or digest.hexdigest() != expected_sha256:
                raise ValueError(f"Downloaded pinned file failed integrity verification: {path.name}")
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    print(f"Verified {path.name} ({received:,} bytes)", flush=True)


def _prepare_python(directory: Path) -> Path:
    # The Kaggle image provides pip but its Python build cannot run ensurepip.
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(directory)
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [
            sys.executable, "-I", "-m", "pip", "--python", str(python), "--isolated", "--disable-pip-version-check",
            "install", "--no-input", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
            *PACKAGES,
        ],
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
        check=True,
        timeout=360,
    )
    return python


def _weight_dtypes(path: Path) -> list[str]:
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= 4 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size: {path}")
        header = json.loads(stream.read(header_size))
    dtypes = {tensor["dtype"] for name, tensor in header.items() if name != "__metadata__"}
    if "F32" not in dtypes or dtypes - {"F32", "I64"}:
        raise ValueError(f"Expected FP32 checkpoint weights, found {sorted(dtypes)} in {path}")
    return sorted(dtypes)


def _probe_runtime(python: Path, code: Path, checkpoint: Path) -> dict:
    probe = """
import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path

import torch
from transformers import CLIPTokenizer

sys.path.insert(0, sys.argv[1])
from src.models.dift_sd import SDFeaturizer

if not torch.cuda.is_available():
    raise RuntimeError('This DIFT runtime requires a working Kaggle CUDA GPU')
torch.ones((2, 2), device='cuda').sum().item()
tokenizer = CLIPTokenizer.from_pretrained(Path(sys.argv[2]) / 'tokenizer', local_files_only=True)
token_ids = tokenizer('', padding='max_length', max_length=77)['input_ids']
if len(token_ids) != 77 or token_ids[0] != 49406 or token_ids[1] != 49407:
    raise RuntimeError('Pinned CLIP empty-prompt tokenization differs from SD 2.1')
packages = ('torch', 'torchvision', 'diffusers', 'huggingface-hub', 'transformers', 'tokenizers',
            'safetensors', 'accelerate', 'Pillow', 'numpy', 'matplotlib', 'xformers')
versions = {}
for package in packages:
    try:
        versions[package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        versions[package] = None
print(json.dumps({'python': platform.python_version(), 'packages': versions,
                  'torch_cuda': torch.version.cuda,
                  'gpu_devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  'gpu_compute_capability': list(torch.cuda.get_device_capability()),
                  'empty_prompt_token_ids': token_ids}))
"""
    result = subprocess.run(
        [str(python), "-I", "-c", probe, str(code), str(checkpoint)],
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "USE_TF": "0",
            "USE_FLAX": "0",
        },
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    runtime = json.loads(result.stdout.splitlines()[-1])
    for requirement in PACKAGES:
        package, version = requirement.split("==")
        if runtime["packages"][package] != version:
            raise ValueError(f"Kaggle runtime did not load {requirement}")
    return runtime


def bootstrap(work_dir: Path) -> tuple[Path, Path, Path]:
    """Return the Python executable, verified code root, and verified model root."""
    if sys.platform != "linux" or not all(Path(path).is_dir() for path in ("/kaggle/input", "/kaggle/working")):
        raise RuntimeError("DIFT GPU bootstrap is restricted to Kaggle")

    start = time.monotonic()
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    code = work_dir / DIFT_REVISION
    checkpoint = work_dir / CHECKPOINT_REVISION
    with ThreadPoolExecutor(max_workers=5) as executor:
        python_future = executor.submit(_prepare_python, work_dir / "venv")
        source_future = executor.submit(
            _verified_file, f"{DIFT_BASE_URL}/{DIFT_FILE}", code / DIFT_FILE, 12317, DIFT_SHA256,
        )
        downloads = [
            executor.submit(
                _verified_file, f"{CHECKPOINT_BASE_URL}/{name}?download=true", checkpoint / name, size, sha256,
            )
            for name, (size, sha256) in CHECKPOINT_FILES.items()
        ]
        source_future.result()
        python = python_future.result()
        for download in downloads:
            download.result()

    weight_dtypes = {
        name: _weight_dtypes(checkpoint / name) for name in CHECKPOINT_FILES if name.endswith(".safetensors")
    }
    provenance = {
        "dift_revision": DIFT_REVISION,
        "dift_source_file": DIFT_FILE,
        "dift_source_sha256": DIFT_SHA256,
        "checkpoint_id": CHECKPOINT_ID,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_files": {
            name: {"size": size, "sha256": sha256} for name, (size, sha256) in CHECKPOINT_FILES.items()
        },
        "checkpoint_weight_dtypes": weight_dtypes,
        "runtime": _probe_runtime(python, code, checkpoint),
        "bootstrap_wall_seconds": time.monotonic() - start,
    }
    (work_dir / "bootstrap_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return python, code, checkpoint
