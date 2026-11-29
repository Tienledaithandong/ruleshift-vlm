"""Run the frozen BLINK SC DIFT tool stage on Kaggle CUDA."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any

DIFT_COMMIT = "9421eb2034396c5b66f1aff37f03e540c264e52f"
DIFT_SOURCE_SHA256 = "ab3c2caac1e61d51d0bdbf1e9c14af7d00f1717d4bd4467ec5cf7decc5933e5e"
CHECKPOINT_ID = "nlightcho/stable-diffusion-2-1"
CHECKPOINT_REVISION = "68d62ebd0e6d2cb9792299c284651a4b7c29f56e"
TIMESTEP = 261
UP_FEATURE_INDEX = 1
ENSEMBLE_SIZE = 8
RESIZE_WH = (768, 768)
CANDIDATE_IDS = "ABCD"
SAMPLE_IDS = {f"brc-sc-{number:02d}" for number in range(1, 25)}
FORBIDDEN_KEYS = {"answer", "correct_answer", "explanation", "gold", "oracle", "choice_label"}
MAPPING = "bilinear_align_corners_false_border_then_cosine"
ATTENTION_BACKEND = "torch_scaled_dot_product_attention"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise TimeoutError("DIFT runner reached its wall-time deadline")


def reject_reference_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in FORBIDDEN_KEYS:
                raise ValueError(f"reference key is forbidden in tool-only input: {key}")
            reject_reference_keys(child)
    elif isinstance(value, list):
        for child in value:
            reject_reference_keys(child)


def image_info(input_dir: Path, row: dict, role: str) -> tuple[Path, int, int]:
    relative = row[f"{role}_image"]
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"{row['sample_id']}: invalid {role} image path")
    image = (input_dir / relative).resolve()
    if not image.is_relative_to(input_dir) or sha256_file(image) != row[f"{role}_image_sha256"]:
        raise ValueError(f"{row['sample_id']}: {role} image hash mismatch")
    width, height = row[f"{role}_width"], row[f"{role}_height"]
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError(f"{row['sample_id']}: invalid {role} image dimensions")
    return image, width, height


def check_point(point: dict, width: int, height: int) -> None:
    if set(point) != {"x", "y"}:
        raise ValueError("point must contain x and y")
    x, y = point["x"], point["y"]
    if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"point outside the original {width}x{height} image: {point}")


def stage_geometry(input_dir: Path, sample_ids: list[str]) -> tuple[str, list[dict]]:
    from PIL import Image

    geometry = json.loads((input_dir / "geometry.json").read_bytes())
    reject_reference_keys(geometry)
    annotation_sha256 = geometry["approved_annotation_sha256"]
    if re.fullmatch(r"[0-9a-f]{64}", annotation_sha256) is None:
        raise ValueError("invalid approved annotation SHA-256")
    rows = {row["sample_id"]: row for row in geometry["samples"]}
    if len(rows) != len(geometry["samples"]) or not set(rows) <= SAMPLE_IDS or not set(sample_ids) <= set(rows):
        raise ValueError("geometry sample IDs do not match the requested frozen SC samples")

    selected = []
    seen_seeds = set()
    for sample_id in sample_ids:
        row = rows[sample_id]
        if set(row["seeds"]) != {"source", "target"}:
            raise ValueError(f"{sample_id}: expected source and target RNG seeds")
        if set(row["target_candidates"]) != set(CANDIDATE_IDS):
            raise ValueError(f"{sample_id}: expected exactly target candidates A–D")
        row = dict(row)
        for role in ("source", "target"):
            seeds = row["seeds"][role]
            if len(seeds) != ENSEMBLE_SIZE or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
                raise ValueError(f"{sample_id}: invalid {role} member seeds")
            if len(set(seeds)) != ENSEMBLE_SIZE or seen_seeds.intersection(seeds):
                raise ValueError(f"{sample_id}: repeated {role} member seeds")
            seen_seeds.update(seeds)
            path, width, height = image_info(input_dir, row, role)
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"{sample_id}: {role} image dimensions do not match")
            row[f"{role}_path"] = path

        check_point(row["source_ref"], row["source_width"], row["source_height"])
        candidates_xy = set()
        for point in row["target_candidates"].values():
            check_point(point, row["target_width"], row["target_height"])
            candidates_xy.add((point["x"], point["y"]))
        if len(candidates_xy) != len(CANDIDATE_IDS):
            raise ValueError(f"{sample_id}: target candidate coordinates must be unique")
        selected.append(row)
    return annotation_sha256, selected


def load_official_featurizer(code_dir: Path, checkpoint_dir: Path):
    from diffusers.models.attention_processor import AttnProcessor2_0

    source = code_dir / "src" / "models" / "dift_sd.py"
    if sha256_file(source) != DIFT_SOURCE_SHA256:
        raise ValueError("pinned DIFT source SHA-256 mismatch")
    module_name = "ruleshift_pinned_dift_sd"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the pinned DIFT implementation")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Diffusers 0.15 provides a PyTorch 2 attention processor. Select it in the
    # upstream constructor at the point where the legacy xFormers kernel was
    # enabled. The VAE, DDIM scheduler, UNet and feature layer remain upstream.
    def use_torch_attention(pipeline):
        pipeline.unet.set_attn_processor(AttnProcessor2_0())

    pipeline_class = module.OneStepSDPipeline
    pipeline_class.enable_xformers_memory_efficient_attention = use_torch_attention
    try:
        featurizer = module.SDFeaturizer(str(checkpoint_dir), null_prompt="")
    finally:
        del pipeline_class.enable_xformers_memory_efficient_attention
    featurizer.pipe.unet.eval()
    featurizer.pipe.vae.eval()
    return featurizer


def image_features(featurizer, image_path: Path, seeds: list[int], deadline: float):
    import torch
    from PIL import Image
    from torchvision.transforms import PILToTensor

    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize(RESIZE_WH, resample=Image.Resampling.BICUBIC)
    image_tensor = (PILToTensor()(rgb) / 255.0 - 0.5) * 2
    total = None
    with torch.inference_mode():
        for seed in seeds:
            check_deadline(deadline)
            # The official single-image forward draws a VAE latent and then
            # diffusion noise from this independently seeded CUDA RNG stream.
            torch.manual_seed(seed)
            member = featurizer.forward(
                image_tensor, prompt="", t=TIMESTEP, up_ft_index=UP_FEATURE_INDEX, ensemble_size=1,
            )
            if member.ndim != 4 or member.shape[0] != 1 or not member.is_cuda:
                raise ValueError(f"unexpected DIFT feature shape or device: {member.shape}, {member.device}")
            member = member[0].float()
            if total is None:
                total = member.clone()
            else:
                total.add_(member)
            del member
        total.div_(ENSEMBLE_SIZE)
        if not torch.isfinite(total).all().item():
            raise ValueError("non-finite DIFT features")
    return total


def sample_vectors(feature, grid):
    from torch.nn.functional import grid_sample

    # Pixel center coordinates reproduce the align_corners=False bilinear
    # upsampling used by upstream DIFT. Border padding preserves edge pixels.
    return grid_sample(feature.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def point_grid(points: list[dict], width: int, height: int, device):
    import torch

    coordinates = [[(point["x"] + 0.5) * 2 / width - 1, (point["y"] + 0.5) * 2 / height - 1] for point in points]
    return torch.tensor(coordinates, dtype=torch.float32, device=device).view(1, 1, len(points), 2)


def tensor_sha256(tensor) -> str:
    values = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    return hashlib.sha256(values.tobytes()).hexdigest()


def feature_xy(point: dict, width: int, height: int, feature_hw: list[int]) -> list[float]:
    feature_height, feature_width = feature_hw
    x = (point["x"] + 0.5) * feature_width / width - 0.5
    y = (point["y"] + 0.5) * feature_height / height - 0.5
    return [min(feature_width - 1, max(0, x)), min(feature_height - 1, max(0, y))]


def original_pixel_similarity(source_vector, target, width: int, height: int, deadline: float):
    import numpy as np
    import torch

    density = np.empty((height, width), dtype="<f4")
    device = target.device
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (2 / width) - 1
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (2 / height) - 1
    tile_rows = max(1, 8_388_608 // (width * target.shape[0]))
    for start in range(0, height, tile_rows):
        check_deadline(deadline)
        end = min(start + tile_rows, height)
        ys, xs = torch.meshgrid(y[start:end], x, indexing="ij")
        grid = torch.stack((xs, ys), dim=-1).unsqueeze(0)
        vectors = sample_vectors(target, grid)
        norms = torch.linalg.vector_norm(vectors, dim=0)
        if not ((norms > 0) & torch.isfinite(norms)).all().item():
            raise ValueError("zero or non-finite target descriptor norm")
        cosine = (vectors * source_vector[:, None, None]).sum(dim=0) / norms
        density[start:end] = cosine.cpu().numpy()
        del vectors, norms, cosine
    if not np.isfinite(density).all() or density.min() < -1.00001 or density.max() > 1.00001:
        raise ValueError("cosine density map is non-finite or out of bounds")
    np.clip(density, -1, 1, out=density)
    return density


def evaluate_sample(featurizer, row: dict, annotation_sha256: str, deadline: float) -> tuple[dict, Any, dict]:
    import torch

    started = perf_counter()
    source = image_features(featurizer, row["source_path"], row["seeds"]["source"], deadline)
    torch.cuda.synchronize()
    source_finished = perf_counter()
    target = image_features(featurizer, row["target_path"], row["seeds"]["target"], deadline)
    torch.cuda.synchronize()
    target_finished = perf_counter()
    if source.shape[0] != target.shape[0]:
        raise ValueError("source and target DIFT channel counts differ")

    source_wh = [row["source_width"], row["source_height"]]
    target_wh = [row["target_width"], row["target_height"]]
    points = [row["target_candidates"][letter] for letter in CANDIDATE_IDS]
    source_shape = list(source.shape)
    target_shape = list(target.shape)
    with torch.inference_mode():
        source_vector = sample_vectors(source, point_grid([row["source_ref"]], *source_wh, source.device))[:, 0, 0]
        source_sha = tensor_sha256(source_vector)
        del source
        source_norm = torch.linalg.vector_norm(source_vector)
        if not torch.isfinite(source_norm).item() or source_norm.item() <= 0:
            raise ValueError("zero or non-finite REF descriptor norm")
        unit_source = source_vector / source_norm
        target_sha = tensor_sha256(target)
        density = original_pixel_similarity(unit_source, target, *target_wh, deadline)
        descriptors = sample_vectors(target, point_grid(points, *target_wh, target.device))[:, 0, :]
        direct_scores = ((descriptors * unit_source[:, None]).sum(dim=0) / torch.linalg.vector_norm(descriptors, dim=0)).tolist()

    scores = {letter: float(density[point["y"], point["x"]]) for letter, point in zip(CANDIDATE_IDS, points)}
    if not all(math.isfinite(score) for score in direct_scores):
        raise ValueError("non-finite direct candidate similarity")
    score_map_delta = max(abs(direct - score) for direct, score in zip(direct_scores, scores.values()))
    if score_map_delta > 2e-5:
        raise ValueError(f"candidate descriptor and density map disagree: {score_map_delta}")
    return {
        "approved_annotation_sha256": annotation_sha256,
        "sample_id": row["sample_id"],
        "source_image_sha256": row["source_image_sha256"],
        "target_image_sha256": row["target_image_sha256"],
        "source_ref": row["source_ref"],
        "target_candidates": row["target_candidates"],
        "scores": scores,
        "dift": {
            "commit": DIFT_COMMIT,
            "source_sha256": DIFT_SOURCE_SHA256,
            "checkpoint_id": CHECKPOINT_ID,
            "checkpoint_revision": CHECKPOINT_REVISION,
            "prompt": "",
            "t": TIMESTEP,
            "up_ft_index": UP_FEATURE_INDEX,
            "ensemble_size": ENSEMBLE_SIZE,
            "resize_wh": list(RESIZE_WH),
            "resize_interpolation": "bicubic",
            "normalization": "(x / 255 - 0.5) * 2",
            "seeds": row["seeds"],
            "ensemble_execution": "eight_seeded_single_member_upstream_forwards_mean_float32",
            "attention_backend": ATTENTION_BACKEND,
        },
        "feature": {
            "dim": source_shape[0],
            "dtype": "little_endian_float32",
            "source_vector_sha256": source_sha,
            "target_map_sha256": target_sha,
            "source_chw": source_shape,
            "target_chw": target_shape,
        },
        "coordinate_convention": "original_image_pixels",
        "mapping": {
            "algorithm": MAPPING,
            "source_image_wh": source_wh,
            "target_image_wh": target_wh,
            "source_ref_feature_xy": feature_xy(row["source_ref"], *source_wh, source_shape[1:]),
            "target_candidates_feature_xy": {
                letter: feature_xy(point, *target_wh, target_shape[1:]) for letter, point in zip(CANDIDATE_IDS, points)
            },
            "max_candidate_density_delta": score_map_delta,
        },
    }, density, {
        "source_features_wall_time_s": source_finished - started,
        "target_features_wall_time_s": target_finished - source_finished,
        "mapping_wall_time_s": perf_counter() - target_finished,
    }


def save_sample(out: Path, sample_id: str, record: dict, density) -> None:
    import numpy as np

    map_file = out / "maps" / f"{sample_id}.npy"
    temporary = map_file.with_name(map_file.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, density, allow_pickle=False)
    record["target_similarity_map_sha256"] = sha256_file(temporary)
    temporary.replace(map_file)
    atomic_write(out / "records" / f"{sample_id}.json", canonical_json(record))


def save_status(out: Path, report: dict, started: float, gpu_started: float | None) -> None:
    report["wall_time_s"] = perf_counter() - started
    report["gpu_wall_time_s"] = perf_counter() - gpu_started if gpu_started is not None else 0.0
    atomic_write(out / "resources.json", canonical_json(report))
    paths = [out / "resources.json"]
    for sample_id in report["completed_sample_ids"]:
        paths.extend([out / "maps" / f"{sample_id}.npy", out / "records" / f"{sample_id}.json"])
    checksums = "".join(f"{sha256_file(path)}  {path.relative_to(out).as_posix()}\n" for path in sorted(paths))
    atomic_write(out / "checksums.sha256", checksums.encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--samples", required=True, help="Comma-separated frozen SC sample IDs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--code-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--deadline-seconds", required=True, type=float)
    args = parser.parse_args()
    started = perf_counter()
    sample_ids = [sample_id.strip() for sample_id in args.samples.split(",")]
    if len(set(sample_ids)) != len(sample_ids) or not set(sample_ids) <= SAMPLE_IDS:
        parser.error("--samples must be unique frozen SC IDs")
    if not math.isfinite(args.deadline_seconds) or not 0 < args.deadline_seconds <= 7200:
        parser.error("--deadline-seconds must be positive and at most 7200")
    deadline = started + args.deadline_seconds
    output_paths = ("maps", "records", "resources.json", "checksums.sha256")
    if any((args.out / name).exists() for name in output_paths):
        parser.error("--out already contains DIFT artifacts")
    (args.out / "maps").mkdir(parents=True)
    (args.out / "records").mkdir()
    report = {
        "status": "RUNNING",
        "approved_annotation_sha256": None,
        "requested_sample_ids": sample_ids,
        "completed_sample_ids": [],
        "deadline_seconds": args.deadline_seconds,
        "gpu_peak_allocated_bytes": 0,
        "gpu_peak_reserved_bytes": 0,
        "sample_resources": {},
        "errors": [],
        "vlm_requests": 0,
    }
    gpu_started = None
    sample_id = None
    torch = None
    try:
        input_dir = args.input_dir.resolve()
        annotation_sha256, rows = stage_geometry(input_dir, sample_ids)
        report["approved_annotation_sha256"] = annotation_sha256
        report["geometry_sha256"] = sha256_file(input_dir / "geometry.json")
        check_deadline(deadline)
        if not Path("/kaggle/working").is_dir():
            raise RuntimeError("DIFT tool execution requires a Kaggle GPU session")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import diffusers
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Kaggle session")
        gpu_started = perf_counter()
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        report["kaggle_gpu_runtime"] = True
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        report["gpu_visible_count"] = torch.cuda.device_count()
        report["torch_version"] = torch.__version__
        report["diffusers_version"] = diffusers.__version__
        report["cuda_torch_build"] = torch.version.cuda
        report["attention_backend"] = ATTENTION_BACKEND
        save_status(args.out, report, started, gpu_started)
        featurizer = load_official_featurizer(args.code_dir, args.checkpoint_dir.resolve())
        torch.cuda.synchronize()
        report["model_load_wall_time_s"] = perf_counter() - gpu_started
        report["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        for row in rows:
            sample_id = row["sample_id"]
            check_deadline(deadline)
            torch.cuda.reset_peak_memory_stats()
            sample_started = perf_counter()
            record, density, sample_timing = evaluate_sample(featurizer, row, annotation_sha256, deadline)
            torch.cuda.synchronize()
            check_deadline(deadline)
            sample_resource = {
                "status": "PASS",
                **sample_timing,
                "gpu_wall_time_s": perf_counter() - sample_started,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            for field in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes"):
                report[field] = max(report[field], sample_resource[field])
            save_sample(args.out, sample_id, record, density)
            report["sample_resources"][sample_id] = sample_resource
            report["completed_sample_ids"].append(sample_id)
            save_status(args.out, report, started, gpu_started)
            print(f"DIFT_SAMPLE_PASS {sample_id}", flush=True)
        sample_id = None
        check_deadline(deadline)
        report["status"] = "PASS"
    except Exception as error:  # noqa: BLE001 - Retain diagnostics from upstream library failures.
        report["status"] = "FAIL"
        report["errors"].append({"sample_id": sample_id, "type": type(error).__name__, "message": str(error)})
        if gpu_started is not None:
            report["gpu_peak_allocated_bytes"] = max(report["gpu_peak_allocated_bytes"], torch.cuda.max_memory_allocated())
            report["gpu_peak_reserved_bytes"] = max(report["gpu_peak_reserved_bytes"], torch.cuda.max_memory_reserved())
        print(f"DIFT_TOOL_FAIL: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    save_status(args.out, report, started, gpu_started)
    print(f"DIFT_TOOL_{report['status']} {len(report['completed_sample_ids'])}/{len(sample_ids)}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
