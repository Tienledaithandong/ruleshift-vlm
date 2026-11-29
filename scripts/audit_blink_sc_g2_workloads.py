"""CPU-only workload audit for the frozen G2 manifest.

No model is loaded and no generation is performed.  The script reads only the
public manifest, public images, and frozen prompts, then records processor
shapes and token counts for all 96 requests.  It deliberately does not read the
approved annotation or any evaluator-only file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA256 = "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab"
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R2": 3, "R3": 2}
CONDITIONS = ("R0", "R1", "R2", "R3")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_images(packet: Path, row: dict) -> list[Image.Image]:
    images = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        if sha256_file(path) != digest:
            raise ValueError(f"image hash mismatch: {relative}")
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    if len(images) != EXPECTED_IMAGES[row["condition"]]:
        raise ValueError(f"image count changed: {row['request_id']}")
    return images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    if sha256_file(packet / "request_manifest.json") != MANIFEST_SHA256:
        raise ValueError("request manifest changed")
    manifest = json.loads((packet / "request_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("request_cap") != 96 or len(manifest.get("requests", [])) != 96:
        raise ValueError("manifest request count changed")

    import torch
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True)
    image_processor = processor.image_processor
    merge_size = int(getattr(image_processor, "merge_size", 2))
    patch_size = int(getattr(image_processor, "patch_size", 14))
    records = []
    for index, row in enumerate(manifest["requests"], start=1):
        images = load_images(packet, row)
        content = [{"type": "text", "text": row["prompt"]}]
        content.extend({"type": "image", "image": image} for image in images)
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = rendered["input_ids"]
        grid = rendered.get("image_grid_thw")
        grid_list = grid.detach().cpu().tolist() if grid is not None else []
        visual_tokens = sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid_list)
        pixel_values = rendered.get("pixel_values")
        original = [{"width": int(image.width), "height": int(image.height)} for image in images]
        processed = [
            {"width": int(w * patch_size), "height": int(h * patch_size), "grid": [int(t), int(h), int(w)]}
            for t, h, w in grid_list
        ]
        records.append({
            "index": index,
            "request_id": row["request_id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "image_count": len(images),
            "original_images": original,
            "processed_images": processed,
            "image_grid_thw": grid_list,
            "pixel_values_shape": list(pixel_values.shape) if pixel_values is not None else None,
            "pixel_values_dtype": str(pixel_values.dtype) if pixel_values is not None else None,
            "input_ids_shape": list(input_ids.shape),
            "total_sequence_tokens": int(input_ids.shape[-1]),
            "visual_tokens": int(visual_tokens),
            "text_tokens": int(input_ids.shape[-1]) - int(visual_tokens),
            "max_new_tokens": int(row["max_new_tokens"]),
            "prompt_sha256": row["prompt_sha256"],
            "payload_sha256": row["payload_sha256"],
        })

    by_condition = {}
    for condition in CONDITIONS:
        rows = [record for record in records if record["condition"] == condition]
        by_condition[condition] = {
            "count": len(rows),
            "total_sequence_tokens_max": max((r["total_sequence_tokens"] for r in rows), default=0),
            "visual_tokens_max": max((r["visual_tokens"] for r in rows), default=0),
            "text_tokens_max": max((r["text_tokens"] for r in rows), default=0),
            "image_counts": dict(Counter(r["image_count"] for r in rows)),
            "image_grid_shapes": [r["image_grid_thw"] for r in rows],
        }
    worst_total = max(records, key=lambda r: (r["total_sequence_tokens"], r["visual_tokens"]))
    worst_visual = max(records, key=lambda r: (r["visual_tokens"], r["total_sequence_tokens"]))
    worst_two = max(
        (r for r in records if r["condition"] in ("R1", "R3")),
        key=lambda r: (r["total_sequence_tokens"], r["visual_tokens"]),
    )
    worst_three = max(
        (r for r in records if r["condition"] == "R2"),
        key=lambda r: (r["total_sequence_tokens"], r["visual_tokens"]),
    )
    result = {
        "schema_version": "blink-sc-g2-workload-audit-v1",
        "experiment_id": "blink_sc_g2_memory_feasibility_v1",
        "manifest_sha256": MANIFEST_SHA256,
        "model_id": manifest["model"]["id"],
        "model_revision": manifest["model"]["revision"],
        "processor_class": type(processor).__name__,
        "image_processor_class": type(image_processor).__name__,
        "processor_settings": {
            "merge_size": merge_size,
            "patch_size": patch_size,
            "temporal_patch_size": int(getattr(image_processor, "temporal_patch_size", 1)),
            "min_pixels": int(getattr(image_processor, "min_pixels", 0)),
            "max_pixels": int(getattr(image_processor, "max_pixels", 0)),
            "do_resize": bool(getattr(image_processor, "do_resize", False)),
            "do_normalize": bool(getattr(image_processor, "do_normalize", False)),
            "do_rescale": bool(getattr(image_processor, "do_rescale", False)),
            "resample": int(getattr(image_processor, "resample", 0)),
            "image_mean": list(getattr(image_processor, "image_mean", [])),
            "image_std": list(getattr(image_processor, "image_std", [])),
        },
        "records": records,
        "by_condition": by_condition,
        "worst_cases": {
            "worst_total": {k: worst_total[k] for k in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
            "worst_visual": {k: worst_visual[k] for k in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
            "worst_two_image": {k: worst_two[k] for k in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
            "worst_three_image": {k: worst_three[k] for k in ("request_id", "condition", "total_sequence_tokens", "visual_tokens", "text_tokens", "image_count", "image_grid_thw")},
        },
        "reference_answers_read": False,
        "generation_performed": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "records": len(records),
        "worst_total": worst_total["request_id"],
        "worst_total_tokens": worst_total["total_sequence_tokens"],
        "worst_two": worst_two["request_id"],
        "worst_three": worst_three["request_id"],
        "out": str(args.out),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
