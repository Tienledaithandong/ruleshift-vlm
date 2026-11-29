"""CPU-only workload audit for the proposed 72-row compact-cue experiment.

No model weights are loaded, no generation is performed, and no approved
annotation or reference answer is read. The audit verifies the frozen rows and
records Qwen2.5-VL processor shapes/token counts plus conservative memory
estimates for the retained R0/R1/R3 requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("R0", "R1", "R3")
EXPECTED_IMAGES = {"R0": 0, "R1": 2, "R3": 2}
REQUEST_CAP = 72
GIB = 1024 ** 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_images(packet: Path, row: dict) -> list[Image.Image]:
    images = []
    for relative, digest in zip(row["image_paths"], row["image_sha256s"], strict=True):
        path = packet / relative
        require(path.is_file(), f"image missing: {relative}")
        require(sha256_file(path) == digest, f"image hash mismatch: {relative}")
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    require(len(images) == EXPECTED_IMAGES[row["condition"]], f"image count changed: {row['request_id']}")
    return images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.resolve()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("experiment_id") == "blink_sc_compact_cue_utility_v1", "wrong experiment")
    require(manifest.get("request_cap") == REQUEST_CAP and len(manifest.get("requests", [])) == REQUEST_CAP,
            "manifest is not 72 rows")
    require(manifest.get("authorized_scored_requests") == 0 and manifest.get("executable") is False,
            "proposed manifest must not be executable")
    rows = manifest["requests"]
    sample_ids = list(dict.fromkeys(row["sample_id"] for row in rows))
    require(len(sample_ids) == 24, "expected 24 samples")
    require([(row["sample_id"], row["condition"]) for row in rows] ==
            [(sample_id, condition) for sample_id in sample_ids for condition in CONDITIONS],
            "rows are not sample-major R0/R1/R3")

    import torch
    import transformers
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.snapshot), local_files_only=True)
    image_processor = processor.image_processor
    merge_size = int(getattr(image_processor, "merge_size", 2))
    patch_size = int(getattr(image_processor, "patch_size", 14))
    config = json.loads((args.snapshot / "config.json").read_text(encoding="utf-8"))
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    vocab = int(config["vocab_size"])
    layers = 28
    head_dim = int(config["hidden_size"]) // heads
    base_weights_bytes = 5_937_458_688  # measured G2-v1 loader allocation after NF4 load
    activation_reserve_bytes = 1 * GIB

    records = []
    for index, row in enumerate(rows, start=1):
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
        total_tokens = int(input_ids.shape[-1])
        grid = rendered.get("image_grid_thw")
        grid_list = grid.detach().cpu().tolist() if grid is not None else []
        visual_tokens = sum(int(t * h * w) // (merge_size * merge_size) for t, h, w in grid_list)
        pixel_values = rendered.get("pixel_values")
        original = [{"width": int(image.width), "height": int(image.height)} for image in images]
        processed = [
            {"width": int(w * patch_size), "height": int(h * patch_size), "grid": [int(t), int(h), int(w)]}
            for t, h, w in grid_list
        ]
        attention_fp32 = heads * total_tokens * total_tokens * 4
        attention_fp16 = heads * total_tokens * total_tokens * 2
        logits_fp32 = total_tokens * vocab * 4
        kv_fp16 = 2 * layers * kv_heads * head_dim * 2 * total_tokens
        estimated_peak = base_weights_bytes + attention_fp32 + logits_fp32 + kv_fp16 + activation_reserve_bytes
        records.append({
            "index": index,
            "request_id": row["request_id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "prompt_sha256": row["prompt_sha256"],
            "payload_sha256": row["payload_sha256"],
            "image_paths": row["image_paths"],
            "image_sha256s": row["image_sha256s"],
            "image_count": len(images),
            "original_images": original,
            "processed_images": processed,
            "image_grid_thw": grid_list,
            "pixel_values_shape": list(pixel_values.shape) if pixel_values is not None else None,
            "pixel_values_dtype": str(pixel_values.dtype) if pixel_values is not None else None,
            "total_sequence_tokens": total_tokens,
            "visual_tokens": visual_tokens,
            "text_tokens": total_tokens - visual_tokens,
            "max_new_tokens": row["max_new_tokens"],
            "estimated_attention_fp32_bytes": attention_fp32,
            "estimated_attention_fp16_bytes": attention_fp16,
            "estimated_logits_fp32_bytes": logits_fp32,
            "estimated_kv_cache_fp16_bytes": kv_fp16,
            "estimated_peak_allocated_bytes": estimated_peak,
        })

    by_condition = {}
    for condition in CONDITIONS:
        selected = [row for row in records if row["condition"] == condition]
        by_condition[condition] = {
            "count": len(selected),
            "image_counts": dict(Counter(row["image_count"] for row in selected)),
            "max_total_sequence_tokens": max(row["total_sequence_tokens"] for row in selected),
            "max_visual_tokens": max(row["visual_tokens"] for row in selected),
            "max_text_tokens": max(row["text_tokens"] for row in selected),
            "max_estimated_attention_fp32_bytes": max(row["estimated_attention_fp32_bytes"] for row in selected),
            "max_estimated_peak_allocated_bytes": max(row["estimated_peak_allocated_bytes"] for row in selected),
            "worst_by_total_tokens": max(selected, key=lambda row: (row["total_sequence_tokens"], row["request_id"]))["request_id"],
        }
    all_worst = max(records, key=lambda row: (row["total_sequence_tokens"], row["request_id"]))
    worst_r1 = max((row for row in records if row["condition"] == "R1"), key=lambda row: (row["total_sequence_tokens"], row["request_id"]))
    worst_r3 = max((row for row in records if row["condition"] == "R3"), key=lambda row: (row["total_sequence_tokens"], row["request_id"]))
    max_estimated = max(row["estimated_peak_allocated_bytes"] for row in records)
    total_gpu_bytes = 15_636_037_632
    estimated_headroom = total_gpu_bytes - max_estimated
    audit = {
        "schema_version": "blink-sc-compact-cue-workload-audit-v1",
        "experiment_id": "blink_sc_compact_cue_utility_v1",
        "manifest_sha256": sha256_file(manifest_path),
        "source_packet_manifest_sha256": "646004beb1b3e4dc9fb3d07260911907047ddda9920d931e4d2fb3b527f524ab",
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "model_revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "processor_class": type(processor).__name__,
        "image_processor_class": type(image_processor).__name__,
        "processor_settings": {
            "do_normalize": bool(getattr(image_processor, "do_normalize", False)),
            "do_rescale": bool(getattr(image_processor, "do_rescale", False)),
            "do_resize": bool(getattr(image_processor, "do_resize", False)),
            "image_mean": list(getattr(image_processor, "image_mean", [])),
            "image_std": list(getattr(image_processor, "image_std", [])),
            "max_pixels": int(getattr(image_processor, "max_pixels", 0)),
            "merge_size": merge_size,
            "min_pixels": int(getattr(image_processor, "min_pixels", 0)),
            "patch_size": patch_size,
            "resample": int(getattr(image_processor, "resample", -1)),
            "temporal_patch_size": int(getattr(image_processor, "temporal_patch_size", 2)),
        },
        "model_memory_constants": {
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "num_hidden_layers": layers,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "base_weights_bytes": base_weights_bytes,
            "activation_reserve_bytes": activation_reserve_bytes,
            "t4_total_bytes": total_gpu_bytes,
        },
        "estimated_peak_formula": "base_weights + 28*S^2*4 (FP32 attention) + S*152064*4 (FP32 logits) + 2*28*4*128*2*S (FP16 KV) + 1 GiB reserve",
        "by_condition": by_condition,
        "worst_cases": {
            "largest_retained": all_worst,
            "R1": worst_r1,
            "R3": worst_r3,
        },
        "max_estimated_peak_allocated_bytes": max_estimated,
        "estimated_headroom_bytes": estimated_headroom,
        "estimated_headroom_gib": estimated_headroom / GIB,
        "single_gpu_audit_supported": bool(max_estimated + 1 * GIB <= total_gpu_bytes),
        "reference_answers_read": False,
        "annotation_read": False,
        "generation_performed": False,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "records": len(records),
        "worst_r1": worst_r1["request_id"],
        "worst_r1_tokens": worst_r1["total_sequence_tokens"],
        "worst_r3": worst_r3["request_id"],
        "worst_r3_tokens": worst_r3["total_sequence_tokens"],
        "max_estimated_peak_gib": max_estimated / GIB,
        "estimated_headroom_gib": estimated_headroom / GIB,
        "single_gpu_audit_supported": audit["single_gpu_audit_supported"],
        "transformers": transformers.__version__,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
