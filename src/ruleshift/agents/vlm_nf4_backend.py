"""Frozen Qwen2.5-VL 3B/7B NF4 backend; one CUDA device, FP16 compute, no fallback."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ruleshift.agents.vlm_backend import ModelRequest, ModelResponse
from ruleshift.agents.vlm_smoke_backend import FrozenQwenBackend

MODEL_SPECS: dict[str, dict[str, str]] = {
    "3b": {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    },
    "7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    },
}

MEMORY_GATES = {
    "3b": {
        "minimum_total_gpu_bytes": 14 * 1024 ** 3,
        "minimum_free_gpu_bytes": 12 * 1024 ** 3,
        "minimum_post_load_free_gpu_bytes": 2 * 1024 ** 3,
    },
    "7b": {
        "minimum_total_gpu_bytes": 14 * 1024 ** 3,
        "minimum_free_gpu_bytes": 12 * 1024 ** 3,
        "minimum_post_load_free_gpu_bytes": 2 * 1024 ** 3,
    },
}

QUANTIZATION_POLICY = {
    "loader": "transformers",
    "quantization_backend": "bitsandbytes",
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
    "non_quantized_dtype": "float16",
    "attention_implementation": "sdpa",
    "device_map": {"": 0},
    "single_gpu": True,
    "local_files_only": True,
    "low_cpu_mem_usage": True,
    "offload": None,
    "quantization_aware_training": False,
    "fine_tuning": False,
}


def quantization_payload() -> dict[str, Any]:
    return dict(QUANTIZATION_POLICY)


class FrozenQwenNF4Backend(FrozenQwenBackend):
    """Quantized checkpoint loader with strict NF4/FP16/SDPA/single-GPU contract."""

    backend_id = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4"

    def __init__(self, model_key: str, model_path: str | Path) -> None:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"unknown model key: {model_key}")
        spec = MODEL_SPECS[model_key]
        super().__init__(model_path, device="cuda", dtype="nf4_float16_compute")
        self.model_key = model_key
        self.model_id = spec["model_id"]
        self.revision = spec["revision"]
        self.quantization_audit: dict[str, Any] = {}

    def load(self) -> None:
        if self.is_loaded:
            return
        import bitsandbytes as bnb
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if self.device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"NF4 backend requires CUDA, got device={self.device!r}")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"NF4 backend requires exactly one CUDA device, got {torch.cuda.device_count()}")
        props = torch.cuda.get_device_properties(0)
        gate = MEMORY_GATES[self.model_key]
        if int(props.major) < 7:
            raise RuntimeError(f"GPU compute capability {props.major}.{props.minor} is below 7.0")
        if "T4" not in str(props.name):
            raise RuntimeError(f"authorized NF4 device is T4, got {props.name!r}")
        free_before, total_before = torch.cuda.mem_get_info(0)
        if int(total_before) < gate["minimum_total_gpu_bytes"] or int(free_before) < gate["minimum_free_gpu_bytes"]:
            raise RuntimeError(f"GPU memory gate failed before load: total={total_before} free={free_before}")
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"frozen model snapshot not found: {self.model_path}")

        quantization = quantization_payload()
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float16,
            "attn_implementation": "sdpa",
            "quantization_config": quant_config,
            "device_map": {"": 0},
            "trust_remote_code": False,
        }
        self._model = AutoModelForImageTextToText.from_pretrained(str(self.model_path), **kwargs)
        self._model.eval()
        if hasattr(self._model, "generation_config"):
            self._model.generation_config.do_sample = False
        self.load_seconds = time.perf_counter() - started

        attention = getattr(self._model.config, "_attn_implementation", None)
        if attention != "sdpa":
            raise RuntimeError(f"attention implementation is {attention!r}, expected sdpa")
        param_devices = sorted({str(parameter.device) for parameter in self._model.parameters()})
        if any(not device.startswith("cuda") for device in param_devices):
            raise RuntimeError(f"non-CUDA parameter placement detected: {param_devices}")
        free_after, total_after = torch.cuda.mem_get_info(0)
        if int(free_after) < gate["minimum_post_load_free_gpu_bytes"]:
            raise RuntimeError(f"post-load generation headroom gate failed: free={free_after}")
        self.quantization_audit = self._audit_quantization(bnb, torch)
        if self.quantization_audit["quantized_module_count"] <= 0:
            raise RuntimeError("no bitsandbytes Linear4bit modules were found")
        if self.quantization_audit["nonquantized_parameter_dtypes"].get("torch.float16", 0) <= 0:
            raise RuntimeError("no FP16 non-quantized parameters were found")
        self.load_metadata = {
            "model_path": str(self.model_path),
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dtype": "nf4_float16_compute",
            "load_seconds": self.load_seconds,
            "parameters": int(sum(parameter.numel() for parameter in self._model.parameters())),
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
            "cuda_total_bytes": int(total_after),
            "cuda_free_bytes": int(free_after),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "quantization": quantization,
            "bitsandbytes": bnb.__version__,
            "transformers": __import__("transformers").__version__,
            "torch": torch.__version__,
            "attention_implementation": attention,
            "parameter_devices": param_devices,
            "quantization_audit": self.quantization_audit,
        }

    def _audit_quantization(self, bnb: Any, torch: Any) -> dict[str, Any]:
        from bitsandbytes.nn import Linear4bit

        quantized_modules: list[dict[str, Any]] = []
        leaf_inventory: list[dict[str, Any]] = []
        class_counts: Counter[str] = Counter()
        quantized_param_numel = 0
        for name, module in self._model.named_modules():
            params = list(module.parameters(recurse=False))
            if not params:
                continue
            quantized = isinstance(module, Linear4bit)
            class_name = type(module).__name__
            dtypes = sorted({str(parameter.dtype) for parameter in params})
            devices = sorted({str(parameter.device) for parameter in params})
            numel = int(sum(parameter.numel() for parameter in params))
            class_counts[class_name] += 1
            if quantized:
                quantized_param_numel += numel
                quantized_modules.append({"name": name, "class": class_name, "parameter_numel": numel, "dtypes": dtypes})
            if quantized or class_name in ("Linear", "Embedding", "LayerNorm", "Conv3d", "Conv2d"):
                leaf_inventory.append({
                    "name": name,
                    "class": class_name,
                    "quantized": quantized,
                    "parameter_dtypes": dtypes,
                    "parameter_devices": devices,
                    "parameter_numel": numel,
                    "precision": ("nf4_4bit_weight_fp16_compute" if quantized else dtypes[0] if dtypes else None),
                })

        all_parameters = list(self._model.named_parameters())
        parameter_dtypes = Counter(str(parameter.dtype) for _name, parameter in all_parameters)
        nonquantized_dtypes = Counter(
            str(parameter.dtype)
            for name, parameter in all_parameters
            if not any(name == row["name"] + ".weight" for row in quantized_modules)
        )
        return {
            "quantization_backend": "bitsandbytes",
            "quant_type": "nf4",
            "double_quant": True,
            "compute_dtype": "torch.float16",
            "quantized_module_count": len(quantized_modules),
            "quantized_parameter_numel": quantized_param_numel,
            "quantized_modules": quantized_modules,
            "quantized_class_counts": dict(class_counts),
            "leaf_module_inventory": leaf_inventory,
            "parameter_dtypes": dict(parameter_dtypes),
            "nonquantized_parameter_dtypes": dict(nonquantized_dtypes),
            "total_parameter_numel": int(sum(parameter.numel() for _name, parameter in all_parameters)),
            "note": "NF4 storage applies to Linear4bit weights; other parameters remain FP16 or their native dtype.",
        }


class StubNF4Backend:
    """Deterministic CPU-only plumbing stub; never scientific evidence."""

    backend_id = "STUB_SYNTHETIC_NF4"

    def __init__(self, model_key: str) -> None:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"unknown model key: {model_key}")
        self.model_key = model_key
        self.model_id = MODEL_SPECS[model_key]["model_id"]
        self.revision = MODEL_SPECS[model_key]["revision"]
        self.device = "cpu"
        self.dtype = "stub"
        self._controls: dict[str, str] = {}
        self.calls = 0
        self.last_metadata: dict[str, Any] = {}

    def register_controls(self, controls: dict[str, str]) -> None:
        self._controls = dict(controls)

    def load(self) -> None:
        return None

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if request.input_mode != "text":
            raise RuntimeError("stub NF4 accepts text only")
        action = self._controls.get(request.prompt)
        if action is None:
            available = list(request.available_actions)
            action = available[(self.calls - 1) % len(available)]
        text = json.dumps({"selected_action": action}, sort_keys=True)
        self.last_metadata = {
            "backend_id": self.backend_id,
            "model_id": self.model_id,
            "revision": self.revision,
            "input_tokens": max(1, len(request.prompt) // 4),
            "input_ids_sha256": None,
            "vision_tensor_sha256": None,
            "vision_tensor_shape": None,
            "image_grid_thw": None,
            "image_seen": False,
            "gpu_time_s": 0.0,
            "latency_ms": 0.0,
            "cuda_peak_allocated_bytes": 0,
            "cuda_peak_reserved_bytes": 0,
            "synthetic_stub": True,
        }
        return ModelResponse(
            text=text,
            input_tokens=int(self.last_metadata["input_tokens"]),
            output_tokens=8,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )

