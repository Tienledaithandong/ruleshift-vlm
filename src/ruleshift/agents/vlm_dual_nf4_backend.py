"""Dual-T4 NF4 backend for the bounded G2 memory-feasibility audit.

This is a runtime-only sharding backend.  It preserves the frozen Qwen2.5-VL
7B checkpoint, NF4 double-quantization, FP16 compute, greedy decoding, the
processor, prompts, image order, and image preprocessing.  It does not train,
fine-tune, rescale images, or change the model.
"""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from ruleshift.agents.vlm_backend import ModelRequest, ModelResponse, _flatten_rendered
from ruleshift.agents.vlm_nf4_backend import MEMORY_GATES, MODEL_SPECS
from ruleshift.agents.vlm_smoke_backend import FrozenQwenBackend, _tensor_sha256, _tensor_shape

BACKEND_ID = "TRANSFORMERS_FROZEN_QWEN25_VL_NF4_DUAL_T4"
DUAL_DEVICE_MAP = {
    "model.visual": 0,
    "model.language_model": 1,
    "lm_head": 1,
}


def _device_name(value: Any) -> str:
    return str(getattr(value, "device", value))


def partition_rendered(rendered: dict[str, Any], vision_device: str, lm_device: str) -> dict[str, Any]:
    """Place vision tensors on the vision device and language tensors on the LM device.

    The Qwen2.5-VL model moves the projected image embeddings to the language
    embedding device itself, so the two groups may live on different GPUs.
    """
    vision_keys = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "second_per_grid_ts"}
    placed: dict[str, Any] = {}
    for key, value in rendered.items():
        target = vision_device if key in vision_keys else lm_device
        if hasattr(value, "to"):
            placed[key] = value.to(target)
        else:
            placed[key] = value
    return placed


def _linear4bit_devices(model: Any) -> dict[str, list[str]]:
    from bitsandbytes.nn import Linear4bit

    result: dict[str, list[str]] = {}
    for name, module in model.named_modules():
        if isinstance(module, Linear4bit):
            for parameter in module.parameters(recurse=False):
                result.setdefault(str(parameter.device), []).append(name)
    return result


def _parameter_audit(model: Any) -> dict[str, Any]:
    dtype_counts: dict[str, int] = {}
    device_counts: dict[str, int] = {}
    numel_by_device: dict[str, int] = {}
    non_cuda = []
    for name, parameter in model.named_parameters():
        dtype = str(parameter.dtype)
        device = str(parameter.device)
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        device_counts[device] = device_counts.get(device, 0) + 1
        numel_by_device[device] = numel_by_device.get(device, 0) + int(parameter.numel())
        if not device.startswith("cuda"):
            non_cuda.append({"name": name, "device": device, "dtype": dtype})
    return {
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "device_counts": dict(sorted(device_counts.items())),
        "numel_by_device": dict(sorted(numel_by_device.items())),
        "non_cuda_parameters": non_cuda,
    }


class DualT4QwenNF4Backend(FrozenQwenBackend):
    """NF4 Qwen2.5-VL 7B sharded over two free T4 GPUs with Accelerate."""

    backend_id = BACKEND_ID

    def __init__(self, model_path: str | Path, *, force_efficient_attention: bool = False) -> None:
        spec = MODEL_SPECS["7b"]
        super().__init__(model_path, device="cuda", dtype="nf4_float16_compute")
        self.model_id = spec["model_id"]
        self.revision = spec["revision"]
        self.force_efficient_attention = bool(force_efficient_attention)
        self.quantization_audit: dict[str, Any] = {}

    def load(self) -> None:
        if self.is_loaded:
            return
        import bitsandbytes as bnb
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if self.device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"dual NF4 backend requires CUDA, got device={self.device!r}")
        if torch.cuda.device_count() != 2:
            raise RuntimeError(f"dual NF4 backend requires exactly two CUDA devices, got {torch.cuda.device_count()}")
        props = [torch.cuda.get_device_properties(index) for index in range(2)]
        for index, prop in enumerate(props):
            if int(prop.major) < 7:
                raise RuntimeError(f"GPU {index} compute capability {prop.major}.{prop.minor} is below 7.0")
            if "T4" not in str(prop.name):
                raise RuntimeError(f"authorized device {index} is T4, got {prop.name!r}")
        gate = MEMORY_GATES["7b"]
        before = []
        for index in range(2):
            free_before, total_before = torch.cuda.mem_get_info(index)
            if int(total_before) < gate["minimum_total_gpu_bytes"] or int(free_before) < gate["minimum_free_gpu_bytes"]:
                raise RuntimeError(f"GPU {index} memory gate failed before load: total={total_before} free={free_before}")
            before.append({"free_bytes": int(free_before), "total_bytes": int(total_before)})
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"frozen model snapshot not found: {self.model_path}")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        torch.cuda.empty_cache()
        for index in range(2):
            torch.cuda.reset_peak_memory_stats(index)
        started = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float16,
            "attn_implementation": "sdpa",
            "quantization_config": quant_config,
            "device_map": dict(DUAL_DEVICE_MAP),
            "max_memory": {0: 14 * 1024 ** 3, 1: 14 * 1024 ** 3},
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
        if not hasattr(self._model, "hf_device_map") or not self._model.hf_device_map:
            raise RuntimeError("Accelerate did not publish hf_device_map")
        param_audit = _parameter_audit(self._model)
        if param_audit["non_cuda_parameters"]:
            raise RuntimeError("non-CUDA parameter placement detected: " + repr(param_audit["non_cuda_parameters"][:3]))
        if set(param_audit["device_counts"]) - {"cuda:0", "cuda:1"}:
            raise RuntimeError("unexpected parameter devices: " + repr(param_audit["device_counts"]))
        module_devices = {}
        for prefix in ("model.visual", "model.language_model", "lm_head"):
            module = self._model.get_submodule(prefix)
            devices = sorted({str(parameter.device) for parameter in module.parameters()})
            module_devices[prefix] = devices
        if module_devices["model.visual"] != ["cuda:0"]:
            raise RuntimeError("vision encoder is not confined to cuda:0: " + repr(module_devices))
        if module_devices["model.language_model"] != ["cuda:1"]:
            raise RuntimeError("language model is not confined to cuda:1: " + repr(module_devices))
        if module_devices["lm_head"] != ["cuda:1"]:
            raise RuntimeError("lm_head is not confined to cuda:1: " + repr(module_devices))
        quantized = _linear4bit_devices(self._model)
        if not quantized:
            raise RuntimeError("no bitsandbytes Linear4bit modules were found")
        if "torch.float16" not in param_audit["dtype_counts"]:
            raise RuntimeError("no FP16 non-quantized parameters were found")
        after = []
        for index in range(2):
            free_after, total_after = torch.cuda.mem_get_info(index)
            after.append({
                "free_bytes": int(free_after),
                "total_bytes": int(total_after),
                "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                "reserved_bytes": int(torch.cuda.memory_reserved(index)),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
            })
        self.quantization_audit = {
            "quantized_module_count": int(sum(len(items) for items in quantized.values())),
            "quantized_modules_by_device": {key: len(value) for key, value in sorted(quantized.items())},
            "parameter_dtype_counts": param_audit["dtype_counts"],
            "parameter_device_counts": param_audit["device_counts"],
            "parameter_numel_by_device": param_audit["numel_by_device"],
            "module_devices": module_devices,
        }
        self.load_metadata = {
            "model_path": str(self.model_path),
            "model_id": self.model_id,
            "revision": self.revision,
            "backend_id": self.backend_id,
            "dtype": "nf4_float16_compute",
            "load_seconds": self.load_seconds,
            "device_map_policy": dict(DUAL_DEVICE_MAP),
            "hf_device_map": {str(key): str(value) for key, value in self._model.hf_device_map.items()},
            "max_memory": {"0": 14 * 1024 ** 3, "1": 14 * 1024 ** 3},
            "devices_before": before,
            "devices_after": after,
            "attention_implementation": attention,
            "vision_attention_implementation": str(getattr(self._model.config.vision_config, "_attn_implementation", None)),
            "quantization": {
                "loader": "transformers",
                "quantization_backend": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": "float16",
                "non_quantized_dtype": "float16",
                "device_map": dict(DUAL_DEVICE_MAP),
                "single_gpu": False,
                "device_count": 2,
                "local_files_only": True,
                "low_cpu_mem_usage": True,
                "offload": None,
            },
            "quantization_audit": self.quantization_audit,
            "bitsandbytes": bnb.__version__,
            "transformers": __import__("transformers").__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }

    def prepare(self, request: ModelRequest) -> dict[str, Any]:
        if self._processor is None:
            raise RuntimeError("processor is not loaded")
        import torch
        from PIL import Image

        content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        if request.input_mode == "rgb":
            images = request.images if request.images is not None else ((request.image,) if request.image is not None else ())
            if not images:
                raise ValueError("RGB request has no image")
            content.extend({"type": "image", "image": Image.fromarray(image)} for image in images)
        rendered = self._processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if not hasattr(rendered, "items"):
            rendered = {"input_ids": rendered}
        rendered = _flatten_rendered(rendered)
        inputs = partition_rendered(rendered, "cuda:0", "cuda:1")
        vision = inputs.get("pixel_values")
        device_audit = {key: _device_name(value) for key, value in inputs.items()}
        return {
            "inputs": inputs,
            "input_tokens": int(inputs["input_ids"].shape[-1]),
            "vision_tensor_sha256": _tensor_sha256(vision) if vision is not None else None,
            "vision_tensor_shape": _tensor_shape(vision),
            "image_grid_thw": (
                inputs.get("image_grid_thw").detach().cpu().tolist()
                if inputs.get("image_grid_thw") is not None
                else None
            ),
            "input_ids_sha256": _tensor_sha256(inputs["input_ids"]),
            "input_device_audit": device_audit,
        }

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.load()
        import torch

        for index in range(2):
            torch.cuda.empty_cache()
        started = time.perf_counter()
        for index in range(2):
            torch.cuda.reset_peak_memory_stats(index)
        before = []
        for index in range(2):
            free_now, total_now = torch.cuda.mem_get_info(index)
            before.append({
                "free_bytes": int(free_now),
                "total_bytes": int(total_now),
                "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                "reserved_bytes": int(torch.cuda.memory_reserved(index)),
            })
        prepared = self.prepare(request)
        inputs = prepared["inputs"]
        post_prepare = []
        for index in range(2):
            free_now, total_now = torch.cuda.mem_get_info(index)
            post_prepare.append({
                "free_bytes": int(free_now),
                "total_bytes": int(total_now),
                "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                "reserved_bytes": int(torch.cuda.memory_reserved(index)),
            })
        torch.cuda.synchronize()
        generation_started = time.perf_counter()
        attention_mode = "sdpa_default"
        context = nullcontext()
        if self.force_efficient_attention:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            attention_mode = "sdpa_efficient_attention_forced"
            context = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])
        with torch.inference_mode(), context:
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        torch.cuda.synchronize()
        generation_finished = time.perf_counter()
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        generated = outputs[:, prompt_tokens:]
        text = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        after = []
        for index in range(2):
            free_now, total_now = torch.cuda.mem_get_info(index)
            after.append({
                "free_bytes": int(free_now),
                "total_bytes": int(total_now),
                "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                "reserved_bytes": int(torch.cuda.memory_reserved(index)),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
            })
        self.last_metadata = {
            "backend_id": self.backend_id,
            "model_id": self.model_id,
            "revision": self.revision,
            "input_tokens": prompt_tokens,
            "input_ids_sha256": prepared["input_ids_sha256"],
            "vision_tensor_sha256": prepared["vision_tensor_sha256"],
            "vision_tensor_shape": prepared["vision_tensor_shape"],
            "image_grid_thw": prepared["image_grid_thw"],
            "image_seen": prepared["vision_tensor_sha256"] is not None,
            "input_device_audit": prepared["input_device_audit"],
            "gpu_time_s": generation_finished - generation_started,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "attention_mode": attention_mode,
            "device_memory": {
                "before": before,
                "post_prepare": post_prepare,
                "after": after,
            },
            "cuda_peak_allocated_bytes": max(item["peak_allocated_bytes"] for item in after),
            "cuda_peak_reserved_bytes": max(item["peak_reserved_bytes"] for item in after),
        }
        return ModelResponse(
            text=text,
            input_tokens=prompt_tokens,
            output_tokens=int(generated.shape[-1]),
            latency_ms=float(self.last_metadata["latency_ms"]),
            model_id=self.model_id,
            backend_id=self.backend_id,
        )

