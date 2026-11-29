"""Frozen Qwen2.5-VL-7B backend and synthetic stub for the capacity check."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from ruleshift.agents.vlm_backend import ModelRequest, ModelResponse
from ruleshift.agents.vlm_smoke_backend import FrozenQwenBackend

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MIN_GPU_MEMORY_BYTES = 19 * 1024 ** 3


class FrozenQwen7BBackend(FrozenQwenBackend):
    """Exact local Qwen2.5-VL-7B-Instruct; BF16 SDPA on one CUDA device."""

    backend_id = "TRANSFORMERS_FROZEN_QWEN25_VL_7B"

    def __init__(self, model_path: str | Path, *, device: str = "cuda", dtype: str = "bfloat16") -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self.model_id = MODEL_ID
        self.revision = REVISION

    def _check_hardware(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("7B capacity check requires CUDA; no CUDA device is available")
        count = int(torch.cuda.device_count())
        if count < 1:
            raise RuntimeError("7B capacity check requires at least one CUDA device")
        props = torch.cuda.get_device_properties(0)
        capability = (int(props.major), int(props.minor))
        if capability[0] < 8:
            raise RuntimeError(f"GPU capability {capability} lacks native BF16; T4/P100 are not eligible")
        total = int(props.total_memory)
        free, _ = torch.cuda.mem_get_info(0)
        if total < MIN_GPU_MEMORY_BYTES:
            raise RuntimeError(f"GPU total memory {total} is below the 19 GiB floor")
        if int(free) < MIN_GPU_MEMORY_BYTES:
            raise RuntimeError(f"GPU free memory {int(free)} is below the 19 GiB floor")

    def load(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not self.model_path.is_dir():
            raise FileNotFoundError(f"frozen model snapshot not found: {self.model_path}")
        self._check_hardware()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_path),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        self._model.eval()
        self._model.to(self.device)
        if hasattr(self._model, "generation_config"):
            self._model.generation_config.do_sample = False
        self.load_seconds = time.perf_counter() - started
        props = torch.cuda.get_device_properties(0)
        self.load_metadata = {
            "model_path": str(self.model_path),
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dtype": self.dtype,
            "attention_implementation": "sdpa",
            "local_files_only": True,
            "quantization": None,
            "load_seconds": self.load_seconds,
            "parameters": int(sum(parameter.numel() for parameter in self._model.parameters())),
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
            "cuda_total_bytes": int(props.total_memory),
            "cuda_free_bytes": int(torch.cuda.mem_get_info()[0]),
            "gpu_name": props.name,
            "capability": [int(props.major), int(props.minor)],
            "device_count": int(torch.cuda.device_count()),
        }


class Stub7BBackend:
    """Deterministic CPU stub for dry runs only; never model evidence."""

    backend_id = "STUB_SYNTHETIC_7B"
    model_id = "stub-vlm-7b"

    def __init__(self) -> None:
        self.calls = 0
        self.last_metadata: dict[str, Any] = {}
        self.control_by_prompt: dict[str, str] = {}

    def register_controls(self, controls: Mapping[str, str]) -> None:
        self.control_by_prompt = dict(controls)

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if request.input_mode != "text" or request.image is not None:
            raise RuntimeError("the 7B feasibility stub accepts only text-only requests")
        action = self.control_by_prompt.get(request.prompt)
        if action is None:
            actions = list(request.available_actions)
            action = actions[(self.calls - 1) % len(actions)]
        text = json.dumps({"selected_action": action}, sort_keys=True)
        self.last_metadata = {
            "backend_id": self.backend_id,
            "model_id": self.model_id,
            "revision": None,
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
        }
        return ModelResponse(
            text=text,
            input_tokens=int(self.last_metadata["input_tokens"]),
            output_tokens=8,
            latency_ms=0.0,
            model_id=self.model_id,
            backend_id=self.backend_id,
        )
