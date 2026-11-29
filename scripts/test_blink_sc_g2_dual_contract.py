"""CPU-only contract checks for the dual-T4 G2 memory-feasibility backend."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruleshift.agents.vlm_dual_nf4_backend import DUAL_DEVICE_MAP, partition_rendered


def main() -> int:
    assert DUAL_DEVICE_MAP == {
        "model.visual": 0,
        "model.language_model": 1,
        "lm_head": 1,
    }, DUAL_DEVICE_MAP
    import torch

    tensor = torch.zeros(2)
    placed = partition_rendered(
        {
            "input_ids": tensor,
            "attention_mask": tensor,
            "pixel_values": tensor,
            "image_grid_thw": tensor,
        },
        "cpu",
        "cpu",
    )
    assert set(placed) == {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    assert all(value.device.type == "cpu" for value in placed.values())
    source = (ROOT / "src" / "ruleshift" / "agents" / "vlm_dual_nf4_backend.py").read_text(encoding="utf-8")
    assert ".to(\"cuda:0\")" not in source, "backend must not force the whole model to cuda:0"
    assert '"device_map": dict(DUAL_DEVICE_MAP)' in source
    assert "sdpa_kernel" in source
    assert "EFFICIENT_ATTENTION" in source
    print("PASS: dual contract, explicit visual/language split, no whole-model cuda:0 move")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
