"""Isolated atomic visual-grounding diagnostic for the RuleShift-VLM renderer.

This packet is deliberately smaller than the v2 rule-induction experiment.  It
asks for one enum value per image, never a multi-row table, and it pairs each
visual request with a text-identical masked control.  It reuses the renderer's
colours and icon primitives; it does not use the environment, planner, or
candidate selector.

The module is CPU-only.  Images are written once and then loaded byte-for-byte
by the runner so a Kaggle re-render cannot change the frozen digest.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from ruleshift.evaluator.visual_rule_render import (
    ICON_GOAL_RGB,
    ICON_HAZARD_RGB,
    ICON_SAFE_RGB,
    INK_RGB,
    MUTED_RGB,
    PALETTES,
    ROLE_COLORS,
    ROLE_ORDER,
    SIGN_BOARD_RGB,
    SIGN_INK_RGB,
    RenderPalette,
    _check,
    _cross,
    _font,
    _star,
    _text_center,
)

EXPERIMENT_ID = "vlm_atomic_visual_grounding_v1"
SCHEMA_VERSION = "atomic-visual-v1"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
REQUEST_CAP = 18
VISUAL_COUNT = 12
MASKED_COUNT = 6
PAIR_COUNT = 6
CANVAS_WIDTH = 840
CANVAS_HEIGHT = 560
CANVAS_DIMENSIONS = (CANVAS_WIDTH, CANVAS_HEIGHT)
PATCH_MULTIPLE = 28
MAX_NEW_TOKENS = 16
PROMPT_VERSION = "atomic-visual-prompt-v1"
PARSER_VERSION = "atomic-single-enum-token-v1"

TASKS = ("object_role", "movement", "sign")
PAIR_IDS = ("a1", "a2", "b1", "b2", "c1", "c2")
ALLOWED_ANSWERS: dict[str, tuple[str, ...]] = {
    "object_role": ("RED", "BLUE", "GREEN"),
    "movement": ("UP", "DOWN", "LEFT", "RIGHT"),
    "sign": ("TRIANGLE", "CIRCLE", "SQUARE"),
}
TASK_TITLES = {
    "object_role": "object-role recognition",
    "movement": "movement direction",
    "sign": "sign-shape recognition",
}


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def payload_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def bytes_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Use the renderer's deterministic PNG settings."""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    task: str
    question: str
    alpha_payload: Any
    beta_payload: Any
    alpha_answer: str
    beta_answer: str
    badge_y: int = 355
    post_height: int = 505

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task: {self.task!r}")
        if self.task == "object_role" and self.question not in ("goal", "hazard"):
            raise ValueError("object-role question must be goal or hazard")
        if self.task != "object_role" and self.question:
            raise ValueError("only object-role pairs carry a question")
        allowed = ALLOWED_ANSWERS[self.task]
        if self.alpha_answer not in allowed or self.beta_answer not in allowed:
            raise ValueError("pair answer is outside the task enum")
        if self.alpha_answer == self.beta_answer:
            raise ValueError("pair members must have different correct answers")


PAIR_SPECS: tuple[PairSpec, ...] = (
    PairSpec(
        pair_id="a1",
        task="object_role",
        question="goal",
        alpha_payload={"red": "goal", "blue": "hazard", "green": "safe"},
        beta_payload={"red": "safe", "blue": "goal", "green": "hazard"},
        alpha_answer="RED",
        beta_answer="BLUE",
    ),
    PairSpec(
        pair_id="a2",
        task="object_role",
        question="hazard",
        alpha_payload={"red": "goal", "blue": "safe", "green": "hazard"},
        beta_payload={"red": "safe", "blue": "hazard", "green": "goal"},
        alpha_answer="GREEN",
        beta_answer="BLUE",
        badge_y=349,
    ),
    PairSpec(
        pair_id="b1",
        task="movement",
        question="",
        alpha_payload=((2, 3), (2, 1)),
        beta_payload=((2, 1), (2, 3)),
        alpha_answer="UP",
        beta_answer="DOWN",
    ),
    PairSpec(
        pair_id="b2",
        task="movement",
        question="",
        alpha_payload=((3, 2), (1, 2)),
        beta_payload=((1, 2), (3, 2)),
        alpha_answer="LEFT",
        beta_answer="RIGHT",
    ),
    PairSpec(
        pair_id="c1",
        task="sign",
        question="",
        alpha_payload="TRIANGLE",
        beta_payload="CIRCLE",
        alpha_answer="TRIANGLE",
        beta_answer="CIRCLE",
    ),
    PairSpec(
        pair_id="c2",
        task="sign",
        question="",
        alpha_payload="SQUARE",
        beta_payload="TRIANGLE_DOWN",
        alpha_answer="SQUARE",
        beta_answer="TRIANGLE",
        post_height=487,
    ),
)


def prompt_for(spec: PairSpec) -> str:
    common = (
        "You are shown one synthetic image. Answer only from the visible evidence. "
        "Do not use filenames, request identifiers, or outside knowledge."
    )
    if spec.task == "object_role":
        body = (
            " The image shows three coloured objects. A star marks the goal, an X marks "
            "the hazard, and a check mark marks safe. Which coloured object is the "
            f"{spec.question}? Return exactly one of RED, BLUE, GREEN. Do not return "
            "JSON, markdown, punctuation, or an explanation."
        )
    elif spec.task == "movement":
        body = (
            " The image shows two panels, BEFORE and AFTER, on the same grid. The top "
            "of the image is up. In which direction did the agent move from BEFORE to "
            "AFTER? Return exactly one of UP, DOWN, LEFT, RIGHT. Do not return JSON, "
            "markdown, punctuation, or an explanation."
        )
    else:
        body = (
            " The image shows one signboard. What shape is drawn on the sign? Return "
            "exactly one of TRIANGLE, CIRCLE, SQUARE. Do not return JSON, markdown, "
            "punctuation, or an explanation."
        )
    return common + body


def public_payload_for(spec: PairSpec) -> dict[str, Any]:
    return {
        "schema_version": "atomic-visual-public-v1",
        "pair_id": spec.pair_id,
        "task": spec.task,
        "question": spec.question or None,
    }


def _validate_roles(roles: Mapping[str, str]) -> None:
    if set(roles) != set(ROLE_ORDER):
        raise ValueError("roles must cover red, blue, and green")
    if sorted(roles.values()) != ["goal", "hazard", "safe"]:
        raise ValueError("roles must contain exactly one goal, hazard, and safe")


def _draw_agent(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    *,
    palette: RenderPalette,
) -> None:
    x, y = center
    draw.ellipse((x - 22, y - 22, x + 22, y + 22), fill=(0, 145, 165), outline=INK_RGB, width=4)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=palette.panel, outline=INK_RGB, width=2)


def render_object_roles(
    roles: Mapping[str, str],
    *,
    masked: bool = False,
    badge_y: int = 355,
    palette: RenderPalette | None = None,
) -> Image.Image:
    _validate_roles(roles)
    palette = palette or PALETTES["default"]
    image = Image.new("RGB", CANVAS_DIMENSIONS, palette.background)
    draw = ImageDraw.Draw(image)
    for index, color in enumerate(ROLE_ORDER):
        left = 30 + index * 270
        panel = (left, 60, left + 250, 500)
        draw.rounded_rectangle(panel, radius=18, fill=palette.panel, outline=palette.grid_line, width=3)
        tile = (left + 45, 110, left + 205, 270)
        draw.rounded_rectangle(tile, radius=18, fill=ROLE_COLORS[color], outline=INK_RGB, width=5)
        cx = left + 125
        cy = badge_y
        draw.ellipse((cx - 58, cy - 58, cx + 58, cy + 58), fill=palette.panel, outline=INK_RGB, width=4)
        if not masked:
            role = roles[color]
            if role == "goal":
                _star(draw, (cx, cy), 36, fill=ICON_GOAL_RGB, outline=INK_RGB)
            elif role == "hazard":
                _cross(draw, (cx - 35, cy - 35, cx + 35, cy + 35), fill=ICON_HAZARD_RGB, width=11)
            else:
                _check(draw, (cx - 35, cy - 35, cx + 35, cy + 35), fill=ICON_SAFE_RGB, width=11)
        else:
            draw.ellipse((cx - 24, cy - 8, cx + 24, cy + 8), fill=(214, 211, 200), outline=MUTED_RGB, width=2)
    return image


def _draw_grid(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    *,
    cell: int,
    palette: RenderPalette,
) -> None:
    for row in range(5):
        for col in range(5):
            fill = palette.floor if (row + col) % 2 == 0 else palette.floor_alt
            draw.rectangle(
                (x + col * cell, y + row * cell, x + (col + 1) * cell, y + (row + 1) * cell),
                fill=fill,
                outline=palette.grid_line,
                width=2,
            )


def render_movement(
    before: tuple[int, int],
    after: tuple[int, int],
    *,
    masked: bool = False,
    palette: RenderPalette | None = None,
) -> Image.Image:
    for point in (before, after):
        if not (0 <= point[0] < 5 and 0 <= point[1] < 5):
            raise ValueError(f"grid point out of range: {point!r}")
    if before == after:
        raise ValueError("before and after must differ")
    palette = palette or PALETTES["default"]
    image = Image.new("RGB", CANVAS_DIMENSIONS, palette.background)
    draw = ImageDraw.Draw(image)
    for label, left, show_after in (("BEFORE", 50, False), ("AFTER", 470, True)):
        _text_center(draw, (left, 24, left + 320, 66), label, fill=INK_RGB, size=30)
        draw.rounded_rectangle((left, 84, left + 320, 500), radius=18, fill=palette.panel, outline=palette.grid_line, width=3)
        _draw_grid(draw, left + 20, 132, cell=56, palette=palette)
        if show_after and masked:
            continue
        point = after if show_after else before
        center = (left + 20 + point[0] * 56 + 28, 132 + point[1] * 56 + 28)
        _draw_agent(draw, center, palette=palette)
    return image


def _triangle_points(center: tuple[float, float], radius: float, *, down: bool) -> tuple[tuple[float, float], ...]:
    cx, cy = center
    if down:
        return ((cx, cy + radius), (cx - radius, cy - radius), (cx + radius, cy - radius))
    return ((cx, cy - radius), (cx - radius, cy + radius), (cx + radius, cy + radius))


def render_sign(
    shape: str,
    *,
    masked: bool = False,
    post_height: int = 505,
    palette: RenderPalette | None = None,
) -> Image.Image:
    if shape not in ("TRIANGLE", "TRIANGLE_DOWN", "CIRCLE", "SQUARE"):
        raise ValueError(f"unknown sign shape: {shape!r}")
    palette = palette or PALETTES["default"]
    image = Image.new("RGB", CANVAS_DIMENSIONS, palette.background)
    draw = ImageDraw.Draw(image)
    left, top, size = 270, 70, 300
    draw.line((left + size // 2, top + size, left + size // 2, post_height), fill=MUTED_RGB, width=18)
    draw.rounded_rectangle((left, top, left + size, top + size), radius=16, fill=SIGN_BOARD_RGB, outline=SIGN_INK_RGB, width=6)
    if masked:
        return image
    center = (left + size / 2, top + size / 2)
    if shape == "CIRCLE":
        r = 92
        draw.ellipse((center[0] - r, center[1] - r, center[0] + r, center[1] + r), outline=SIGN_INK_RGB, width=18)
    elif shape == "SQUARE":
        r = 88
        draw.rectangle((center[0] - r, center[1] - r, center[0] + r, center[1] + r), outline=SIGN_INK_RGB, width=18)
    else:
        down = shape == "TRIANGLE_DOWN"
        outer = _triangle_points(center, 104, down=down)
        inner = _triangle_points(center, 58, down=down)
        draw.polygon(outer, fill=SIGN_INK_RGB)
        draw.polygon(inner, fill=SIGN_BOARD_RGB)
    return image


def shape_answer(shape: str) -> str:
    if shape == "TRIANGLE_DOWN":
        return "TRIANGLE"
    return shape


def _context_id(pair_id: str, member: str | None = None) -> str:
    if member is None:
        return f"atomic-{pair_id}-masked"
    return f"atomic-{pair_id}-{member}"


def _request_id(kind: str, index: int) -> str:
    prefix = "atomic-v" if kind == "visual" else "atomic-m"
    return f"{prefix}-{index:02d}"


def _render_payload(pair: PairSpec, payload: Any) -> Image.Image:
    if pair.task == "object_role":
        return render_object_roles(payload, badge_y=pair.badge_y)
    if pair.task == "movement":
        return render_movement(payload[0], payload[1])
    return render_sign(payload, post_height=pair.post_height)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _contact_sheet(
    pair: PairSpec,
    visual_images: Sequence[tuple[str, Image.Image]],
    masked_name: str,
    masked_image: Image.Image,
) -> Image.Image:
    sheet = Image.new("RGB", (1320, 500), (250, 248, 242))
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 16), "HUMAN REVIEW ONLY - NOT MODEL INPUT", font=_font(22), fill=(160, 30, 30))
    draw.text((24, 48), f"Pair {pair.pair_id}: {TASK_TITLES[pair.task]}", font=_font(24), fill=INK_RGB)
    panels = list(visual_images) + [(masked_name, masked_image)]
    for index, (caption, image) in enumerate(panels):
        left = 20 + index * 430
        thumb = image.copy()
        thumb.thumbnail((390, 300))
        sheet.paste(thumb, (left, 90))
        draw.text((left, 410), caption, font=_font(18), fill=INK_RGB)
        draw.text((left, 440), "reference hidden from model" if index < 2 else "masked control", font=_font(16), fill=MUTED_RGB)
    return sheet


def _make_reference(pair: PairSpec, kind: str, request_id: str, context_id: str, answer: str, source_id: str | None = None, source_answer: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "context_id": context_id,
        "pair_id": pair.pair_id,
        "task": pair.task,
        "answer": answer,
        "allowed_answers": list(ALLOWED_ANSWERS[pair.task]),
        "source_context_id": source_id,
        "source_answer": source_answer,
    }


@dataclass(frozen=True)
class AtomicRequest:
    request_id: str
    call_index: int
    kind: str
    context_id: str
    pair_id: str
    task: str
    prompt: str
    prompt_sha256: str
    public_payload: Mapping[str, Any]
    public_payload_sha256: str
    image_path: str
    image_sha256: str
    image: Image.Image
    source_context_id: str | None = None

    @property
    def cache_key(self) -> str:
        return payload_sha256({
            "prompt_sha256": self.prompt_sha256,
            "image_sha256": self.image_sha256,
            "task": self.task,
            "kind": self.kind,
        })


@dataclass(frozen=True)
class AtomicReference:
    request_id: str
    context_id: str
    pair_id: str
    task: str
    answer: str
    allowed_answers: tuple[str, ...]
    source_context_id: str | None
    source_answer: str | None


@dataclass(frozen=True)
class AtomicBundle:
    requests: tuple[AtomicRequest, ...]
    references: Mapping[str, AtomicReference]
    public_manifest: Mapping[str, Any]
    request_manifest: Mapping[str, Any]
    reference_manifest: Mapping[str, Any]
    config_manifest: Mapping[str, Any]
    contact_sheets: Mapping[str, Image.Image]
    image_bytes: Mapping[str, bytes]
    contact_sheet_bytes: Mapping[str, bytes]

    def digest(self) -> str:
        return artifact_digest(self)


def artifact_digest(bundle: AtomicBundle) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "public_manifest": bundle.public_manifest,
        "request_manifest": bundle.request_manifest,
        "reference_manifest": bundle.reference_manifest,
        "config_manifest": bundle.config_manifest,
        "images": {request_id: bytes_sha256(payload) for request_id, payload in sorted(bundle.image_bytes.items())},
        "contact_sheets": {name: bytes_sha256(payload) for name, payload in sorted(bundle.contact_sheet_bytes.items())},
    }
    return payload_sha256(payload)


def build_bundle(root: Path) -> AtomicBundle:
    root = Path(root)
    image_dir = root / "images"
    sheet_dir = root / "contact_sheets"
    image_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    for path in list(image_dir.glob("*.png")) + list(sheet_dir.glob("*.png")):
        path.unlink()

    visual_rows: list[dict[str, Any]] = []
    mask_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    image_bytes: dict[str, bytes] = {}
    context_images: dict[tuple[str, str], Image.Image] = {}
    visual_by_context: dict[str, dict[str, Any]] = {}

    call_index = 1
    for pair in PAIR_SPECS:
        prompt = prompt_for(pair)
        public = public_payload_for(pair)
        prompt_hash = payload_sha256(prompt)
        public_hash = payload_sha256(public)
        for member, answer in (("alpha", pair.alpha_answer), ("beta", pair.beta_answer)):
            context_id = _context_id(pair.pair_id, member)
            request_id = _request_id("visual", len(visual_rows) + 1)
            image = _render_payload(pair, pair.alpha_payload if member == "alpha" else pair.beta_payload)
            payload = image_to_png_bytes(image)
            filename = f"visual-{call_index:02d}.png"
            path = image_dir / filename
            path.write_bytes(payload)
            image_hash = bytes_sha256(payload)
            row = {
                "request_id": request_id,
                "call_index": call_index,
                "kind": "visual",
                "context_id": context_id,
                "pair_id": pair.pair_id,
                "task": pair.task,
                "prompt": prompt,
                "prompt_sha256": prompt_hash,
                "public_payload": public,
                "public_payload_sha256": public_hash,
                "image_path": f"images/{filename}",
                "image_sha256": image_hash,
                "source_context_id": None,
            }
            visual_rows.append(row)
            visual_by_context[context_id] = row
            image_bytes[request_id] = payload
            context_images[(pair.pair_id, member)] = image
            reference_rows.append(_make_reference(pair, "visual", request_id, context_id, answer))
            call_index += 1

        selected_member = "alpha" if (PAIR_IDS.index(pair.pair_id) % 2 == 0) else "beta"
        source_id = _context_id(pair.pair_id, selected_member)
        source_row = visual_by_context[source_id]
        source_answer = pair.alpha_answer if selected_member == "alpha" else pair.beta_answer
        mask_id = _request_id("masked_control", len(mask_rows) + 1)
        context_id = _context_id(pair.pair_id, None)
        source_payload = pair.alpha_payload if selected_member == "alpha" else pair.beta_payload
        if pair.task == "object_role":
            image = render_object_roles(source_payload, masked=True, badge_y=pair.badge_y)
        elif pair.task == "movement":
            image = render_movement(source_payload[0], source_payload[1], masked=True)
        else:
            image = render_sign(source_payload, masked=True, post_height=pair.post_height)
        payload = image_to_png_bytes(image)
        filename = f"masked-{len(mask_rows) + 1:02d}.png"
        (image_dir / filename).write_bytes(payload)
        image_hash = bytes_sha256(payload)
        row = {
            "request_id": mask_id,
            "call_index": call_index,
            "kind": "masked_control",
            "context_id": context_id,
            "pair_id": pair.pair_id,
            "task": pair.task,
            "prompt": source_row["prompt"],
            "prompt_sha256": source_row["prompt_sha256"],
            "public_payload": source_row["public_payload"],
            "public_payload_sha256": source_row["public_payload_sha256"],
            "image_path": f"images/{filename}",
            "image_sha256": image_hash,
            "source_context_id": source_id,
        }
        mask_rows.append(row)
        image_bytes[mask_id] = payload
        context_images[(pair.pair_id, "masked")] = image
        reference_rows.append(_make_reference(pair, "masked_control", mask_id, context_id, source_answer, source_id, source_answer))
        call_index += 1

    all_rows = visual_rows + mask_rows
    public_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "contexts": [
            {
                "context_id": row["context_id"],
                "request_id": row["request_id"],
                "pair_id": row["pair_id"],
                "task": row["task"],
                "kind": row["kind"],
                "prompt_sha256": row["prompt_sha256"],
                "public_payload_sha256": row["public_payload_sha256"],
                "image_sha256": row["image_sha256"],
                "source_context_id": row["source_context_id"],
            }
            for row in all_rows
        ],
    }
    request_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "request_count": len(all_rows),
        "visual_count": len(visual_rows),
        "masked_count": len(mask_rows),
        "pair_count": len(PAIR_SPECS),
        "request_cap": REQUEST_CAP,
        "parser": {
            "version": PARSER_VERSION,
            "normalization": ["strip_surrounding_whitespace"],
            "case_sensitive": True,
        },
        "requests": all_rows,
    }
    reference_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "references": reference_rows,
    }
    config_manifest = {
        "schema_version": "atomic-config-v1",
        "experiment_id": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
            "non_quantized_dtype": "float16",
            "attention_implementation": "sdpa",
            "single_gpu": True,
            "fine_tuning": False,
            "quantization_aware_training": False,
        },
        "runtime": {
            "transformers": "4.57.6",
            "accelerate": "1.10.1",
            "bitsandbytes": "0.50.2",
            "torch": "2.11.0+cu130",
            "cuda": "13.0",
        },
        "generation": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "seed": 0},
        "parser": {"version": PARSER_VERSION, "normalization": ["strip_surrounding_whitespace"], "case_sensitive": True},
        "canvas": {"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT, "patch_multiple": PATCH_MULTIPLE},
        "tasks": list(TASKS),
        "pair_order": list(PAIR_IDS),
        "allowed_answers": {task: list(values) for task, values in ALLOWED_ANSWERS.items()},
        "execution_order": [row["request_id"] for row in all_rows],
    }
    contact_sheets: dict[str, Image.Image] = {}
    contact_sheet_bytes: dict[str, bytes] = {}
    for pair in PAIR_SPECS:
        alpha = context_images[(pair.pair_id, "alpha")]
        beta = context_images[(pair.pair_id, "beta")]
        masked = context_images[(pair.pair_id, "masked")]
        sheet = _contact_sheet(
            pair,
            [(f"{pair.pair_id}-alpha", alpha), (f"{pair.pair_id}-beta", beta)],
            f"{pair.pair_id}-masked",
            masked,
        )
        name = f"pair-{pair.pair_id}.png"
        payload = image_to_png_bytes(sheet)
        (sheet_dir / name).write_bytes(payload)
        contact_sheets[name] = sheet
        contact_sheet_bytes[name] = payload

    bundle = AtomicBundle(
        requests=tuple(
            AtomicRequest(
                request_id=row["request_id"],
                call_index=int(row["call_index"]),
                kind=row["kind"],
                context_id=row["context_id"],
                pair_id=row["pair_id"],
                task=row["task"],
                prompt=row["prompt"],
                prompt_sha256=row["prompt_sha256"],
                public_payload=row["public_payload"],
                public_payload_sha256=row["public_payload_sha256"],
                image_path=row["image_path"],
                image_sha256=row["image_sha256"],
                image=Image.open(io.BytesIO(image_bytes[row["request_id"]])).convert("RGB"),
                source_context_id=row["source_context_id"],
            )
            for row in all_rows
        ),
        references={
            row["request_id"]: AtomicReference(
                request_id=row["request_id"],
                context_id=row["context_id"],
                pair_id=row["pair_id"],
                task=row["task"],
                answer=row["answer"],
                allowed_answers=tuple(row["allowed_answers"]),
                source_context_id=row["source_context_id"],
                source_answer=row["source_answer"],
            )
            for row in reference_rows
        },
        public_manifest=public_manifest,
        request_manifest=request_manifest,
        reference_manifest=reference_manifest,
        config_manifest=config_manifest,
        contact_sheets=contact_sheets,
        image_bytes=image_bytes,
        contact_sheet_bytes=contact_sheet_bytes,
    )
    _write_json(root / "public_manifest.json", public_manifest)
    _write_json(root / "request_manifest.json", request_manifest)
    _write_json(root / "reference_manifest.json", reference_manifest)
    _write_json(root / "config_manifest.json", config_manifest)
    _write_checksums(root)
    return bundle


def load_bundle(root: Path) -> AtomicBundle:
    root = Path(root)
    public_manifest = json.loads((root / "public_manifest.json").read_text(encoding="utf-8"))
    request_manifest = json.loads((root / "request_manifest.json").read_text(encoding="utf-8"))
    reference_manifest = json.loads((root / "reference_manifest.json").read_text(encoding="utf-8"))
    config_manifest = json.loads((root / "config_manifest.json").read_text(encoding="utf-8"))
    image_bytes: dict[str, bytes] = {}
    requests: list[AtomicRequest] = []
    for row in request_manifest["requests"]:
        path = root / row["image_path"]
        payload = path.read_bytes()
        actual = bytes_sha256(payload)
        if actual != row["image_sha256"]:
            raise RuntimeError(f"frozen image hash mismatch: {row['image_path']}")
        image_bytes[row["request_id"]] = payload
        image = Image.open(io.BytesIO(payload))
        image.load()
        if image.mode != "RGB":
            image = image.convert("RGB")
        requests.append(
            AtomicRequest(
                request_id=row["request_id"],
                call_index=int(row["call_index"]),
                kind=row["kind"],
                context_id=row["context_id"],
                pair_id=row["pair_id"],
                task=row["task"],
                prompt=row["prompt"],
                prompt_sha256=row["prompt_sha256"],
                public_payload=row["public_payload"],
                public_payload_sha256=row["public_payload_sha256"],
                image_path=row["image_path"],
                image_sha256=row["image_sha256"],
                image=image,
                source_context_id=row["source_context_id"],
            )
        )
    references = {
        row["request_id"]: AtomicReference(
            request_id=row["request_id"],
            context_id=row["context_id"],
            pair_id=row["pair_id"],
            task=row["task"],
            answer=row["answer"],
            allowed_answers=tuple(row["allowed_answers"]),
            source_context_id=row["source_context_id"],
            source_answer=row["source_answer"],
        )
        for row in reference_manifest["references"]
    }
    contact_sheet_bytes: dict[str, bytes] = {}
    contact_sheets: dict[str, Image.Image] = {}
    for path in sorted((root / "contact_sheets").glob("*.png")):
        payload = path.read_bytes()
        contact_sheet_bytes[path.name] = payload
        contact_sheets[path.name] = Image.open(io.BytesIO(payload)).convert("RGB")
    return AtomicBundle(
        requests=tuple(requests),
        references=references,
        public_manifest=public_manifest,
        request_manifest=request_manifest,
        reference_manifest=reference_manifest,
        config_manifest=config_manifest,
        contact_sheets=contact_sheets,
        image_bytes=image_bytes,
        contact_sheet_bytes=contact_sheet_bytes,
    )


def _write_checksums(root: Path) -> None:
    lines = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "checksums.sha256":
            continue
        lines.append(f"{bytes_sha256(path.read_bytes())}  {path.relative_to(root).as_posix()}")
    (root / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_enum(raw_text: str, task: str, *, allowed: Sequence[str] | None = None) -> str:
    """Parse exactly one enum token; only surrounding whitespace is normalized."""

    if task not in ALLOWED_ANSWERS:
        raise ValueError(f"unknown task: {task!r}")
    values = tuple(allowed if allowed is not None else ALLOWED_ANSWERS[task])
    normalized = str(raw_text).strip()
    if normalized not in values:
        raise ValueError(f"expected exactly one of {values}, got {raw_text!r}")
    return normalized


def make_model_request(request: AtomicRequest, *, max_new_tokens: int = MAX_NEW_TOKENS):
    """Build a public-only RGB request; references are never consulted."""

    import numpy as np

    from ruleshift.agents.vlm_backend import ModelRequest

    image = np.asarray(request.image.convert("RGB"))
    allowed = tuple(ALLOWED_ANSWERS[request.task])
    return ModelRequest(
        model_id=MODEL_ID,
        prompt=request.prompt,
        image_hash=request.image_sha256,
        history_hash=payload_sha256("atomic-visual-no-public-history"),
        available_actions=allowed,
        candidate_hash=payload_sha256(list(allowed)),
        decoding_seed=0,
        max_new_tokens=max_new_tokens,
        prompt_version=PROMPT_VERSION,
        candidate_rules=allowed,
        revision=MODEL_REVISION,
        dtype="nf4_float16_compute",
        backend_id="TRANSFORMERS_FROZEN_QWEN25_VL_NF4",
        do_sample=False,
        device="cuda",
        input_mode="rgb",
        image=image,
    )
