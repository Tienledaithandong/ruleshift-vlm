"""Template/sampling CV parser for the v2 visual catalog.

This is a baseline, not an oracle.  It reads only the rendered image and uses
the renderer's published layout constants.  It deliberately does not receive
the slot-to-rule binding, public posterior, or any hidden reference value.

If this parser solves the benchmark, that is a finding: the visual task is
visually explicit at this catalog scale.  The CPU audit reports it rather than
hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from ruleshift.evaluator import visual_rule_render as layout
from ruleshift.evaluator.vlm_visual_rule_induction_v2 import (
    CANDIDATE_IDS,
    COLORS,
    MOVEMENTS,
    ROLES,
    SIGN_SYMBOLS,
    PredictionTable,
    RulePrediction,
    VisualPrediction,
    _validate_prediction_rows,
)

class CVParserError(ValueError):
    pass


def _distance(left, right):
    return sum((int(a) - int(b)) ** 2 for a, b in zip(left, right)) ** 0.5


def _nearest_role(pixel):
    ranked = sorted(COLORS, key=lambda color: _distance(pixel, layout.ROLE_COLORS[color]))
    if len(ranked) > 1 and _distance(pixel, layout.ROLE_COLORS[ranked[0]]) + 35 >= _distance(
        pixel, layout.ROLE_COLORS[ranked[1]]
    ):
        raise CVParserError("role tile colour is ambiguous")
    return ranked[0]


def _count_near(image, box, target, threshold=55):
    x0, y0, x1, y1 = box
    count = 0
    for y in range(max(0, y0), min(image.height, y1)):
        for x in range(max(0, x0), min(image.width, x1)):
            if _distance(image.getpixel((x, y)), target) <= threshold:
                count += 1
    return count


def _event_role(image, box):
    counts = {
        "goal": _count_near(image, box, layout.ICON_GOAL_RGB),
        "hazard": _count_near(image, box, layout.ICON_HAZARD_RGB),
        "safe": _count_near(image, box, layout.ICON_SAFE_RGB),
    }
    best = max(counts, key=counts.get)
    if counts[best] < 4:
        raise CVParserError("event icon is not legible: " + repr(counts))
    if list(counts.values()).count(counts[best]) > 1:
        raise CVParserError("event icon is ambiguous: " + repr(counts))
    return best


def _movement(image, row_y):
    origin_x = layout.MOVE_X
    origin_y = row_y + layout.MOVE_Y_OFFSET
    cell = layout.MOVE_CELL

    def occupied(col, row):
        cx = origin_x + col * cell + cell // 2
        cy = origin_y + row * cell + cell // 2
        count = 0
        for y in range(cy - 9, cy + 10):
            for x in range(cx - 9, cx + 10):
                if x < 0 or y < 0 or x >= image.width or y >= image.height:
                    continue
                pixel = image.getpixel((x, y))
                if _distance(pixel, layout.MOVEMENT_AGENT_RGB) <= 45:
                    count += 1
                elif _distance(pixel, layout.MOVEMENT_GHOST_RGB) <= 45:
                    count += 1
        return count >= 12

    up = occupied(2, 1)
    down = occupied(2, 3)
    right = occupied(3, 2)
    left = occupied(1, 2)
    up_two = occupied(2, 0)
    if up_two and left and right:
        return "slippery"
    if right:
        return "rotate"
    if down:
        return "swap"
    if up:
        return "identity"
    raise CVParserError("movement diagram is not legible")


def _row_profile(image, box, board_colour, threshold=55):
    x0, y0, x1, y1 = box
    height = y1 - y0
    profiles = []
    for frac in (0.20, 0.30, 0.50, 0.70, 0.80):
        y = y0 + int(round(height * frac))
        xs = [
            x
            for x in range(x0, x1)
            if _distance(image.getpixel((x, y)), board_colour) > threshold
        ]
        profiles.append((y, min(xs), max(xs), len(xs)) if xs else (y, None, None, 0))
    return profiles


def _sign_symbol(image, row_y):
    board_x = layout.SIGN_X
    board_y = row_y + layout.SIGN_Y_OFFSET
    board_colour = image.getpixel((board_x + 4, board_y + 4))
    # The glyph is centred in the board; stay inside the board outline.
    box = (board_x + 10, board_y + 10, board_x + layout.SIGN_BOARD - 10, board_y + layout.SIGN_BOARD - 18)
    x0, y0, x1, y1 = box
    height = y1 - y0
    width = x1 - x0
    widths = []
    for frac in (0.18, 0.30, 0.50, 0.70, 0.82):
        y = y0 + int(round(height * frac))
        xs = [
            x
            for x in range(x0, x1)
            if _distance(image.getpixel((x, y)), board_colour) > 55
        ]
        widths.append(0.0 if not xs else (max(xs) - min(xs) + 1) / float(width))
    top = max(widths[0], widths[1])
    middle = widths[2]
    bottom = max(widths[3], widths[4])
    if top < 0.45 and bottom > 0.55:
        return "A"
    if top > 0.62 and bottom > 0.62 and middle > 0.62:
        return "C"
    if middle > 0.55:
        return "B"
    raise CVParserError("sign glyph is not legible: " + repr(widths))


def parse_visual_image(image):
    if not isinstance(image, Image.Image):
        raise CVParserError("expected a PIL image")
    image = image.convert("RGB")
    rows = []
    movement = {}
    for index, candidate_id in enumerate(CANDIDATE_IDS):
        row_y = layout.CATALOG_ROW_TOP + index * layout.CATALOG_ROW_HEIGHT
        frame_y = row_y + layout.FRAME_Y_OFFSET
        colors = []
        roles = {}
        for col, color in enumerate(layout.ROLE_ORDER):
            cell_x = layout.ROLE_X + col * layout.ROLE_WIDTH
            sample_x = cell_x + layout.FRAME_BEFORE_DX + layout.TILE_INSET + 6
            sample_y = frame_y + 20 + 8
            colors.append((color, _nearest_role(image.getpixel((sample_x, sample_y)))))
            after_x = cell_x + layout.FRAME_AFTER_DX
            icon_box = (
                after_x + layout.ICON_X_OFFSET,
                frame_y + layout.ICON_Y_OFFSET,
                after_x + layout.ICON_X_OFFSET + layout.ICON_SIZE,
                frame_y + layout.ICON_Y_OFFSET + layout.ICON_SIZE,
            )
            roles[color] = _event_role(image, icon_box)
        if len({color for color, _ in colors}) != 3 or set(roles) != set(COLORS):
            raise CVParserError("candidate row does not expose three role colours")
        if list(roles.values()).count("goal") != 1 or list(roles.values()).count("hazard") != 1:
            raise CVParserError("candidate row role counts are invalid")
        goal = next(color for color in COLORS if roles[color] == "goal")
        rows.append(
            RulePrediction(
                rule_id=candidate_id,
                goal_color=goal,
                roles=dict(roles),
                sign_clause=_sign_symbol(image, row_y),
            )
        )
        movement[candidate_id] = _movement(image, row_y)
    table = PredictionTable(tuple(rows))
    _validate_prediction_rows(table, movement)
    return VisualPrediction(table=table, movement_by_candidate=movement)


def parse_visual_path(path):
    with Image.open(Path(path)) as image:
        return parse_visual_image(image)


@dataclass(frozen=True)
class CVFieldScore:
    candidate_fields: int
    exact_rows: int
    exact_tables: int
    movement_fields: int
    sign_fields: int


def compare_prediction(prediction, reference):
    by_pred = prediction.table.by_rule()
    by_ref = reference.table.by_rule()
    fields = 0
    exact_rows = 0
    movement_fields = 0
    sign_fields = 0
    for candidate_id in CANDIDATE_IDS:
        pred = by_pred[candidate_id]
        ref = by_ref[candidate_id]
        row_exact = True
        for key in ("goal_color", "red", "blue", "green"):
            left = pred.goal_color if key == "goal_color" else pred.roles[key]
            right = ref.goal_color if key == "goal_color" else ref.roles[key]
            if left == right:
                fields += 1
            else:
                row_exact = False
        if prediction.movement_by_candidate[candidate_id] == reference.movement_by_candidate[candidate_id]:
            movement_fields += 1
        else:
            row_exact = False
        if pred.sign_clause == ref.sign_clause:
            sign_fields += 1
        else:
            row_exact = False
        if row_exact:
            exact_rows += 1
    return CVFieldScore(fields, exact_rows, int(exact_rows == len(CANDIDATE_IDS)), movement_fields, sign_fields)
