"""Hình minh họa góc giữa hai vector cho phần giải thích cosine."""

from __future__ import annotations

import math

import numpy as np


_WIDTH = 360
_HEIGHT = 230
_ORIGIN = (170.0, 180.0)
_ARM = 150.0
_ARC_RADIUS = 45.0
_LABEL_RADIUS = 66.0
_AXIS_END = 335.0

_COLOR_A = "#2157a5"
_COLOR_B = "#0e746b"
_COLOR_AXIS = "#c8d3de"
_COLOR_TEXT = "#132f4c"


def _fmt(value: float) -> str:
    """Format one SVG coordinate; normalise -0.0 so output stays deterministic."""
    if value == 0.0:
        value = 0.0
    return f"{value:.2f}"


def angle_degrees(vector_a, vector_b) -> float:
    """Góc (độ) giữa hai vector thô, tính từ cosine; 0.0 nếu một vector bằng 0."""
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    cosine = float(np.dot(a, b)) / (norm_a * norm_b)
    cosine = max(-1.0, min(1.0, cosine))
    return float(np.degrees(np.arccos(cosine)))


def angle_svg(degrees: float, score: float) -> str:
    """Vẽ hai mũi tên từ gốc chung và cung góc giữa chúng."""
    try:
        deg = float(degrees)
    except (TypeError, ValueError):
        deg = 0.0
    if not math.isfinite(deg):
        deg = 0.0
    deg = max(0.0, min(180.0, deg))

    try:
        sim = float(score)
    except (TypeError, ValueError):
        sim = 0.0
    if not math.isfinite(sim):
        sim = 0.0
    if sim == 0.0:
        sim = 0.0  # normalise -0.0 so the label never reads "-0.0000"

    ox, oy = _ORIGIN

    ax, ay = ox + _ARM, oy
    rad = math.radians(deg)
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    bx = ox + _ARM * cos_r
    by = oy - _ARM * sin_r

    # Cung góc nằm sát gốc tọa độ: hai đầu mút cách gốc đúng _ARC_RADIUS
    # trên mỗi nhánh, nên cung bán kính 45 nối được hai điểm (khoảng cách
    # giữa hai đầu mút luôn <= 2 * _ARC_RADIUS).
    arc_ax, arc_ay = ox + _ARC_RADIUS, oy
    arc_bx = ox + _ARC_RADIUS * cos_r
    arc_by = oy - _ARC_RADIUS * sin_r

    half = math.radians(deg / 2.0)
    lx = ox + _LABEL_RADIUS * math.cos(half)
    ly = oy - _LABEL_RADIUS * math.sin(half)

    finite = (ax, ay, bx, by, arc_ax, arc_ay, arc_bx, arc_by, lx, ly)
    if not all(math.isfinite(v) for v in finite):
        # Không bao giờ để "nan" lọt vào SVG: quay về bố cục 0°.
        deg = 0.0
        bx, by = ax, ay
        arc_bx, arc_by = arc_ax, arc_ay
        lx = ox + _LABEL_RADIUS
        ly = oy

    # Góc quá hẹp hoặc quá rộng: nhãn nằm sát trục ngang, nâng lên 12px
    # để không đè lên đường trục.
    if deg < 5.0 or deg > 175.0:
        ly -= 12.0

    label = f"{deg:.0f}°"

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{_HEIGHT}" '
            f'viewBox="0 0 {_WIDTH} {_HEIGHT}" role="img" aria-label="Góc giữa hai câu">'
        ),
        "  <defs>",
        (
            '    <marker id="arrow-a" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto">'
        ),
        f'      <path d="M 0 0 L 10 5 L 0 10 z" fill="{_COLOR_A}" />',
        "    </marker>",
        (
            '    <marker id="arrow-b" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto">'
        ),
        f'      <path d="M 0 0 L 10 5 L 0 10 z" fill="{_COLOR_B}" />',
        "    </marker>",
        "  </defs>",
        (
            f'  <line x1="{_fmt(ox)}" y1="{_fmt(oy)}" x2="{_fmt(_AXIS_END)}" '
            f'y2="{_fmt(oy)}" stroke="{_COLOR_AXIS}" stroke-width="2" '
            'stroke-linecap="round" />'
        ),
        (
            f'  <path d="M {_fmt(arc_ax)} {_fmt(arc_ay)} A {_fmt(_ARC_RADIUS)} '
            f'{_fmt(_ARC_RADIUS)} 0 0 0 {_fmt(arc_bx)} {_fmt(arc_by)}" fill="none" '
            f'stroke="{_COLOR_B}" stroke-width="2" />'
        ),
        (
            f'  <line x1="{_fmt(ox)}" y1="{_fmt(oy)}" x2="{_fmt(bx)}" y2="{_fmt(by)}" '
            f'stroke="{_COLOR_B}" stroke-width="3" stroke-linecap="round" '
            'marker-end="url(#arrow-b)" />'
        ),
        (
            f'  <line x1="{_fmt(ox)}" y1="{_fmt(oy)}" x2="{_fmt(ax)}" y2="{_fmt(ay)}" '
            f'stroke="{_COLOR_A}" stroke-width="3" stroke-linecap="round" '
            'marker-end="url(#arrow-a)" />'
        ),
        (
            f'  <text x="{_fmt(lx)}" y="{_fmt(ly)}" text-anchor="middle" '
            'font-family="Georgia, serif" font-size="15" '
            f'fill="{_COLOR_TEXT}">{label}</text>'
        ),
        (
            '  <text x="346" y="218" text-anchor="end" '
            'font-family="Georgia, serif" font-size="14" '
            f'fill="{_COLOR_TEXT}">cos = {sim:.4f}</text>'
        ),
        "</svg>",
    ]
    return "\n".join(parts) + "\n"
