from __future__ import annotations

from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont


WIDTH = 846
HEIGHT = 360
CENTER_X = WIDTH / 2.0

NAME_TEXT = "Francesco Maria La Marca"
ROLE_TEXT = "Computer Engineering & Statistics @ University of Salerno · Research @ INGV"

NAME_FONT = Path(r"C:\Windows\Fonts\GeorgiaPro-Light.ttf")
UI_FONT = Path(r"C:\Windows\Fonts\segoeui.ttf")

OUT_DIR = Path(__file__).resolve().parent / "assets"
LINKS_DIR = OUT_DIR / "links"


def get_kern_map(tt: TTFont) -> dict[tuple[str, str], int]:
    pairs: dict[tuple[str, str], int] = {}
    if "kern" not in tt:
        return pairs
    for subtable in tt["kern"].kernTables:
        if hasattr(subtable, "kernTable"):
            for pair, val in subtable.kernTable.items():
                pairs[pair] = pairs.get(pair, 0) + val
    return pairs


def text_to_svg_path(
    font_path: Path,
    text: str,
    font_size: float,
    center_x: float,
    baseline_y: float,
    letter_spacing: float = 0.0,
) -> tuple[str, tuple[float, float, float, float]]:
    tt = TTFont(str(font_path))
    cmap = tt.getBestCmap()
    glyph_set = tt.getGlyphSet()
    hmtx = tt["hmtx"].metrics
    kern = get_kern_map(tt)
    upm = tt["head"].unitsPerEm
    scale = font_size / upm

    glyph_names: list[str] = []
    for ch in text:
        code = ord(ch)
        if code not in cmap:
            raise ValueError(f"Missing glyph {ch!r} (U+{code:04X}) in {font_path}")
        glyph_names.append(cmap[code])

    # First pass: compute inked bounding box at origin
    bounds_pen = BoundsPen(glyph_set)
    cursor = 0.0
    prev_g: str | None = None
    for gname in glyph_names:
        if prev_g is not None:
            cursor += kern.get((prev_g, gname), 0) * scale + letter_spacing
        t_pen = TransformPen(bounds_pen, (scale, 0, 0, -scale, cursor, 0))
        glyph_set[gname].draw(t_pen)
        adv, _ = hmtx[gname]
        cursor += adv * scale
        prev_g = gname

    if bounds_pen.bounds is None:
        return "", (center_x, baseline_y, center_x, baseline_y)

    x_min, y_min, x_max, y_max = bounds_pen.bounds
    dx = center_x - (x_min + x_max) / 2.0
    dy = baseline_y

    # Second pass: emit SVG path centered horizontally on center_x
    svg_pen = SVGPathPen(glyph_set)
    cursor = dx
    prev_g = None
    for gname in glyph_names:
        if prev_g is not None:
            cursor += kern.get((prev_g, gname), 0) * scale + letter_spacing
        t_pen = TransformPen(svg_pen, (scale, 0, 0, -scale, cursor, dy))
        glyph_set[gname].draw(t_pen)
        adv, _ = hmtx[gname]
        cursor += adv * scale
        prev_g = gname

    final_bounds = (x_min + dx, y_min + dy, x_max + dx, y_max + dy)
    return svg_pen.getCommands(), final_bounds


def aniso_gaussian(
    X: np.ndarray,
    Y: np.ndarray,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    angle_deg: float,
    amp: float,
) -> np.ndarray:
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    dx = X - cx
    dy = Y - cy
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    return amp * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))


def compute_field() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float]]]:
    xs = np.linspace(0, WIDTH, 280)
    ys = np.linspace(0, HEIGHT, 140)
    X, Y = np.meshgrid(xs, ys)

    # Twin anisotropic peaks flanking a calm central saddle, plus subtle secondary ridges
    Z = (
        aniso_gaussian(X, Y, 152, 126, 84, 52, -20, 1.00)
        + aniso_gaussian(X, Y, 698, 228, 86, 50, 22, 0.94)
        + aniso_gaussian(X, Y, 545, 76, 110, 38, -10, 0.42)
        + aniso_gaussian(X, Y, 305, 290, 115, 38, 12, 0.38)
        + 0.040 * np.sin(X / 66.0 + 0.4) * np.cos(Y / 50.0 - 0.3)
    )
    Z = np.clip(Z, 0.0, None)
    Z = Z / Z.max()

    # Locate the two main local peaks for subtle survey crosshairs
    left_mask = X < WIDTH * 0.45
    right_mask = X > WIDTH * 0.55
    li = np.unravel_index(np.argmax(np.where(left_mask, Z, -1.0)), Z.shape)
    ri = np.unravel_index(np.argmax(np.where(right_mask, Z, -1.0)), Z.shape)
    peaks = [(float(X[li]), float(Y[li])), (float(X[ri]), float(Y[ri]))]

    return X, Y, Z, peaks


def simplify_polyline(pts: np.ndarray, min_dist: float = 3.0) -> tuple[np.ndarray, bool]:
    if len(pts) < 4:
        return pts, False
    closed = np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 2.0
    kept = [pts[0]]
    for pt in pts[1:-1]:
        if np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1]) >= min_dist:
            kept.append(pt)
    if closed:
        if np.hypot(kept[0][0] - kept[-1][0], kept[0][1] - kept[-1][1]) < 1.5 and len(kept) > 3:
            kept.pop()
    else:
        kept.append(pts[-1])
    return np.array(kept), closed


def polyline_to_smooth_svg(pts: np.ndarray, closed: bool) -> str:
    n = len(pts)
    if n < 3:
        return ""
    if closed:
        mids = 0.5 * (pts + np.roll(pts, -1, axis=0))
        parts = [f"M{mids[-1, 0]:.1f} {mids[-1, 1]:.1f}"]
        for i in range(n):
            parts.append(f"Q{pts[i, 0]:.1f} {pts[i, 1]:.1f} {mids[i, 0]:.1f} {mids[i, 1]:.1f}")
        parts.append("Z")
        return "".join(parts)

    parts = [f"M{pts[0, 0]:.1f} {pts[0, 1]:.1f}"]
    for i in range(1, n - 1):
        mx = 0.5 * (pts[i, 0] + pts[i + 1, 0])
        my = 0.5 * (pts[i, 1] + pts[i + 1, 1])
        parts.append(f"Q{pts[i, 0]:.1f} {pts[i, 1]:.1f} {mx:.1f} {my:.1f}")
    parts.append(f"L{pts[-1, 0]:.1f} {pts[-1, 1]:.1f}")
    return "".join(parts)


def extract_contour_paths(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> list[tuple[int, str]]:
    levels = np.linspace(0.08, 0.93, 18)
    fig, ax = plt.subplots()
    cs = ax.contour(X, Y, Z, levels=levels)
    plt.close(fig)

    paths: list[tuple[int, str]] = []
    for idx, seg_list in enumerate(cs.allsegs):
        d_parts: list[str] = []
        for seg in seg_list:
            if len(seg) < 5:
                continue
            pts, closed = simplify_polyline(seg, min_dist=3.2)
            if len(pts) < 4:
                continue
            span = np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])
            if span < 14.0:
                continue
            d = polyline_to_smooth_svg(pts, closed)
            if d:
                d_parts.append(d)
        if d_parts:
            paths.append((idx, "".join(d_parts)))
    return paths


def build_banner_svg(
    theme: str,
    contour_paths: list[tuple[int, str]],
    peaks: list[tuple[float, float]],
    name_d: str,
    role_d: str,
) -> str:
    if theme == "dark":
        text_primary = "#f0f6fc"
        text_secondary = "#8b949e"
        line_main = "#c9d1d9"
        line_accent = "#d97706"
        center_veil = "0.18"
    else:
        text_primary = "#1f2328"
        text_secondary = "#59636e"
        line_main = "#24292f"
        line_accent = "#b45309"
        center_veil = "0.16"

    # Group contours by drift layer (3 ambient layers) and visual hierarchy
    groups: dict[int, list[str]] = {0: [], 1: [], 2: []}
    for idx, d in contour_paths:
        is_peak = idx >= 15
        is_index = (idx % 4 == 0)
        if is_peak:
            stroke = line_accent
            sw = "1.00"
            op = "0.48" if theme == "dark" else "0.44"
        elif is_index:
            stroke = line_main
            sw = "1.05"
            op = "0.30" if theme == "dark" else "0.26"
        else:
            stroke = line_main
            sw = "0.65"
            op = "0.17" if theme == "dark" else "0.14"

        groups[idx % 3].append(
            f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" stroke-opacity="{op}"/>'
        )

    crosshairs = []
    for px, py in peaks:
        crosshairs.append(
            f'<path d="M{px - 4.5:.1f} {py:.1f}h9M{px:.1f} {py - 4.5:.1f}v9" '
            f'stroke="{line_accent}" stroke-width="0.95" stroke-opacity="0.72"/>'
        )

    aria = f"{NAME_TEXT}. {ROLE_TEXT}".replace("&", "&amp;")

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{aria}">
<style>
  .c0{{animation:drift0 16s ease-in-out infinite alternate}}
  .c1{{animation:drift1 19s ease-in-out infinite alternate}}
  .c2{{animation:drift2 22s ease-in-out infinite alternate}}
  .t0{{animation:rise 0.9s cubic-bezier(.22,.61,.36,1) both}}
  .t1{{animation:rise 1.0s cubic-bezier(.22,.61,.36,1) .08s both}}
  @keyframes drift0{{from{{transform:translate(0,0);opacity:.90}}to{{transform:translate(1.8px,-1.2px);opacity:1}}}}
  @keyframes drift1{{from{{transform:translate(0,0);opacity:.95}}to{{transform:translate(-1.5px,1.4px);opacity:.84}}}}
  @keyframes drift2{{from{{transform:translate(0,0);opacity:.86}}to{{transform:translate(1.2px,1.6px);opacity:1}}}}
  @keyframes rise{{from{{opacity:.88;transform:translateY(3px)}}to{{opacity:1;transform:translateY(0)}}}}
  @media (prefers-reduced-motion:reduce){{.c0,.c1,.c2,.t0,.t1{{animation:none}}}}
</style>
<defs>
  <radialGradient id="edgeFade" cx="50%" cy="50%" r="54%" fx="50%" fy="50%">
    <stop offset="0%" stop-color="#fff" stop-opacity="{center_veil}"/>
    <stop offset="28%" stop-color="#fff" stop-opacity="0.44"/>
    <stop offset="68%" stop-color="#fff" stop-opacity="0.96"/>
    <stop offset="88%" stop-color="#fff" stop-opacity="0.48"/>
    <stop offset="100%" stop-color="#fff" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="vFade" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#fff" stop-opacity="0"/>
    <stop offset="14%" stop-color="#fff" stop-opacity="1"/>
    <stop offset="86%" stop-color="#fff" stop-opacity="1"/>
    <stop offset="100%" stop-color="#fff" stop-opacity="0"/>
  </linearGradient>
  <mask id="fieldMask">
    <rect width="{WIDTH}" height="{HEIGHT}" fill="url(#edgeFade)"/>
  </mask>
  <mask id="vertMask">
    <rect width="{WIDTH}" height="{HEIGHT}" fill="url(#vFade)"/>
  </mask>
</defs>
<g mask="url(#vertMask)">
  <g mask="url(#fieldMask)" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <g class="c0">{"".join(groups[0])}</g>
    <g class="c1">{"".join(groups[1])}</g>
    <g class="c2">{"".join(groups[2])}</g>
    <g>{"".join(crosshairs)}</g>
  </g>
</g>
<g class="t0" fill="{text_primary}">
  <path d="{name_d}"/>
</g>
<g class="t1" fill="{text_secondary}">
  <path d="{role_d}"/>
</g>
</svg>
'''


def build_link_svg(label: str, fill: str) -> str:
    height = 26
    pad_x = 13.0
    font_size = 13.0
    baseline = 17.5
    path_d, bounds = text_to_svg_path(UI_FONT, label, font_size, 0.0, baseline, letter_spacing=0.15)
    x_min, _, x_max, _ = bounds
    text_w = x_max - x_min
    width = math.ceil(text_w + 2 * pad_x)
    # Re-render centered inside [0, width]
    path_d, _ = text_to_svg_path(UI_FONT, label, font_size, width / 2.0, baseline, letter_spacing=0.15)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{label}">'
        f'<path fill="{fill}" d="{path_d}"/></svg>'
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LINKS_DIR.mkdir(parents=True, exist_ok=True)

    X, Y, Z, peaks = compute_field()
    contour_paths = extract_contour_paths(X, Y, Z)

    name_d, _ = text_to_svg_path(
        NAME_FONT, NAME_TEXT, font_size=43.0, center_x=CENTER_X, baseline_y=173.0, letter_spacing=0.0
    )
    role_d, _ = text_to_svg_path(
        UI_FONT, ROLE_TEXT, font_size=13.5, center_x=CENTER_X, baseline_y=207.0, letter_spacing=0.25
    )

    for theme in ("light", "dark"):
        svg = build_banner_svg(theme, contour_paths, peaks, name_d, role_d)
        out_path = OUT_DIR / f"banner-{theme}.svg"
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")

    link_specs = {
        "linkedin": "LinkedIn",
        "publications": "Publications",
        "email": "Email",
        "website": "Website",
    }
    for slug, label in link_specs.items():
        (LINKS_DIR / f"{slug}-light.svg").write_text(build_link_svg(label, "#59636e"), encoding="utf-8")
        (LINKS_DIR / f"{slug}-dark.svg").write_text(build_link_svg(label, "#9198a1"), encoding="utf-8")
        print(f"Wrote link SVGs for {slug}")


if __name__ == "__main__":
    main()
