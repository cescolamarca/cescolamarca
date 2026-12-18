from __future__ import annotations

from pathlib import Path
import math
import re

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

N_FRAMES = 96
DURATION_S = 8.0
N_LEVELS = 14

NAME_TEXT = "Francesco Maria La Marca"
ROLE_TEXT = "Computer Engineering & Statistics @ University of Salerno · Research @ INGV"

NAME_FONT = Path(r"C:\Windows\Fonts\GeorgiaPro-Light.ttf")
UI_FONT = Path(r"C:\Windows\Fonts\segoeui.ttf")

OUT_DIR = Path(__file__).resolve().parent / "assets"
LINKS_DIR = OUT_DIR / "links"

_FLOAT_RE = re.compile(r"-?\d+\.\d+")


def compact_path_numbers(d: str, decimals: int = 2) -> str:
    fmt = f"{{:.{decimals}f}}"

    def _repl(m: re.Match[str]) -> str:
        s = fmt.format(float(m.group(0))).rstrip("0").rstrip(".")
        return "0" if s == "-0" else s

    return _FLOAT_RE.sub(_repl, d)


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
    return compact_path_numbers(svg_pen.getCommands(), decimals=2), final_bounds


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


def compute_field(
    X: np.ndarray, Y: np.ndarray, phi: float
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    Z = (
        aniso_gaussian(
            X, Y,
            165.0 + 26.0 * math.cos(phi),
            138.0 + 18.0 * math.sin(phi),
            82.0, 52.0,
            -18.0 + 14.0 * math.sin(phi),
            0.94 + 0.08 * math.cos(phi),
        )
        + aniso_gaussian(
            X, Y,
            682.0 - 24.0 * math.cos(phi + 0.6),
            218.0 + 19.0 * math.sin(phi + 0.6),
            86.0, 50.0,
            20.0 - 15.0 * math.cos(phi),
            0.90 + 0.10 * math.sin(phi),
        )
        + aniso_gaussian(
            X, Y,
            540.0 + 34.0 * math.sin(phi),
            80.0 + 14.0 * math.cos(phi),
            108.0, 40.0,
            -10.0,
            0.44 + 0.12 * math.cos(phi + 1.0),
        )
        + aniso_gaussian(
            X, Y,
            310.0 - 30.0 * math.sin(phi + 0.8),
            284.0 - 14.0 * math.cos(phi + 0.8),
            112.0, 40.0,
            12.0,
            0.42 + 0.12 * math.sin(phi),
        )
        + 0.065 * np.sin(X / 62.0 - phi) * np.cos(Y / 48.0 + phi)
    )
    Z = np.clip(Z, 0.0, None)
    zmax = float(Z.max())
    if zmax > 0.0:
        Z = Z / zmax

    left_mask = X < WIDTH * 0.45
    right_mask = X > WIDTH * 0.55
    li = np.unravel_index(np.argmax(np.where(left_mask, Z, -1.0)), Z.shape)
    ri = np.unravel_index(np.argmax(np.where(right_mask, Z, -1.0)), Z.shape)
    peaks = [(float(X[li]), float(Y[li])), (float(X[ri]), float(Y[ri]))]
    return Z, peaks


def _rdp_open(pts: np.ndarray, eps: float) -> np.ndarray:
    n = len(pts)
    if n <= 2:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        p0 = pts[a]
        p1 = pts[b]
        seg = pts[a + 1 : b]
        v = p1 - p0
        vlen = math.hypot(float(v[0]), float(v[1]))
        if vlen < 1e-9:
            dists = np.hypot(seg[:, 0] - p0[0], seg[:, 1] - p0[1])
        else:
            dists = np.abs(v[0] * (p0[1] - seg[:, 1]) - (p0[0] - seg[:, 0]) * v[1]) / vlen
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > eps:
            split = a + 1 + rel_idx
            keep[split] = True
            stack.append((a, split))
            stack.append((split, b))
    return pts[keep]


def simplify_polyline(pts: np.ndarray, eps: float = 1.35) -> tuple[np.ndarray, bool]:
    if len(pts) < 4:
        return pts, False
    closed = math.hypot(float(pts[0, 0] - pts[-1, 0]), float(pts[0, 1] - pts[-1, 1])) < 2.0
    if closed:
        body = pts[:-1]
        d2 = (body[:, 0] - body[0, 0]) ** 2 + (body[:, 1] - body[0, 1]) ** 2
        far = int(np.argmax(d2))
        if far == 0 or far == len(body) - 1:
            out = _rdp_open(body, eps)
        else:
            h1 = _rdp_open(body[: far + 1], eps)
            h2 = _rdp_open(np.vstack([body[far:], body[0:1]]), eps)
            out = np.vstack([h1[:-1], h2[:-1]])
        return out, True
    return _rdp_open(pts, eps), False


def _num(v: float) -> str:
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def polyline_to_smooth_svg(pts: np.ndarray, closed: bool) -> str:
    n = len(pts)
    if n < 3:
        return ""
    if closed:
        mids = 0.5 * (pts + np.roll(pts, -1, axis=0))
        parts = [f"M{_num(mids[-1, 0])} {_num(mids[-1, 1])}"]
        for i in range(n):
            parts.append(f"Q{_num(pts[i, 0])} {_num(pts[i, 1])} {_num(mids[i, 0])} {_num(mids[i, 1])}")
        parts.append("Z")
        return "".join(parts)

    parts = [f"M{_num(pts[0, 0])} {_num(pts[0, 1])}"]
    for i in range(1, n - 1):
        mx = 0.5 * (pts[i, 0] + pts[i + 1, 0])
        my = 0.5 * (pts[i, 1] + pts[i + 1, 1])
        parts.append(f"Q{_num(pts[i, 0])} {_num(pts[i, 1])} {_num(mx)} {_num(my)}")
    parts.append(f"L{_num(pts[-1, 0])} {_num(pts[-1, 1])}")
    return "".join(parts)


def extract_frame_layers(
    ax: plt.Axes,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    peaks: list[tuple[float, float]],
    levels: np.ndarray,
    eps: float = 1.35,
) -> tuple[str, str, str]:
    ax.cla()
    cs = ax.contour(X, Y, Z, levels=levels)

    d_norm: list[str] = []
    d_idx: list[str] = []
    d_peak: list[str] = []

    for idx, seg_list in enumerate(cs.allsegs):
        bucket = d_peak if idx >= N_LEVELS - 2 else (d_idx if idx % 4 == 0 else d_norm)
        for seg in seg_list:
            if len(seg) < 5:
                continue
            pts, closed = simplify_polyline(seg, eps=eps)
            if len(pts) < 4:
                continue
            span = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
            if span < 16.0:
                continue
            d = polyline_to_smooth_svg(pts, closed)
            if d:
                bucket.append(d)

    for px, py in peaks:
        d_peak.append(f"M{px - 4.5:.1f} {py:.1f}h9M{px:.1f} {py - 4.5:.1f}v9")

    return "".join(d_norm), "".join(d_idx), "".join(d_peak)


def build_banner_svg(
    theme: str,
    frames: list[tuple[str, str, str]],
    name_d: str,
    role_d: str,
) -> str:
    if theme == "dark":
        text_primary = "#f0f6fc"
        text_secondary = "#8b949e"
        line_main = "#c9d1d9"
        line_accent = "#d97706"
        center_veil = "0.18"
        op_n, op_i, op_p = "0.18", "0.31", "0.54"
    else:
        text_primary = "#1f2328"
        text_secondary = "#59636e"
        line_main = "#24292f"
        line_accent = "#b45309"
        center_veil = "0.16"
        op_n, op_i, op_p = "0.15", "0.27", "0.50"

    n_frames = len(frames)
    dt = DURATION_S / n_frames
    step_pct = 100.0 / n_frames

    frame_groups: list[str] = []
    for k, (dn, di, dp) in enumerate(frames):
        cls = "f f0" if k == 0 else "f"
        delay_attr = "" if k == 0 else f' style="animation-delay:-{(n_frames - k) * dt:.4f}s"'
        inner = []
        if dn:
            inner.append(f'<path class="ln" d="{dn}"/>')
        if di:
            inner.append(f'<path class="li" d="{di}"/>')
        if dp:
            inner.append(f'<path class="lp" d="{dp}"/>')
        frame_groups.append(f'<g class="{cls}"{delay_attr}>{"".join(inner)}</g>')

    aria = f"{NAME_TEXT}. {ROLE_TEXT}".replace("&", "&amp;")

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{aria}">
<style>
  .f{{opacity:0;animation:v {DURATION_S:g}s step-end infinite}}
  .ln{{stroke:{line_main};stroke-width:0.7;stroke-opacity:{op_n}}}
  .li{{stroke:{line_main};stroke-width:1.1;stroke-opacity:{op_i}}}
  .lp{{stroke:{line_accent};stroke-width:1.0;stroke-opacity:{op_p}}}
  .t0{{animation:rise 0.9s cubic-bezier(.22,.61,.36,1) both}}
  .t1{{animation:rise 1.0s cubic-bezier(.22,.61,.36,1) .08s both}}
  @keyframes v{{0%{{opacity:1}}{step_pct:.5f}%{{opacity:0}}}}
  @keyframes rise{{from{{opacity:.88;transform:translateY(3px)}}to{{opacity:1;transform:translateY(0)}}}}
  @media (prefers-reduced-motion:reduce){{.f{{animation:none;opacity:0}}.f0{{opacity:1}}.t0,.t1{{animation:none}}}}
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
    {"".join(frame_groups)}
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
    _, bounds = text_to_svg_path(UI_FONT, label, font_size, 0.0, baseline, letter_spacing=0.15)
    x_min, _, x_max, _ = bounds
    text_w = x_max - x_min
    width = math.ceil(text_w + 2 * pad_x)
    path_d, _ = text_to_svg_path(UI_FONT, label, font_size, width / 2.0, baseline, letter_spacing=0.15)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{label}">'
        f'<path fill="{fill}" d="{path_d}"/></svg>'
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LINKS_DIR.mkdir(parents=True, exist_ok=True)

    xs = np.linspace(0, WIDTH, 200)
    ys = np.linspace(0, HEIGHT, 100)
    X, Y = np.meshgrid(xs, ys)
    levels = np.linspace(0.10, 0.92, N_LEVELS)

    fig, ax = plt.subplots()
    frames: list[tuple[str, str, str]] = []
    for k in range(N_FRAMES):
        phi = 2.0 * math.pi * k / N_FRAMES
        Z, peaks = compute_field(X, Y, phi)
        frames.append(extract_frame_layers(ax, X, Y, Z, peaks, levels, eps=1.9))
    plt.close(fig)

    name_d, _ = text_to_svg_path(
        NAME_FONT, NAME_TEXT, font_size=43.0, center_x=CENTER_X, baseline_y=173.0, letter_spacing=0.0
    )
    role_d, _ = text_to_svg_path(
        UI_FONT, ROLE_TEXT, font_size=13.5, center_x=CENTER_X, baseline_y=207.0, letter_spacing=0.25
    )

    for theme in ("light", "dark"):
        svg = build_banner_svg(theme, frames, name_d, role_d)
        out_path = OUT_DIR / f"banner-{theme}.svg"
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")

    link_specs = {
        "contact": "Get in touch",
    }
    for slug, label in link_specs.items():
        (LINKS_DIR / f"{slug}-light.svg").write_text(build_link_svg(label, "#59636e"), encoding="utf-8")
        (LINKS_DIR / f"{slug}-dark.svg").write_text(build_link_svg(label, "#9198a1"), encoding="utf-8")
        print(f"Wrote link SVGs for {slug}")


if __name__ == "__main__":
    main()
