"""Whiteboard (hand-drawn explainer) look: paper, sketchy line-art furniture, pop-in icons.

Used when a scene has ``"environment": "whiteboard"``:

    "furniture": [{"type": "desk", "x": 0.62, "w": 0.30}, {"type": "chair", "x": 0.40}]
    "props": [{"type": "icon", "icon": "lightbulb", "x": 0.55, "y": 0.52, "size": 0.06},
              {"type": "thought", "from": "hero", "icon": "question"}]

Furniture is drawn into the scene world (static, behind the cast). Icons and
thought bubbles are drawn in screen space by ``character_rig.render_cast`` and
pop in at the start of every shot.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

INK = (24, 22, 20)
PAPER = (250, 249, 245)
FLOOR_Y = 0.845
SS = 2  # supersampling for icons

YELLOW = (255, 214, 64)
RED = (222, 52, 44)
GREEN = (52, 168, 83)
BLUE = (66, 133, 244)
WOOD = (238, 232, 220)


# ------------------------------------------------------------------- strokes


def _wobble(points: list[tuple[float, float]], amp: float, rng: random.Random, step: float) -> list[tuple[float, float]]:
    """Resample a polyline every ``step`` px and nudge it sideways a little (hand-drawn feel)."""
    out: list[tuple[float, float]] = []
    phase, freq = rng.uniform(0, math.tau), rng.uniform(0.6, 1.4)
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(length / step))
        nx, ny = (-(y1 - y0) / length, (x1 - x0) / length) if length else (0.0, 0.0)
        for k in range(n):
            f = k / n
            d = travelled + f * length
            off = amp * (0.7 * math.sin(d / step * 0.9 * freq + phase) + 0.3 * math.sin(d / step * 2.3 + phase * 1.7))
            out.append((x0 + (x1 - x0) * f + nx * off, y0 + (y1 - y0) * f + ny * off))
        travelled += length
    out.append(points[-1])
    return out


def sketch(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], width: float, rng: random.Random,
           fill: tuple[int, ...] = INK, closed: bool = False) -> None:
    pts = list(points) + ([points[0]] if closed else [])
    line = _wobble(pts, amp=width * 0.35, rng=rng, step=max(6.0, width * 4))
    w = max(1, int(round(width)))
    draw.line(line, fill=fill, width=w, joint="curve")
    r = w / 2.0
    for x, y in (line[0], line[-1]):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def sketch_rect(draw, box, width, rng, fill=None):
    x0, y0, x1, y1 = box
    if fill is not None:
        draw.rectangle(box, fill=fill)
    sketch(draw, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], width, rng, closed=True)


def sketch_poly(draw, points, width, rng, fill=None):
    if fill is not None:
        draw.polygon(points, fill=fill)
    sketch(draw, points, width, rng, closed=True)


def sketch_ellipse(draw, box, width, rng, fill=None, start=0.0, end=360.0):
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    if fill is not None and end - start >= 360:
        draw.ellipse(box, fill=fill)
    n = max(16, int((rx + ry) * 0.25))
    pts = [(cx + rx * math.cos(math.radians(start + (end - start) * k / n)),
            cy + ry * math.sin(math.radians(start + (end - start) * k / n))) for k in range(n + 1)]
    sketch(draw, pts, width, rng)


# --------------------------------------------------------------------- world


def paper(size: tuple[int, int], seed: int = 0) -> Image.Image:
    """Off-white paper with soft blotches and fine grain."""
    w, h = size
    rng = np.random.default_rng(seed)
    small = rng.normal(0.0, 1.0, (max(2, h // 64), max(2, w // 64))).astype(np.float32)
    blot = np.asarray(Image.fromarray(((small * 20 + 128).clip(0, 255)).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
                      dtype=np.float32) - 128.0
    grain = rng.normal(0.0, 1.6, (h, w)).astype(np.float32)
    base = np.array(PAPER, dtype=np.float32)[None, None, :]
    img = base + (blot * 0.10 + grain)[:, :, None]
    return Image.fromarray(img.clip(0, 255).astype(np.uint8), "RGB")


def draw_world(size: tuple[int, int], scene: dict[str, Any]) -> Image.Image:
    seed = int(scene.get("seed", 0))
    image = paper(size, seed)
    w, h = size
    draw = ImageDraw.Draw(image)
    rng = random.Random(seed)
    ink = max(3.0, h * 0.0032)
    floor = float(scene.get("floor_y", FLOOR_Y)) * h
    # faint floor stroke
    if scene.get("floor_line", True):
        sketch(draw, [(w * 0.04, floor + h * 0.004), (w * 0.96, floor - h * 0.002)], ink * 0.55, rng, fill=(205, 200, 192))
    for item in scene.get("furniture", []) or []:
        kind = str(item.get("type", ""))
        fn = FURNITURE.get(kind)
        if fn is None:
            continue
        x = float(item.get("x", 0.5)) * w
        y = float(item.get("y", FLOOR_Y)) * h
        fn(draw, x, y, h, float(item.get("w", 0.0)), ink, random.Random(seed + hash(kind) % 997), item)
    return image


def _desk(draw, x, y, H, w, ink, rng, item):
    w = (w or 0.30) * H
    top = y - H * float(item.get("top", 0.10))
    depth = H * 0.035
    sketch_poly(draw, [(x - w / 2, top), (x + w / 2, top), (x + w / 2 + depth, top - depth * 0.7), (x - w / 2 + depth, top - depth * 0.7)],
                ink, rng, fill=WOOD)
    sketch_rect(draw, (x - w / 2, top, x + w / 2, top + H * 0.014), ink, rng, fill=WOOD)
    for lx in (x - w / 2 + H * 0.012, x + w / 2 - H * 0.012):
        sketch(draw, [(lx, top + H * 0.014), (lx, y)], ink, rng)
    sketch(draw, [(x + w / 2 + depth - H * 0.01, top - depth * 0.5), (x + w / 2 + depth - H * 0.01, y - depth * 0.7)], ink * 0.8, rng)
    for clutter in item.get("on", []) or []:
        if clutter == "laptop":
            lx = x - w * 0.15
            sketch_poly(draw, [(lx - H * 0.04, top - H * 0.004), (lx + H * 0.04, top - H * 0.004), (lx + H * 0.03, top - H * 0.06), (lx - H * 0.05, top - H * 0.06)],
                        ink, rng, fill=(230, 236, 244))
        elif clutter == "papers":
            for k in range(3):
                px = x + w * (0.05 + 0.12 * k)
                sketch_ellipse(draw, (px - H * 0.012, top - H * 0.018, px + H * 0.012, top + H * 0.002), ink * 0.7, rng, fill=(255, 255, 255))
        elif clutter == "books":
            bx = x + w * 0.3
            for k, colour in enumerate(((222, 52, 44), (66, 133, 244), (52, 168, 83))):
                sketch_rect(draw, (bx - H * 0.03, top - H * 0.012 * (k + 1), bx + H * 0.03, top - H * 0.012 * k), ink * 0.7, rng, fill=colour)


def _chair(draw, x, y, H, w, ink, rng, item):
    seat_y = y - H * float(item.get("seat", 0.042))
    half = H * 0.035
    back = -1 if item.get("back", "left") == "left" else 1
    bx = x + back * half
    sketch_poly(draw, [(x - half, seat_y), (x + half, seat_y), (x + half + H * 0.01, seat_y - H * 0.008), (x - half + H * 0.01, seat_y - H * 0.008)],
                ink, rng, fill=WOOD)
    for lx in (x - half + H * 0.004, x + half - H * 0.004):
        sketch(draw, [(lx, seat_y), (lx, y)], ink, rng)
    sketch(draw, [(bx, seat_y), (bx, seat_y - H * 0.115)], ink, rng)
    sketch(draw, [(bx + back * H * 0.012, seat_y - H * 0.004), (bx + back * H * 0.012, seat_y - H * 0.112)], ink, rng)
    for k in range(3):
        yy = seat_y - H * (0.03 + 0.03 * k)
        sketch(draw, [(bx, yy), (bx + back * H * 0.012, yy - H * 0.002)], ink * 0.8, rng)


def _board(draw, x, y, H, w, ink, rng, item):
    w = (w or 0.20) * H
    top, bottom = y - H * 0.33, y - H * 0.14
    for lx, fx in ((x - w * 0.35, x - w * 0.45), (x + w * 0.35, x + w * 0.45)):
        sketch(draw, [(lx, bottom - H * 0.02), (fx, y)], ink, rng)
    sketch_rect(draw, (x - w / 2, top, x + w / 2, bottom), ink, rng, fill=(255, 255, 255))
    content = item.get("content", "chart")
    if content == "chart":
        base = bottom - H * 0.025
        for k, frac in enumerate((0.3, 0.5, 0.42, 0.75)):
            bx = x - w * 0.36 + k * w * 0.2
            sketch_rect(draw, (bx, base - (base - top) * frac * 0.8, bx + w * 0.11, base), ink * 0.8, rng,
                        fill=(BLUE, GREEN, YELLOW, RED)[k])
        sketch(draw, [(x - w * 0.38, base - (base - top) * 0.25), (x - w * 0.05, base - (base - top) * 0.45),
                      (x + w * 0.1, base - (base - top) * 0.38), (x + w * 0.38, base - (base - top) * 0.85)], ink, rng, fill=RED)
    else:
        for k in range(4):
            yy = top + (bottom - top) * (0.22 + 0.18 * k)
            sketch(draw, [(x - w * 0.38, yy), (x + w * (0.1 + 0.25 * ((k * 7) % 3) / 2), yy)], ink * 0.7, rng)


def _stairs(draw, x, y, H, w, ink, rng, item):
    steps = int(item.get("steps", 4))
    sw, sh = H * 0.035, H * 0.032
    x0 = x - steps * sw / 2
    pts = [(x0, y)]
    for k in range(steps):
        pts += [(x0 + k * sw, y - (k + 1) * sh), (x0 + (k + 1) * sw, y - (k + 1) * sh)]
    pts += [(x0 + steps * sw, y)]
    sketch_poly(draw, pts, ink, rng, fill=(255, 255, 255))


def _door(draw, x, y, H, w, ink, rng, item):
    dw, dh = H * 0.085, H * 0.30
    sketch_rect(draw, (x - dw / 2, y - dh, x + dw / 2, y), ink, rng, fill=WOOD)
    sketch_ellipse(draw, (x + dw * 0.28, y - dh * 0.5, x + dw * 0.38, y - dh * 0.46), ink * 0.7, rng, fill=INK)


def _window(draw, x, y, H, w, ink, rng, item):
    ww, wh = H * 0.13, H * 0.11
    cy = y - H * float(item.get("height", 0.27))
    sketch_rect(draw, (x - ww / 2, cy - wh / 2, x + ww / 2, cy + wh / 2), ink, rng, fill=(222, 238, 250))
    sketch(draw, [(x, cy - wh / 2), (x, cy + wh / 2)], ink * 0.8, rng)
    sketch(draw, [(x - ww / 2, cy), (x + ww / 2, cy)], ink * 0.8, rng)


def _bed(draw, x, y, H, w, ink, rng, item):
    bw = (w or 0.32) * H
    sketch_rect(draw, (x - bw / 2, y - H * 0.07, x + bw / 2, y - H * 0.035), ink, rng, fill=(200, 220, 245))
    sketch(draw, [(x - bw / 2, y - H * 0.035), (x - bw / 2, y)], ink, rng)
    sketch(draw, [(x + bw / 2, y - H * 0.035), (x + bw / 2, y)], ink, rng)
    sketch_rect(draw, (x - bw / 2 - H * 0.01, y - H * 0.13, x - bw / 2 + H * 0.005, y), ink, rng, fill=WOOD)
    sketch_ellipse(draw, (x - bw / 2 + H * 0.01, y - H * 0.095, x - bw / 2 + H * 0.07, y - H * 0.065), ink * 0.8, rng, fill=(255, 255, 255))


def _tree(draw, x, y, H, w, ink, rng, item):
    sketch_poly(draw, [(x - H * 0.012, y), (x + H * 0.012, y), (x + H * 0.008, y - H * 0.16), (x - H * 0.008, y - H * 0.16)], ink, rng, fill=(214, 196, 170))
    for dx, dy, r in ((0, -0.24, 0.075), (-0.06, -0.19, 0.055), (0.06, -0.19, 0.055)):
        sketch_ellipse(draw, (x + (dx - r) * H, y + (dy - r) * H, x + (dx + r) * H, y + (dy + r) * H), ink, rng, fill=(198, 230, 190))


def _house(draw, x, y, H, w, ink, rng, item):
    hw, hh = H * 0.16, H * 0.12
    sketch_rect(draw, (x - hw / 2, y - hh, x + hw / 2, y), ink, rng, fill=(255, 255, 255))
    sketch_poly(draw, [(x - hw * 0.62, y - hh), (x, y - hh - H * 0.09), (x + hw * 0.62, y - hh)], ink, rng, fill=(240, 160, 140))
    sketch_rect(draw, (x - hw * 0.12, y - hh * 0.55, x + hw * 0.12, y), ink * 0.8, rng, fill=WOOD)


def _shelf(draw, x, y, H, w, ink, rng, item):
    sw = (w or 0.16) * H
    top = y - H * 0.30
    sketch_rect(draw, (x - sw / 2, top, x + sw / 2, y), ink, rng, fill=WOOD)
    colours = (RED, BLUE, GREEN, YELLOW, (150, 110, 200))
    for row in range(3):
        sy = top + (y - top) * (row + 1) / 3.2
        sketch(draw, [(x - sw / 2, sy), (x + sw / 2, sy)], ink * 0.8, rng)
        bx = x - sw / 2 + H * 0.01
        for k in range(4 + row % 2):
            bh = H * rng.uniform(0.04, 0.06)
            bw = H * 0.016
            sketch_rect(draw, (bx, sy - bh, bx + bw, sy), ink * 0.6, rng, fill=colours[(k + row) % len(colours)])
            bx += bw + H * 0.006


def _plant(draw, x, y, H, w, ink, rng, item):
    sketch_poly(draw, [(x - H * 0.03, y - H * 0.06), (x + H * 0.03, y - H * 0.06), (x + H * 0.022, y), (x - H * 0.022, y)], ink, rng, fill=(220, 140, 100))
    for a in (-50, -20, 10, 40):
        r = math.radians(a - 90)
        tip = (x + math.cos(r) * H * 0.09, y - H * 0.06 + math.sin(r) * H * 0.09)
        sketch(draw, [(x, y - H * 0.06), tip], ink * 0.8, rng, fill=(40, 120, 60))
        sketch_ellipse(draw, (tip[0] - H * 0.018, tip[1] - H * 0.01, tip[0] + H * 0.018, tip[1] + H * 0.01), ink * 0.6, rng, fill=(120, 200, 120))


def _podium(draw, x, y, H, w, ink, rng, item):
    sketch_poly(draw, [(x - H * 0.05, y - H * 0.14), (x + H * 0.05, y - H * 0.14), (x + H * 0.04, y), (x - H * 0.04, y)], ink, rng, fill=WOOD)


def _papers(draw, x, y, H, w, ink, rng, item):
    for k in range(int(item.get("count", 4))):
        px = x + rng.uniform(-0.12, 0.12) * H
        r = H * rng.uniform(0.012, 0.018)
        pts = [(px + r * math.cos(a) * rng.uniform(0.7, 1.15), y - r + r * math.sin(a) * rng.uniform(0.7, 1.15))
               for a in np.linspace(0, math.tau, 9)[:-1]]
        sketch_poly(draw, pts, ink * 0.7, rng, fill=(255, 255, 255))
        sketch(draw, [(px - r * 0.5, y - r), (px + r * 0.3, y - r * 1.3)], ink * 0.4, rng)


FURNITURE: dict[str, Callable[..., None]] = {
    "desk": _desk, "table": _desk, "chair": _chair, "board": _board, "easel": _board, "stairs": _stairs,
    "door": _door, "window": _window, "bed": _bed, "tree": _tree, "house": _house, "shelf": _shelf,
    "plant": _plant, "podium": _podium, "papers": _papers,
}


# --------------------------------------------------------------------- icons


def _pop(t: float, duration: float = 0.35) -> float:
    """Ease-out-back from 0 to 1 (a little overshoot)."""
    if t <= 0:
        return 0.0
    if t >= duration:
        return 1.0
    x = t / duration - 1.0
    c = 1.9
    return 1.0 + (c + 1.0) * x ** 3 + c * x ** 2


def _star_points(cx, cy, r_out, r_in, n=5, rot=-90.0):
    pts = []
    for k in range(n * 2):
        r = r_out if k % 2 == 0 else r_in
        a = math.radians(rot + k * 180.0 / n)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _icon(draw: ImageDraw.ImageDraw, kind: str, c: float, R: float, t: float, w: float, rng: random.Random) -> None:
    """Draw icon ``kind`` centred at (c, c) with radius ``R`` on a square canvas."""
    if kind in ("lightbulb", "idea", "bulb"):
        glow = 0.5 + 0.5 * math.sin(t * 6.0)
        for k in range(7):
            a = math.radians(-180 + k * 30)
            r0, r1 = R * 0.72, R * (0.92 + 0.08 * glow)
            sketch(draw, [(c + r0 * math.cos(a), c - R * 0.15 + r0 * math.sin(a)), (c + r1 * math.cos(a), c - R * 0.15 + r1 * math.sin(a))], w, rng)
        sketch_ellipse(draw, (c - R * 0.48, c - R * 0.62, c + R * 0.48, c + R * 0.32), w, rng, fill=YELLOW)
        sketch_rect(draw, (c - R * 0.22, c + R * 0.32, c + R * 0.22, c + R * 0.62), w, rng, fill=(190, 190, 196))
        sketch(draw, [(c - R * 0.22, c + R * 0.47), (c + R * 0.22, c + R * 0.47)], w * 0.7, rng)
    elif kind == "question":
        sketch_ellipse(draw, (c - R * 0.42, c - R * 0.85, c + R * 0.42, c - R * 0.05), w * 1.6, rng, start=180, end=420)
        sketch(draw, [(c + R * 0.2, c - R * 0.14), (c, c + R * 0.05), (c, c + R * 0.3)], w * 1.6, rng)
        draw.ellipse((c - R * 0.11, c + R * 0.52, c + R * 0.11, c + R * 0.74), fill=INK)
    elif kind in ("exclaim", "exclamation", "alert"):
        sketch(draw, [(c, c - R * 0.85), (c, c + R * 0.3)], w * 2.0, rng, fill=RED)
        draw.ellipse((c - R * 0.13, c + R * 0.52, c + R * 0.13, c + R * 0.78), fill=RED)
    elif kind in ("clock", "time"):
        sketch_ellipse(draw, (c - R * 0.9, c - R * 0.9, c + R * 0.9, c + R * 0.9), w, rng, fill=(255, 255, 255))
        for k in range(12):
            a = math.radians(k * 30)
            r0 = R * (0.68 if k % 3 == 0 else 0.76)
            draw.line([(c + r0 * math.cos(a), c + r0 * math.sin(a)), (c + R * 0.82 * math.cos(a), c + R * 0.82 * math.sin(a))], fill=INK, width=max(1, int(w * 0.6)))
        am = math.radians(t * 240.0 - 90)
        ah = math.radians(t * 20.0 - 90 + 120)
        draw.line([(c, c), (c + R * 0.62 * math.cos(am), c + R * 0.62 * math.sin(am))], fill=INK, width=int(w))
        draw.line([(c, c), (c + R * 0.40 * math.cos(ah), c + R * 0.40 * math.sin(ah))], fill=INK, width=int(w * 1.3))
        draw.ellipse((c - w, c - w, c + w, c + w), fill=INK)
    elif kind in ("heart", "love"):
        beat = 1.0 + 0.08 * max(0.0, math.sin(t * 7.0))
        r = R * 0.42 * beat
        pts = [(c + 16 * math.sin(a) ** 3 * r / 16 * 1.05, c - (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) * r / 16 * 1.05)
               for a in np.linspace(0, math.tau, 40)]
        sketch_poly(draw, pts, w, rng, fill=RED)
    elif kind in ("money", "cash", "dollar"):
        for k, dy in enumerate((0.18, 0.0)):
            box = (c - R * 0.85, c - R * 0.42 + dy * R, c + R * 0.85, c + R * 0.42 + dy * R)
            sketch_rect(draw, box, w, rng, fill=(150, 210, 140) if k else (120, 196, 110))
        sketch_ellipse(draw, (c - R * 0.24, c - R * 0.26, c + R * 0.24, c + R * 0.26), w * 0.8, rng, fill=(200, 236, 190))
        sketch(draw, [(c, c - R * 0.2), (c, c + R * 0.2)], w * 0.7, rng)
    elif kind in ("coin", "coins", "gold"):
        for dx, dy in ((-0.3, 0.2), (0.3, 0.2), (0.0, -0.25)):
            sketch_ellipse(draw, (c + (dx - 0.38) * R, c + (dy - 0.38) * R, c + (dx + 0.38) * R, c + (dy + 0.38) * R), w, rng, fill=YELLOW)
    elif kind in ("arrow_up", "up", "growth"):
        lift = R * 0.08 * math.sin(t * 4.0)
        pts = [(c, c - R * 0.9 - lift), (c + R * 0.6, c - R * 0.2 - lift), (c + R * 0.25, c - R * 0.2 - lift),
               (c + R * 0.25, c + R * 0.85 - lift), (c - R * 0.25, c + R * 0.85 - lift), (c - R * 0.25, c - R * 0.2 - lift), (c - R * 0.6, c - R * 0.2 - lift)]
        sketch_poly(draw, pts, w, rng, fill=GREEN)
    elif kind in ("arrow_down", "down", "loss"):
        drop = R * 0.08 * math.sin(t * 4.0)
        pts = [(c, c + R * 0.9 + drop), (c + R * 0.6, c + R * 0.2 + drop), (c + R * 0.25, c + R * 0.2 + drop),
               (c + R * 0.25, c - R * 0.85 + drop), (c - R * 0.25, c - R * 0.85 + drop), (c - R * 0.25, c + R * 0.2 + drop), (c - R * 0.6, c + R * 0.2 + drop)]
        sketch_poly(draw, pts, w, rng, fill=RED)
    elif kind in ("trophy", "win", "success"):
        gold = (246, 196, 60)
        sketch_ellipse(draw, (c - R * 0.85, c - R * 0.7, c - R * 0.25, c - R * 0.1), w, rng, start=90, end=270)
        sketch_ellipse(draw, (c + R * 0.25, c - R * 0.7, c + R * 0.85, c - R * 0.1), w, rng, start=-90, end=90)
        sketch_poly(draw, [(c - R * 0.55, c - R * 0.85), (c + R * 0.55, c - R * 0.85), (c + R * 0.4, c - R * 0.1), (c, c + R * 0.12), (c - R * 0.4, c - R * 0.1)], w, rng, fill=gold)
        sketch_rect(draw, (c - R * 0.1, c + R * 0.12, c + R * 0.1, c + R * 0.5), w, rng, fill=gold)
        sketch_rect(draw, (c - R * 0.45, c + R * 0.5, c + R * 0.45, c + R * 0.72), w, rng, fill=(150, 110, 70))
        draw.polygon(_star_points(c, c - R * 0.45, R * 0.18, R * 0.08), fill=(255, 255, 255))
    elif kind in ("star", "sparkle"):
        spin = 8.0 * math.sin(t * 3.0)
        sketch_poly(draw, _star_points(c, c, R * 0.85, R * 0.38, rot=-90 + spin), w, rng, fill=YELLOW)
    elif kind in ("check", "tick", "done"):
        sketch(draw, [(c - R * 0.6, c), (c - R * 0.15, c + R * 0.5), (c + R * 0.7, c - R * 0.6)], w * 2.4, rng, fill=GREEN)
    elif kind in ("cross", "wrong", "no"):
        sketch(draw, [(c - R * 0.6, c - R * 0.6), (c + R * 0.6, c + R * 0.6)], w * 2.4, rng, fill=RED)
        sketch(draw, [(c + R * 0.6, c - R * 0.6), (c - R * 0.6, c + R * 0.6)], w * 2.4, rng, fill=RED)
    elif kind in ("zzz", "sleep"):
        for k in range(3):
            phase = (t * 0.6 + k / 3.0) % 1.0
            s = R * (0.22 + 0.12 * k)
            zx, zy = c - R * 0.5 + k * R * 0.42, c + R * 0.5 - k * R * 0.5 - phase * R * 0.2
            sketch(draw, [(zx - s / 2, zy - s / 2), (zx + s / 2, zy - s / 2), (zx - s / 2, zy + s / 2), (zx + s / 2, zy + s / 2)], w, rng)
    elif kind in ("sweat", "drop", "nervous"):
        for dx, dy, s in ((-0.3, -0.1, 0.42), (0.35, 0.25, 0.3)):
            x0, y0, r = c + dx * R, c + dy * R, s * R
            pts = [(x0, y0 - r * 1.4)] + [(x0 + r * math.cos(a), y0 + r * math.sin(a)) for a in np.linspace(-0.3, math.pi + 0.3, 14)]
            sketch_poly(draw, pts, w * 0.8, rng, fill=(150, 200, 250))
    elif kind in ("chart", "graph"):
        sketch_rect(draw, (c - R * 0.85, c - R * 0.75, c + R * 0.85, c + R * 0.75), w, rng, fill=(255, 255, 255))
        grow = min(1.0, 0.4 + t * 0.6)
        for k, frac in enumerate((0.3, 0.5, 0.75)):
            bx = c - R * 0.6 + k * R * 0.45
            sketch_rect(draw, (bx, c + R * 0.6 - R * 1.1 * frac * grow, bx + R * 0.3, c + R * 0.6), w * 0.8, rng, fill=(BLUE, GREEN, RED)[k])
    elif kind in ("book", "study", "read"):
        sketch_poly(draw, [(c, c - R * 0.45), (c - R * 0.85, c - R * 0.6), (c - R * 0.85, c + R * 0.45), (c, c + R * 0.6)], w, rng, fill=(255, 255, 255))
        sketch_poly(draw, [(c, c - R * 0.45), (c + R * 0.85, c - R * 0.6), (c + R * 0.85, c + R * 0.45), (c, c + R * 0.6)], w, rng, fill=(255, 255, 255))
        for k in range(3):
            yy = c - R * 0.3 + k * R * 0.25
            sketch(draw, [(c - R * 0.7, yy - R * 0.08), (c - R * 0.15, yy)], w * 0.6, rng)
            sketch(draw, [(c + R * 0.15, yy), (c + R * 0.7, yy - R * 0.08)], w * 0.6, rng)
    elif kind in ("phone", "mobile"):
        sketch_rect(draw, (c - R * 0.42, c - R * 0.82, c + R * 0.42, c + R * 0.82), w, rng, fill=(40, 40, 46))
        draw.rectangle((c - R * 0.32, c - R * 0.66, c + R * 0.32, c + R * 0.6), fill=(150, 200, 250))
    elif kind in ("list", "todo", "clipboard"):
        sketch_rect(draw, (c - R * 0.65, c - R * 0.85, c + R * 0.65, c + R * 0.85), w, rng, fill=(255, 255, 255))
        for k in range(4):
            yy = c - R * 0.5 + k * R * 0.38
            sketch_rect(draw, (c - R * 0.5, yy - R * 0.1, c - R * 0.3, yy + R * 0.1), w * 0.6, rng)
            sketch(draw, [(c - R * 0.15, yy), (c + R * 0.5, yy)], w * 0.6, rng)
            if k < 2:
                sketch(draw, [(c - R * 0.52, yy - R * 0.02), (c - R * 0.42, yy + R * 0.1), (c - R * 0.25, yy - R * 0.18)], w * 0.8, rng, fill=GREEN)
    elif kind in ("calendar", "date"):
        sketch_rect(draw, (c - R * 0.8, c - R * 0.7, c + R * 0.8, c + R * 0.8), w, rng, fill=(255, 255, 255))
        sketch_rect(draw, (c - R * 0.8, c - R * 0.7, c + R * 0.8, c - R * 0.35), w, rng, fill=RED)
        for row in range(3):
            for col in range(4):
                x0 = c - R * 0.6 + col * R * 0.38
                y0 = c - R * 0.15 + row * R * 0.3
                draw.rectangle((x0, y0, x0 + R * 0.16, y0 + R * 0.14), fill=(200, 200, 200))
    elif kind in ("fire", "flame", "hot"):
        flick = 0.08 * math.sin(t * 12.0)
        pts = [(c, c - R * (0.9 + flick)), (c + R * 0.55, c), (c + R * 0.4, c + R * 0.6), (c, c + R * 0.8), (c - R * 0.4, c + R * 0.6), (c - R * 0.55, c)]
        sketch_poly(draw, pts, w, rng, fill=(250, 140, 40))
        sketch_poly(draw, [(c, c - R * 0.2), (c + R * 0.25, c + R * 0.35), (c, c + R * 0.6), (c - R * 0.25, c + R * 0.35)], w * 0.6, rng, fill=YELLOW)
    elif kind in ("angry", "anger"):
        for k in range(4):
            a = math.radians(45 + k * 90)
            p0 = (c + R * 0.2 * math.cos(a), c + R * 0.2 * math.sin(a))
            p1 = (c + R * 0.75 * math.cos(a), c + R * 0.75 * math.sin(a))
            sketch(draw, [p0, p1], w * 2.0, rng, fill=RED)
    elif kind in ("music", "note"):
        sketch(draw, [(c - R * 0.2, c + R * 0.5), (c - R * 0.2, c - R * 0.7), (c + R * 0.5, c - R * 0.85), (c + R * 0.5, c + R * 0.3)], w * 1.4, rng)
        draw.ellipse((c - R * 0.55, c + R * 0.32, c - R * 0.15, c + R * 0.66), fill=INK)
        draw.ellipse((c + R * 0.15, c + R * 0.14, c + R * 0.55, c + R * 0.48), fill=INK)
    else:  # unknown: a small star burst
        sketch_poly(draw, _star_points(c, c, R * 0.7, R * 0.3, n=8), w, rng, fill=YELLOW)


ICONS = ["lightbulb", "question", "exclaim", "clock", "heart", "money", "coin", "arrow_up", "arrow_down", "trophy",
         "star", "check", "cross", "zzz", "sweat", "chart", "book", "phone", "list", "calendar", "fire", "angry", "music"]


def draw_icon(layer: Image.Image, kind: str, center: tuple[float, float], size: float, t: float, shot_t: float,
              delay: float = 0.15, seed: int = 0) -> None:
    """Composite an icon of radius ``size`` px at ``center`` with a pop-in at the shot start."""
    scale = _pop(shot_t - delay)
    if scale <= 0.02 or size < 3:
        return
    R = size * scale * SS
    bob = math.sin(t * 2.2 + seed) * size * 0.04
    canvas_size = int(R * 2.6) + 4
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    w = max(2.0, R * 0.07)
    _icon(draw, kind, canvas_size / 2.0, R, t, w, random.Random(seed))
    small = canvas.reduce(SS)
    layer.alpha_composite(small, (int(center[0] - small.width / 2), int(center[1] + bob - small.height / 2)))


def draw_thought(layer: Image.Image, head: tuple[float, float], icon: str | None, size: float, t: float, shot_t: float,
                 side: int = 1, seed: int = 0) -> None:
    """A cloud thought bubble above the head, leaning to ``side`` (1 = right), with an icon inside."""
    scale = _pop(shot_t - 0.1, 0.45)
    if scale <= 0.02 or size < 4:
        return
    R = size * SS
    canvas_w, canvas_h = int(R * 3.4), int(R * 3.4)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    rng = random.Random(seed)
    w = max(2.0, R * 0.045)
    cx, cy = canvas_w / 2.0, R * 1.25
    puffs = [(0, 0, 0.78), (-0.62, 0.1, 0.52), (0.62, 0.1, 0.52), (-0.32, -0.45, 0.5), (0.32, -0.45, 0.5), (0, 0.42, 0.5)]
    for dx, dy, r in puffs:  # ink outline, then white fill on top = one cloud outline
        draw.ellipse((cx + (dx - r) * R, cy + (dy - r) * R, cx + (dx + r) * R, cy + (dy + r) * R), fill=INK)
    for dx, dy, r in puffs:
        rr = r * R - w
        draw.ellipse((cx + dx * R - rr, cy + dy * R - rr, cx + dx * R + rr, cy + dy * R + rr), fill=(255, 255, 255))
    tail = [(-0.5, 1.12, 0.16), (-0.78, 1.5, 0.1)]
    for fx, fy, r in tail:
        x0, y0 = cx + fx * R * side, cy + fy * R
        sketch_ellipse(draw, (x0 - r * R, y0 - r * R, x0 + r * R, y0 + r * R), w, rng, fill=(255, 255, 255))
    if icon:
        inner = Image.new("RGBA", (int(R * 1.6), int(R * 1.6)), (0, 0, 0, 0))
        _icon(ImageDraw.Draw(inner), icon, R * 0.8, R * 0.55, t, w, rng)
        canvas.alpha_composite(inner, (int(cx - R * 0.8), int(cy - R * 0.8)))
    small = canvas.reduce(SS)
    if scale < 0.999:
        small = small.resize((max(1, int(small.width * scale)), max(1, int(small.height * scale))), Image.Resampling.BILINEAR)
    # put the last (smallest) tail puff just above the head, toward ``side``
    tip_x = (cx + tail[-1][0] * R * side) / SS * scale
    tip_y = (cy + tail[-1][1] * R) / SS * scale
    ox = head[0] + side * size * 0.55 - tip_x
    oy = head[1] - size * 0.70 - tip_y
    ox = max(4, min(layer.width - small.width - 4, ox))
    oy = max(4, oy)
    layer.alpha_composite(small, (int(ox), int(oy)))
