"""Procedural 2.5D scene renderer with smooth camera keyframes."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import config


@dataclass(frozen=True)
class CameraState:
    """Interpolated camera state for a single frame."""

    x: float
    y: float
    zoom: float
    orbit: float
    tilt: float


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Convert a CSS-style hexadecimal color to an RGB tuple."""
    value = value.lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def mix_color(
    first: tuple[int, int, int],
    second: tuple[int, int, int],
    amount: float,
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors."""
    amount = max(0.0, min(1.0, amount))
    return tuple(
        int(round(first[index] + (second[index] - first[index]) * amount))
        for index in range(3)
    )


def ease(value: float, mode: str = "ease_in_out") -> float:
    """Apply a normalized easing curve to a 0..1 value."""
    value = max(0.0, min(1.0, value))
    if mode in {"linear", "none"}:
        return value
    if mode == "ease_in":
        return value * value
    if mode == "ease_out":
        return 1.0 - (1.0 - value) ** 2
    if mode == "ease_in_out_cubic":
        if value < 0.5:
            return 4.0 * value * value * value
        return 1.0 - ((-2.0 * value + 2.0) ** 3) / 2.0
    return value * value * (3.0 - 2.0 * value)


class SceneRenderer:
    """Render a storyboard into vertical RGB frames using procedural 2.5D art."""

    def __init__(
        self,
        storyboard: dict[str, Any],
        width: int,
        height: int,
        fps: int,
        duration: float | None = None,
    ) -> None:
        self.storyboard = storyboard
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.duration = float(
            duration
            if duration is not None
            else storyboard.get("duration", config.PREVIEW_DURATION)
        )
        self.world_scale = float(config.WORLD_SCALE)
        self.world_size = (
            max(self.width, int(round(self.width * self.world_scale))),
            max(self.height, int(round(self.height * self.world_scale))),
        )
        self.scenes = self._normalize_scenes(storyboard.get("scenes", []))
        self._world_cache: dict[tuple[Any, ...], Image.Image] = {}
        self._particle_cache: dict[int, list[dict[str, float]]] = {}
        self._vignette: np.ndarray | None = None
        self._background_only = False
        self.character_styles = dict(storyboard.get("characters", {}) or {})
        self._wb_parts: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._resolve_prop_times()

    # --------------------------------------------------------- word timing

    def _scene_words(self, scene: dict[str, Any]) -> tuple[list[tuple[float, str]], list[tuple[float, float, str]]]:
        """Spoken words in a scene as (time from scene start, text), plus the voice cues without word data."""
        s0 = float(scene["start"])
        s1 = s0 + float(scene["duration"])
        words: list[tuple[float, str]] = []
        plain: list[tuple[float, float, str]] = []
        for cue in (self.storyboard.get("audio", {}) or {}).get("voiceover", []) or []:
            start = float(cue.get("start", 0.0))
            if not (s0 - 0.5 <= start < s1):
                continue
            if cue.get("words"):
                words += [(start + float(w[0]) - s0, str(w[2])) for w in cue["words"]]
            else:
                plain.append((start - s0, float(cue.get("duration", 1.0)), str(cue.get("text", ""))))
        return words, plain

    def _resolve_prop_times(self) -> None:
        """Give icon/thought props an ``_at`` time (seconds from scene start): when their word is spoken.

        A prop's ``"word"`` picks the word; without it the first icon comes with the first word (after
        the scene has drawn itself) and later ones with the subtitle's impact word.
        """
        subtitles = self.storyboard.get("subtitles", []) or []
        for scene in self.scenes:
            props = [p for p in scene.get("props", []) or [] if p.get("type") in ("icon", "thought")]
            if not props:
                continue
            s0 = float(scene["start"])
            s1 = s0 + float(scene["duration"])
            words, plain = self._scene_words(scene)
            impact = next((str(s.get("impact", "")) for s in subtitles
                           if s0 - 0.5 <= float(s.get("start", 0.0)) < s1 and s.get("impact")), "")
            drawn = float(scene.get("draw_on", 0.0)) * 0.8 if str(scene.get("environment", "")) == "whiteboard" else 0.0

            def find(target: str) -> float | None:
                target = target.replace(" ", "")
                if not target:
                    return None
                for at, text in words:
                    text = text.replace(" ", "")
                    if target in text or (len(text) >= 2 and text in target):
                        return at
                for at, dur, text in plain:  # no word timing: place by position in the sentence
                    flat = text.replace(" ", "")
                    if target in flat:
                        return at + dur * flat.index(target) / max(1, len(flat))
                return None

            for k, prop in enumerate(props):
                if "at" in prop:
                    prop["_at"] = float(prop["at"])
                    continue
                at = find(str(prop.get("word", "")))
                if at is None and k > 0 and impact:
                    at = find(impact)
                if at is None:
                    first = words[0][0] if words else (plain[0][0] if plain else 0.3)
                    span = (words[-1][0] - first) if len(words) > 1 else (plain[0][1] if plain else 2.0)
                    at = first + span * k / max(1, len(props))
                prop["_at"] = round(max(drawn if k == 0 else 0.0, at), 3)

    def _normalize_scenes(self, raw_scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scenes: list[dict[str, Any]] = []
        cursor = 0.0
        for raw_scene in raw_scenes:
            scene = dict(raw_scene)
            scene["start"] = float(scene.get("start", cursor))
            scene["duration"] = max(0.05, float(scene.get("duration", 1.0)))
            scenes.append(scene)
            cursor = scene["start"] + scene["duration"]
        if not scenes:
            scenes.append(
                {
                    "id": "fallback",
                    "start": 0.0,
                    "duration": max(0.05, self.duration),
                    "environment": "terrain",
                    "seed": 7,
                }
            )
        return scenes

    def _scene_at(self, timestamp: float) -> tuple[dict[str, Any], float]:
        timestamp = max(0.0, min(self.duration - 1e-6, timestamp))
        for scene in self.scenes:
            start = float(scene["start"])
            end = start + float(scene["duration"])
            if start <= timestamp < end:
                return scene, timestamp - start
        scene = self.scenes[-1]
        return scene, min(float(scene["duration"]), max(0.0, timestamp - float(scene["start"])))

    def _shot_at(self, scene: dict[str, Any], local_time: float) -> tuple[dict[str, Any], float, float, int]:
        """Return ``(shot, time_in_shot, shot_duration, shot_index)`` for a scene with shots."""
        shots = scene["shots"]
        cursor = 0.0
        for index, shot in enumerate(shots):
            is_last = index == len(shots) - 1
            duration = float(scene["duration"]) - cursor if is_last else max(0.1, float(shot.get("duration", 2.0)))
            if local_time < cursor + duration or is_last:
                return shot, max(0.0, local_time - cursor), max(0.1, duration), index
            cursor += duration
        return shots[-1], 0.0, 1.0, len(shots) - 1

    def _shot_camera(self, scene: dict[str, Any], local_time: float) -> CameraState:
        """Camera for a short shot that frames a subject.

        Shot keys (positions are 0..1 in world space):
          focus      [x, y]   point to frame, e.g. a character's face
          screen_y   0..1     where the focus lands vertically (default 0.42,
                              which keeps faces above the captions)
          zoom       z or [start, end]
          drift      [dx, dy] world-space movement over the shot
          punch      true     quick zoom kick at the cut
          shake      0..0.03  camera shake strength
          easing     name     see ``ease``
        """
        shot, shot_time, shot_duration, shot_index = self._shot_at(scene, local_time)
        image_mode = self._shot_image_path(shot) is not None
        world_scale = config.AI_IMAGE_SCALE if image_mode else self.world_scale
        amount = ease(shot_time / shot_duration, str(shot.get("easing", "ease_out")))
        if image_mode:
            # Procedural focus points do not apply to a generated picture:
            # use the image_* keys, defaulting to a slow centred push-in.
            zoom_value = shot.get("image_zoom", [1.0, 1.08])
            focus = shot.get("image_focus", [0.5, 0.5])
            drift = shot.get("image_drift", [0.0, 0.0])
            screen_y = 0.5
        else:
            zoom_value = shot.get("zoom", 1.0)
            focus = shot.get("focus", [0.5, 0.5])
            drift = shot.get("drift", [0.0, 0.0])
            screen_y = float(shot.get("screen_y", 0.42))
        if isinstance(zoom_value, (list, tuple)):
            zoom = float(zoom_value[0]) + (float(zoom_value[-1]) - float(zoom_value[0])) * amount
        else:
            zoom = float(zoom_value)
        if shot.get("punch"):
            zoom *= 1.0 + 0.07 * math.exp(-shot_time / 0.10)
        zoom = max(1.0, zoom)
        focus_x = float(focus[0]) + float(drift[0]) * amount
        focus_y = float(focus[1]) + float(drift[1]) * amount
        screen_x = float(shot.get("screen_x", 0.5))
        span = 1.0 / (world_scale * zoom)
        center_x = focus_x - (screen_x - 0.5) * span
        center_y = focus_y - (screen_y - 0.5) * span
        half = span / 2.0
        center_x = min(1.0 - half, max(half, center_x))
        center_y = min(1.0 - half, max(half, center_y))
        shake = float(shot.get("shake", 0.0))
        if shake > 0.0:
            decay = math.exp(-shot_time * float(shot.get("shake_decay", 2.5)))
            seed = shot_index * 1.7 + int(scene.get("seed", 0)) * 0.13
            center_x += span * shake * decay * math.sin(shot_time * 47.0 + seed)
            center_y += span * shake * decay * math.sin(shot_time * 39.0 + seed * 2.3)
        return CameraState(center_x, center_y, zoom, float(shot.get("orbit", 0.0)), 0.0)

    def _camera_state(self, scene: dict[str, Any], local_time: float) -> CameraState:
        if scene.get("shots"):
            return self._shot_camera(scene, local_time)
        camera = scene.get("camera", {}) or {}
        keyframes = sorted(camera.get("keyframes", []) or [], key=lambda item: float(item.get("t", 0.0)))
        if not keyframes:
            return CameraState(0.5, 0.5, 1.08, 0.0, 0.0)
        if len(keyframes) == 1:
            frame = keyframes[0]
            return CameraState(
                float(frame.get("x", 0.5)),
                float(frame.get("y", 0.5)),
                max(0.8, float(frame.get("zoom", 1.0))),
                float(frame.get("orbit", frame.get("roll", 0.0))),
                float(frame.get("tilt", 0.0)),
            )

        clamped_time = max(float(keyframes[0].get("t", 0.0)), local_time)
        clamped_time = min(float(keyframes[-1].get("t", clamped_time)), clamped_time)
        mode = str(camera.get("easing", "ease_in_out"))
        for left, right in zip(keyframes, keyframes[1:]):
            left_time = float(left.get("t", 0.0))
            right_time = float(right.get("t", left_time))
            if clamped_time <= right_time or right is keyframes[-1]:
                span = max(1e-6, right_time - left_time)
                amount = ease((clamped_time - left_time) / span, mode)
                return CameraState(
                    x=float(left.get("x", 0.5)) + (float(right.get("x", 0.5)) - float(left.get("x", 0.5))) * amount,
                    y=float(left.get("y", 0.5)) + (float(right.get("y", 0.5)) - float(left.get("y", 0.5))) * amount,
                    zoom=max(
                        0.8,
                        float(left.get("zoom", 1.0))
                        + (float(right.get("zoom", 1.0)) - float(left.get("zoom", 1.0))) * amount,
                    ),
                    orbit=float(left.get("orbit", left.get("roll", 0.0)))
                    + (
                        float(right.get("orbit", right.get("roll", 0.0)))
                        - float(left.get("orbit", left.get("roll", 0.0)))
                    )
                    * amount,
                    tilt=float(left.get("tilt", 0.0))
                    + (float(right.get("tilt", 0.0)) - float(left.get("tilt", 0.0))) * amount,
                )
        frame = keyframes[-1]
        return CameraState(
            float(frame.get("x", 0.5)),
            float(frame.get("y", 0.5)),
            max(0.8, float(frame.get("zoom", 1.0))),
            float(frame.get("orbit", frame.get("roll", 0.0))),
            float(frame.get("tilt", 0.0)),
        )

    def _palette(self, scene: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
        raw = scene.get("palette", {}) or {}
        defaults = {
            "sky_top": "#061826",
            "sky_mid": "#12384a",
            "horizon": "#d98b4a",
            "ground": "#2a1710",
            "mid": "#5b3a2a",
            "accent": "#ffd27a",
            "water": "#1b4f63",
        }
        return {
            key: hex_to_rgb(str(raw.get(key, value)))
            for key, value in defaults.items()
        }

    def _gradient_base(self, palette: dict[str, tuple[int, int, int]]) -> Image.Image:
        width, height = self.world_size
        rows = np.linspace(0.0, 1.0, height, dtype=np.float32)
        stops = np.array([0.0, 0.46, 0.67, 1.0], dtype=np.float32)
        colors = np.array(
            [palette["sky_top"], palette["sky_mid"], palette["horizon"], palette["ground"]],
            dtype=np.float32,
        )
        image = np.empty((height, width, 3), dtype=np.float32)
        for channel in range(3):
            values = np.interp(rows, stops, colors[:, channel])
            image[:, :, channel] = values[:, None]

        horizon_glow = np.exp(-((rows - 0.64) / 0.10) ** 2).astype(np.float32)
        accent = np.array(palette["accent"], dtype=np.float32)
        image += (accent[None, None, :] - image) * horizon_glow[:, None, None] * 0.16

        rng = np.random.default_rng(0)
        grain = rng.normal(0.0, 2.2, (height, width, 1)).astype(np.float32)
        image = np.clip(image + grain, 0, 255)
        return Image.fromarray(image.astype(np.uint8), mode="RGB")

    def _painterly_finish(self, image: Image.Image, seed: int) -> Image.Image:
        width, height = image.size
        rng = np.random.default_rng(seed + 991)
        low_w = max(8, width // 36)
        low_h = max(8, height // 36)
        low = rng.random((low_h, low_w, 3), dtype=np.float32)
        low_image = Image.fromarray((low * 255).astype(np.uint8), mode="RGB").resize(
            (width, height), Image.Resampling.BICUBIC
        )
        low_array = np.asarray(low_image).astype(np.float32) - 127.5
        array = np.asarray(image).astype(np.float32)
        array += low_array * 0.018
        grain = rng.normal(0.0, 0.9, (height, width, 1)).astype(np.float32)
        array += grain
        rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        array[..., 0] += (1.0 - rows) * 1.5
        array[..., 2] += rows * 2.0
        luma = array.mean(axis=2, keepdims=True)
        array = luma + (array - luma) * 1.10
        array = (array - 128.0) * 1.02 + 128.0
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")

    def _add_glow(
        self,
        image: Image.Image,
        center: tuple[float, float],
        radius: float,
        color: tuple[int, int, int],
        strength: float = 0.8,
    ) -> Image.Image:
        width, height = image.size
        center_x, center_y = center
        radius = max(2.0, float(radius))
        x0 = max(0, int(center_x - radius))
        x1 = min(width, int(center_x + radius) + 1)
        y0 = max(0, int(center_y - radius))
        y1 = min(height, int(center_y + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            return image
        array = np.asarray(image).astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        distance = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2) / radius
        falloff = np.clip(1.0 - distance, 0.0, 1.0) ** 2.2
        array[y0:y1, x0:x1] += (
            np.array(color, dtype=np.float32)[None, None, :]
            * falloff[:, :, None]
            * float(strength)
        )
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")

    def _draw_stars(self, image: Image.Image, seed: int, coverage: float = 0.58) -> Image.Image:
        width, height = image.size
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rng = random.Random(seed)
        count = max(60, int(width * height / 9000))
        for _ in range(count):
            x = rng.uniform(0.0, width)
            y = rng.uniform(0.0, height * coverage)
            radius = rng.choice((0.7, 0.8, 1.0, 1.2, 1.8))
            alpha = rng.randint(55, 210)
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(255, 246, 218, alpha),
            )
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.55))
        return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

    def _draw_clouds(self, image: Image.Image, seed: int, y_center: float, color: tuple[int, int, int]) -> Image.Image:
        width, height = image.size
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rng = random.Random(seed + 17)
        for _ in range(14):
            center_x = rng.uniform(0.0, width)
            center_y = y_center + rng.uniform(-height * 0.035, height * 0.035)
            cloud_width = rng.uniform(width * 0.10, width * 0.28)
            cloud_height = cloud_width * rng.uniform(0.12, 0.22)
            alpha = rng.randint(14, 42)
            for _ in range(4):
                offset_x = rng.uniform(-cloud_width * 0.35, cloud_width * 0.35)
                offset_y = rng.uniform(-cloud_height * 0.4, cloud_height * 0.4)
                ellipse_width = cloud_width * rng.uniform(0.55, 0.95)
                ellipse_height = cloud_height * rng.uniform(0.6, 1.0)
                draw.ellipse(
                    (
                        center_x + offset_x - ellipse_width / 2,
                        center_y + offset_y - ellipse_height / 2,
                        center_x + offset_x + ellipse_width / 2,
                        center_y + offset_y + ellipse_height / 2,
                    ),
                    fill=(*color, alpha),
                )
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(4.0, width * 0.012)))
        return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

    def _draw_mountains(
        self,
        image: Image.Image,
        seed: int,
        base_y: float,
        amplitude: float,
        color: tuple[int, int, int],
        ridge_color: tuple[int, int, int],
    ) -> Image.Image:
        width, height = image.size
        draw = ImageDraw.Draw(image)
        rng = np.random.default_rng(seed)
        xs = np.linspace(0.0, width, 96)
        wave = np.zeros_like(xs)
        for frequency, weight in ((1.0, 0.55), (2.3, 0.22), (4.7, 0.13), (8.1, 0.06)):
            phase = rng.uniform(0.0, math.tau)
            wave += np.sin(xs / width * math.tau * frequency + phase) * weight
        wave = (wave - wave.min()) / max(1e-6, wave.max() - wave.min())
        ys = base_y - wave * amplitude
        points = [(float(x), float(y)) for x, y in zip(xs, ys)]
        polygon = [(0.0, float(height))] + points + [(float(width), float(height))]
        draw.polygon(polygon, fill=color)
        draw.line(points, fill=ridge_color, width=1)
        return image

    def _draw_pagoda(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        height_scale: float,
        color: tuple[int, int, int],
        accent: tuple[int, int, int],
        seed: int,
    ) -> None:
        rng = random.Random(seed)
        tiers = 5
        tier_height = height_scale * 0.095
        base_width = height_scale * 0.32
        current_y = base_y
        for tier in range(tiers):
            ratio = 1.0 - tier * 0.145
            half_width = base_width * ratio * 0.5
            top_y = current_y - tier_height
            draw.polygon(
                [
                    (center_x - half_width, current_y),
                    (center_x + half_width, current_y),
                    (center_x + half_width * 0.82, top_y),
                    (center_x - half_width * 0.82, top_y),
                ],
                fill=color,
            )
            if tier < 2 and rng.random() > 0.35:
                window_width = max(2.0, height_scale * 0.022)
                draw.rectangle(
                    (
                        center_x - window_width / 2,
                        current_y - tier_height * 0.62,
                        center_x + window_width / 2,
                        current_y - tier_height * 0.30,
                    ),
                    fill=accent,
                )
            current_y = top_y
        spire_height = height_scale * 0.18
        spire_width = base_width * 0.13
        draw.polygon(
            [
                (center_x - spire_width, current_y),
                (center_x + spire_width, current_y),
                (center_x, current_y - spire_height),
            ],
            fill=color,
        )
        draw.line(
            (center_x, current_y - spire_height, center_x, current_y - spire_height - height_scale * 0.07),
            fill=accent,
            width=max(1, int(height_scale * 0.006)),
        )

    def _draw_person_legacy(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        person_height: float,
        skin: tuple[int, int, int],
        shirt: tuple[int, int, int],
        lower: tuple[int, int, int],
        *,
        hair: tuple[int, int, int] = (42, 30, 24),
        turban: tuple[int, int, int] | None = None,
        coat: tuple[int, int, int] | None = None,
        mouth: str = "neutral",
        moustache: bool = False,
        show_head: bool = True,
    ) -> None:
        height = person_height
        leg_width = height * 0.055
        foot_spread = height * 0.060
        hip_y = base_y - height * 0.32
        waist_y = base_y - height * 0.38
        shoulder_y = base_y - height * 0.68
        head_radius = height * 0.095
        head_y = base_y - height * 0.82

        for side in (-1, 1):
            leg_x = center_x + side * foot_spread
            draw.rounded_rectangle(
                (leg_x - leg_width / 2, hip_y, leg_x + leg_width / 2, base_y),
                radius=leg_width * 0.35,
                fill=mix_color(skin, lower, 0.22),
            )
        draw.polygon(
            [
                (center_x - height * 0.095, waist_y),
                (center_x + height * 0.095, waist_y),
                (center_x + height * 0.120, base_y - height * 0.08),
                (center_x - height * 0.120, base_y - height * 0.08),
            ],
            fill=lower,
        )
        draw.rectangle(
            (center_x - height * 0.112, base_y - height * 0.16, center_x + height * 0.112, base_y - height * 0.10),
            fill=mix_color(lower, (0, 0, 0), 0.16),
        )
        draw.polygon(
            [
                (center_x - height * 0.105, shoulder_y),
                (center_x + height * 0.105, shoulder_y),
                (center_x + height * 0.088, waist_y + height * 0.02),
                (center_x - height * 0.088, waist_y + height * 0.02),
            ],
            fill=shirt,
        )
        for side in (-1, 1):
            hand_x = center_x + side * height * 0.145
            hand_y = waist_y + height * 0.015
            draw.line(
                (
                    center_x + side * height * 0.085,
                    shoulder_y + height * 0.025,
                    hand_x,
                    hand_y,
                ),
                fill=shirt,
                width=max(2, int(height * 0.040)),
            )
            draw.ellipse(
                (hand_x - height * 0.025, hand_y - height * 0.025, hand_x + height * 0.025, hand_y + height * 0.025),
                fill=skin,
            )
        if coat is not None:
            draw.polygon(
                [
                    (center_x - height * 0.112, shoulder_y),
                    (center_x + height * 0.112, shoulder_y),
                    (center_x + height * 0.125, base_y - height * 0.18),
                    (center_x - height * 0.125, base_y - height * 0.18),
                ],
                fill=coat,
            )
            draw.line(
                (center_x, shoulder_y + height * 0.03, center_x, base_y - height * 0.20),
                fill=mix_color(coat, (0, 0, 0), 0.18),
                width=1,
            )
            draw.arc(
                (
                    center_x - height * 0.072,
                    shoulder_y + height * 0.01,
                    center_x + height * 0.072,
                    shoulder_y + height * 0.20,
                ),
                15,
                165,
                fill=mix_color(coat, (40, 55, 60), 0.55),
                width=max(1, int(height * 0.009)),
            )
        if show_head:
            draw.rectangle(
                (center_x - height * 0.030, shoulder_y - height * 0.04, center_x + height * 0.030, shoulder_y + height * 0.03),
                fill=skin,
            )
            draw.ellipse(
                (center_x - head_radius, head_y - head_radius, center_x + head_radius, head_y + head_radius),
                fill=skin,
            )
            draw.pieslice(
                (
                    center_x - head_radius * 1.04,
                    head_y - head_radius * 1.05,
                    center_x + head_radius * 1.04,
                    head_y + head_radius * 0.65,
                ),
                180,
                360,
                fill=hair,
            )
            if turban is not None:
                draw.rounded_rectangle(
                    (
                        center_x - head_radius * 1.05,
                        head_y - head_radius * 0.95,
                        center_x + head_radius * 1.05,
                        head_y - head_radius * 0.58,
                    ),
                    radius=head_radius * 0.25,
                    fill=turban,
                )
                draw.arc(
                    (
                        center_x - head_radius * 1.05,
                        head_y - head_radius * 1.12,
                        center_x + head_radius * 1.05,
                        head_y - head_radius * 0.25,
                    ),
                    190,
                    350,
                    fill=mix_color(turban, (0, 0, 0), 0.18),
                    width=max(1, int(height * 0.006)),
                )
            eye_y = head_y + head_radius * 0.05
            for side in (-1, 1):
                eye_x = center_x + side * head_radius * 0.34
                draw.ellipse(
                    (eye_x - head_radius * 0.09, eye_y - head_radius * 0.09, eye_x + head_radius * 0.09, eye_y + head_radius * 0.09),
                    fill=(38, 28, 24),
                )
            draw.line(
                (center_x, eye_y, center_x - head_radius * 0.10, head_y + head_radius * 0.34),
                fill=mix_color(skin, (0, 0, 0), 0.22),
                width=max(1, int(height * 0.005)),
            )
            mouth_y = head_y + head_radius * 0.52
            if mouth == "laugh":
                draw.ellipse(
                    (center_x - head_radius * 0.26, mouth_y - head_radius * 0.12, center_x + head_radius * 0.26, mouth_y + head_radius * 0.22),
                    fill=(92, 38, 34),
                )
                draw.ellipse(
                    (center_x - head_radius * 0.15, mouth_y - head_radius * 0.02, center_x + head_radius * 0.15, mouth_y + head_radius * 0.11),
                    fill=(224, 150, 132),
                )
            elif mouth == "surprised":
                draw.ellipse(
                    (center_x - head_radius * 0.14, mouth_y - head_radius * 0.10, center_x + head_radius * 0.14, mouth_y + head_radius * 0.18),
                    fill=(92, 38, 34),
                )
            else:
                draw.arc(
                    (center_x - head_radius * 0.26, mouth_y - head_radius * 0.12, center_x + head_radius * 0.26, mouth_y + head_radius * 0.16),
                    20,
                    160,
                    fill=mix_color(skin, (0, 0, 0), 0.38),
                    width=max(1, int(height * 0.006)),
                )
            if moustache:
                draw.line(
                    (center_x - head_radius * 0.22, mouth_y - head_radius * 0.13, center_x + head_radius * 0.22, mouth_y - head_radius * 0.13),
                    fill=(48, 32, 24),
                    width=max(1, int(height * 0.014)),
                )

    def _draw_face(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        head_y: float,
        head_radius: float,
        skin: tuple[int, int, int],
        *,
        hair: tuple[int, int, int] = (42, 30, 24),
        turban: tuple[int, int, int] | None = None,
        mouth: str = "neutral",
        moustache: bool = False,
        ink: tuple[int, int, int] = (26, 22, 20),
        outline: int = 3,
    ) -> None:
        face = mix_color(skin, (255, 252, 240), 0.76)
        outline = max(2, int(outline))
        ear_radius = head_radius * 0.18
        for side in (-1, 1):
            ear_x = center_x + side * head_radius * 0.94
            draw.ellipse(
                (
                    ear_x - ear_radius,
                    head_y - ear_radius * 0.10,
                    ear_x + ear_radius,
                    head_y + ear_radius * 0.85,
                ),
                fill=face,
                outline=ink,
                width=outline,
            )
        draw.ellipse(
            (
                center_x - head_radius,
                head_y - head_radius,
                center_x + head_radius,
                head_y + head_radius,
            ),
            fill=face,
            outline=ink,
            width=outline,
        )
        draw.pieslice(
            (
                center_x - head_radius * 1.04,
                head_y - head_radius * 1.08,
                center_x + head_radius * 1.04,
                head_y + head_radius * 0.62,
            ),
            180,
            360,
            fill=hair,
            outline=ink,
            width=outline,
        )
        if turban is not None:
            turban_top = head_y - head_radius * 1.04
            turban_bottom = head_y - head_radius * 0.54
            draw.rounded_rectangle(
                (
                    center_x - head_radius * 1.08,
                    turban_top,
                    center_x + head_radius * 1.08,
                    turban_bottom,
                ),
                radius=head_radius * 0.24,
                fill=turban,
                outline=ink,
                width=outline,
            )
            draw.line(
                (
                    center_x - head_radius * 1.02,
                    turban_bottom - head_radius * 0.12,
                    center_x + head_radius * 1.02,
                    turban_bottom - head_radius * 0.12,
                ),
                fill=mix_color(turban, ink, 0.24),
                width=max(1, outline),
            )
            draw.ellipse(
                (
                    center_x - head_radius * 0.15,
                    turban_top - head_radius * 0.16,
                    center_x + head_radius * 0.15,
                    turban_top + head_radius * 0.10,
                ),
                fill=turban,
                outline=ink,
                width=outline,
            )
        eye_y = head_y + head_radius * 0.10
        eye_dx = head_radius * 0.38
        eye_width = head_radius * 0.24
        eye_height = head_radius * 0.30
        for side in (-1, 1):
            eye_x = center_x + side * eye_dx
            draw.ellipse(
                (
                    eye_x - eye_width,
                    eye_y - eye_height,
                    eye_x + eye_width,
                    eye_y + eye_height,
                ),
                fill=(255, 251, 240),
                outline=ink,
                width=max(1, outline - 1),
            )
            pupil_radius = eye_width * 0.40
            pupil_x = eye_x + side * head_radius * 0.018
            pupil_y = eye_y + eye_height * 0.10
            draw.ellipse(
                (
                    pupil_x - pupil_radius,
                    pupil_y - pupil_radius,
                    pupil_x + pupil_radius,
                    pupil_y + pupil_radius,
                ),
                fill=(22, 19, 18),
            )
            draw.ellipse(
                (
                    pupil_x - pupil_radius * 0.40,
                    pupil_y - pupil_radius * 0.55,
                    pupil_x + pupil_radius * 0.06,
                    pupil_y - pupil_radius * 0.10,
                ),
                fill=(255, 255, 255),
            )
            brow_y = eye_y - eye_height * 1.45
            draw.arc(
                (
                    eye_x - eye_width * 1.20,
                    brow_y - eye_height * 0.25,
                    eye_x + eye_width * 1.20,
                    brow_y + eye_height * 0.55,
                ),
                205,
                335,
                fill=ink,
                width=max(2, outline),
            )
        draw.arc(
            (
                center_x - head_radius * 0.08,
                head_y + head_radius * 0.30,
                center_x + head_radius * 0.10,
                head_y + head_radius * 0.48,
            ),
            25,
            150,
            fill=mix_color(skin, ink, 0.40),
            width=max(1, outline - 1),
        )
        mouth_y = head_y + head_radius * 0.62
        if mouth == "laugh":
            draw.ellipse(
                (
                    center_x - head_radius * 0.30,
                    mouth_y - head_radius * 0.16,
                    center_x + head_radius * 0.30,
                    mouth_y + head_radius * 0.26,
                ),
                fill=(80, 31, 28),
                outline=ink,
                width=max(1, outline),
            )
            draw.ellipse(
                (
                    center_x - head_radius * 0.17,
                    mouth_y + head_radius * 0.08,
                    center_x + head_radius * 0.17,
                    mouth_y + head_radius * 0.24,
                ),
                fill=(226, 142, 126),
            )
        elif mouth == "surprised":
            draw.ellipse(
                (
                    center_x - head_radius * 0.16,
                    mouth_y - head_radius * 0.12,
                    center_x + head_radius * 0.16,
                    mouth_y + head_radius * 0.22,
                ),
                fill=(80, 31, 28),
                outline=ink,
                width=max(1, outline),
            )
        elif mouth in {"sad", "frown"}:
            draw.arc(
                (
                    center_x - head_radius * 0.28,
                    mouth_y + head_radius * 0.06,
                    center_x + head_radius * 0.28,
                    mouth_y + head_radius * 0.34,
                ),
                200,
                340,
                fill=ink,
                width=max(2, outline),
            )
        elif mouth == "talk":
            draw.ellipse(
                (
                    center_x - head_radius * 0.15,
                    mouth_y - head_radius * 0.08,
                    center_x + head_radius * 0.15,
                    mouth_y + head_radius * 0.18,
                ),
                fill=(80, 31, 28),
                outline=ink,
                width=max(1, outline),
            )
        else:
            draw.arc(
                (
                    center_x - head_radius * 0.28,
                    mouth_y - head_radius * 0.14,
                    center_x + head_radius * 0.28,
                    mouth_y + head_radius * 0.18,
                ),
                20,
                160,
                fill=ink,
                width=max(2, outline),
            )
        if moustache:
            for side in (-1, 1):
                draw.arc(
                    (
                        center_x + side * head_radius * 0.02 - head_radius * 0.24,
                        mouth_y - head_radius * 0.20,
                        center_x + side * head_radius * 0.02 + head_radius * 0.24,
                        mouth_y + head_radius * 0.04,
                    ),
                    200 if side < 0 else 340,
                    340 if side < 0 else 480,
                    fill=ink,
                    width=max(2, outline + 1),
                )

    def _draw_person(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        person_height: float,
        skin: tuple[int, int, int],
        shirt: tuple[int, int, int],
        lower: tuple[int, int, int],
        *,
        hair: tuple[int, int, int] = (42, 30, 24),
        turban: tuple[int, int, int] | None = None,
        coat: tuple[int, int, int] | None = None,
        mouth: str = "neutral",
        moustache: bool = False,
        show_head: bool = True,
    ) -> None:
        if self._background_only:
            return
        ink = (26, 22, 20)
        height = person_height
        outline = max(2, int(round(height * 0.010)))
        head_radius = height * 0.155
        head_y = base_y - height * 0.80
        shoulder_y = head_y + head_radius * 0.94
        waist_y = base_y - height * 0.30
        hip_y = base_y - height * 0.24
        shoulder_half = head_radius * 1.02
        waist_half = head_radius * 0.80
        foot_spread = head_radius * 0.42
        leg_width = max(2, int(round(height * 0.026)))
        arm_width = max(2, int(round(height * 0.024)))
        face = mix_color(skin, (255, 252, 240), 0.76)
        shadow_color = mix_color(lower, ink, 0.62)
        draw.ellipse(
            (
                center_x - head_radius * 1.10,
                base_y - head_radius * 0.10,
                center_x + head_radius * 1.10,
                base_y + head_radius * 0.10,
            ),
            fill=shadow_color,
        )
        for side in (-1, 1):
            hip_x = center_x + side * head_radius * 0.26
            foot_x = center_x + side * foot_spread
            draw.line(
                (hip_x, hip_y, foot_x, base_y - height * 0.018),
                fill=ink,
                width=leg_width + outline * 2,
            )
            draw.line(
                (hip_x, hip_y, foot_x, base_y - height * 0.018),
                fill=mix_color(skin, lower, 0.35),
                width=leg_width,
            )
            foot_width = head_radius * 0.30
            foot_height = head_radius * 0.15
            draw.ellipse(
                (
                    foot_x - foot_width,
                    base_y - foot_height,
                    foot_x + foot_width,
                    base_y + foot_height * 0.35,
                ),
                fill=ink,
            )
            draw.ellipse(
                (
                    foot_x - foot_width * 0.72,
                    base_y - foot_height * 0.72,
                    foot_x + foot_width * 0.72,
                    base_y + foot_height * 0.06,
                ),
                fill=mix_color(lower, ink, 0.25),
            )
        draw.polygon(
            [
                (center_x - waist_half * 1.12, waist_y),
                (center_x + waist_half * 1.12, waist_y),
                (center_x + waist_half * 1.48, base_y - height * 0.09),
                (center_x - waist_half * 1.48, base_y - height * 0.09),
            ],
            fill=lower,
            outline=ink,
            width=outline,
        )
        draw.line(
            (
                center_x - waist_half * 1.34,
                base_y - height * 0.15,
                center_x + waist_half * 1.34,
                base_y - height * 0.15,
            ),
            fill=mix_color(lower, ink, 0.28),
            width=max(2, outline),
        )
        draw.polygon(
            [
                (center_x - shoulder_half, shoulder_y),
                (center_x + shoulder_half, shoulder_y),
                (center_x + waist_half, waist_y),
                (center_x - waist_half, waist_y),
            ],
            fill=shirt,
            outline=ink,
            width=outline,
        )
        draw.line(
            (
                center_x - head_radius * 0.38,
                shoulder_y + head_radius * 0.06,
                center_x,
                shoulder_y + head_radius * 0.42,
            ),
            fill=ink,
            width=max(2, outline),
        )
        draw.line(
            (
                center_x + head_radius * 0.38,
                shoulder_y + head_radius * 0.06,
                center_x,
                shoulder_y + head_radius * 0.42,
            ),
            fill=ink,
            width=max(2, outline),
        )
        for side in (-1, 1):
            shoulder_x = center_x + side * shoulder_half * 0.88
            hand_x = center_x + side * head_radius * 1.24
            hand_y = waist_y + head_radius * 0.08
            draw.line(
                (shoulder_x, shoulder_y + head_radius * 0.14, hand_x, hand_y),
                fill=ink,
                width=arm_width + outline * 2,
            )
            draw.line(
                (shoulder_x, shoulder_y + head_radius * 0.14, hand_x, hand_y),
                fill=shirt,
                width=arm_width,
            )
            hand_radius = head_radius * 0.19
            draw.ellipse(
                (
                    hand_x - hand_radius,
                    hand_y - hand_radius,
                    hand_x + hand_radius,
                    hand_y + hand_radius,
                ),
                fill=ink,
            )
            draw.ellipse(
                (
                    hand_x - hand_radius * 0.72,
                    hand_y - hand_radius * 0.72,
                    hand_x + hand_radius * 0.72,
                    hand_y + hand_radius * 0.72,
                ),
                fill=face,
            )
        if coat is not None:
            draw.polygon(
                [
                    (center_x - shoulder_half * 0.96, shoulder_y + head_radius * 0.05),
                    (center_x + shoulder_half * 0.96, shoulder_y + head_radius * 0.05),
                    (center_x + waist_half * 1.10, waist_y + head_radius * 0.16),
                    (center_x - waist_half * 1.10, waist_y + head_radius * 0.16),
                ],
                fill=coat,
                outline=ink,
                width=outline,
            )
            draw.line(
                (
                    center_x,
                    shoulder_y + head_radius * 0.10,
                    center_x,
                    waist_y + head_radius * 0.16,
                ),
                fill=ink,
                width=max(2, outline),
            )
            for side in (-1, 1):
                draw.line(
                    (
                        center_x + side * shoulder_half * 0.58,
                        shoulder_y + head_radius * 0.10,
                        center_x + side * head_radius * 0.08,
                        shoulder_y + head_radius * 0.50,
                    ),
                    fill=ink,
                    width=max(2, outline),
                )
            for index in range(3):
                button_y = shoulder_y + head_radius * (0.66 + index * 0.26)
                draw.ellipse(
                    (
                        center_x - head_radius * 0.045,
                        button_y - head_radius * 0.045,
                        center_x + head_radius * 0.045,
                        button_y + head_radius * 0.045,
                    ),
                    fill=ink,
                )
            draw.arc(
                (
                    center_x - head_radius * 0.54,
                    shoulder_y + head_radius * 0.04,
                    center_x + head_radius * 0.54,
                    shoulder_y + head_radius * 0.72,
                ),
                15,
                165,
                fill=mix_color(coat, (54, 72, 78), 0.55),
                width=max(2, outline),
            )
        if show_head:
            neck_width = head_radius * 0.30
            draw.rectangle(
                (
                    center_x - neck_width,
                    shoulder_y - head_radius * 0.12,
                    center_x + neck_width,
                    shoulder_y + head_radius * 0.14,
                ),
                fill=face,
                outline=ink,
                width=outline,
            )
            self._draw_face(
                draw,
                center_x,
                head_y,
                head_radius,
                skin,
                hair=hair,
                turban=turban,
                mouth=mouth,
                moustache=moustache,
                ink=ink,
                outline=outline,
            )

    def _draw_hut(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        hut_width: float,
        hut_height: float,
        wall: tuple[int, int, int],
        roof: tuple[int, int, int],
        accent: tuple[int, int, int],
    ) -> None:
        ink = mix_color(wall, (0, 0, 0), 0.58)
        outline = max(2, int(hut_height * 0.045))
        draw.rectangle(
            (center_x - hut_width / 2, base_y - hut_height, center_x + hut_width / 2, base_y),
            fill=wall,
            outline=ink,
            width=outline,
        )
        roof_points = [
            (center_x - hut_width * 0.62, base_y - hut_height),
            (center_x + hut_width * 0.62, base_y - hut_height),
            (center_x, base_y - hut_height * 1.62),
        ]
        draw.polygon(roof_points, fill=roof, outline=ink, width=outline)
        for index in range(1, 5):
            line_y = base_y - hut_height * (1.0 + 0.105 * index)
            half_width = hut_width * (0.60 - 0.095 * index)
            draw.line(
                (center_x - half_width, line_y, center_x + half_width, line_y),
                fill=mix_color(roof, (0, 0, 0), 0.26),
                width=max(1, outline // 2),
            )
        door = (
            center_x - hut_width * 0.10,
            base_y - hut_height * 0.48,
            center_x + hut_width * 0.10,
            base_y,
        )
        draw.rectangle(door, fill=mix_color(wall, (0, 0, 0), 0.48), outline=ink, width=max(2, outline // 2))
        window = (
            center_x - hut_width * 0.33,
            base_y - hut_height * 0.74,
            center_x - hut_width * 0.20,
            base_y - hut_height * 0.56,
        )
        draw.rectangle(window, fill=accent, outline=ink, width=max(2, outline // 2))
        draw.line(
            (center_x - hut_width * 0.52, base_y - hut_height, center_x + hut_width * 0.52, base_y - hut_height),
            fill=ink,
            width=max(2, int(hut_height * 0.045)),
        )
        for side in (-1, 1):
            post_x = center_x + side * hut_width * 0.56
            draw.line(
                (post_x, base_y - hut_height * 0.10, post_x, base_y + hut_height * 0.02),
                fill=ink,
                width=max(2, outline),
            )

    def _draw_palm(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        palm_height: float,
        trunk: tuple[int, int, int],
        leaf: tuple[int, int, int],
    ) -> None:
        ink = mix_color(trunk, (0, 0, 0), 0.62)
        outline = max(2, int(palm_height * 0.010))
        top_y = base_y - palm_height * 0.72
        trunk_width = max(2, int(palm_height * 0.035))
        draw.line(
            (center_x, base_y, center_x + palm_height * 0.03, top_y),
            fill=ink,
            width=trunk_width + outline * 2,
        )
        draw.line(
            (center_x, base_y, center_x + palm_height * 0.03, top_y),
            fill=trunk,
            width=trunk_width,
        )
        for index in range(7):
            angle = math.radians(-160 + index * 27)
            length = palm_height * (0.25 + 0.04 * (index % 3))
            end_x = center_x + math.cos(angle) * length
            end_y = top_y + math.sin(angle) * length * 0.55
            leaf_width = max(2, int(palm_height * 0.018))
            draw.line(
                (center_x, top_y, end_x, end_y),
                fill=ink,
                width=leaf_width + outline * 2,
            )
            draw.line(
                (center_x, top_y, end_x, end_y),
                fill=leaf,
                width=leaf_width,
            )
            draw.line(
                (end_x, end_y, end_x + math.cos(angle + 0.9) * length * 0.35, end_y + math.sin(angle + 0.9) * length * 0.22),
                fill=ink,
                width=max(2, int(palm_height * 0.010) + outline),
            )
            draw.line(
                (end_x, end_y, end_x + math.cos(angle + 0.9) * length * 0.35, end_y + math.sin(angle + 0.9) * length * 0.22),
                fill=leaf,
                width=max(1, int(palm_height * 0.010)),
            )
        for side in (-1, 1):
            coconut_x = center_x + side * palm_height * 0.035
            coconut_y = top_y + palm_height * 0.035
            radius = palm_height * 0.025
            draw.ellipse(
                (
                    coconut_x - radius,
                    coconut_y - radius,
                    coconut_x + radius,
                    coconut_y + radius,
                ),
                fill=mix_color(trunk, (0, 0, 0), 0.25),
                outline=ink,
                width=max(1, outline),
            )

    def _draw_bottle(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        bottle_width: float,
        bottle_height: float,
        body: tuple[int, int, int],
        cap: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        ink = mix_color(body, (0, 0, 0), 0.58)
        outline = max(1, int(bottle_width * 0.10))
        draw.rounded_rectangle(
            (
                center_x - bottle_width / 2,
                base_y - bottle_height * 0.68,
                center_x + bottle_width / 2,
                base_y,
            ),
            radius=bottle_width * 0.16,
            fill=body,
            outline=ink,
            width=outline,
        )
        draw.rectangle(
            (
                center_x - bottle_width * 0.23,
                base_y - bottle_height,
                center_x + bottle_width * 0.23,
                base_y - bottle_height * 0.64,
            ),
            fill=cap,
            outline=ink,
            width=outline,
        )
        draw.rectangle(
            (
                center_x - bottle_width * 0.36,
                base_y - bottle_height * 0.49,
                center_x + bottle_width * 0.36,
                base_y - bottle_height * 0.24,
            ),
            fill=mix_color(body, (255, 255, 255), 0.55),
        )

    def _draw_eye_chart(
        self,
        draw: ImageDraw.ImageDraw,
        x: float,
        y: float,
        chart_width: float,
        chart_height: float,
        board: tuple[int, int, int],
        ink: tuple[int, int, int],
    ) -> None:
        draw.rounded_rectangle(
            (x, y, x + chart_width, y + chart_height),
            radius=chart_width * 0.02,
            fill=board,
            outline=mix_color(board, (0, 0, 0), 0.28),
            width=max(1, int(chart_width * 0.01)),
        )
        for row, count in enumerate((1, 2, 3, 4, 5)):
            letter_size = chart_height * (0.070 - row * 0.006)
            row_width = count * letter_size * 1.55
            start_x = x + (chart_width - row_width) / 2
            row_y = y + chart_height * (0.075 + row * 0.155)
            line_width = max(1, int(letter_size * 0.16))
            for column in range(count):
                letter_x = start_x + column * letter_size * 1.55
                draw.line((letter_x, row_y, letter_x, row_y + letter_size), fill=ink, width=line_width)
                draw.line((letter_x, row_y, letter_x + letter_size * 0.78, row_y), fill=ink, width=line_width)
                draw.line((letter_x, row_y + letter_size * 0.50, letter_x + letter_size * 0.64, row_y + letter_size * 0.50), fill=ink, width=line_width)
                draw.line((letter_x, row_y + letter_size, letter_x + letter_size * 0.78, row_y + letter_size), fill=ink, width=line_width)

    def _draw_fridge(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        fridge_width: float,
        fridge_height: float,
        body: tuple[int, int, int],
        interior: tuple[int, int, int],
        accent: tuple[int, int, int],
    ) -> None:
        left = center_x - fridge_width / 2
        top = base_y - fridge_height
        right = center_x + fridge_width / 2
        ink = mix_color(body, (0, 0, 0), 0.62)
        outline = max(2, int(fridge_width * 0.022))
        draw.rounded_rectangle(
            (left, top, right, base_y),
            radius=fridge_width * 0.035,
            fill=body,
            outline=ink,
            width=outline,
        )
        draw.rounded_rectangle(
            (left + fridge_width * 0.035, top + fridge_height * 0.055, right - fridge_width * 0.035, base_y - fridge_height * 0.06),
            radius=fridge_width * 0.025,
            fill=interior,
            outline=ink,
            width=max(2, outline // 2),
        )
        draw.rectangle(
            (left + fridge_width * 0.035, top + fridge_height * 0.36, right - fridge_width * 0.035, top + fridge_height * 0.385),
            fill=mix_color(body, (0, 0, 0), 0.18),
        )
        draw.rectangle(
            (left + fridge_width * 0.035, top + fridge_height * 0.64, right - fridge_width * 0.035, top + fridge_height * 0.665),
            fill=mix_color(body, (0, 0, 0), 0.18),
        )
        for index in range(4):
            bottle_x = left + fridge_width * (0.14 + index * 0.19)
            bottle_h = fridge_height * (0.10 + 0.035 * (index % 2))
            self._draw_bottle(
                draw,
                bottle_x,
                top + fridge_height * 0.62,
                fridge_width * 0.055,
                bottle_h,
                mix_color(accent, (255, 255, 255), 0.20 + 0.15 * index),
                accent,
            )
        draw.polygon(
            [
                (left, top + fridge_height * 0.07),
                (left - fridge_width * 0.13, top + fridge_height * 0.14),
                (left - fridge_width * 0.13, base_y - fridge_height * 0.08),
                (left, base_y - fridge_height * 0.02),
            ],
            fill=mix_color(body, (0, 0, 0), 0.08),
            outline=mix_color(body, (0, 0, 0), 0.24),
        )
        draw.line(
            (left - fridge_width * 0.10, top + fridge_height * 0.24, left - fridge_width * 0.10, base_y - fridge_height * 0.16),
            fill=mix_color(body, (0, 0, 0), 0.38),
            width=max(2, int(fridge_width * 0.030)),
        )

    def _draw_speech_bubble(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        center_y: float,
        bubble_width: float,
        bubble_height: float,
        fill: tuple[int, int, int],
        ink: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        left = center_x - bubble_width / 2
        top = center_y - bubble_height / 2
        right = center_x + bubble_width / 2
        bottom = center_y + bubble_height / 2
        draw.rounded_rectangle(
            (left, top, right, bottom),
            radius=bubble_height * 0.42,
            fill=fill,
            outline=ink,
            width=max(1, int(bubble_height * 0.07)),
        )
        draw.polygon(
            [
                (center_x - bubble_width * 0.16, bottom - bubble_height * 0.08),
                (center_x - bubble_width * 0.02, bottom + bubble_height * 0.30),
                (center_x + bubble_width * 0.10, bottom - bubble_height * 0.04),
            ],
            fill=fill,
            outline=ink,
        )
        for index in range(3):
            dot_x = center_x + (index - 1) * bubble_width * 0.18
            draw.ellipse(
                (
                    dot_x - bubble_height * 0.075,
                    center_y - bubble_height * 0.075,
                    dot_x + bubble_height * 0.075,
                    center_y + bubble_height * 0.075,
                ),
                fill=ink,
            )

    def _draw_plough(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        plough_size: float,
        wood: tuple[int, int, int],
        metal: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        draw.line(
            (center_x - plough_size * 0.54, base_y, center_x + plough_size * 0.50, base_y - plough_size * 0.20),
            fill=wood,
            width=max(2, int(plough_size * 0.055)),
        )
        draw.line(
            (center_x - plough_size * 0.20, base_y, center_x - plough_size * 0.20, base_y - plough_size * 0.58),
            fill=wood,
            width=max(2, int(plough_size * 0.050)),
        )
        draw.polygon(
            [
                (center_x + plough_size * 0.38, base_y - plough_size * 0.13),
                (center_x + plough_size * 0.62, base_y - plough_size * 0.05),
                (center_x + plough_size * 0.50, base_y + plough_size * 0.12),
                (center_x + plough_size * 0.31, base_y + plough_size * 0.04),
            ],
            fill=metal,
        )

    def _draw_fridge_man(
        self,
        draw: ImageDraw.ImageDraw,
        fridge_center_x: float,
        fridge_base_y: float,
        fridge_width: float,
        fridge_height: float,
        skin: tuple[int, int, int],
        shirt: tuple[int, int, int],
        lower: tuple[int, int, int],
        turban: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        body_x = fridge_center_x - fridge_width * 0.66
        body_height = fridge_height * 0.78
        self._draw_person(
            draw,
            body_x,
            fridge_base_y,
            body_height,
            skin,
            shirt,
            lower,
            turban=None,
            moustache=True,
            show_head=False,
        )
        head_x = fridge_center_x + fridge_width * 0.01
        head_y = fridge_base_y - fridge_height * 0.55
        head_radius = body_height * 0.155
        ink = (26, 22, 20)
        outline = max(2, int(round(body_height * 0.010)))
        arm_width = max(2, int(round(body_height * 0.026)))
        for start, end in (
            (
                (
                    body_x + body_height * 0.06,
                    fridge_base_y - body_height * 0.68,
                    head_x - head_radius * 0.55,
                    head_y + head_radius * 0.72,
                ),
                (
                    body_x + body_height * 0.06,
                    fridge_base_y - body_height * 0.68,
                    head_x - head_radius * 0.55,
                    head_y + head_radius * 0.72,
                ),
            ),
            (
                (
                    body_x + body_height * 0.055,
                    fridge_base_y - body_height * 0.62,
                    fridge_center_x - fridge_width * 0.02,
                    fridge_base_y - fridge_height * 0.42,
                ),
                (
                    body_x + body_height * 0.055,
                    fridge_base_y - body_height * 0.62,
                    fridge_center_x - fridge_width * 0.02,
                    fridge_base_y - fridge_height * 0.42,
                ),
            ),
        ):
            draw.line(start, fill=ink, width=arm_width + outline * 2)
            draw.line(end, fill=skin, width=arm_width)
        self._draw_face(
            draw,
            head_x,
            head_y,
            head_radius,
            skin,
            hair=(42, 30, 24),
            turban=turban,
            mouth="neutral",
            moustache=True,
            ink=ink,
            outline=outline,
        )

    def _draw_silhouette(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        figure_height: float,
        color: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        ink = mix_color(color, (0, 0, 0), 0.42)
        outline = max(1, int(figure_height * 0.020))
        head_radius = figure_height * 0.13
        head_y = base_y - figure_height * 0.86
        draw.ellipse(
            (
                center_x - head_radius,
                head_y - head_radius,
                center_x + head_radius,
                head_y + head_radius,
            ),
            fill=color,
            outline=ink,
            width=outline,
        )
        draw.polygon(
            [
                (center_x - head_radius * 1.55, base_y - figure_height * 0.62),
                (center_x + head_radius * 1.55, base_y - figure_height * 0.62),
                (center_x + head_radius * 1.85, base_y - figure_height * 0.18),
                (center_x - head_radius * 1.85, base_y - figure_height * 0.18),
            ],
            fill=color,
            outline=ink,
            width=outline,
        )
        for side in (-1, 1):
            draw.line(
                (
                    center_x + side * head_radius * 0.55,
                    base_y - figure_height * 0.18,
                    center_x + side * head_radius * 0.80,
                    base_y,
                ),
                fill=color,
                width=max(2, int(figure_height * 0.075)),
            )
        spear_x = center_x + head_radius * 2.55
        draw.line(
            (spear_x, base_y, spear_x, base_y - figure_height * 1.12),
            fill=ink,
            width=max(2, int(figure_height * 0.030)),
        )
        draw.polygon(
            [
                (spear_x, base_y - figure_height * 1.18),
                (spear_x - figure_height * 0.035, base_y - figure_height * 1.06),
                (spear_x + figure_height * 0.035, base_y - figure_height * 1.06),
            ],
            fill=mix_color(color, (255, 255, 255), 0.20),
            outline=ink,
        )

    def _draw_thread_ball(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        radius: float,
        thread: tuple[int, int, int],
        iron: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        ink = (26, 22, 20)
        outline = max(2, int(radius * 0.065))
        draw.ellipse(
            (
                center_x - radius * 0.94,
                base_y - radius * 0.10,
                center_x + radius * 0.94,
                base_y + radius * 0.18,
            ),
            fill=mix_color(iron, (0, 0, 0), 0.55),
        )
        draw.ellipse(
            (
                center_x - radius,
                base_y - radius,
                center_x + radius,
                base_y + radius,
            ),
            fill=iron,
            outline=ink,
            width=outline,
        )
        draw.ellipse(
            (
                center_x - radius * 0.62,
                base_y - radius * 0.62,
                center_x - radius * 0.10,
                base_y - radius * 0.10,
            ),
            fill=mix_color(iron, (255, 255, 255), 0.35),
        )
        for index in range(5):
            inset = radius * (0.12 + index * 0.12)
            draw.arc(
                (
                    center_x - radius + inset,
                    base_y - radius + inset * 0.35,
                    center_x + radius - inset,
                    base_y + radius - inset * 0.35,
                ),
                198,
                342,
                fill=thread,
                width=max(2, int(radius * 0.055)),
            )
        for index in range(3):
            inset = radius * (0.34 + index * 0.16)
            draw.arc(
                (
                    center_x - radius * 0.72 + inset * 0.20,
                    base_y - radius + inset * 0.30,
                    center_x + radius * 0.72 - inset * 0.20,
                    base_y + radius - inset * 0.30,
                ),
                82,
                278,
                fill=thread,
                width=max(2, int(radius * 0.050)),
            )
        draw.ellipse(
            (
                center_x - radius * 0.12,
                base_y - radius * 0.92,
                center_x + radius * 0.12,
                base_y - radius * 0.68,
            ),
            fill=thread,
            outline=ink,
            width=max(1, outline // 2),
        )

    def _draw_campfire(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        size: float,
    ) -> None:
        ink = (38, 24, 18)
        draw.ellipse(
            (
                center_x - size * 0.72,
                base_y - size * 0.16,
                center_x + size * 0.72,
                base_y + size * 0.18,
            ),
            fill=mix_color((214, 104, 42), (0, 0, 0), 0.45),
        )
        for side in (-1, 1):
            draw.line(
                (
                    center_x + side * size * 0.55,
                    base_y - size * 0.05,
                    center_x - side * size * 0.30,
                    base_y - size * 0.30,
                ),
                fill=ink,
                width=max(3, int(size * 0.12)),
            )
        flames = (
            ((-0.28, 0.02), (-0.02, -0.92), (0.24, 0.02)),
            ((-0.10, 0.02), (0.10, -1.20), (0.38, 0.02)),
            ((-0.48, 0.02), (-0.22, -0.70), (0.06, 0.02)),
        )
        for index, flame in enumerate(flames):
            points = [
                (center_x + point[0] * size, base_y + point[1] * size)
                for point in flame
            ]
            color = mix_color((255, 196, 72), (255, 88, 34), 0.20 + index * 0.18)
            draw.polygon(points, fill=color, outline=ink, width=max(1, int(size * 0.035)))
        for index in range(6):
            spark_x = center_x + size * (-0.45 + index * 0.18)
            spark_y = base_y - size * (0.85 + (index % 3) * 0.16)
            draw.ellipse(
                (
                    spark_x - size * 0.035,
                    spark_y - size * 0.035,
                    spark_x + size * 0.035,
                    spark_y + size * 0.035,
                ),
                fill=(255, 224, 132),
            )

    def _draw_tent(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        tent_width: float,
        tent_height: float,
        fabric: tuple[int, int, int],
        accent: tuple[int, int, int],
    ) -> None:
        ink = mix_color(fabric, (0, 0, 0), 0.55)
        outline = max(2, int(tent_width * 0.030))
        draw.polygon(
            [
                (center_x - tent_width * 0.56, base_y),
                (center_x, base_y - tent_height),
                (center_x + tent_width * 0.56, base_y),
            ],
            fill=fabric,
            outline=ink,
            width=outline,
        )
        draw.polygon(
            [
                (center_x - tent_width * 0.17, base_y),
                (center_x, base_y - tent_height * 0.58),
                (center_x + tent_width * 0.17, base_y),
            ],
            fill=mix_color(fabric, (0, 0, 0), 0.46),
            outline=ink,
            width=max(2, outline // 2),
        )
        draw.line(
            (
                center_x,
                base_y - tent_height,
                center_x,
                base_y - tent_height * 0.60,
            ),
            fill=accent,
            width=max(1, outline // 2),
        )
        for side in (-1, 1):
            draw.line(
                (
                    center_x + side * tent_width * 0.52,
                    base_y - tent_height * 0.06,
                    center_x + side * tent_width * 0.70,
                    base_y,
                ),
                fill=ink,
                width=max(1, outline // 2),
            )

    def _draw_powder_keg(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        keg_width: float,
        keg_height: float,
        wood: tuple[int, int, int],
        metal: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        ink = (26, 22, 20)
        outline = max(2, int(keg_width * 0.055))
        draw.rounded_rectangle(
            (
                center_x - keg_width * 0.50,
                base_y - keg_height,
                center_x + keg_width * 0.50,
                base_y,
            ),
            radius=keg_width * 0.10,
            fill=wood,
            outline=ink,
            width=outline,
        )
        for amount in (0.18, 0.50, 0.82):
            band_y = base_y - keg_height * amount
            draw.line(
                (
                    center_x - keg_width * 0.50,
                    band_y,
                    center_x + keg_width * 0.50,
                    band_y,
                ),
                fill=metal,
                width=max(2, int(keg_width * 0.055)),
            )
        draw.ellipse(
            (
                center_x - keg_width * 0.18,
                base_y - keg_height - keg_width * 0.05,
                center_x + keg_width * 0.18,
                base_y - keg_height + keg_width * 0.10,
            ),
            fill=mix_color(wood, (255, 255, 255), 0.16),
            outline=ink,
            width=max(1, outline // 2),
        )
        fuse_end = (center_x + keg_width * 0.44, base_y - keg_height * 0.94)
        draw.line(
            (
                center_x + keg_width * 0.16,
                base_y - keg_height * 0.96,
                fuse_end[0],
                fuse_end[1],
            ),
            fill=(214, 180, 110),
            width=max(2, int(keg_width * 0.035)),
        )
        draw.ellipse(
            (
                fuse_end[0] - keg_width * 0.055,
                fuse_end[1] - keg_width * 0.055,
                fuse_end[0] + keg_width * 0.055,
                fuse_end[1] + keg_width * 0.055,
            ),
            fill=(255, 226, 92),
            outline=(255, 104, 32),
            width=max(1, int(keg_width * 0.020)),
        )

    def _draw_coffee_cup(
        self,
        draw: ImageDraw.ImageDraw,
        center_x: float,
        base_y: float,
        cup_width: float,
        cup_height: float,
        cup: tuple[int, int, int],
        steam: tuple[int, int, int],
    ) -> None:
        if self._background_only:
            return
        ink = (26, 22, 20)
        outline = max(2, int(cup_width * 0.10))
        draw.rounded_rectangle(
            (
                center_x - cup_width * 0.50,
                base_y - cup_height,
                center_x + cup_width * 0.50,
                base_y,
            ),
            radius=cup_width * 0.12,
            fill=cup,
            outline=ink,
            width=outline,
        )
        draw.arc(
            (
                center_x + cup_width * 0.40,
                base_y - cup_height * 0.78,
                center_x + cup_width * 0.90,
                base_y - cup_height * 0.20,
            ),
            270,
            90,
            fill=ink,
            width=max(2, outline),
        )
        for index, offset in enumerate((-0.18, 0.0, 0.18)):
            steam_x = center_x + cup_width * offset
            top_y = base_y - cup_height * (1.15 + index * 0.10)
            draw.arc(
                (
                    steam_x - cup_width * 0.12,
                    top_y,
                    steam_x + cup_width * 0.12,
                    top_y + cup_height * 0.38,
                ),
                200,
                340,
                fill=steam,
                width=max(1, int(cup_width * 0.045)),
            )

    def _draw_city_gate(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 51))
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed, coverage=0.22)
        image = self._add_glow(
            image,
            (width * 0.72, height * 0.26),
            width * 0.22,
            palette["accent"],
            strength=0.55,
        )
        draw = ImageDraw.Draw(image)
        sun_radius = width * 0.045
        draw.ellipse(
            (
                width * 0.72 - sun_radius,
                height * 0.26 - sun_radius,
                width * 0.72 + sun_radius,
                height * 0.26 + sun_radius,
            ),
            fill=mix_color(palette["accent"], (255, 255, 255), 0.30),
        )
        image = self._draw_clouds(
            image,
            seed,
            height * 0.33,
            mix_color(palette["horizon"], (255, 255, 255), 0.32),
        )
        image = self._draw_mountains(
            image,
            seed + 1,
            height * 0.54,
            height * 0.090,
            mix_color(palette["sky_mid"], palette["ground"], 0.52),
            mix_color(palette["horizon"], palette["accent"], 0.28),
        )
        image = self._draw_mountains(
            image,
            seed + 2,
            height * 0.60,
            height * 0.070,
            mix_color(palette["ground"], palette["mid"], 0.56),
            mix_color(palette["accent"], palette["mid"], 0.36),
        )
        draw = ImageDraw.Draw(image)
        horizon_y = height * 0.62
        draw.rectangle(
            (0, horizon_y, width, height),
            fill=mix_color(palette["ground"], palette["mid"], 0.28),
        )
        draw.polygon(
            [
                (width * 0.44, horizon_y),
                (width * 0.56, horizon_y),
                (width * 0.72, height),
                (width * 0.28, height),
            ],
            fill=mix_color(palette["mid"], palette["horizon"], 0.18),
        )
        ink = (26, 22, 20)
        outline = max(2, int(width * 0.005))
        wall_left = width * 0.11
        wall_right = width * 0.89
        wall_top = height * 0.36
        wall_base = height * 0.70
        wall = mix_color(palette["horizon"], palette["ground"], 0.42)
        wall_dark = mix_color(wall, (0, 0, 0), 0.18)
        draw.rectangle(
            (wall_left, wall_top, wall_right, wall_base),
            fill=wall,
            outline=ink,
            width=outline,
        )
        for row in range(4):
            line_y = wall_top + (wall_base - wall_top) * (row + 1) / 5.0
            draw.line(
                (wall_left, line_y, wall_right, line_y),
                fill=mix_color(wall, (0, 0, 0), 0.16),
                width=max(1, outline // 2),
            )
            offset = 0.0 if row % 2 == 0 else width * 0.055
            brick_x = wall_left + offset
            while brick_x < wall_right:
                draw.line(
                    (brick_x, line_y - (wall_base - wall_top) / 5.0, brick_x, line_y),
                    fill=mix_color(wall, (0, 0, 0), 0.12),
                    width=max(1, outline // 2),
                )
                brick_x += width * 0.110
        for index in range(9):
            merlon_x = wall_left + (wall_right - wall_left) * index / 8.0
            draw.rectangle(
                (
                    merlon_x - width * 0.022,
                    wall_top - height * 0.030,
                    merlon_x + width * 0.022,
                    wall_top,
                ),
                fill=wall_dark,
                outline=ink,
                width=max(1, outline // 2),
            )
        gate_width = width * 0.21
        gate_top = wall_top + height * 0.10
        gate_color = mix_color(palette["sky_top"], (0, 0, 0), 0.52)
        draw.rounded_rectangle(
            (
                width * 0.50 - gate_width * 0.50,
                gate_top,
                width * 0.50 + gate_width * 0.50,
                wall_base,
            ),
            radius=gate_width * 0.42,
            fill=gate_color,
            outline=ink,
            width=outline,
        )
        draw.rounded_rectangle(
            (
                width * 0.50 - gate_width * 0.36,
                gate_top + height * 0.035,
                width * 0.50 + gate_width * 0.36,
                wall_base - height * 0.010,
            ),
            radius=gate_width * 0.30,
            fill=mix_color(gate_color, palette["ground"], 0.20),
            outline=mix_color(gate_color, (255, 255, 255), 0.12),
            width=max(1, outline // 2),
        )
        for side in (-1, 1):
            torch_x = width * 0.50 + side * gate_width * 0.72
            torch_y = wall_top + height * 0.15
            draw.line(
                (torch_x, torch_y, torch_x, torch_y + height * 0.060),
                fill=ink,
                width=max(2, int(width * 0.006)),
            )
            draw.ellipse(
                (
                    torch_x - width * 0.020,
                    torch_y - height * 0.020,
                    torch_x + width * 0.020,
                    torch_y + height * 0.020,
                ),
                fill=(255, 188, 68),
                outline=(255, 96, 32),
                width=max(1, outline // 2),
            )
        enemy_color = mix_color(palette["sky_top"], (0, 0, 0), 0.30)
        for index, person_x in enumerate((0.28, 0.37, 0.46, 0.56, 0.66, 0.75)):
            self._draw_silhouette(
                draw,
                width * person_x,
                height * 0.695 + height * 0.004 * (index % 2),
                height * 0.078,
                enemy_color,
            )
        thread = (246, 196, 64)
        iron = mix_color(palette["sky_top"], palette["mid"], 0.34)
        ball_x = width * 0.55
        ball_base = height * 0.81
        ball_radius = width * 0.105
        hero_x = width * 0.32
        hero_base = height * 0.84
        hero_height = height * 0.235
        draw.line(
            (
                hero_x + width * 0.050,
                hero_base - hero_height * 0.52,
                ball_x - ball_radius * 0.50,
                ball_base - ball_radius * 0.22,
            ),
            fill=thread,
            width=max(3, int(width * 0.008)),
        )
        self._draw_thread_ball(draw, ball_x, ball_base, ball_radius, thread, iron)
        self._draw_person(
            draw,
            hero_x,
            hero_base,
            hero_height,
            (196, 142, 92),
            mix_color(palette["accent"], (255, 255, 255), 0.12),
            mix_color(palette["ground"], palette["mid"], 0.50),
            turban=(238, 230, 204),
            mouth="neutral",
        )
        return image

    def _draw_tent_scene(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        image = self._gradient_base(palette)
        image = self._add_glow(
            image,
            (width * 0.50, height * 0.31),
            width * 0.20,
            palette["accent"],
            strength=0.55,
        )
        draw = ImageDraw.Draw(image)
        fabric = mix_color(palette["sky_mid"], palette["ground"], 0.36)
        fabric_dark = mix_color(fabric, (0, 0, 0), 0.24)
        ink = mix_color(fabric, (0, 0, 0), 0.58)
        outline = max(2, int(width * 0.005))
        draw.polygon(
            [
                (0, 0),
                (width, 0),
                (width * 0.88, height * 0.68),
                (width * 0.12, height * 0.68),
            ],
            fill=fabric,
            outline=ink,
            width=outline,
        )
        for seam_x in (0.22, 0.42, 0.62, 0.82):
            draw.line(
                (width * seam_x, 0, width * (0.50 + (seam_x - 0.50) * 0.78), height * 0.68),
                fill=mix_color(fabric, (0, 0, 0), 0.16),
                width=max(1, outline // 2),
            )
        draw.polygon(
            [
                (width * 0.50, 0),
                (width * 0.12, height * 0.68),
                (width * 0.26, height * 0.68),
            ],
            fill=fabric_dark,
            outline=ink,
            width=max(1, outline // 2),
        )
        draw.polygon(
            [
                (width * 0.50, 0),
                (width * 0.74, height * 0.68),
                (width * 0.88, height * 0.68),
            ],
            fill=fabric_dark,
            outline=ink,
            width=max(1, outline // 2),
        )
        draw.rectangle(
            (0, height * 0.66, width, height),
            fill=mix_color(palette["ground"], palette["mid"], 0.30),
        )
        table_top = height * 0.62
        wood = mix_color(palette["ground"], palette["horizon"], 0.30)
        draw.rectangle(
            (width * 0.20, table_top, width * 0.80, table_top + height * 0.035),
            fill=wood,
            outline=ink,
            width=outline,
        )
        for leg_x in (0.24, 0.76):
            draw.rectangle(
                (width * leg_x, table_top + height * 0.03, width * (leg_x + 0.035), height * 0.82),
                fill=mix_color(wood, (0, 0, 0), 0.24),
                outline=ink,
                width=max(1, outline // 2),
            )
        lantern_x = width * 0.50
        lantern_y = height * 0.26
        draw.line(
            (lantern_x, 0, lantern_x, lantern_y),
            fill=ink,
            width=max(2, int(width * 0.005)),
        )
        draw.rounded_rectangle(
            (
                lantern_x - width * 0.055,
                lantern_y,
                lantern_x + width * 0.055,
                lantern_y + height * 0.075,
            ),
            radius=width * 0.020,
            fill=mix_color(palette["accent"], (255, 255, 255), 0.18),
            outline=ink,
            width=outline,
        )
        thread = (246, 196, 64)
        iron = mix_color(palette["ground"], palette["sky_top"], 0.42)
        ball_x = width * 0.38
        ball_base = height * 0.615
        ball_radius = width * 0.080
        self._draw_thread_ball(draw, ball_x, ball_base, ball_radius, thread, iron)
        hero_x = width * 0.27
        hero_base = height * 0.76
        hero_height = height * 0.220
        draw.line(
            (
                hero_x + width * 0.045,
                hero_base - hero_height * 0.50,
                ball_x - ball_radius * 0.70,
                ball_base - ball_radius * 0.20,
            ),
            fill=thread,
            width=max(3, int(width * 0.007)),
        )
        self._draw_person(
            draw,
            hero_x,
            hero_base,
            hero_height,
            (196, 142, 92),
            mix_color(palette["accent"], (255, 255, 255), 0.12),
            mix_color(palette["ground"], palette["mid"], 0.50),
            turban=(238, 230, 204),
            mouth="neutral",
        )
        commander_x = width * 0.70
        commander_base = height * 0.77
        commander_height = height * 0.255
        self._draw_person(
            draw,
            commander_x,
            commander_base,
            commander_height,
            mix_color((196, 142, 92), palette["horizon"], 0.08),
            mix_color(palette["accent"], palette["ground"], 0.30),
            mix_color(palette["ground"], (0, 0, 0), 0.22),
            coat=mix_color(palette["accent"], palette["ground"], 0.44),
            mouth="frown",
            moustache=True,
        )
        draw.line(
            (
                commander_x + width * 0.070,
                commander_base - commander_height * 0.62,
                commander_x + width * 0.145,
                commander_base - commander_height * 0.50,
            ),
            fill=ink,
            width=max(3, int(width * 0.009)),
        )
        draw.line(
            (
                commander_x + width * 0.145,
                commander_base - commander_height * 0.50,
                commander_x + width * 0.120,
                commander_base - commander_height * 0.34,
            ),
            fill=ink,
            width=max(3, int(width * 0.009)),
        )
        return image

    def _draw_camp(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 61))
        variant = str(scene.get("variant", "sneak")).lower()
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed, coverage=0.62)
        image = self._add_glow(
            image,
            (width * 0.72, height * 0.23),
            width * 0.16,
            palette["accent"],
            strength=0.38,
        )
        image = self._draw_clouds(
            image,
            seed,
            height * 0.32,
            mix_color(palette["sky_mid"], palette["sky_top"], 0.35),
        )
        image = self._draw_mountains(
            image,
            seed + 1,
            height * 0.58,
            height * 0.095,
            mix_color(palette["sky_mid"], palette["ground"], 0.56),
            mix_color(palette["horizon"], palette["accent"], 0.22),
        )
        draw = ImageDraw.Draw(image)
        horizon_y = height * 0.62
        draw.rectangle(
            (0, horizon_y, width, height),
            fill=mix_color(palette["ground"], palette["mid"], 0.26),
        )
        ground = mix_color(palette["ground"], palette["mid"], 0.34)
        draw.ellipse(
            (
                width * 0.22,
                height * 0.70,
                width * 0.78,
                height * 0.92,
            ),
            fill=ground,
        )
        tent_fabric = mix_color(palette["sky_mid"], palette["ground"], 0.42)
        self._draw_tent(draw, width * 0.19, height * 0.70, width * 0.22, height * 0.17, tent_fabric, palette["accent"])
        self._draw_tent(draw, width * 0.82, height * 0.72, width * 0.19, height * 0.15, tent_fabric, palette["accent"])
        image = self._add_glow(
            image,
            (width * 0.55, height * 0.69),
            width * 0.20,
            palette["accent"],
            strength=0.62,
        )
        draw = ImageDraw.Draw(image)
        self._draw_campfire(draw, width * 0.55, height * 0.71, width * 0.055)
        thread = (246, 196, 64)
        iron = mix_color(palette["sky_top"], palette["mid"], 0.32)
        skin = (196, 142, 92)
        turban = (238, 230, 204)
        if variant == "greed":
            ball_x = width * 0.42
            ball_base = height * 0.735
            ball_radius = width * 0.090
            self._draw_thread_ball(draw, ball_x, ball_base, ball_radius, thread, iron)
            draw.line(
                (
                    ball_x + ball_radius * 0.82,
                    ball_base - ball_radius * 0.18,
                    width * 0.55,
                    ball_base - height * 0.030,
                ),
                fill=thread,
                width=max(3, int(width * 0.009)),
            )
            for coin_x, coin_y, size in (
                (0.24, 0.755, 0.030),
                (0.29, 0.765, 0.026),
                (0.72, 0.750, 0.032),
                (0.78, 0.762, 0.027),
            ):
                for index in range(3):
                    draw.ellipse(
                        (
                            width * (coin_x + index * 0.014) - width * size * 0.50,
                            height * coin_y - height * size * 0.22,
                            width * (coin_x + index * 0.014) + width * size * 0.50,
                            height * coin_y + height * size * 0.22,
                        ),
                        fill=(255, 204, 72),
                        outline=(126, 82, 18),
                        width=max(1, int(width * 0.002)),
                    )
            self._draw_person(
                draw,
                width * 0.62,
                height * 0.80,
                height * 0.215,
                skin,
                mix_color(palette["horizon"], palette["accent"], 0.26),
                mix_color(palette["ground"], (0, 0, 0), 0.18),
                mouth="laugh",
            )
            for person_x, person_h, mouth in (
                (0.30, 0.225, "neutral"),
                (0.80, 0.235, "frown"),
            ):
                self._draw_person(
                    draw,
                    width * person_x,
                    height * 0.755,
                    height * person_h,
                    mix_color(skin, palette["horizon"], 0.06),
                    mix_color(palette["mid"], palette["ground"], 0.38),
                    mix_color(palette["ground"], (0, 0, 0), 0.22),
                    mouth=mouth,
                )
        elif variant == "reveal":
            ball_x = width * 0.47
            ball_base = height * 0.735
            ball_radius = width * 0.095
            self._draw_thread_ball(draw, ball_x, ball_base, ball_radius, thread, iron)
            self._draw_powder_keg(
                draw,
                ball_x,
                ball_base - ball_radius * 0.10,
                width * 0.160,
                height * 0.205,
                mix_color(palette["ground"], palette["horizon"], 0.30),
                (120, 86, 44),
            )
            draw.line(
                (
                    ball_x + ball_radius * 0.76,
                    ball_base - ball_radius * 0.22,
                    width * 0.61,
                    height * 0.690,
                ),
                fill=thread,
                width=max(3, int(width * 0.010)),
            )
            self._draw_person(
                draw,
                width * 0.66,
                height * 0.80,
                height * 0.245,
                mix_color(skin, palette["horizon"], 0.06),
                mix_color(palette["accent"], palette["ground"], 0.32),
                mix_color(palette["ground"], (0, 0, 0), 0.22),
                mouth="frown",
                moustache=True,
            )
            for person_x, person_h in ((0.87, 0.205),):
                self._draw_person(
                    draw,
                    width * person_x,
                    height * 0.755,
                    height * person_h,
                    skin,
                    mix_color(palette["mid"], palette["ground"], 0.38),
                    mix_color(palette["ground"], (0, 0, 0), 0.22),
                    mouth="surprised",
                )
        else:
            ball_x = width * 0.44
            ball_base = height * 0.735
            ball_radius = width * 0.085
            self._draw_thread_ball(draw, ball_x, ball_base, ball_radius, thread, iron)
            draw.line(
                (
                    ball_x - ball_radius * 0.88,
                    ball_base - ball_radius * 0.12,
                    width * 0.23,
                    height * 0.735,
                ),
                fill=thread,
                width=max(3, int(width * 0.008)),
            )
            self._draw_person(
                draw,
                width * 0.17,
                height * 0.78,
                height * 0.205,
                skin,
                mix_color(palette["accent"], (255, 255, 255), 0.10),
                mix_color(palette["ground"], palette["mid"], 0.48),
                turban=turban,
                mouth="laugh",
            )
            for person_x, person_h, mouth in (
                (0.62, 0.150, "surprised"),
                (0.72, 0.145, "neutral"),
            ):
                self._draw_person(
                    draw,
                    width * person_x,
                    height * 0.735,
                    height * person_h,
                    mix_color(skin, palette["horizon"], 0.05),
                    mix_color(palette["mid"], palette["ground"], 0.40),
                    mix_color(palette["ground"], (0, 0, 0), 0.22),
                    mouth=mouth,
                )
        return image

    def _draw_explosion(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 71))
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed, coverage=0.40)
        image = self._add_glow(
            image,
            (width * 0.50, height * 0.56),
            width * 0.54,
            palette["accent"],
            strength=0.90,
        )
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (0, height * 0.68, width, height),
            fill=mix_color(palette["ground"], palette["mid"], 0.24),
        )
        smoke = mix_color(palette["sky_top"], palette["horizon"], 0.24)
        for index, (smoke_x, smoke_y, smoke_w, smoke_h) in enumerate(
            (
                (0.24, 0.40, 0.30, 0.22),
                (0.45, 0.30, 0.38, 0.26),
                (0.68, 0.42, 0.30, 0.20),
                (0.36, 0.55, 0.34, 0.22),
                (0.62, 0.57, 0.32, 0.20),
            )
        ):
            draw.ellipse(
                (
                    width * (smoke_x - smoke_w * 0.50),
                    height * (smoke_y - smoke_h * 0.50),
                    width * (smoke_x + smoke_w * 0.50),
                    height * (smoke_y + smoke_h * 0.50),
                ),
                fill=mix_color(smoke, (0, 0, 0), 0.18 + index * 0.03),
            )
        for index, (burst_x, burst_y, burst_w, burst_h) in enumerate(
            (
                (0.50, 0.54, 0.46, 0.34),
                (0.36, 0.50, 0.24, 0.20),
                (0.64, 0.49, 0.25, 0.21),
                (0.50, 0.42, 0.20, 0.18),
            )
        ):
            draw.ellipse(
                (
                    width * (burst_x - burst_w * 0.50),
                    height * (burst_y - burst_h * 0.50),
                    width * (burst_x + burst_w * 0.50),
                    height * (burst_y + burst_h * 0.50),
                ),
                fill=mix_color((255, 154, 44), (255, 238, 150), 0.35 + index * 0.12),
            )
        for index in range(18):
            angle = index * 0.35
            start_x = width * 0.50 + math.cos(angle) * width * 0.10
            start_y = height * 0.55 + math.sin(angle) * height * 0.06
            end_x = width * 0.50 + math.cos(angle) * width * (0.20 + (index % 4) * 0.04)
            end_y = height * 0.55 + math.sin(angle) * height * (0.12 + (index % 3) * 0.03)
            draw.line(
                (start_x, start_y, end_x, end_y),
                fill=mix_color((255, 218, 120), (255, 80, 30), 0.30),
                width=max(2, int(width * 0.006)),
            )
        for index, person_x in enumerate((0.28, 0.48, 0.68)):
            person_base = height * (0.70 + 0.015 * (index % 2))
            draw.polygon(
                [
                    (width * person_x - width * 0.030, person_base),
                    (width * person_x - width * 0.010, person_base - height * 0.090),
                    (width * person_x + width * 0.035, person_base - height * 0.060),
                    (width * person_x + width * 0.045, person_base),
                ],
                fill=mix_color(palette["sky_top"], (0, 0, 0), 0.28),
                outline=(26, 22, 20),
            )
            draw.ellipse(
                (
                    width * person_x - width * 0.025,
                    person_base - height * 0.135,
                    width * person_x + width * 0.025,
                    person_base - height * 0.085,
                ),
                fill=mix_color(palette["sky_top"], (0, 0, 0), 0.28),
                outline=(26, 22, 20),
            )
        for index in range(12):
            debris_x = width * (0.16 + (index * 0.061) % 0.68)
            debris_y = height * (0.28 + (index % 4) * 0.060)
            debris_size = width * (0.010 + (index % 3) * 0.006)
            draw.line(
                (
                    debris_x,
                    debris_y,
                    debris_x + width * (0.030 if index % 2 else -0.030),
                    debris_y + height * 0.035,
                ),
                fill=mix_color(palette["horizon"], (0, 0, 0), 0.30),
                width=max(1, int(debris_size)),
            )
        return image

    def _draw_hill(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 81))
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed, coverage=0.70)
        image = self._add_glow(
            image,
            (width * 0.76, height * 0.24),
            width * 0.18,
            palette["accent"],
            strength=0.42,
        )
        draw = ImageDraw.Draw(image)
        moon_radius = width * 0.048
        draw.ellipse(
            (
                width * 0.76 - moon_radius,
                height * 0.24 - moon_radius,
                width * 0.76 + moon_radius,
                height * 0.24 + moon_radius,
            ),
            fill=mix_color(palette["accent"], (255, 255, 255), 0.42),
        )
        draw.ellipse(
            (
                width * 0.78 - moon_radius * 0.80,
                height * 0.22 - moon_radius * 0.80,
                width * 0.78 + moon_radius * 0.80,
                height * 0.22 + moon_radius * 0.80,
            ),
            fill=mix_color(palette["sky_top"], palette["sky_mid"], 0.30),
        )
        image = self._draw_mountains(
            image,
            seed + 1,
            height * 0.60,
            height * 0.10,
            mix_color(palette["sky_mid"], palette["ground"], 0.52),
            mix_color(palette["horizon"], palette["accent"], 0.22),
        )
        image = self._draw_mountains(
            image,
            seed + 2,
            height * 0.66,
            height * 0.075,
            mix_color(palette["ground"], palette["mid"], 0.58),
            mix_color(palette["accent"], palette["mid"], 0.30),
        )
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (0, height * 0.66, width, height),
            fill=mix_color(palette["ground"], palette["mid"], 0.26),
        )
        draw.polygon(
            [
                (0, height * 0.84),
                (width * 0.22, height * 0.72),
                (width * 0.50, height * 0.80),
                (width * 0.78, height * 0.70),
                (width, height * 0.82),
                (width, height),
                (0, height),
            ],
            fill=mix_color(palette["ground"], (0, 0, 0), 0.18),
            outline=mix_color(palette["ground"], (0, 0, 0), 0.45),
            width=max(2, int(width * 0.005)),
        )
        image = self._add_glow(
            image,
            (width * 0.34, height * 0.68),
            width * 0.10,
            (255, 154, 64),
            strength=0.55,
        )
        draw = ImageDraw.Draw(image)
        for index, (smoke_x, smoke_y, smoke_size) in enumerate(
            (
                (0.32, 0.64, 0.028),
                (0.36, 0.60, 0.022),
                (0.29, 0.58, 0.018),
            )
        ):
            draw.ellipse(
                (
                    width * (smoke_x - smoke_size),
                    height * (smoke_y - smoke_size),
                    width * (smoke_x + smoke_size),
                    height * (smoke_y + smoke_size),
                ),
                fill=mix_color(palette["sky_mid"], palette["horizon"], 0.28),
            )
        draw.polygon(
            [
                (width * 0.34 - width * 0.045, height * 0.72),
                (width * 0.34 - width * 0.020, height * 0.67),
                (width * 0.34 + width * 0.025, height * 0.69),
                (width * 0.34 + width * 0.045, height * 0.72),
            ],
            fill=(255, 138, 54),
            outline=(120, 48, 24),
            width=max(1, int(width * 0.003)),
        )
        thread = (246, 196, 64)
        hero_x = width * 0.50
        hero_base = height * 0.84
        hero_height = height * 0.235
        self._draw_coffee_cup(
            draw,
            width * 0.61,
            height * 0.735,
            width * 0.085,
            height * 0.075,
            (238, 230, 204),
            mix_color(palette["accent"], (255, 255, 255), 0.30),
        )
        self._draw_person(
            draw,
            hero_x,
            hero_base,
            hero_height,
            (196, 142, 92),
            mix_color(palette["accent"], (255, 255, 255), 0.12),
            mix_color(palette["ground"], palette["mid"], 0.50),
            turban=(238, 230, 204),
            mouth="laugh",
        )
        draw.line(
            (
                hero_x + width * 0.045,
                hero_base - hero_height * 0.52,
                width * 0.59,
                height * 0.735,
            ),
            fill=(196, 142, 92),
            width=max(3, int(width * 0.008)),
        )
        draw.line(
            (
                hero_x - width * 0.045,
                hero_base - hero_height * 0.52,
                width * 0.41,
                height * 0.735,
            ),
            fill=(196, 142, 92),
            width=max(3, int(width * 0.008)),
        )
        return image

    def _draw_village(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 21))
        variant = str(scene.get("variant", "intro")).lower()
        image = self._gradient_base(palette)
        if variant == "blur":
            image = self._draw_stars(image, seed)
        image = self._add_glow(
            image,
            (width * 0.68, height * 0.27),
            width * 0.18,
            palette["accent"],
            strength=0.50,
        )
        draw = ImageDraw.Draw(image)
        sun_radius = width * 0.040
        draw.ellipse(
            (
                width * 0.68 - sun_radius,
                height * 0.27 - sun_radius,
                width * 0.68 + sun_radius,
                height * 0.27 + sun_radius,
            ),
            fill=mix_color(palette["accent"], (255, 255, 255), 0.32),
        )
        image = self._draw_clouds(image, seed, height * 0.30, mix_color(palette["horizon"], (255, 255, 255), 0.40))
        image = self._draw_mountains(
            image,
            seed + 1,
            height * 0.52,
            height * 0.090,
            mix_color(palette["sky_mid"], palette["ground"], 0.55),
            mix_color(palette["horizon"], palette["accent"], 0.25),
        )
        image = self._draw_mountains(
            image,
            seed + 2,
            height * 0.575,
            height * 0.070,
            mix_color(palette["ground"], palette["mid"], 0.55),
            mix_color(palette["accent"], palette["mid"], 0.40),
        )
        draw = ImageDraw.Draw(image)
        horizon_y = height * 0.58
        draw.rectangle((0, horizon_y, width, height), fill=mix_color(palette["ground"], palette["mid"], 0.28))
        for row in range(8):
            band_y = horizon_y + (height - horizon_y) * (row / 8.0) ** 1.15
            band_color = mix_color(
                mix_color(palette["ground"], palette["mid"], 0.30),
                palette["horizon"],
                0.08 + 0.025 * (row % 2),
            )
            draw.rectangle((0, band_y, width, height), fill=band_color)
        for index in range(9):
            line_x = width * (0.04 + index * 0.115)
            draw.line(
                (line_x, horizon_y + height * 0.015, line_x + width * 0.035, height),
                fill=mix_color(palette["ground"], palette["mid"], 0.48),
                width=1,
            )
        path_color = mix_color(palette["horizon"], palette["ground"], 0.56)
        draw.polygon(
            [
                (width * 0.43, horizon_y),
                (width * 0.57, horizon_y),
                (width * 0.78, height),
                (width * 0.22, height),
            ],
            fill=path_color,
            outline=mix_color(path_color, (0, 0, 0), 0.32),
            width=max(2, int(width * 0.004)),
        )
        draw.polygon(
            [
                (width * 0.46, horizon_y),
                (width * 0.54, horizon_y),
                (width * 0.68, height),
                (width * 0.32, height),
            ],
            fill=mix_color(path_color, palette["accent"], 0.10),
        )
        rng = random.Random(seed + 41)
        grass_color = mix_color(palette["ground"], palette["mid"], 0.55)
        for _ in range(110):
            grass_x = rng.uniform(0.0, width)
            grass_y = rng.uniform(horizon_y + height * 0.02, height * 0.96)
            grass_height = rng.uniform(height * 0.006, height * 0.022)
            draw.line(
                (
                    grass_x,
                    grass_y,
                    grass_x + rng.uniform(-grass_height * 0.35, grass_height * 0.35),
                    grass_y - grass_height,
                ),
                fill=grass_color,
                width=max(1, int(height * 0.0015)),
            )
        fence_color = mix_color(palette["ground"], (0, 0, 0), 0.28)
        for index in range(12):
            fence_x = width * (0.035 + index * 0.086)
            fence_y = height * (0.700 + 0.012 * (index % 3))
            draw.line(
                (fence_x, fence_y, fence_x, fence_y + height * 0.038),
                fill=fence_color,
                width=max(2, int(width * 0.004)),
            )
            draw.line(
                (fence_x, fence_y + height * 0.010, fence_x + width * 0.086, fence_y + height * 0.010),
                fill=fence_color,
                width=max(2, int(width * 0.003)),
            )
        for side in (-1, 1):
            bush_x = width * (0.07 if side < 0 else 0.93)
            bush_y = height * 0.875
            bush_width = width * 0.16
            bush_height = height * 0.070
            draw.ellipse(
                (
                    bush_x - bush_width / 2,
                    bush_y - bush_height / 2,
                    bush_x + bush_width / 2,
                    bush_y + bush_height / 2,
                ),
                fill=mix_color(palette["ground"], palette["mid"], 0.38),
                outline=mix_color(palette["ground"], (0, 0, 0), 0.55),
                width=max(2, int(width * 0.004)),
            )
        wall = mix_color(palette["horizon"], palette["ground"], 0.38)
        roof = mix_color(palette["ground"], palette["mid"], 0.55)
        self._draw_hut(draw, width * 0.30, height * 0.635, width * 0.090, height * 0.070, wall, roof, palette["accent"])
        self._draw_hut(draw, width * 0.70, height * 0.655, width * 0.100, height * 0.078, wall, roof, palette["accent"])
        self._draw_palm(
            draw,
            width * 0.24,
            height * 0.68,
            height * 0.16,
            mix_color(palette["ground"], (0, 0, 0), 0.20),
            mix_color(palette["mid"], palette["ground"], 0.35),
        )
        self._draw_palm(
            draw,
            width * 0.76,
            height * 0.69,
            height * 0.17,
            mix_color(palette["ground"], (0, 0, 0), 0.20),
            mix_color(palette["mid"], palette["ground"], 0.35),
        )
        skin = (196, 142, 92)
        farmer_shirt = mix_color(palette["mid"], palette["horizon"], 0.25)
        farmer_lower = mix_color(palette["ground"], palette["horizon"], 0.18)
        friend_shirt = mix_color(palette["sky_mid"], palette["water"], 0.40)
        friend_lower = mix_color(palette["ground"], palette["mid"], 0.55)
        turban = (238, 230, 204)
        if variant == "work":
            self._draw_plough(draw, width * 0.30, height * 0.70, width * 0.11, mix_color(palette["ground"], (0, 0, 0), 0.12), palette["accent"])
            self._draw_person(
                draw,
                width * 0.45,
                height * 0.70,
                height * 0.215,
                skin,
                farmer_shirt,
                farmer_lower,
                turban=turban,
                moustache=True,
                mouth="neutral",
            )
        elif variant == "gossip":
            for index, person_x in enumerate((0.34, 0.50, 0.66)):
                self._draw_person(
                    draw,
                    width * person_x,
                    height * 0.70,
                    height * (0.185 if index != 1 else 0.205),
                    skin if index != 1 else mix_color(skin, palette["horizon"], 0.08),
                    farmer_shirt if index != 1 else friend_shirt,
                    farmer_lower if index != 1 else friend_lower,
                    turban=turban if index == 1 else None,
                    moustache=index == 1,
                    mouth="surprised" if index == 1 else "neutral",
                )
            self._draw_speech_bubble(draw, width * 0.34, height * 0.58, width * 0.085, height * 0.045, (246, 238, 214), (54, 42, 32))
            self._draw_speech_bubble(draw, width * 0.52, height * 0.54, width * 0.075, height * 0.040, (246, 238, 214), (54, 42, 32))
            self._draw_speech_bubble(draw, width * 0.70, height * 0.60, width * 0.080, height * 0.042, (246, 238, 214), (54, 42, 32))
        else:
            self._draw_person(
                draw,
                width * 0.42,
                height * 0.70,
                height * 0.210,
                skin,
                farmer_shirt,
                farmer_lower,
                turban=turban,
                moustache=True,
                mouth="neutral",
            )
            self._draw_person(
                draw,
                width * 0.58,
                height * 0.70,
                height * 0.200,
                mix_color(skin, palette["horizon"], 0.08),
                friend_shirt,
                friend_lower,
                mouth="neutral",
            )
        return image

    def _draw_clinic(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        image = self._gradient_base(palette)
        draw = ImageDraw.Draw(image)
        wall_top = mix_color(palette["sky_mid"], palette["horizon"], 0.22)
        wall_bottom = mix_color(palette["sky_top"], palette["sky_mid"], 0.40)
        draw.rectangle((0, 0, width, height * 0.65), fill=wall_top)
        draw.rectangle((0, height * 0.65, width, height), fill=mix_color(palette["ground"], palette["mid"], 0.35))
        for panel_x in (0.20, 0.40, 0.60, 0.80):
            draw.line((width * panel_x, 0, width * panel_x, height * 0.65), fill=mix_color(wall_top, wall_bottom, 0.45), width=1)
        draw.rectangle((0, height * 0.62, width, height * 0.645), fill=mix_color(wall_bottom, palette["ground"], 0.40))
        window_x0, window_y0 = width * 0.26, height * 0.26
        window_x1, window_y1 = width * 0.42, height * 0.42
        draw.rectangle((window_x0, window_y0, window_x1, window_y1), fill=mix_color(palette["horizon"], (255, 255, 255), 0.18))
        draw.rectangle(
            (window_x0, window_y0, window_x1, window_y1),
            outline=mix_color(palette["ground"], (0, 0, 0), 0.14),
            width=max(2, int(width * 0.006)),
        )
        draw.line(((window_x0 + window_x1) / 2, window_y0, (window_x0 + window_x1) / 2, window_y1), fill=mix_color(palette["ground"], (0, 0, 0), 0.14), width=2)
        draw.line((window_x0, (window_y0 + window_y1) / 2, window_x1, (window_y0 + window_y1) / 2), fill=mix_color(palette["ground"], (0, 0, 0), 0.14), width=2)
        for index in range(5):
            town_x = window_x0 + (window_x1 - window_x0) * (0.10 + index * 0.18)
            town_h = (window_y1 - window_y0) * (0.10 + 0.035 * (index % 3))
            draw.rectangle(
                (town_x, window_y1 - town_h, town_x + (window_x1 - window_x0) * 0.10, window_y1),
                fill=mix_color(palette["sky_mid"], palette["ground"], 0.45),
            )
        self._draw_eye_chart(
            draw,
            width * 0.50,
            height * 0.24,
            width * 0.26,
            height * 0.20,
            mix_color(palette["horizon"], (255, 255, 255), 0.55),
            mix_color(palette["ground"], (0, 0, 0), 0.25),
        )
        skin = (196, 142, 92)
        coat = (238, 234, 220)
        doctor_shirt = mix_color(palette["sky_mid"], (255, 255, 255), 0.20)
        doctor_lower = mix_color(palette["ground"], palette["mid"], 0.45)
        patient_shirt = mix_color(palette["mid"], palette["horizon"], 0.25)
        patient_lower = mix_color(palette["ground"], palette["horizon"], 0.18)
        self._draw_person(
            draw,
            width * 0.34,
            height * 0.66,
            height * 0.225,
            skin,
            patient_shirt,
            patient_lower,
            turban=(238, 230, 204),
            moustache=True,
            mouth="neutral",
        )
        self._draw_person(
            draw,
            width * 0.65,
            height * 0.60,
            height * 0.235,
            mix_color(skin, palette["horizon"], 0.06),
            doctor_shirt,
            doctor_lower,
            coat=coat,
            mouth="neutral",
        )
        desk_top = height * 0.625
        ink = mix_color(palette["ground"], (0, 0, 0), 0.58)
        outline = max(2, int(width * 0.005))
        draw.rounded_rectangle(
            (width * 0.12, desk_top, width * 0.88, desk_top + height * 0.055),
            radius=height * 0.015,
            fill=mix_color(palette["horizon"], palette["ground"], 0.42),
            outline=ink,
            width=outline,
        )
        draw.rectangle(
            (width * 0.16, desk_top + height * 0.045, width * 0.84, height * 0.78),
            fill=mix_color(palette["ground"], palette["mid"], 0.58),
            outline=ink,
            width=outline,
        )
        self._draw_bottle(
            draw,
            width * 0.49,
            desk_top + height * 0.050,
            width * 0.030,
            height * 0.055,
            mix_color(palette["water"], (255, 255, 255), 0.30),
            mix_color(palette["accent"], (255, 255, 255), 0.20),
        )
        return image

    def _draw_kitchen(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        image = self._gradient_base(palette)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, width, height * 0.66), fill=mix_color(palette["sky_top"], palette["sky_mid"], 0.35))
        draw.rectangle((0, height * 0.66, width, height), fill=mix_color(palette["ground"], palette["mid"], 0.30))
        draw.rectangle(
            (width * 0.32, height * 0.30, width * 0.48, height * 0.46),
            fill=mix_color(palette["horizon"], (255, 255, 255), 0.18),
            outline=mix_color(palette["ground"], (0, 0, 0), 0.15),
            width=max(2, int(width * 0.005)),
        )
        draw.line((width * 0.40, height * 0.30, width * 0.40, height * 0.46), fill=mix_color(palette["ground"], (0, 0, 0), 0.15), width=2)
        ink = mix_color(palette["ground"], (0, 0, 0), 0.58)
        outline = max(2, int(width * 0.004))
        draw.rectangle(
            (width * 0.18, height * 0.68, width * 0.44, height * 0.72),
            fill=mix_color(palette["horizon"], palette["ground"], 0.40),
            outline=ink,
            width=outline,
        )
        draw.rectangle(
            (width * 0.21, height * 0.72, width * 0.24, height * 0.86),
            fill=mix_color(palette["ground"], (0, 0, 0), 0.20),
            outline=ink,
            width=outline,
        )
        draw.rectangle(
            (width * 0.38, height * 0.72, width * 0.41, height * 0.86),
            fill=mix_color(palette["ground"], (0, 0, 0), 0.20),
            outline=ink,
            width=outline,
        )
        self._draw_bottle(
            draw,
            width * 0.31,
            height * 0.685,
            width * 0.035,
            height * 0.060,
            mix_color(palette["water"], (255, 255, 255), 0.28),
            palette["accent"],
        )
        image = self._add_glow(image, (width * 0.62, height * 0.55), width * 0.22, (232, 246, 224), strength=0.38)
        draw = ImageDraw.Draw(image)
        fridge_x = width * 0.62
        fridge_base = height * 0.80
        fridge_width = width * 0.24
        fridge_height = height * 0.46
        draw.ellipse(
            (
                fridge_x - fridge_width * 0.62,
                fridge_base - fridge_height * 0.035,
                fridge_x + fridge_width * 0.62,
                fridge_base + fridge_height * 0.035,
            ),
            fill=mix_color(palette["ground"], (0, 0, 0), 0.58),
        )
        self._draw_fridge(
            draw,
            fridge_x,
            fridge_base,
            fridge_width,
            fridge_height,
            mix_color(palette["horizon"], palette["ground"], 0.24),
            mix_color(palette["horizon"], (255, 255, 255), 0.18),
            palette["accent"],
        )
        skin = (196, 142, 92)
        self._draw_fridge_man(
            draw,
            fridge_x,
            fridge_base,
            fridge_width,
            fridge_height,
            skin,
            mix_color(palette["mid"], palette["accent"], 0.35),
            mix_color(palette["ground"], palette["horizon"], 0.16),
            (238, 230, 204),
        )
        self._draw_person(
            draw,
            width * 0.35,
            height * 0.70,
            height * 0.205,
            mix_color(skin, palette["horizon"], 0.08),
            mix_color(palette["sky_mid"], palette["water"], 0.40),
            mix_color(palette["ground"], palette["mid"], 0.55),
            mouth="laugh",
        )
        return image

    def _draw_terrain(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 3))
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed)
        image = self._add_glow(
            image,
            (width * 0.66, height * 0.29),
            width * 0.20,
            palette["accent"],
            strength=0.55,
        )
        draw = ImageDraw.Draw(image)
        sun_radius = width * 0.045
        draw.ellipse(
            (
                width * 0.66 - sun_radius,
                height * 0.29 - sun_radius,
                width * 0.66 + sun_radius,
                height * 0.29 + sun_radius,
            ),
            fill=mix_color(palette["accent"], (255, 255, 255), 0.28),
        )
        image = self._draw_clouds(image, seed, height * 0.38, mix_color(palette["horizon"], (255, 255, 255), 0.35))
        image = self._draw_mountains(
            image,
            seed + 1,
            height * 0.615,
            height * 0.11,
            mix_color(palette["sky_mid"], palette["ground"], 0.55),
            mix_color(palette["horizon"], palette["accent"], 0.3),
        )
        image = self._draw_mountains(
            image,
            seed + 2,
            height * 0.655,
            height * 0.085,
            mix_color(palette["ground"], palette["mid"], 0.55),
            mix_color(palette["accent"], palette["mid"], 0.4),
        )

        draw = ImageDraw.Draw(image)
        horizon_y = height * 0.66
        draw.polygon(
            [(0, horizon_y), (width, horizon_y), (width, height), (0, height)],
            fill=mix_color(palette["ground"], palette["mid"], 0.25),
        )
        draw.polygon(
            [
                (width * 0.50, horizon_y),
                (width * 0.16, height),
                (width * 0.84, height),
            ],
            fill=mix_color(palette["mid"], palette["accent"], 0.20),
        )
        draw.polygon(
            [
                (width * 0.50, horizon_y),
                (width * 0.23, height),
                (width * 0.77, height),
            ],
            fill=mix_color(palette["mid"], palette["horizon"], 0.12),
        )

        rng = random.Random(seed + 33)
        for row in range(24):
            depth = (row + 1) / 24.0
            y = horizon_y + (height - horizon_y) * (depth ** 1.55) * 0.95
            spread = width * (0.08 + 0.32 * depth)
            stone_width = width * (0.010 + 0.040 * depth)
            stone_height = stone_width * rng.uniform(0.22, 0.42)
            count = max(1, int(1 + depth * 3.0))
            for _ in range(count):
                x = width * 0.50 + rng.uniform(-spread, spread)
                tone = rng.uniform(0.18, 0.42)
                stone_color = mix_color(
                    mix_color(palette["mid"], palette["ground"], 0.45),
                    palette["horizon"],
                    tone,
                )
                draw.ellipse(
                    (
                        x - stone_width / 2,
                        y - stone_height / 2,
                        x + stone_width / 2,
                        y + stone_height / 2,
                    ),
                    fill=stone_color,
                )

        self._draw_pagoda(
            draw,
            width * 0.34,
            height * 0.70,
            height * 0.20,
            mix_color(palette["ground"], palette["sky_top"], 0.45),
            palette["accent"],
            seed + 10,
        )
        self._draw_pagoda(
            draw,
            width * 0.66,
            height * 0.69,
            height * 0.16,
            mix_color(palette["ground"], palette["sky_top"], 0.40),
            palette["accent"],
            seed + 11,
        )

        for center_x, base_y, size in (
            (width * 0.36, height * 0.66, width * 0.035),
            (width * 0.64, height * 0.64, width * 0.028),
        ):
            image = self._add_glow(image, (center_x, base_y), size * 4.2, palette["accent"], strength=0.55)
            draw = ImageDraw.Draw(image)
            draw.rectangle(
                (center_x - size * 0.45, base_y - size * 0.8, center_x + size * 0.45, base_y + size * 0.3),
                fill=mix_color(palette["accent"], (255, 255, 255), 0.25),
            )
            draw.line(
                (center_x, base_y - size * 0.8, center_x, base_y - size * 1.5),
                fill=palette["ground"],
                width=max(1, int(size * 0.12)),
            )

        return image

    def _draw_ship(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 5))
        image = self._gradient_base(palette)
        image = self._draw_stars(image, seed)
        image = self._add_glow(
            image,
            (width * 0.68, height * 0.25),
            width * 0.21,
            palette["accent"],
            strength=0.50,
        )
        draw = ImageDraw.Draw(image)
        moon_radius = width * 0.040
        draw.ellipse(
            (
                width * 0.68 - moon_radius,
                height * 0.25 - moon_radius,
                width * 0.68 + moon_radius,
                height * 0.25 + moon_radius,
            ),
            fill=mix_color(palette["accent"], (255, 255, 255), 0.55),
        )
        image = self._draw_clouds(image, seed, height * 0.40, mix_color(palette["horizon"], (255, 255, 255), 0.3))

        draw = ImageDraw.Draw(image)
        horizon_y = height * 0.57
        draw.rectangle((0, horizon_y, width, height), fill=palette["water"])
        draw.polygon(
            [(0, horizon_y), (width, horizon_y), (width, height), (0, height)],
            fill=mix_color(palette["water"], palette["sky_top"], 0.10),
        )
        distance_water = mix_color(palette["water"], palette["horizon"], 0.18)
        for index in range(30):
            y = horizon_y + (height - horizon_y) * (index / 30.0) ** 1.7
            alpha = 35 + int(35 * (1.0 - index / 30.0))
            line_width = 1 + index // 8
            draw.line(
                (width * 0.06, y, width * 0.94, y),
                fill=mix_color(distance_water, palette["water"], 1.0 - alpha / 255.0),
                width=line_width,
            )

        for index in range(18):
            y = horizon_y + (height - horizon_y) * (index / 18.0) ** 1.25
            x_center = width * 0.68 + (index % 3 - 1) * width * 0.012
            length = width * (0.02 + 0.055 * (index / 18.0))
            draw.line(
                (x_center - length / 2, y, x_center + length / 2, y),
                fill=mix_color(palette["water"], palette["accent"], 0.38),
                width=max(1, int(width * 0.0025)),
            )

        hull_center_x = width * 0.50
        hull_center_y = height * 0.615
        hull_width = width * 0.34
        hull_height = height * 0.045
        reflection = mix_color(palette["water"], palette["ground"], 0.25)
        draw.polygon(
            [
                (hull_center_x - hull_width * 0.52, hull_center_y + hull_height * 1.1),
                (hull_center_x + hull_width * 0.52, hull_center_y + hull_height * 1.1),
                (hull_center_x + hull_width * 0.30, hull_center_y + hull_height * 2.6),
                (hull_center_x - hull_width * 0.30, hull_center_y + hull_height * 2.6),
            ],
            fill=reflection,
        )
        draw.polygon(
            [
                (hull_center_x - hull_width * 0.55, hull_center_y - hull_height * 0.1),
                (hull_center_x + hull_width * 0.55, hull_center_y - hull_height * 0.1),
                (hull_center_x + hull_width * 0.38, hull_center_y + hull_height),
                (hull_center_x - hull_width * 0.38, hull_center_y + hull_height),
            ],
            fill=mix_color(palette["ground"], palette["mid"], 0.45),
        )
        draw.line(
            (hull_center_x - hull_width * 0.5, hull_center_y + hull_height * 0.35, hull_center_x + hull_width * 0.5, hull_center_y + hull_height * 0.35),
            fill=palette["accent"],
            width=max(1, int(width * 0.003)),
        )

        mast_color = mix_color(palette["ground"], (255, 255, 255), 0.15)
        sail_color = mix_color(palette["horizon"], palette["accent"], 0.38)
        sail_shadow = mix_color(sail_color, palette["ground"], 0.40)
        mast_offsets = (-0.20, 0.02, 0.23)
        mast_heights = (0.26, 0.36, 0.24)
        for index, (offset, mast_height) in enumerate(zip(mast_offsets, mast_heights)):
            mast_x = hull_center_x + hull_width * offset
            mast_top = hull_center_y - height * mast_height
            draw.line(
                (mast_x, hull_center_y + hull_height * 0.2, mast_x, mast_top),
                fill=mast_color,
                width=max(2, int(width * 0.005)),
            )
            sail_width = hull_width * (0.23 if index != 1 else 0.28)
            sail_bottom = hull_center_y - height * 0.035
            sail_top = mast_top + height * 0.03
            draw.polygon(
                [
                    (mast_x + width * 0.004, sail_top),
                    (mast_x + sail_width, sail_bottom),
                    (mast_x + width * 0.004, sail_bottom),
                ],
                fill=sail_color,
            )
            draw.polygon(
                [
                    (mast_x + width * 0.004, sail_top),
                    (mast_x + sail_width * 0.55, sail_bottom),
                    (mast_x + width * 0.004, sail_bottom),
                ],
                fill=sail_shadow,
            )
            draw.line(
                (mast_x + width * 0.004, sail_top, mast_x + sail_width, sail_bottom),
                fill=mix_color(palette["ground"], palette["accent"], 0.35),
                width=max(1, int(width * 0.002)),
            )

        flag_x = hull_center_x + hull_width * 0.23
        flag_y = hull_center_y - height * mast_heights[2] + height * 0.01
        draw.polygon(
            [
                (flag_x, flag_y),
                (flag_x + width * 0.05, flag_y + height * 0.012),
                (flag_x, flag_y + height * 0.032),
            ],
            fill=palette["accent"],
        )

        for center_x, center_y, size in (
            (hull_center_x - hull_width * 0.22, hull_center_y + hull_height * 0.15, width * 0.022),
            (hull_center_x + hull_width * 0.19, hull_center_y + hull_height * 0.15, width * 0.018),
        ):
            image = self._add_glow(image, (center_x, center_y), size * 5.0, palette["accent"], strength=0.8)
            draw = ImageDraw.Draw(image)
            draw.ellipse(
                (center_x - size, center_y - size, center_x + size, center_y + size),
                fill=mix_color(palette["accent"], (255, 255, 255), 0.4),
            )

        return image

    def _draw_map(self, scene: dict[str, Any]) -> Image.Image:
        palette = self._palette(scene)
        width, height = self.world_size
        seed = int(scene.get("seed", 9))
        image = self._gradient_base(palette)
        rng = np.random.default_rng(seed)

        texture = rng.normal(0.0, 7.0, (height // 8, width // 8)).astype(np.float32)
        texture_image = Image.fromarray(
            np.clip(texture + 128.0, 0, 255).astype(np.uint8),
            mode="L",
        ).resize((width, height), Image.Resampling.BICUBIC)
        texture_array = np.asarray(texture_image).astype(np.float32) - 128.0
        image_array = np.asarray(image).astype(np.float32)
        image_array += texture_array[:, :, None] * 0.08
        image = Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), mode="RGB")

        grid_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        grid_draw = ImageDraw.Draw(grid_layer)
        grid_color = (*mix_color(palette["horizon"], palette["ground"], 0.10), 34)
        step = max(24, int(width / 12))
        for x in range(0, width, step):
            grid_draw.line((x, 0, x, height), fill=grid_color, width=1)
        for y in range(0, height, step):
            grid_draw.line((0, y, width, y), fill=grid_color, width=1)
        image = Image.alpha_composite(image.convert("RGBA"), grid_layer).convert("RGB")
        draw = ImageDraw.Draw(image)

        coast_color = mix_color(palette["water"], palette["horizon"], 0.66)
        for index in range(4):
            island_x = width * (0.30 + 0.035 * index)
            island_y = height * (0.40 + 0.055 * index)
            island_radius = width * (0.020 + 0.005 * (index % 2))
            draw.ellipse(
                (
                    island_x - island_radius,
                    island_y - island_radius * 0.6,
                    island_x + island_radius,
                    island_y + island_radius * 0.6,
                ),
                fill=coast_color,
            )
        for index in range(3):
            island_x = width * (0.66 + 0.035 * index)
            island_y = height * (0.72 - 0.02 * index)
            island_radius = width * (0.018 + 0.006 * (index % 2))
            draw.ellipse(
                (
                    island_x - island_radius,
                    island_y - island_radius * 0.6,
                    island_x + island_radius,
                    island_y + island_radius * 0.6,
                ),
                fill=coast_color,
            )

        route_points = [
            (width * 0.32, height * 0.72),
            (width * 0.38, height * 0.62),
            (width * 0.46, height * 0.56),
            (width * 0.55, height * 0.48),
            (width * 0.63, height * 0.40),
            (width * 0.70, height * 0.33),
        ]
        route_color = palette["accent"]
        for index in range(len(route_points) - 1):
            start_point = route_points[index]
            end_point = route_points[index + 1]
            segments = 14
            for segment in range(segments):
                if segment % 2:
                    continue
                start_amount = segment / segments
                end_amount = (segment + 1.0) / segments
                draw.line(
                    (
                        start_point[0] + (end_point[0] - start_point[0]) * start_amount,
                        start_point[1] + (end_point[1] - start_point[1]) * start_amount,
                        start_point[0] + (end_point[0] - start_point[0]) * end_amount,
                        start_point[1] + (end_point[1] - start_point[1]) * end_amount,
                    ),
                    fill=route_color,
                    width=max(2, int(width * 0.004)),
                )

        for index, point in enumerate(route_points):
            radius = width * (0.012 if index not in {0, len(route_points) - 1} else 0.018)
            draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=mix_color(palette["accent"], (255, 255, 255), 0.35),
                outline=palette["ground"],
                width=max(1, int(width * 0.002)),
            )

        compass_x = width * 0.50
        compass_y = height * 0.28
        compass_radius = width * 0.065
        draw.ellipse(
            (
                compass_x - compass_radius,
                compass_y - compass_radius,
                compass_x + compass_radius,
                compass_y + compass_radius,
            ),
            outline=mix_color(palette["ground"], palette["horizon"], 0.55),
            width=max(2, int(width * 0.003)),
        )
        for angle in range(0, 360, 45):
            radians = math.radians(angle)
            inner = compass_radius * (0.35 if angle % 90 else 0.16)
            draw.line(
                (
                    compass_x + math.cos(radians) * inner,
                    compass_y + math.sin(radians) * inner,
                    compass_x + math.cos(radians) * compass_radius * 0.82,
                    compass_y + math.sin(radians) * compass_radius * 0.82,
                ),
                fill=mix_color(palette["ground"], palette["horizon"], 0.48),
                width=max(1, int(width * 0.0025)),
            )
        draw.polygon(
            [
                (compass_x, compass_y - compass_radius * 0.70),
                (compass_x - compass_radius * 0.10, compass_y),
                (compass_x + compass_radius * 0.10, compass_y),
            ],
            fill=palette["accent"],
        )

        self._draw_pagoda(
            draw,
            width * 0.38,
            height * 0.48,
            height * 0.12,
            mix_color(palette["ground"], palette["mid"], 0.25),
            palette["accent"],
            seed + 4,
        )
        self._draw_pagoda(
            draw,
            width * 0.62,
            height * 0.34,
            height * 0.10,
            mix_color(palette["ground"], palette["mid"], 0.25),
            palette["accent"],
            seed + 5,
        )

        return image

    def _world_key(self, scene: dict[str, Any]) -> tuple[Any, ...]:
        return (
            str(scene.get("id", "scene")),
            int(scene.get("seed", 0)),
            str(scene.get("environment", "terrain")),
            str(scene.get("variant", "")),
            self.world_size,
            bool(scene.get("background_only")),
        )

    def _scene_world(self, scene: dict[str, Any]) -> Image.Image:
        key = (
            str(scene.get("id", "scene")),
            int(scene.get("seed", 0)),
            str(scene.get("environment", "terrain")),
            str(scene.get("variant", "")),
            self.world_size,
            bool(scene.get("background_only")),
        )
        if key in self._world_cache:
            return self._world_cache[key]
        plate = self._shot_image_path({"image": scene.get("background_image")})
        if plate is not None:
            world = self._cover(Image.open(plate).convert("RGB"), self.world_size)
            self._world_cache[key] = world
            return world
        self._background_only = bool(scene.get("background_only"))
        try:
            return self._build_scene_world(scene, key)
        finally:
            self._background_only = False

    def _build_scene_world(self, scene: dict[str, Any], key: tuple[Any, ...]) -> Image.Image:
        environment = str(scene.get("environment", "terrain")).lower()
        if environment == "whiteboard":
            from src.whiteboard import build_world, schedule

            blank, ops, world = build_world(self.world_size, scene)
            self._wb_parts[key] = (blank, ops, schedule(ops))
            self._world_cache[key] = world
            return world
        if environment == "ship":
            world = self._draw_ship(scene)
        elif environment == "map":
            world = self._draw_map(scene)
        elif environment == "village":
            world = self._draw_village(scene)
        elif environment == "clinic":
            world = self._draw_clinic(scene)
        elif environment == "kitchen":
            world = self._draw_kitchen(scene)
        elif environment == "city_gate":
            world = self._draw_city_gate(scene)
        elif environment == "tent":
            world = self._draw_tent_scene(scene)
        elif environment == "camp":
            world = self._draw_camp(scene)
        elif environment == "explosion":
            world = self._draw_explosion(scene)
        elif environment == "hill":
            world = self._draw_hill(scene)
        else:
            world = self._draw_terrain(scene)
        world = self._painterly_finish(world, int(scene.get("seed", 0)))
        self._world_cache[key] = world
        return world

    def _apply_camera(self, world: Image.Image, camera: CameraState, scene: dict[str, Any]) -> Image.Image:
        width, height = self.width, self.height
        world_width, world_height = world.size
        orbit = math.radians(camera.orbit)
        tilt = math.radians(camera.tilt)
        cos_orbit = math.cos(orbit)
        sin_orbit = math.sin(orbit)
        zoom = max(0.8, camera.zoom)
        perspective = math.tan(tilt) * 0.18
        a = cos_orbit / zoom
        b = (sin_orbit + perspective) / zoom
        d = -sin_orbit / zoom
        e = (cos_orbit / zoom) * (1.0 + math.tan(tilt) * 0.10)
        center_x = camera.x * world_width
        center_y = camera.y * world_height
        c = center_x - a * (width / 2.0) - b * (height / 2.0)
        f = center_y - d * (width / 2.0) - e * (height / 2.0)
        palette = self._palette(scene)
        fill_color = palette.get("sky_top", (6, 24, 38))
        return world.transform(
            (width, height),
            Image.Transform.AFFINE,
            (a, b, c, d, e, f),
            resample=Image.Resampling.BILINEAR,
            fillcolor=fill_color,
        )

    def _particles_for(self, scene: dict[str, Any]) -> list[dict[str, float]]:
        seed = int(scene.get("seed", 1))
        if seed in self._particle_cache:
            return self._particle_cache[seed]
        rng = random.Random(seed * 7919 + 13)
        count = 44 if self.height >= 1400 else 26
        particles: list[dict[str, float]] = []
        for _ in range(count):
            particles.append(
                {
                    "x": rng.random(),
                    "y": rng.random(),
                    "vx": rng.uniform(-0.004, 0.004),
                    "vy": rng.uniform(0.004, 0.016),
                    "size": rng.uniform(0.7, 2.8),
                    "alpha": rng.uniform(35.0, 145.0),
                    "phase": rng.uniform(0.0, math.tau),
                    "frequency": rng.uniform(0.4, 2.2),
                }
            )
        self._particle_cache[seed] = particles
        return particles

    def _vignette_mask(self) -> np.ndarray:
        if self._vignette is not None:
            return self._vignette
        width, height = self.width, self.height
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        normalized_x = (xx - width / 2.0) / (width / 2.0)
        normalized_y = (yy - height / 2.0) / (height / 2.0)
        distance = np.sqrt(normalized_x * normalized_x + normalized_y * normalized_y)
        vignette = 1.0 - 0.20 * np.clip((distance - 0.42) / 0.72, 0.0, 1.0) ** 1.7
        self._vignette = vignette[:, :, None].astype(np.float32)
        return self._vignette

    def _draw_atmosphere(
        self,
        frame: Image.Image,
        scene: dict[str, Any],
        local_time: float,
        global_time: float,
        ai: bool = False,
    ) -> Image.Image:
        if str(scene.get("environment", "")).lower() == "whiteboard":
            return frame  # clean paper: no particles, grading or vignette
        width, height = frame.size
        palette = self._palette(scene)
        accent = palette["accent"]
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        environment = str(scene.get("environment", "terrain")).lower()

        for particle in ([] if ai else self._particles_for(scene)):
            x = ((particle["x"] + particle["vx"] * global_time + 0.008 * math.sin(global_time * particle["frequency"] + particle["phase"])) % 1.0) * width
            y = ((particle["y"] - particle["vy"] * global_time) % 1.0) * height
            radius = particle["size"] * (height / 1920.0)
            pulse = 0.65 + 0.35 * math.sin(global_time * particle["frequency"] * 1.7 + particle["phase"])
            alpha = max(0, min(255, int(particle["alpha"] * pulse)))
            draw.ellipse(
                (x - radius * 2.4, y - radius * 2.4, x + radius * 2.4, y + radius * 2.4),
                fill=(*accent, max(0, alpha // 4)),
            )
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(*accent, alpha),
            )

        if environment == "ship":
            for index in range(18):
                phase = index * 1.37 + global_time * (0.7 + index * 0.03)
                y = height * (0.62 + 0.34 * (index / 18.0)) + math.sin(phase) * height * 0.003
                start_x = width * (0.05 + 0.05 * (index % 3))
                line_width = width * (0.025 + 0.03 * (index / 18.0))
                draw.line(
                    (start_x, y, start_x + line_width, y),
                    fill=(*mix_color(accent, (255, 255, 255), 0.25), 45),
                    width=max(1, int(height * 0.0015)),
                )
        elif environment == "map":
            pulse = (math.sin(global_time * 3.4) + 1.0) / 2.0
            marker_x = width * 0.56
            marker_y = height * 0.49
            radius = width * (0.018 + 0.030 * pulse)
            draw.ellipse(
                (marker_x - radius, marker_y - radius, marker_x + radius, marker_y + radius),
                outline=(*accent, int(150 * (1.0 - pulse))),
                width=max(2, int(width * 0.004)),
            )
        elif environment == "explosion":
            flash = int(235 * math.exp(-local_time / 0.22))
            if flash > 2:
                draw.rectangle((0, 0, width, height), fill=(255, 244, 214, flash))
            for index in range(26):
                fall = (index * 0.137 + local_time * (0.10 + (index % 5) * 0.03)) % 1.0
                x = width * ((index * 0.383 + 0.02 * math.sin(local_time * 2.0 + index)) % 1.0)
                y = height * fall
                radius = max(1.5, height * (0.0018 + 0.0012 * (index % 3)))
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=(255, 170 + (index * 13) % 70, 60, 200),
                )
        elif environment in {"camp", "tent"}:
            flicker = (
                0.5
                + 0.30 * math.sin(global_time * 9.1)
                + 0.20 * math.sin(global_time * 23.7 + 1.3)
            )
            draw.rectangle(
                (0, 0, width, height),
                fill=(255, 150, 60, max(0, int(10 + 12 * flicker))),
            )
            for index in range(10):
                rise = (index * 0.21 + global_time * (0.06 + (index % 4) * 0.02)) % 1.0
                x = width * (0.30 + 0.40 * ((index * 0.317) % 1.0)) + math.sin(global_time * 3.0 + index) * width * 0.02
                y = height * (0.80 - 0.55 * rise)
                radius = max(1.2, height * 0.0016)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=(255, 196, 96, int(190 * (1.0 - rise))),
                )
        elif not ai:
            for index in range(8):
                phase = global_time * 0.5 + index * 0.9
                x = width * (0.18 + 0.64 * ((index * 0.173 + global_time * 0.013) % 1.0))
                y = height * (0.72 + 0.20 * ((index * 0.237 + global_time * 0.021) % 1.0))
                draw.ellipse(
                    (x - 2, y - 2, x + 2, y + 2),
                    fill=(*accent, int(65 + 35 * math.sin(phase))),
                )

        weather = str(scene.get("weather", "")).lower()
        if weather in {"rain", "drizzle", "storm"}:
            self._draw_rain(draw, width, height, global_time, weather)
        else:
            draw.rectangle((0, 0, width, height), fill=(255, 176, 96, 6))
        composited = Image.alpha_composite(frame.convert("RGBA"), overlay)
        array = np.asarray(composited.convert("RGB")).astype(np.float32)
        array *= self._vignette_mask()
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")

    @staticmethod
    def _shot_image_path(shot: dict[str, Any]) -> Path | None:
        """Return the shot's generated image if it exists on disk."""
        source = shot.get("image")
        if not source:
            return None
        path = Path(str(source))
        if not path.is_absolute():
            path = config.PROJECT_ROOT / path
        return path if path.is_file() else None

    @staticmethod
    def _cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
        target_w, target_h = size
        ratio = max(target_w / image.width, target_h / image.height)
        resized = image.resize(
            (max(target_w, round(image.width * ratio)), max(target_h, round(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
        left = (resized.width - target_w) // 2
        top = (resized.height - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))

    def _image_world(self, path: Path) -> Image.Image:
        """Load a generated keyframe, cover-cropped to the camera's world size."""
        key = ("image", str(path), self.width, self.height)
        if key in self._world_cache:
            return self._world_cache[key]
        target_w = int(round(self.width * config.AI_IMAGE_SCALE))
        target_h = int(round(self.height * config.AI_IMAGE_SCALE))
        image = Image.open(path).convert("RGB")
        ratio = max(target_w / image.width, target_h / image.height)
        resized = image.resize(
            (max(target_w, round(image.width * ratio)), max(target_h, round(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
        left = (resized.width - target_w) // 2
        top = (resized.height - target_h) // 2
        world = resized.crop((left, top, left + target_w, top + target_h))
        self._world_cache[key] = world
        return world

    def _draw_rain(self, draw: ImageDraw.ImageDraw, width: int, height: int, time: float, kind: str) -> None:
        """Falling rain streaks with a cool, overcast tint."""
        count = {"drizzle": 70, "rain": 150, "storm": 260}[kind]
        draw.rectangle((0, 0, width, height), fill=(60, 80, 110, 34))
        rng = random.Random(4242)
        length = height * (0.035 if kind != "storm" else 0.05)
        slant = length * 0.22
        line_width = max(1, int(height / 900))
        for index in range(count):
            speed = rng.uniform(1.6, 2.4)
            x0 = rng.random()
            phase = rng.random()
            y = ((phase + time * speed) % 1.15 - 0.1) * height
            x = (x0 * 1.1 - 0.05) * width + (y / height) * slant * 4
            alpha = int(rng.uniform(70, 150))
            draw.line((x, y, x - slant, y + length), fill=(210, 225, 240, alpha), width=line_width)
        if kind == "storm" and int(time * 0.4) % 5 == 0 and (time * 0.4) % 1.0 < 0.06:
            draw.rectangle((0, 0, width, height), fill=(235, 240, 255, 90))

    def render_frame(self, timestamp: float) -> Image.Image:
        """Render one timestamp as an RGB Pillow image."""
        scene, local_time = self._scene_at(timestamp)
        image_path = None
        if scene.get("shots"):
            shot, _, _, _ = self._shot_at(scene, local_time)
            image_path = self._shot_image_path(shot)
        if image_path is not None:
            world = self._image_world(image_path)
        else:
            world = self._scene_world(scene)
        camera = self._camera_state(scene, local_time)
        drawing = None
        if image_path is None and str(scene.get("environment", "")).lower() == "whiteboard":
            # the scene draws itself, one pen stroke after another
            draw_on = float(scene.get("draw_on", 0.0))
            parts = self._wb_parts.get(self._world_key(scene))
            if parts and draw_on > 0 and local_time < draw_on:
                drawing = (parts, local_time / draw_on)
                world = parts[0]
        frame = self._apply_camera(world, camera, scene)
        if drawing is not None:
            from src.whiteboard import draw_on_frame

            (blank, ops, plan), progress = drawing
            eased = 1.0 - (1.0 - progress) ** 1.6
            frame = draw_on_frame(frame, ops, eased, camera.x, camera.y, max(0.8, camera.zoom), world.size, plan)
        if image_path is None and (scene.get("cast") or scene.get("props")):
            frame = self._draw_cast(frame, world.size, camera, scene, local_time, timestamp)
        uses_plate = image_path is not None or bool(scene.get("background_image") and world is not None
                                                     and self._shot_image_path({"image": scene.get("background_image")}))
        return self._draw_atmosphere(frame, scene, local_time, timestamp, ai=uses_plate)

    def _draw_cast(
        self,
        frame: Image.Image,
        world_size: tuple[int, int],
        camera: CameraState,
        scene: dict[str, Any],
        local_time: float,
        timestamp: float,
    ) -> Image.Image:
        """Draw the scene's animated characters and props for the current shot."""
        from src.character_rig import render_cast

        shot: dict[str, Any] = {}
        shot_time = local_time
        if scene.get("shots"):
            shot, shot_time, _, _ = self._shot_at(scene, local_time)
        if shot.get("cast") is not None:
            cast = [dict(member) for member in shot["cast"]]
        else:
            acts = shot.get("act", {}) or {}
            cast = []
            for member in scene.get("cast", []) or []:
                merged = dict(member)
                merged.update(acts.get(str(member.get("id")), {}) or {})
                cast.append(merged)
        props = list(scene.get("props", []) or []) + list(shot.get("props", []) or [])
        hidden_props = set(shot.get("hide_props", []) or [])
        props = [prop for prop in props if prop.get("name") not in hidden_props]
        world_w, world_h = world_size
        zoom = max(0.8, camera.zoom)
        width, height = self.width, self.height

        def to_screen(nx: float, ny: float) -> tuple[float, float]:
            return (
                (nx - camera.x) * world_w * zoom + width / 2.0,
                (ny - camera.y) * world_h * zoom + height / 2.0,
            )

        unit = world_h * zoom
        return render_cast(
            frame, self.character_styles, cast, props, to_screen, unit, timestamp, shot_time, local_time
        )

    def iter_frames(self, duration: float | None = None) -> Iterator[tuple[float, Image.Image]]:
        """Yield ``(timestamp, frame)`` pairs for the requested duration."""
        total_duration = float(duration if duration is not None else self.duration)
        frame_count = max(1, int(round(total_duration * self.fps)))
        for index in range(frame_count):
            timestamp = index / float(self.fps)
            yield timestamp, self.render_frame(timestamp)


def load_storyboard(path: str | Path) -> dict[str, Any]:
    """Load and validate a storyboard JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        storyboard = json.load(handle)
    if not isinstance(storyboard, dict):
        raise ValueError("Storyboard root must be a JSON object")
    if not storyboard.get("scenes"):
        raise ValueError("Storyboard must contain at least one scene")
    return storyboard
