"""Burmese subtitle rendering with HarfBuzz shaping and outlined safe-area text.

Two modes:

* ``phrase`` (default): one phrase at a time, big outlined text around 70% of
  the frame height, timed to the narration, with the storyboard's ``impact``
  word in yellow and a small pop-in. This matches the reference videos.
* ``sentence``: the whole line at the bottom of the frame.
"""

from __future__ import annotations

import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

import config


def normalize_text(text: str) -> str:
    """Normalize punctuation the Myanmar font cannot draw."""
    text = text.replace("...", "…")
    return " ".join(text.split())


def _is_myanmar(character: str) -> bool:
    code = ord(character)
    return (
        0x1000 <= code <= 0x109F
        or 0xA9E0 <= code <= 0xA9FF
        or 0xAA60 <= code <= 0xAA7F
    )


class HarfBuzzLineRenderer:
    """Shape text with HarfBuzz and rasterize glyphs with FreeType.

    Characters the primary (Myanmar) font lacks are drawn with an optional
    fallback font instead of showing as empty boxes.
    """

    def __init__(self, font_path: Path, font_size: int, fallback_path: Path | None = None) -> None:
        import freetype
        import uharfbuzz as hb

        self.freetype = freetype
        self.hb = hb
        self.font_path = font_path
        self.font_size = int(font_size)
        self.faces: list[tuple[Any, Any]] = [self._load_face(font_path)]
        if fallback_path is not None and Path(fallback_path) != Path(font_path):
            try:
                self.faces.append(self._load_face(Path(fallback_path)))
            except Exception:  # noqa: BLE001 - a broken fallback must not stop rendering
                pass
        self.ascent = max(1, int(round(self.font_size * 1.10)))
        self.descent = max(1, int(round(self.font_size * 0.35)))
        self.line_height = max(self.ascent + self.descent, int(round(self.font_size * 2.15)))

    def _load_face(self, path: Path) -> tuple[Any, Any]:
        blob = self.hb.Blob.from_file_path(str(path))
        hb_font = self.hb.Font(self.hb.Face(blob))
        hb_font.scale = (self.font_size * 64, self.font_size * 64)
        ft_face = self.freetype.Face(str(path))
        ft_face.set_pixel_sizes(0, self.font_size)
        return hb_font, ft_face

    def _face_index(self, character: str) -> int:
        if len(self.faces) == 1 or character.isspace() or _is_myanmar(character):
            return 0
        if unicodedata.category(character) in {"Mn", "Mc", "Cf"}:
            return 0
        if self.faces[0][1].get_char_index(ord(character)):
            return 0
        if self.faces[1][1].get_char_index(ord(character)):
            return 1
        return 0

    def _runs(self, text: str) -> list[tuple[int, str]]:
        runs: list[tuple[int, str]] = []
        for character in text:
            index = runs[-1][0] if runs and character.isspace() else self._face_index(character)
            if runs and runs[-1][0] == index:
                runs[-1] = (index, runs[-1][1] + character)
            else:
                runs.append((index, character))
        return runs

    def _shape(self, text: str) -> tuple[list[tuple[int, int, int, int, int, int]], float]:
        shaped: list[tuple[int, int, int, int, int, int]] = []
        advance = 0.0
        for face_index, run in self._runs(text):
            buffer = self.hb.Buffer()
            buffer.add_str(run)
            buffer.guess_segment_properties()
            self.hb.shape(
                self.faces[face_index][0],
                buffer,
                {"kern": True, "liga": True, "ccmp": True, "mark": True, "mkmk": True},
            )
            for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
                shaped.append(
                    (
                        face_index,
                        int(info.codepoint),
                        int(position.x_offset),
                        int(position.y_offset),
                        int(position.x_advance),
                        int(position.y_advance),
                    )
                )
                advance += float(position.x_advance) / 64.0
        return shaped, advance

    def advance(self, text: str) -> float:
        """Return the shaped advance width in pixels."""
        _, width = self._shape(text)
        return width

    def _glyph_bitmap(self, face_index: int, glyph_id: int) -> tuple[np.ndarray, int, int]:
        ft_face = self.faces[face_index][1]
        ft_face.load_glyph(
            glyph_id,
            self.freetype.FT_LOAD_RENDER | self.freetype.FT_LOAD_TARGET_NORMAL,
        )
        glyph = ft_face.glyph
        bitmap = glyph.bitmap
        width = int(bitmap.width)
        rows = int(bitmap.rows)
        pitch = int(bitmap.pitch)
        if width <= 0 or rows <= 0 or not bitmap.buffer:
            return np.zeros((0, 0), dtype=np.uint8), 0, 0
        raw_buffer = bitmap.buffer
        if not isinstance(raw_buffer, (bytes, bytearray, memoryview)):
            raw_buffer = bytes(raw_buffer)
        data = np.frombuffer(raw_buffer, dtype=np.uint8, count=rows * abs(pitch))
        data = data.reshape(rows, abs(pitch))[:, :width]
        if pitch < 0:
            data = data[::-1]
        return data, int(glyph.bitmap_left), int(glyph.bitmap_top)

    def render_lines(self, lines: list[str], spacing: int) -> Image.Image:
        """Rasterize centered lines into a tightly cropped alpha mask."""
        if not lines:
            return Image.new("L", (1, 1), 0)
        shaped_lines = [self._shape(line) for line in lines]
        max_advance = max((advance for _, advance in shaped_lines), default=0.0)
        margin = max(8, int(round(self.font_size * 0.55)))
        canvas_width = max(1, int(round(max_advance + margin * 2)))
        step = self.line_height + max(0, int(spacing))
        canvas_height = max(1, margin * 2 + self.ascent + self.descent + step * (len(lines) - 1))
        mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)

        for line_index, (glyphs, advance) in enumerate(shaped_lines):
            baseline = margin + self.ascent + line_index * step
            pen_x = (canvas_width - advance) / 2.0
            pen_y = float(baseline)
            for face_index, glyph_id, x_offset, y_offset, x_advance, y_advance in glyphs:
                bitmap, left, top = self._glyph_bitmap(face_index, glyph_id)
                if bitmap.size:
                    target_x = int(round(pen_x + x_offset / 64.0 + left))
                    target_y = int(round(pen_y - y_offset / 64.0 - top))
                    source_x = max(0, -target_x)
                    source_y = max(0, -target_y)
                    destination_x = max(0, target_x)
                    destination_y = max(0, target_y)
                    copy_width = min(bitmap.shape[1] - source_x, canvas_width - destination_x)
                    copy_height = min(bitmap.shape[0] - source_y, canvas_height - destination_y)
                    if copy_width > 0 and copy_height > 0:
                        region = mask[
                            destination_y : destination_y + copy_height,
                            destination_x : destination_x + copy_width,
                        ]
                        glyph_region = bitmap[
                            source_y : source_y + copy_height,
                            source_x : source_x + copy_width,
                        ]
                        np.maximum(region, glyph_region, out=region)
                pen_x += x_advance / 64.0
                pen_y -= y_advance / 64.0

        nonzero = np.argwhere(mask > 0)
        if nonzero.size == 0:
            return Image.new("L", (1, 1), 0)
        min_y, min_x = nonzero.min(axis=0)
        max_y, max_x = nonzero.max(axis=0)
        cropped = mask[min_y : max_y + 1, min_x : max_x + 1]
        return Image.fromarray(cropped, mode="L")


@dataclass
class Phrase:
    start: float
    end: float
    text: str
    impact: bool
    cue_end: float


def _ease_out_back(value: float) -> float:
    value = max(0.0, min(1.0, value))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * (value - 1.0) ** 3 + c1 * (value - 1.0) ** 2


class SubtitleEngine:
    """Composite Burmese subtitles onto frames."""

    def __init__(self, storyboard: dict[str, Any], width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.scale = self.height / 1920.0
        self.mode = str(storyboard.get("subtitle_mode", config.SUBTITLE_MODE)).lower()
        self.phrase_center_y = float(storyboard.get("phrase_center_y", config.PHRASE_CENTER_Y))
        if self.mode not in {"phrase", "sentence"}:
            self.mode = "phrase"
        self.font_size = max(18, int(round(config.SUBTITLE_FONT_SIZE * self.scale)))
        self.phrase_font_size = max(24, int(round(config.PHRASE_FONT_SIZE * self.scale)))
        self.max_width = min(
            int(self.width * config.SUBTITLE_MAX_WIDTH_RATIO),
            int(self.width - 2 * config.SUBTITLE_SAFE_SIDE * self.scale),
        )
        self.phrase_max_width = int(self.width * config.PHRASE_MAX_WIDTH_RATIO)
        self.bottom_padding = int(round(config.SUBTITLE_BOTTOM_PADDING * self.scale))
        self.safe_side = int(round(config.SUBTITLE_SAFE_SIDE * self.scale))
        self.pill_radius = max(12, int(round(config.SUBTITLE_PILL_RADIUS * self.scale)))
        self.pill_enabled = bool(config.SUBTITLE_PILL_ENABLED)
        self.stroke_width = max(2, int(round(config.SUBTITLE_STROKE_WIDTH * self.scale)))
        self.phrase_stroke_width = max(3, int(round(config.PHRASE_STROKE_WIDTH * self.scale)))
        self.line_spacing = max(3, int(round(config.SUBTITLE_LINE_SPACING * self.scale)))
        self.fade_duration = max(0.08, config.SUBTITLE_FADE)
        self.subtitles = sorted(
            (cue for cue in storyboard.get("subtitles", []) if cue.get("text")),
            key=lambda cue: float(cue.get("start", 0.0)),
        )
        self.voice_cues = list((storyboard.get("audio", {}) or {}).get("voiceover", []) or [])
        self.raqm_available = bool(features.check("raqm"))
        self.font_path = config.find_font(bold=False)
        self.bold_font_path = config.find_font(bold=True) or self.font_path
        self.fallback_font_path = config.find_fallback_font()
        self.hb_renderers: dict[tuple[bool, int], HarfBuzzLineRenderer] = {}
        self.pil_fonts: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self.backend = "pillow-basic"

        # HarfBuzz is preferred everywhere so local and Kaggle renders match.
        if self.font_path is not None:
            try:
                self._hb_renderer(False, self.font_size)
                self.backend = "harfbuzz"
            except Exception as exc:  # noqa: BLE001
                if self.raqm_available:
                    self.backend = "raqm"
                else:
                    warnings.warn(
                        "HarfBuzz/FreeType could not be initialized and Pillow lacks libraqm "
                        f"({exc}). Burmese glyph shaping may be incorrect. Install uharfbuzz and "
                        "freetype-py.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        else:
            warnings.warn(
                "Noto Sans Myanmar was not found in fonts/ or system font directories. "
                "Burmese text may render as missing-glyph boxes. Place NotoSansMyanmar-Regular.ttf "
                "in the fonts/ directory.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.phrases = self._build_phrases() if self.mode == "phrase" else []
        self._phrase_cache: dict[tuple[str, bool], Image.Image] = {}

    # ------------------------------------------------------------------ fonts

    def _hb_renderer(self, bold: bool, size: int) -> HarfBuzzLineRenderer:
        key = (bold, size)
        if key not in self.hb_renderers:
            path = self.bold_font_path if bold else self.font_path
            if path is None:
                raise FileNotFoundError("No Myanmar font available for HarfBuzz shaping")
            self.hb_renderers[key] = HarfBuzzLineRenderer(path, size, self.fallback_font_path)
        return self.hb_renderers[key]

    def _pil_font(self, bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (bold, size)
        if key not in self.pil_fonts:
            path = self.bold_font_path if bold else self.font_path
            layout_engine = ImageFont.Layout.RAQM if self.raqm_available else ImageFont.Layout.BASIC
            font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
            if path is not None:
                try:
                    font = ImageFont.truetype(str(path), size=size, layout_engine=layout_engine)
                except OSError as exc:
                    warnings.warn(f"Could not load subtitle font {path}: {exc}", RuntimeWarning, stacklevel=2)
            if font is None:
                try:
                    font = ImageFont.load_default(size=size)
                except TypeError:
                    font = ImageFont.load_default()
            self.pil_fonts[key] = font
        return self.pil_fonts[key]

    def diagnostics(self) -> dict[str, Any]:
        """Return shaping and font information for logs."""
        return {
            "backend": self.backend,
            "mode": self.mode,
            "raqm": self.raqm_available,
            "font": str(self.font_path) if self.font_path else None,
            "bold_font": str(self.bold_font_path) if self.bold_font_path else None,
            "fallback_font": str(self.fallback_font_path) if self.fallback_font_path else None,
            "font_size": self.phrase_font_size if self.mode == "phrase" else self.font_size,
        }

    # ------------------------------------------------------- measure and mask

    def _measurer(self, bold: bool, size: int) -> Callable[[str], float]:
        if self.backend == "harfbuzz":
            return self._hb_renderer(bold, size).advance
        font = self._pil_font(bold, size)
        scratch = ImageDraw.Draw(Image.new("L", (1, 1)))

        def measure(text: str) -> float:
            bbox = scratch.textbbox((0, 0), text, font=font, language="my", direction="ltr")
            return float(bbox[2] - bbox[0])

        return measure

    def _wrap(self, text: str, measure: Callable[[str], float], max_width: int) -> list[str]:
        tokens: list[str] = []
        for word in text.split():
            if measure(word) <= max_width:
                tokens.append(word)
                continue
            current = ""
            for character in word:
                candidate = current + character
                if current and measure(candidate) > max_width:
                    tokens.append(current)
                    current = character
                else:
                    current = candidate
            if current:
                tokens.append(current)
        if not tokens:
            return [text]
        lines: list[str] = []
        current = ""
        for token in tokens:
            candidate = f"{current} {token}".strip()
            if current and measure(candidate) > max_width:
                lines.append(current)
                current = token
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def _text_mask(self, lines: list[str], bold: bool, size: int, spacing: int) -> Image.Image:
        if self.backend == "harfbuzz":
            return self._hb_renderer(bold, size).render_lines(lines, spacing)
        font = self._pil_font(bold, size)
        text = "\n".join(lines)
        scratch = ImageDraw.Draw(Image.new("L", (1, 1)))
        bbox = scratch.multiline_textbbox(
            (0, 0), text, font=font, spacing=spacing, align="center", language="my", direction="ltr"
        )
        width = max(1, bbox[2] - bbox[0])
        height = max(1, bbox[3] - bbox[1])
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).multiline_text(
            (-bbox[0], -bbox[1]),
            text,
            font=font,
            fill=255,
            spacing=spacing,
            align="center",
            language="my",
            direction="ltr",
        )
        return mask

    @staticmethod
    def _styled_text(
        mask: Image.Image,
        fill: tuple[int, int, int, int],
        stroke: int,
        shadow_offset: int,
        shadow_alpha: float = 0.45,
    ) -> Image.Image:
        """Return an RGBA image of outlined text, padded so the outline is not cut."""
        pad = stroke + shadow_offset + 2
        width, height = mask.size
        padded = Image.new("L", (width + pad * 2, height + pad * 2), 0)
        padded.paste(mask, (pad, pad))
        result = Image.new("RGBA", padded.size, (0, 0, 0, 0))
        if stroke > 0:
            stroke_mask = padded.filter(ImageFilter.MaxFilter(stroke * 2 + 1))
            if shadow_offset > 0:
                shadow = Image.new("RGBA", padded.size, (0, 0, 0, 0))
                shadow_layer = Image.new("RGBA", padded.size, (0, 0, 0, 255))
                shadow_layer.putalpha(stroke_mask.point(lambda value: int(value * shadow_alpha)))
                shadow.alpha_composite(shadow_layer, (shadow_offset, shadow_offset))
                result.alpha_composite(shadow)
            stroke_layer = Image.new("RGBA", padded.size, (0, 0, 0, 255))
            stroke_layer.putalpha(stroke_mask.point(lambda value: min(255, int(value * 1.6))))
            result.alpha_composite(stroke_layer)
        text_layer = Image.new("RGBA", padded.size, fill[:3] + (255,))
        text_layer.putalpha(padded.point(lambda value: int(value * fill[3] / 255)))
        result.alpha_composite(text_layer)
        return result

    @staticmethod
    def _with_opacity(image: Image.Image, opacity: float) -> Image.Image:
        if opacity >= 0.999:
            return image
        alpha = image.getchannel("A").point(lambda value: int(value * opacity))
        faded = image.copy()
        faded.putalpha(alpha)
        return faded

    # ----------------------------------------------------------- phrase mode

    def _voice_span(self, cue: dict[str, Any]) -> tuple[float, float]:
        start = float(cue.get("start", 0.0))
        end = float(cue.get("end", start + 1.0))
        best: dict[str, Any] | None = None
        best_gap = config.PHRASE_VOICE_MATCH
        for voice in self.voice_cues:
            gap = abs(float(voice.get("start", -99.0)) - start)
            if gap <= best_gap:
                best, best_gap = voice, gap
        if best is None:
            return start, end
        voice_start = max(start, float(best.get("start", start)))
        voice_end = min(end, voice_start + float(best.get("duration", end - voice_start)))
        if voice_end - voice_start < 0.3:
            return start, end
        return voice_start, voice_end

    @staticmethod
    def _is_impact(token: str, impact: str) -> bool:
        if not impact:
            return False
        impact = impact.strip()
        return impact in token or (len(token) >= 3 and token in impact)

    def _voice_words(self, cue: dict[str, Any]) -> list[tuple[float, float, str]] | None:
        """Absolute (start, end, text) of each spoken word of the voice cue matching this subtitle."""
        start = float(cue.get("start", 0.0))
        best, best_gap = None, config.PHRASE_VOICE_MATCH
        for voice in self.voice_cues:
            gap = abs(float(voice.get("start", -99.0)) - start)
            if gap <= best_gap:
                best, best_gap = voice, gap
        if best is None or not best.get("words"):
            return None
        v0 = float(best.get("start", start))
        return [(v0 + float(w[0]), v0 + float(w[0]) + float(w[1]), str(w[2])) for w in best["words"]]

    @staticmethod
    def _token_times(tokens: list[str], words: list[tuple[float, float, str]]) -> list[float]:
        """When each caption token starts, mapped through character positions onto the spoken words."""
        def size(text: str) -> int:
            return len(text.replace(" ", ""))

        bounds = []
        cursor = 0
        for w_start, w_end, text in words:
            n = max(1, size(text))
            bounds.append((cursor, cursor + n, w_start, w_end))
            cursor += n
        total_words = max(1, cursor)
        total_tokens = max(1, sum(size(tok) for tok in tokens))
        times = []
        pos = 0
        for token in tokens:
            target = pos * total_words / total_tokens
            for c0, c1, w_start, w_end in bounds:
                if target < c1:
                    times.append(w_start + (w_end - w_start) * max(0.0, target - c0) / (c1 - c0))
                    break
            else:
                times.append(bounds[-1][3])
            pos += size(token)
        return times

    def _build_phrases(self) -> list[Phrase]:
        phrases: list[Phrase] = []
        for cue in self.subtitles:
            text = normalize_text(str(cue.get("text", "")))
            raw_tokens = text.split()
            tokens: list[str] = []
            for token in raw_tokens:
                if tokens and len(token) <= 2:
                    tokens[-1] = f"{tokens[-1]} {token}"
                else:
                    tokens.append(token)
            if not tokens:
                continue
            cue_start = float(cue.get("start", 0.0))
            cue_end = float(cue.get("end", cue_start + 1.0))
            speak_start, speak_end = self._voice_span(cue)
            weights = [len(token) + 3 for token in tokens]
            total = float(sum(weights))
            impact = normalize_text(str(cue.get("impact", cue.get("impact_word", "")) or ""))
            words = self._voice_words(cue)
            if words:  # real word timing from the TTS: each phrase appears exactly when it is spoken
                starts = self._token_times(tokens, words)
                for index, token in enumerate(tokens):
                    start = max(cue_start, starts[index])
                    end = (min(cue_end, max(start + 0.8, words[-1][1] + 1.2)) if index == len(tokens) - 1
                           else max(start + 0.12, starts[index + 1]))
                    phrases.append(Phrase(start, end, token, self._is_impact(token, impact), cue_end))
                continue
            cursor = speak_start
            for index, (token, weight) in enumerate(zip(tokens, weights)):
                start = cue_start if index == 0 else cursor
                cursor += (speak_end - speak_start) * weight / total
                end = cue_end if index == len(tokens) - 1 else cursor
                phrases.append(Phrase(start, end, token, self._is_impact(token, impact), cue_end))
        return phrases

    def _phrase_image(self, phrase: Phrase) -> Image.Image:
        key = (phrase.text, phrase.impact)
        if key not in self._phrase_cache:
            size = self.phrase_font_size
            if phrase.impact:
                size = int(round(size * config.PHRASE_IMPACT_SCALE))
            # Shrink a long phrase to fit on one line: breaking a Burmese word
            # between characters would split a syllable.
            natural = self._measurer(True, size)(phrase.text)
            if natural > self.phrase_max_width:
                size = max(12, int(size * self.phrase_max_width / natural * 0.98))
            measure = self._measurer(True, size)
            lines = self._wrap(phrase.text, measure, self.phrase_max_width)
            mask = self._text_mask(lines, True, size, self.line_spacing)
            fill = config.PHRASE_IMPACT_COLOR if phrase.impact else config.SUBTITLE_TEXT_COLOR
            self._phrase_cache[key] = self._styled_text(
                mask,
                tuple(fill),
                self.phrase_stroke_width,
                max(2, int(round(size * 0.06))),
                shadow_alpha=0.55,
            )
        return self._phrase_cache[key]

    def _render_phrase(self, frame: Image.Image, timestamp: float) -> Image.Image:
        phrase = next((item for item in self.phrases if item.start <= timestamp < item.end), None)
        if phrase is None:
            return frame
        fade_out = min(1.0, max(0.0, (phrase.cue_end - timestamp) / 0.12))
        if fade_out <= 0.001:
            return frame
        image = self._phrase_image(phrase)
        progress = (timestamp - phrase.start) / max(1e-6, config.PHRASE_POP_SECONDS)
        if progress < 1.0:
            scale = 0.78 + 0.22 * _ease_out_back(progress)
            new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            image = image.resize(new_size, Image.Resampling.BILINEAR)
            fade_out *= min(1.0, 0.35 + progress)
        image = self._with_opacity(image, fade_out)
        x = int(round(self.width / 2.0 - image.width / 2.0))
        y = int(round(self.height * self.phrase_center_y - image.height / 2.0))
        y = max(self.safe_side, min(self.height - self.bottom_padding - image.height, y))
        base = frame.convert("RGBA")
        base.alpha_composite(image, (max(0, x), y))
        return base.convert("RGB")

    # --------------------------------------------------------- sentence mode

    def _active_cue(self, timestamp: float) -> dict[str, Any] | None:
        for cue in self.subtitles:
            start = float(cue.get("start", 0.0))
            end = float(cue.get("end", start + 1.0))
            if start <= timestamp <= end:
                return cue
        return None

    def _opacity(self, cue: dict[str, Any], timestamp: float) -> float:
        start = float(cue.get("start", 0.0))
        end = float(cue.get("end", start + 1.0))
        if end <= start:
            return 0.0
        fade = min(self.fade_duration, (end - start) / 3.0)
        fade_in = 1.0 if fade <= 0.0 else min(1.0, (timestamp - start) / fade)
        fade_out = 1.0 if fade <= 0.0 else min(1.0, (end - timestamp) / fade)
        return max(0.0, min(fade_in, fade_out))

    def _draw_subtitle_band(self, draw: ImageDraw.ImageDraw, opacity: float) -> None:
        top = int(self.height * 0.76)
        span = max(1, self.height - top)
        for y in range(top, self.height):
            amount = (y - top) / span
            alpha = int((amount ** 1.35) * 95 * opacity)
            if alpha > 0:
                draw.line((0, y, self.width, y), fill=(0, 0, 0, alpha))

    def _render_sentence(self, frame: Image.Image, timestamp: float) -> Image.Image:
        cue = self._active_cue(timestamp)
        if cue is None:
            return frame
        opacity = self._opacity(cue, timestamp)
        if opacity <= 0.001:
            return frame
        bold = str(cue.get("style", "default")).lower() in {"bold", "title"}
        text = normalize_text(str(cue["text"]))
        lines = self._wrap(text, self._measurer(bold, self.font_size), self.max_width)
        mask = self._text_mask(lines, bold, self.font_size, self.line_spacing)
        if mask.width <= 1 or mask.height <= 1:
            return frame
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stroke = 0 if self.pill_enabled else self.stroke_width
        text_image = self._styled_text(
            mask, config.SUBTITLE_TEXT_COLOR, stroke, max(2, int(round(self.font_size * 0.07)))
        )
        pad = (text_image.width - mask.width) // 2
        text_x = int(round(self.width / 2.0 - mask.width / 2.0))
        text_y = int(round(self.height - self.bottom_padding - mask.height))
        if self.pill_enabled:
            pad_x = max(12, int(round(self.font_size * 0.48)))
            pad_y = max(8, int(round(self.font_size * 0.34)))
            pill_width = min(self.width - 2 * self.safe_side, mask.width + pad_x * 2)
            pill_height = mask.height + pad_y * 2
            pill_top = max(self.safe_side, self.height - self.bottom_padding - pill_height)
            pill_left = self.width / 2.0 - pill_width / 2.0
            draw.rounded_rectangle(
                (pill_left, pill_top, pill_left + pill_width, pill_top + pill_height),
                radius=self.pill_radius,
                fill=(*config.SUBTITLE_PILL_COLOR[:3], int(config.SUBTITLE_PILL_COLOR[3] * opacity)),
            )
            text_y = int(round(pill_top + pad_y))
        else:
            self._draw_subtitle_band(draw, opacity)
        overlay.alpha_composite(self._with_opacity(text_image, opacity), (max(0, text_x - pad), max(0, text_y - pad)))
        return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

    # ---------------------------------------------------------------- public

    def render(self, frame: Image.Image, timestamp: float) -> Image.Image:
        """Composite the active subtitle onto a frame."""
        if self.mode == "phrase":
            return self._render_phrase(frame, timestamp)
        return self._render_sentence(frame, timestamp)


__all__ = ["SubtitleEngine", "HarfBuzzLineRenderer", "normalize_text"]
