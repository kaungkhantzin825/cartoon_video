"""Burmese subtitle rendering with HarfBuzz shaping and outlined safe-area text."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

import config


class HarfBuzzLineRenderer:
    """Shape text with HarfBuzz and rasterize glyphs with FreeType."""

    def __init__(self, font_path: Path, font_size: int) -> None:
        import freetype
        import uharfbuzz as hb

        self.freetype = freetype
        self.hb = hb
        self.font_path = font_path
        self.font_size = int(font_size)
        self.blob = hb.Blob.from_file_path(str(font_path))
        self.face = hb.Face(self.blob)
        self.font = hb.Font(self.face)
        self.font.scale = (self.font_size * 64, self.font_size * 64)
        self.ft_face = freetype.Face(str(font_path))
        self.ft_face.set_pixel_sizes(0, self.font_size)
        self.ascent = max(1, int(round(self.font_size * 1.10)))
        self.descent = max(1, int(round(self.font_size * 0.35)))
        self.line_height = max(self.ascent + self.descent, int(round(self.font_size * 2.15)))

    def _shape(self, text: str) -> tuple[list[tuple[int, int, int, int, int]], float]:
        buffer = self.hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        self.hb.shape(
            self.font,
            buffer,
            {"kern": True, "liga": True, "ccmp": True, "mark": True, "mkmk": True},
        )
        shaped: list[tuple[int, int, int, int, int]] = []
        advance = 0.0
        for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
            shaped.append(
                (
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

    def _glyph_bitmap(self, glyph_id: int) -> np.ndarray:
        self.ft_face.load_glyph(
            glyph_id,
            self.freetype.FT_LOAD_RENDER | self.freetype.FT_LOAD_TARGET_NORMAL,
        )
        bitmap = self.ft_face.glyph.bitmap
        width = int(bitmap.width)
        rows = int(bitmap.rows)
        pitch = int(bitmap.pitch)
        if width <= 0 or rows <= 0 or not bitmap.buffer:
            return np.zeros((0, 0), dtype=np.uint8)
        raw_buffer = bitmap.buffer
        if not isinstance(raw_buffer, (bytes, bytearray, memoryview)):
            raw_buffer = bytes(raw_buffer)
        data = np.frombuffer(raw_buffer, dtype=np.uint8, count=rows * abs(pitch))
        data = data.reshape(rows, abs(pitch))[:, :width]
        if pitch < 0:
            data = data[::-1]
        return data

    def render_lines(self, lines: list[str], spacing: int) -> Image.Image:
        """Rasterize centered lines into a tightly cropped alpha mask."""
        if not lines:
            return Image.new("L", (1, 1), 0)
        shaped_lines: list[tuple[list[tuple[int, int, int, int, int]], float]] = [
            self._shape(line) for line in lines
        ]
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
            for glyph_id, x_offset, y_offset, x_advance, y_advance in glyphs:
                bitmap = self._glyph_bitmap(glyph_id)
                if bitmap.size:
                    glyph = self.ft_face.glyph
                    target_x = int(round(pen_x + x_offset / 64.0 + glyph.bitmap_left))
                    target_y = int(round(pen_y - y_offset / 64.0 - glyph.bitmap_top))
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


class SubtitleEngine:
    """Draw timed Burmese subtitles with proper glyph shaping and safe-area padding."""

    def __init__(self, storyboard: dict[str, Any], width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.scale = self.height / 1920.0
        self.font_size = max(18, int(round(config.SUBTITLE_FONT_SIZE * self.scale)))
        self.max_width = min(
            int(self.width * config.SUBTITLE_MAX_WIDTH_RATIO),
            int(self.width - 2 * config.SUBTITLE_SAFE_SIDE * self.scale),
        )
        self.bottom_padding = int(round(config.SUBTITLE_BOTTOM_PADDING * self.scale))
        self.safe_side = int(round(config.SUBTITLE_SAFE_SIDE * self.scale))
        self.pill_radius = max(12, int(round(config.SUBTITLE_PILL_RADIUS * self.scale)))
        self.pill_enabled = bool(config.SUBTITLE_PILL_ENABLED)
        self.stroke_width = max(2, int(round(config.SUBTITLE_STROKE_WIDTH * self.scale)))
        self.line_spacing = max(3, int(round(config.SUBTITLE_LINE_SPACING * self.scale)))
        self.fade_duration = max(0.08, config.SUBTITLE_FADE)
        self.subtitles = sorted(
            (cue for cue in storyboard.get("subtitles", []) if cue.get("text")),
            key=lambda cue: float(cue.get("start", 0.0)),
        )
        self.raqm_available = bool(features.check("raqm"))
        self.font_path = config.find_font(bold=False)
        self.bold_font_path = config.find_font(bold=True) or self.font_path
        self.font = self._load_font(self.font_path, self.font_size)
        self.bold_font = self._load_font(self.bold_font_path, self.font_size)
        self.hb_renderer: HarfBuzzLineRenderer | None = None
        self.hb_bold_renderer: HarfBuzzLineRenderer | None = None
        self.backend = "pillow-basic"

        if self.raqm_available:
            self.backend = "raqm"
        else:
            try:
                if self.font_path is not None:
                    self.hb_renderer = HarfBuzzLineRenderer(self.font_path, self.font_size)
                    self.hb_bold_renderer = (
                        HarfBuzzLineRenderer(self.bold_font_path, self.font_size)
                        if self.bold_font_path is not None
                        else self.hb_renderer
                    )
                    self.backend = "harfbuzz"
                else:
                    raise FileNotFoundError("No Myanmar font available for HarfBuzz shaping")
            except Exception as exc:
                warnings.warn(
                    "Pillow lacks libraqm and the HarfBuzz/FreeType fallback could not be initialized "
                    f"({exc}). Burmese glyph shaping may be incorrect. Install uharfbuzz and freetype-py, "
                    "or use a Pillow build with libraqm.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if self.backend == "harfbuzz":
            warnings.warn(
                "Pillow was built without libraqm. Using HarfBuzz + FreeType for correct Burmese shaping.",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.font_path is None:
            warnings.warn(
                "Noto Sans Myanmar was not found in fonts/ or system font directories. "
                "Burmese text may render as missing-glyph boxes. Place NotoSansMyanmar-Regular.ttf "
                "in the fonts/ directory.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _load_font(self, path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        layout_engine = ImageFont.Layout.RAQM if self.raqm_available else ImageFont.Layout.BASIC
        if path is not None:
            try:
                return ImageFont.truetype(str(path), size=size, layout_engine=layout_engine)
            except OSError as exc:
                warnings.warn(
                    f"Could not load subtitle font {path}: {exc}. Falling back to Pillow's default font.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def diagnostics(self) -> dict[str, Any]:
        """Return shaping and font information for logs."""
        return {
            "backend": self.backend,
            "raqm": self.raqm_available,
            "font": str(self.font_path) if self.font_path else None,
            "bold_font": str(self.bold_font_path) if self.bold_font_path else None,
            "font_size": self.font_size,
        }

    def _text_bbox(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> tuple[int, int, int, int]:
        return draw.textbbox(
            (0, 0),
            text,
            font=font,
            language="my",
            direction="ltr",
        )

    def _text_width(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> int:
        bbox = self._text_bbox(draw, text, font)
        return bbox[2] - bbox[0]

    def _split_long_token(
        self,
        draw: ImageDraw.ImageDraw,
        token: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> list[str]:
        chunks: list[str] = []
        current = ""
        for character in token:
            candidate = current + character
            if current and self._text_width(draw, candidate, font) > self.max_width:
                chunks.append(current)
                current = character
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def _wrap_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> list[str]:
        tokens: list[str] = []
        for word in text.split():
            if self._text_width(draw, word, font) <= self.max_width:
                tokens.append(word)
            else:
                tokens.extend(self._split_long_token(draw, word, font))
        if not tokens:
            return [text]

        lines: list[str] = []
        current = ""
        for token in tokens:
            candidate = f"{current} {token}".strip()
            if current and self._text_width(draw, candidate, font) > self.max_width:
                lines.append(current)
                current = token
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def _split_long_token_hb(self, token: str, renderer: HarfBuzzLineRenderer) -> list[str]:
        chunks: list[str] = []
        current = ""
        for character in token:
            candidate = current + character
            if current and renderer.advance(candidate) > self.max_width:
                chunks.append(current)
                current = character
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def _wrap_text_hb(self, text: str, renderer: HarfBuzzLineRenderer) -> list[str]:
        tokens: list[str] = []
        for word in text.split():
            if renderer.advance(word) <= self.max_width:
                tokens.append(word)
            else:
                tokens.extend(self._split_long_token_hb(word, renderer))
        if not tokens:
            return [text]

        lines: list[str] = []
        current = ""
        for token in tokens:
            candidate = f"{current} {token}".strip()
            if current and renderer.advance(candidate) > self.max_width:
                lines.append(current)
                current = token
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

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

    def _draw_pill(
        self,
        draw: ImageDraw.ImageDraw,
        pill_left: float,
        pill_top: float,
        pill_width: float,
        pill_height: float,
        opacity: float,
    ) -> None:
        shadow_offset = max(2, int(round(self.font_size * 0.07)))
        shadow_alpha = int(config.SUBTITLE_SHADOW_COLOR[3] * opacity)
        pill_alpha = int(config.SUBTITLE_PILL_COLOR[3] * opacity)
        draw.rounded_rectangle(
            (
                pill_left + shadow_offset,
                pill_top + shadow_offset,
                pill_left + pill_width + shadow_offset,
                pill_top + pill_height + shadow_offset,
            ),
            radius=self.pill_radius,
            fill=(0, 0, 0, max(0, int(shadow_alpha * 0.65))),
        )
        draw.rounded_rectangle(
            (pill_left, pill_top, pill_left + pill_width, pill_top + pill_height),
            radius=self.pill_radius,
            fill=(*config.SUBTITLE_PILL_COLOR[:3], pill_alpha),
        )
        draw.line(
            (
                pill_left + self.pill_radius,
                pill_top,
                pill_left + pill_width - self.pill_radius,
                pill_top,
            ),
            fill=(*config.SUBTITLE_TEXT_COLOR[:3], max(0, int(65 * opacity))),
            width=max(1, int(round(self.scale * 2))),
        )

    def _draw_subtitle_band(self, draw: ImageDraw.ImageDraw, opacity: float) -> None:
        top = int(self.height * 0.76)
        span = max(1, self.height - top)
        for y in range(top, self.height):
            amount = (y - top) / span
            alpha = int((amount ** 1.35) * 95 * opacity)
            if alpha > 0:
                draw.line((0, y, self.width, y), fill=(0, 0, 0, alpha))

    def _render_harfbuzz(
        self,
        frame: Image.Image,
        cue: dict[str, Any],
        opacity: float,
    ) -> Image.Image:
        style = str(cue.get("style", "default")).lower()
        renderer = self.hb_bold_renderer if style in {"bold", "title"} else self.hb_renderer
        if renderer is None:
            return frame
        lines = self._wrap_text_hb(str(cue["text"]), renderer)
        mask = renderer.render_lines(lines, self.line_spacing)
        text_width, text_height = mask.size
        if text_width <= 1 or text_height <= 1:
            return frame
        center_x = self.width / 2.0
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if not self.pill_enabled:
            self._draw_subtitle_band(draw, opacity)
        if self.pill_enabled:
            pad_x = max(12, int(round(self.font_size * 0.48)))
            pad_y = max(8, int(round(self.font_size * 0.34)))
            pill_width = min(self.width - 2 * self.safe_side, text_width + pad_x * 2)
            pill_height = text_height + pad_y * 2
            pill_bottom = self.height - self.bottom_padding
            pill_top = max(self.safe_side, pill_bottom - pill_height)
            pill_left = center_x - pill_width / 2.0
            self._draw_pill(draw, pill_left, pill_top, pill_width, pill_height, opacity)
            text_x = int(round(center_x - text_width / 2.0))
            text_y = int(round(pill_top + pad_y))
            shadow_offset = max(2, int(round(self.font_size * 0.07)))
            shadow_alpha_mask = mask.point(lambda value: int(value * opacity * 0.55))
            shadow_layer = Image.new("RGBA", mask.size, (0, 0, 0, 255))
            shadow_layer.putalpha(shadow_alpha_mask)
            overlay.alpha_composite(shadow_layer, (text_x + shadow_offset, text_y + shadow_offset))
        else:
            text_x = int(round(center_x - text_width / 2.0))
            text_y = int(round(self.height - self.bottom_padding - text_height))
            shadow_offset = max(2, int(round(self.font_size * 0.07)))
            shadow_alpha_mask = mask.point(lambda value: int(value * opacity * 0.45))
            shadow_layer = Image.new("RGBA", mask.size, (0, 0, 0, 255))
            shadow_layer.putalpha(shadow_alpha_mask)
            overlay.alpha_composite(shadow_layer, (text_x + shadow_offset, text_y + shadow_offset))
            stroke_size = self.stroke_width * 2 + 1
            stroke_mask = mask.filter(ImageFilter.MaxFilter(stroke_size))
            stroke_alpha = stroke_mask.point(lambda value: int(value * opacity))
            stroke_layer = Image.new("RGBA", mask.size, (0, 0, 0, 255))
            stroke_layer.putalpha(stroke_alpha)
            overlay.alpha_composite(stroke_layer, (text_x, text_y))

        alpha_mask = mask.point(lambda value: int(value * opacity))
        text_layer = Image.new("RGBA", mask.size, (*config.SUBTITLE_TEXT_COLOR[:3], 255))
        text_layer.putalpha(alpha_mask)
        overlay.alpha_composite(text_layer, (text_x, text_y))
        return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

    def render(self, frame: Image.Image, timestamp: float) -> Image.Image:
        """Composite the active subtitle onto a frame."""
        cue = self._active_cue(timestamp)
        if cue is None:
            return frame
        opacity = self._opacity(cue, timestamp)
        if opacity <= 0.001:
            return frame
        if self.backend == "harfbuzz":
            return self._render_harfbuzz(frame, cue, opacity)

        style = str(cue.get("style", "default")).lower()
        font = self.bold_font if style in {"bold", "title"} else self.font
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if not self.pill_enabled:
            self._draw_subtitle_band(draw, opacity)
        lines = self._wrap_text(draw, str(cue["text"]), font)
        display_text = "\n".join(lines)
        text_bbox = draw.multiline_textbbox(
            (0, 0),
            display_text,
            font=font,
            spacing=self.line_spacing,
            align="center",
            language="my",
            direction="ltr",
        )
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        center_x = self.width / 2.0
        if self.pill_enabled:
            pad_x = max(12, int(round(self.font_size * 0.48)))
            pad_y = max(8, int(round(self.font_size * 0.34)))
            pill_width = min(self.width - 2 * self.safe_side, text_width + pad_x * 2)
            pill_height = text_height + pad_y * 2
            pill_bottom = self.height - self.bottom_padding
            pill_top = max(self.safe_side, pill_bottom - pill_height)
            pill_left = center_x - pill_width / 2.0
            self._draw_pill(draw, pill_left, pill_top, pill_width, pill_height, opacity)
            shadow_offset = max(2, int(round(self.font_size * 0.07)))
            shadow_alpha = int(config.SUBTITLE_SHADOW_COLOR[3] * opacity)
            text_x = center_x - (text_bbox[0] + text_bbox[2]) / 2.0
            text_y = pill_top + pad_y - text_bbox[1]
            draw.multiline_text(
                (text_x, text_y + shadow_offset),
                display_text,
                font=font,
                fill=(0, 0, 0, shadow_alpha),
                spacing=self.line_spacing,
                align="center",
                language="my",
                direction="ltr",
            )
            draw.multiline_text(
                (text_x, text_y),
                display_text,
                font=font,
                fill=(*config.SUBTITLE_TEXT_COLOR[:3], int(255 * opacity)),
                spacing=self.line_spacing,
                align="center",
                language="my",
                direction="ltr",
            )
        else:
            text_x = center_x - (text_bbox[0] + text_bbox[2]) / 2.0
            text_y = self.height - self.bottom_padding - text_height - text_bbox[1]
            draw.multiline_text(
                (text_x, text_y),
                display_text,
                font=font,
                fill=(*config.SUBTITLE_TEXT_COLOR[:3], int(255 * opacity)),
                stroke_width=self.stroke_width,
                stroke_fill=(0, 0, 0, int(235 * opacity)),
                spacing=self.line_spacing,
                align="center",
                language="my",
                direction="ltr",
            )
        return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
