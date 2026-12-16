"""Central configuration for the vertical story video pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / "cache"
FONTS_DIR = PROJECT_ROOT / "fonts"

WIDTH = 1080
HEIGHT = 1920
FPS = 30

PREVIEW_WIDTH = 540
PREVIEW_HEIGHT = 960
PREVIEW_FPS = 15
PREVIEW_DURATION = 3.0

VIDEO_CODEC = "libx264"
VIDEO_PRESET = "veryfast"
VIDEO_CRF = 18
AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_BITRATE = "192k"
AUDIO_LOUDNESS_TARGET = -14.0
AUDIO_TRUE_PEAK = -2.2
AUDIO_LRA = 11.0

SUBTITLE_FONT_SIZE = 58
SUBTITLE_MAX_WIDTH_RATIO = 0.84
SUBTITLE_BOTTOM_PADDING = 120
SUBTITLE_SAFE_SIDE = 96
SUBTITLE_PILL_ALPHA = 170
SUBTITLE_PILL_RADIUS = 28
SUBTITLE_PILL_ENABLED = False
SUBTITLE_STROKE_WIDTH = 7
SUBTITLE_LINE_SPACING = 12
SUBTITLE_FADE = 0.22
SUBTITLE_TEXT_COLOR = (255, 255, 255, 255)
SUBTITLE_PILL_COLOR = (7, 12, 20, SUBTITLE_PILL_ALPHA)
SUBTITLE_SHADOW_COLOR = (0, 0, 0, 150)

# "phrase" shows one Burmese phrase at a time in big outlined text (like the
# reference videos); "sentence" shows the whole line at the bottom.
# A storyboard can override this with a top-level "subtitle_mode" key.
SUBTITLE_MODE = "phrase"
PHRASE_FONT_SIZE = 84
PHRASE_CENTER_Y = 0.70
PHRASE_MAX_WIDTH_RATIO = 0.86
PHRASE_STROKE_WIDTH = 10
PHRASE_POP_SECONDS = 0.14
PHRASE_IMPACT_SCALE = 1.14
PHRASE_IMPACT_COLOR = (255, 214, 10, 255)
# Voice cues that start within this many seconds of a subtitle are used to
# time the phrases, so captions follow the narration.
PHRASE_VOICE_MATCH = 0.6

# Fonts used for characters the Myanmar font lacks (Latin, digits, punctuation).
FALLBACK_FONT_NAMES = (
    "NotoSans-Bold.ttf",
    "NotoSans-Regular.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans.ttf",
    "LiberationSans-Bold.ttf",
    "arialbd.ttf",
    "arial.ttf",
    "segoeuib.ttf",
)

WORLD_SCALE = 1.55
# AI keyframes are scaled to this multiple of the frame so the camera has
# room to push in and shake without showing the image edge.
AI_IMAGE_SCALE = 1.12

QA_SAMPLE_INTERVAL = 0.5
QA_DARK_LUMA = 12.0
QA_DUPLICATE_MAD = 0.25
QA_AUDIO_DRIFT = 0.2
QA_PEAK_LIMIT = -1.0
QA_CLIP_SALIENT_SAT = 0.30
QA_CLIP_SALIENT_VAL = 0.55
QA_CLIP_GRADIENT = 22
QA_CLIP_MIN_AREA_RATIO = 0.001
# Close-ups crop characters at the waist on purpose (as in the reference
# videos), so objects touching only the bottom edge are not reported.
QA_CLIP_IGNORE_BOTTOM = True

MYANMAR_FONT_NAMES = (
    "NotoSansMyanmar-Regular.ttf",
    "NotoSansMyanmarUI-Regular.ttf",
    "NotoSansMyanmar-Bold.ttf",
    "NotoSansMyanmarUI-Bold.ttf",
)


def _system_font_dirs() -> tuple[Path, ...]:
    """Return likely font directories for the current operating system."""
    dirs = [
        FONTS_DIR,
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
        Path.home() / ".local" / "share" / "fonts",
    ]
    return tuple(dict.fromkeys(dirs))


def find_font(bold: bool = False) -> Optional[Path]:
    """Find a Noto Sans Myanmar font, preferring the bundled fonts directory."""
    preferred = (
        FONTS_DIR / ("NotoSansMyanmar-Bold.ttf" if bold else "NotoSansMyanmar-Regular.ttf"),
        FONTS_DIR / ("NotoSansMyanmarUI-Bold.ttf" if bold else "NotoSansMyanmarUI-Regular.ttf"),
    )
    for candidate in preferred:
        if candidate.is_file():
            return candidate

    names = list(MYANMAR_FONT_NAMES)
    if bold:
        names = [name for name in names if "Bold" in name] + [
            name for name in names if "Bold" not in name
        ]

    for directory in _system_font_dirs():
        if not directory.is_dir():
            continue
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        for candidate in directory.rglob("*.ttf"):
            lowered = candidate.name.lower()
            if "myanmar" in lowered and (("bold" in lowered) == bold):
                return candidate

    for directory in _system_font_dirs():
        if not directory.is_dir():
            continue
        for candidate in directory.rglob("*Myanmar*.ttf"):
            return candidate
        for candidate in directory.rglob("*Myanmar*.otf"):
            return candidate

    return None


def find_fallback_font() -> Optional[Path]:
    """Find a Latin-capable font for characters missing from the Myanmar font."""
    for directory in _system_font_dirs():
        if not directory.is_dir():
            continue
        for name in FALLBACK_FONT_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    for directory in _system_font_dirs():
        if not directory.is_dir() or directory == FONTS_DIR:
            continue
        for name in FALLBACK_FONT_NAMES[:6]:
            for candidate in directory.rglob(name):
                return candidate
    return None


def ensure_directories() -> None:
    """Create runtime directories if they do not already exist."""
    for directory in (OUTPUT_DIR, CACHE_DIR, FONTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
