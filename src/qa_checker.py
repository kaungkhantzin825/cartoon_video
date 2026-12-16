"""Automated QA for rendered vertical videos."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def _run(command: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def _ffprobe_json(video: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,duration,avg_frame_rate,width,height",
        "-of",
        "json",
        str(video),
    ]
    result = _run(command, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video}:\n{result.stderr}")
    return json.loads(result.stdout)


def _parse_fraction(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        denominator_value = float(denominator)
        if denominator_value == 0:
            return None
        return float(numerator) / denominator_value
    return float(value)


def _media_info(video: Path) -> dict[str, Any]:
    probe = _ffprobe_json(video)
    streams = probe.get("streams", [])
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    format_duration = probe.get("format", {}).get("duration")
    video_duration = None
    audio_duration = None
    if video_stream and video_stream.get("duration"):
        try:
            video_duration = float(video_stream["duration"])
        except (TypeError, ValueError):
            video_duration = None
    if audio_stream and audio_stream.get("duration"):
        try:
            audio_duration = float(audio_stream["duration"])
        except (TypeError, ValueError):
            audio_duration = None
    if video_duration is None and format_duration:
        try:
            video_duration = float(format_duration)
        except (TypeError, ValueError):
            video_duration = None
    if audio_duration is None:
        audio_duration = video_duration
    return {
        "video_stream": video_stream,
        "audio_stream": audio_stream,
        "video_duration": video_duration,
        "audio_duration": audio_duration,
        "format_duration": float(format_duration) if format_duration else video_duration,
        "fps": _parse_fraction(video_stream.get("avg_frame_rate")) if video_stream else None,
        "width": int(video_stream["width"]) if video_stream and video_stream.get("width") else None,
        "height": int(video_stream["height"]) if video_stream and video_stream.get("height") else None,
    }


def _extract_frame(video: Path, timestamp: float) -> Image.Image:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, timestamp):.6f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(
            f"Could not extract frame at {timestamp:.3f}s from {video}:\n"
            f"{result.stderr.decode('utf-8', errors='replace')}"
        )
    return Image.open(io.BytesIO(result.stdout)).convert("RGB")


def _sample_timestamps(duration: float, interval: float) -> list[float]:
    if duration <= 0:
        return [0.0]
    timestamps: list[float] = []
    current = 0.0
    while current < max(0.0, duration - 0.02):
        timestamps.append(round(current, 6))
        current += interval
    return timestamps or [0.0]


def _mean_luminance(image: Image.Image) -> float:
    return float(ImageStat.Stat(image.convert("L")).mean[0])


def _frame_array(image: Image.Image, max_width: int = 320) -> np.ndarray:
    width, height = image.size
    if width > max_width:
        height = max(1, int(round(height * max_width / width)))
        width = max_width
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image.convert("L"), dtype=np.float32)


def _mean_absolute_difference(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        height = min(first.shape[0], second.shape[0])
        width = min(first.shape[1], second.shape[1])
        first = first[:height, :width]
        second = second[:height, :width]
    return float(np.mean(np.abs(first - second)))


def _dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    output = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    for offset_y in range(3):
        for offset_x in range(3):
            output |= padded[offset_y : offset_y + height, offset_x : offset_x + width]
    return output


def _salient_components(image: Image.Image) -> list[dict[str, Any]]:
    target_width = 270
    width, height = image.size
    if width > target_width:
        height = max(1, int(round(height * target_width / width)))
        width = target_width
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    gradient_x = np.zeros_like(gray)
    gradient_y = np.zeros_like(gray)
    gradient_x[:, :-1] = np.abs(np.diff(gray, axis=1))
    gradient_y[:-1, :] = np.abs(np.diff(gray, axis=0))
    gradient = gradient_x + gradient_y
    salient = (
        (saturation > config.QA_CLIP_SALIENT_SAT)
        & (value > config.QA_CLIP_SALIENT_VAL)
        & (gradient > config.QA_CLIP_GRADIENT)
    )
    salient = _dilate(salient)
    min_area = max(20, int(round(width * height * config.QA_CLIP_MIN_AREA_RATIO)))
    visited = np.zeros_like(salient, dtype=bool)
    components: list[dict[str, Any]] = []
    for y in range(height):
        for x in np.flatnonzero(salient[y]):
            x = int(x)
            if visited[y, x]:
                continue
            stack: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            area = 0
            min_x = max_x = x
            min_y = max_y = y
            touches_edge = False
            while stack:
                current_y, current_x = stack.pop()
                area += 1
                min_x = min(min_x, current_x)
                max_x = max(max_x, current_x)
                min_y = min(min_y, current_y)
                max_y = max(max_y, current_y)
                if (
                    current_x == 0
                    or current_x == width - 1
                    or current_y == 0
                    or (current_y == height - 1 and not config.QA_CLIP_IGNORE_BOTTOM)
                ):
                    touches_edge = True
                for neighbor_y, neighbor_x in (
                    (current_y - 1, current_x),
                    (current_y + 1, current_x),
                    (current_y, current_x - 1),
                    (current_y, current_x + 1),
                ):
                    if (
                        0 <= neighbor_y < height
                        and 0 <= neighbor_x < width
                        and salient[neighbor_y, neighbor_x]
                        and not visited[neighbor_y, neighbor_x]
                    ):
                        visited[neighbor_y, neighbor_x] = True
                        stack.append((neighbor_y, neighbor_x))
            if touches_edge and area >= min_area:
                components.append(
                    {
                        "area_pixels": area,
                        "area_ratio": area / float(width * height),
                        "bbox": [min_x, min_y, max_x + 1, max_y + 1],
                        "sampled_size": [width, height],
                        "rgb": rgb[min_y : max_y + 1, min_x : max_x + 1].mean(axis=(0, 1)).round(1).tolist(),
                    }
                )
    components.sort(key=lambda component: component["area_ratio"], reverse=True)
    return components


def _audio_metrics(video: Path) -> dict[str, float | None]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video),
        "-filter_complex",
        "[0:a]ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    output = result.stderr
    peaks = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", output, re.IGNORECASE)
    loudness_values = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", output, re.IGNORECASE)
    true_peak = float(peaks[-1]) if peaks else None
    integrated = float(loudness_values[-1]) if loudness_values else None
    return {"true_peak_dbtp": true_peak, "integrated_lufs": integrated}


def _issue(issue_type: str, severity: str, timestamp: float | None, detail: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": issue_type,
        "severity": severity,
        "timestamp": round(float(timestamp), 6) if timestamp is not None else None,
        "detail": detail,
    }
    payload.update(extra)
    return payload


def run_qa(
    video_path: str | Path,
    report_path: str | Path | None = None,
    sample_interval: float = config.QA_SAMPLE_INTERVAL,
    print_report: bool = True,
) -> dict[str, Any]:
    """Inspect a rendered video and write a machine-readable QA report."""
    video = Path(video_path).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if report_path is None:
        report = video.parent / "qa_report.json"
    else:
        report = Path(report_path).resolve()
    report.parent.mkdir(parents=True, exist_ok=True)

    info = _media_info(video)
    issues: list[dict[str, Any]] = []
    if not info["video_stream"]:
        issues.append(_issue("missing_video_stream", "critical", None, "No video stream found"))
    if not info["audio_stream"]:
        issues.append(_issue("missing_audio_stream", "critical", None, "No audio stream found"))

    duration = float(info["video_duration"] or info["format_duration"] or 0.0)
    timestamps = _sample_timestamps(duration, sample_interval)
    frames: list[Image.Image] = []
    luminance_values: list[float] = []
    dark_frames: list[float] = []
    duplicate_pairs: list[dict[str, float]] = []
    clipped_subjects: list[dict[str, Any]] = []

    previous_array: np.ndarray | None = None
    previous_timestamp: float | None = None
    for timestamp in timestamps:
        frame = _extract_frame(video, timestamp)
        frames.append(frame)
        luminance = _mean_luminance(frame)
        luminance_values.append(luminance)
        if luminance < config.QA_DARK_LUMA:
            dark_frames.append(timestamp)
            issues.append(
                _issue(
                    "dark_frame",
                    "critical",
                    timestamp,
                    f"Mean luminance {luminance:.2f} is below {config.QA_DARK_LUMA:.2f}",
                    luminance=round(luminance, 3),
                )
            )
        current_array = _frame_array(frame)
        if previous_array is not None and previous_timestamp is not None:
            difference = _mean_absolute_difference(previous_array, current_array)
            if difference < config.QA_DUPLICATE_MAD:
                duplicate_pairs.append(
                    {
                        "timestamp": timestamp,
                        "previous_timestamp": previous_timestamp,
                        "mean_abs_difference": difference,
                    }
                )
                issues.append(
                    _issue(
                        "frozen_frame",
                        "critical",
                        timestamp,
                        f"Frame is nearly identical to the previous sample ({difference:.4f} MAD)",
                        previous_timestamp=previous_timestamp,
                        mean_abs_difference=round(difference, 5),
                    )
                )
        previous_array = current_array
        previous_timestamp = timestamp

        components = _salient_components(frame)
        if components:
            component = components[0]
            clipped_subjects.append({"timestamp": timestamp, "component": component})
            issues.append(
                _issue(
                    "subject_clipped",
                    "critical",
                    timestamp,
                    "A salient foreground component touches the frame edge",
                    area_ratio=round(float(component["area_ratio"]), 5),
                    bbox=component["bbox"],
                    rgb=component["rgb"],
                )
            )

    duration_drift = None
    if info["video_duration"] is not None and info["audio_duration"] is not None:
        duration_drift = abs(float(info["video_duration"]) - float(info["audio_duration"]))
        if duration_drift > config.QA_AUDIO_DRIFT:
            issues.append(
                _issue(
                    "audio_duration_mismatch",
                    "critical",
                    None,
                    f"Audio/video duration drift is {duration_drift:.3f}s (limit {config.QA_AUDIO_DRIFT:.3f}s)",
                    video_duration=round(float(info["video_duration"]), 4),
                    audio_duration=round(float(info["audio_duration"]), 4),
                )
            )

    audio_metrics = {"true_peak_dbtp": None, "integrated_lufs": None}
    if info["audio_stream"]:
        audio_metrics = _audio_metrics(video)
        true_peak = audio_metrics.get("true_peak_dbtp")
        if true_peak is not None and float(true_peak) > config.QA_PEAK_LIMIT:
            issues.append(
                _issue(
                    "audio_peak_clipping",
                    "critical",
                    None,
                    f"True peak {float(true_peak):.2f} dBTP exceeds {config.QA_PEAK_LIMIT:.2f} dBTP",
                    true_peak_dbtp=round(float(true_peak), 3),
                )
            )
        if true_peak is None:
            issues.append(
                _issue(
                    "audio_peak_unavailable",
                    "warning",
                    None,
                    "Could not parse true peak from FFmpeg ebur128 output",
                )
            )

    critical_count = sum(1 for issue in issues if issue["severity"] == "critical")
    warning_count = sum(1 for issue in issues if issue["severity"] == "warning")
    report_payload = {
        "video": str(video),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": critical_count == 0,
        "summary": {
            "critical_failures": critical_count,
            "warnings": warning_count,
            "sampled_frames": len(timestamps),
            "sample_interval_seconds": sample_interval,
        },
        "checks": {
            "video_stream": bool(info["video_stream"]),
            "audio_stream": bool(info["audio_stream"]),
            "width": info["width"],
            "height": info["height"],
            "fps": round(float(info["fps"]), 3) if info["fps"] else None,
            "duration_seconds": round(duration, 3),
            "video_duration_seconds": round(float(info["video_duration"]), 3) if info["video_duration"] else None,
            "audio_duration_seconds": round(float(info["audio_duration"]), 3) if info["audio_duration"] else None,
            "duration_drift_seconds": round(duration_drift, 4) if duration_drift is not None else None,
            "integrated_lufs": audio_metrics.get("integrated_lufs"),
            "true_peak_dbtp": audio_metrics.get("true_peak_dbtp"),
            "sampled_timestamps": timestamps,
            "mean_luminance": round(float(np.mean(luminance_values)), 3) if luminance_values else None,
            "minimum_luminance": round(float(np.min(luminance_values)), 3) if luminance_values else None,
            "dark_frames": dark_frames,
            "duplicate_pairs": duplicate_pairs,
            "clipped_subjects": clipped_subjects,
        },
        "issues": issues,
    }
    with report.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, ensure_ascii=False, indent=2)
    if print_report:
        print(json.dumps(report_payload, ensure_ascii=False, indent=2))
    return report_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run automated QA on a rendered video.")
    parser.add_argument("video", help="Path to the MP4 to inspect")
    parser.add_argument("--report", default=None, help="Output path for qa_report.json")
    parser.add_argument("--interval", type=float, default=config.QA_SAMPLE_INTERVAL, help="Frame sampling interval in seconds")
    parser.add_argument("--quiet", action="store_true", help="Write the report without printing it")
    args = parser.parse_args(argv)
    try:
        report = run_qa(args.video, args.report, args.interval, print_report=not args.quiet)
    except Exception as exc:
        print(f"QA failed to run: {exc}", file=sys.stderr)
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
