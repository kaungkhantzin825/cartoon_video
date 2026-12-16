"""CLI entry point for the vertical story video pipeline."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import config
from src.audio_mixer import AudioMixer
from src.qa_checker import run_qa
from src.scene_renderer import SceneRenderer, load_storyboard
from src.subtitle_engine import SubtitleEngine


def _require_tools() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "ffmpeg and ffprobe must be available in PATH. "
            "Install FFmpeg and reopen the terminal before rendering."
        )
    return ffmpeg, ffprobe


def _render_video(
    storyboard: dict,
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    duration: float,
) -> Path:
    config.ensure_directories()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg, _ = _require_tools()
    renderer = SceneRenderer(storyboard, width, height, fps, duration)
    subtitle_engine = SubtitleEngine(storyboard, width, height)
    print(
        f"Rendering {width}x{height} @ {fps}fps for {duration:.2f}s "
        f"({int(round(duration * fps))} frames)"
    )
    print(f"Subtitle shaper: {subtitle_engine.diagnostics()}")

    soundtrack_path = config.CACHE_DIR / f"{output_path.stem}_soundtrack.wav"
    mixer = AudioMixer(storyboard, duration)
    print("Mixing voiceover, SFX, and BGM...")
    mixer.mix(soundtrack_path)

    silent_path = config.CACHE_DIR / f"{output_path.stem}_silent.mp4"
    encode_command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        config.VIDEO_CODEC,
        "-preset",
        config.VIDEO_PRESET,
        "-crf",
        str(config.VIDEO_CRF),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(silent_path),
    ]
    process = subprocess.Popen(
        encode_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None:
        raise RuntimeError("Could not open FFmpeg stdin")
    frame_count = max(1, int(round(duration * fps)))
    progress_step = max(1, frame_count // 10)
    try:
        for index, (timestamp, frame) in enumerate(renderer.iter_frames(duration)):
            frame = subtitle_engine.render(frame, timestamp)
            process.stdin.write(frame.tobytes())
            if index % progress_step == 0 or index == frame_count - 1:
                percent = (index + 1) / frame_count * 100.0
                print(f"  frame {index + 1}/{frame_count} ({percent:5.1f}%)")
    except Exception:
        process.kill()
        raise
    finally:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Video encoding failed:\n{stderr}")

    mux_command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(silent_path),
        "-i",
        str(soundtrack_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        config.AUDIO_BITRATE,
        "-ar",
        str(config.AUDIO_SAMPLE_RATE),
        "-ac",
        str(config.AUDIO_CHANNELS),
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    mux_result = subprocess.run(mux_command, capture_output=True, text=True)
    if mux_result.returncode != 0:
        raise RuntimeError(f"Audio/video mux failed:\n{mux_result.stderr}")

    print(f"Wrote {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a vertical story video from a JSON storyboard.")
    parser.add_argument(
        "--storyboard",
        default="storyboards/sample_story.json",
        help="Path to the storyboard JSON file",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Render a 3-second low-resolution preview")
    mode.add_argument("--full", action="store_true", help="Render the full-resolution storyboard")
    mode.add_argument("--qa-only", action="store_true", help="Run QA against an existing output video")
    parser.add_argument("--output", default=None, help="Override the output MP4 path")
    parser.add_argument("--qa-report", default=None, help="Override the QA report path")
    args = parser.parse_args(argv)

    try:
        _require_tools()
        storyboard_path = Path(args.storyboard)
        if not storyboard_path.is_file():
            raise FileNotFoundError(f"Storyboard not found: {storyboard_path}")
        storyboard = load_storyboard(storyboard_path)

        if args.qa_only:
            if args.output:
                video_path = Path(args.output)
            else:
                final_path = config.OUTPUT_DIR / "final.mp4"
                preview_path = config.OUTPUT_DIR / "preview.mp4"
                video_path = final_path if final_path.is_file() else preview_path
            if not video_path.is_file():
                raise FileNotFoundError(f"No output video found at {video_path}")
            report = run_qa(video_path, args.qa_report)
            return 0 if report["passed"] else 1

        storyboard_duration = float(storyboard.get("duration", 10.0))
        if args.preview:
            width = config.PREVIEW_WIDTH
            height = config.PREVIEW_HEIGHT
            fps = config.PREVIEW_FPS
            duration = min(config.PREVIEW_DURATION, storyboard_duration)
            output_path = Path(args.output) if args.output else config.OUTPUT_DIR / "preview.mp4"
        else:
            width = int(storyboard.get("width", config.WIDTH))
            height = int(storyboard.get("height", config.HEIGHT))
            fps = int(storyboard.get("fps", config.FPS))
            duration = storyboard_duration
            output_path = Path(args.output) if args.output else config.OUTPUT_DIR / "final.mp4"

        _render_video(storyboard, output_path, width, height, fps, duration)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
