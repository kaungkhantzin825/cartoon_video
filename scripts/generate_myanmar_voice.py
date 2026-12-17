from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parents[1]


def probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe was not found in PATH")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"Could not read {path}")
    return float(result.stdout.strip())


async def render_line(text: str, voice: str, rate: str, path: Path) -> list[list]:
    """Write the MP3 and return word timings [[start_s, duration_s, text], ...] within it."""
    try:
        communicator = edge_tts.Communicate(text, voice=voice, rate=rate, boundary="WordBoundary")
    except TypeError:  # older edge-tts: no word timings
        communicator = edge_tts.Communicate(text, voice=voice, rate=rate)
    words: list[list] = []
    with path.open("wb") as handle:
        async for chunk in communicator.stream():
            if chunk["type"] == "audio":
                handle.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append([round(chunk["offset"] / 1e7, 3), round(chunk["duration"] / 1e7, 3), chunk["text"]])
    return words


async def generate(storyboard_path: Path, output_storyboard: Path, voice: str, out_dir: Path) -> int:
    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    cues = data.get("audio", {}).get("voiceover", []) or []
    if not cues:
        raise RuntimeError("Storyboard has no audio.voiceover cues")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = storyboard_path.stem
    rates = ("+0%", "+4%", "+8%", "+12%", "+16%", "+20%", "+25%", "+30%")

    for index, cue in enumerate(cues, start=1):
        text = str(cue.get("text", "")).strip()
        if not text:
            continue
        window = max(0.2, float(cue.get("duration", 2.0)))
        target = out_dir / f"{stem}_line_{index:02d}.mp3"
        duration = 0.0
        selected_rate = rates[0]
        words: list[list] = []
        for rate in rates:
            words = await render_line(text, voice, rate, target)
            duration = probe_duration(target)
            selected_rate = rate
            if duration <= window + 0.05:
                break
        cue["source"] = target.relative_to(ROOT).as_posix()
        cue["duration"] = round(max(0.2, duration), 3)
        cue["voice"] = voice
        cue["rate"] = selected_rate
        if words:
            cue["words"] = words  # exact per-word timing for captions and icons
        else:
            cue.pop("words", None)
        print(
            f"line {index:02d}: {duration:6.2f}s  window={window:5.2f}s  "
            f"rate={selected_rate}  words={len(words):2d}  {target.name}"
        )

    output_storyboard.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"updated {output_storyboard}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Myanmar narration with edge-tts.")
    parser.add_argument("--storyboard", default="storyboards/foe_tote.json")
    parser.add_argument("--output-storyboard", default=None)
    parser.add_argument("--voice", default="my-MM-ThihaNeural")
    parser.add_argument("--out-dir", default="assets/voice")
    args = parser.parse_args(argv)

    storyboard_path = Path(args.storyboard)
    if not storyboard_path.is_absolute():
        storyboard_path = ROOT / storyboard_path
    if not storyboard_path.is_file():
        raise FileNotFoundError(f"Storyboard not found: {storyboard_path}")

    output_storyboard = Path(args.output_storyboard) if args.output_storyboard else storyboard_path
    if not output_storyboard.is_absolute():
        output_storyboard = ROOT / output_storyboard
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    try:
        return asyncio.run(generate(storyboard_path, output_storyboard, args.voice, out_dir))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
