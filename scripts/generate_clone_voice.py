"""Narrate a storyboard with a cloned Myanmar voice (VoxCPM2).

Each ``audio.voiceover`` cue is spoken in the voice from
``assets/voice/voices.json`` (a reference recording plus its exact text).
The script saves one MP3 per line and rewrites each cue's ``source``,
``duration`` and ``voice`` in the storyboard, like
``generate_myanmar_voice.py`` does for edge-tts. Lines are saved as MP3
(WAV files are git-ignored).

Two ways to run the model:

* local (default): VoxCPM2 on this machine's GPU (Kaggle/Colab T4).
      pip install voxcpm soundfile
      python scripts/generate_clone_voice.py --storyboard storyboards/thread_ball_siege_render.json

* api: your running app_api.py server (VoxCPM2 behind ngrok).
      python scripts/generate_clone_voice.py --storyboard ... --api https://xxxx.ngrok-free.app

A line longer than its subtitle window is sped up with FFmpeg (up to
``--max-speed``) so the narration stays in sync with the pictures.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "voice_clone"


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} was not found in PATH")
    return path


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"Could not read {path}")
    return float(result.stdout.strip())


def finish_audio(raw: Path, target: Path, speed: float) -> None:
    """Trim edge silence, apply speed-up, and write a 48 kHz MP3."""
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
    filters = [trim, "areverse", trim, "areverse"]
    remaining = speed
    while remaining > 1.0001:
        step = min(2.0, remaining)
        filters.append(f"atempo={step:.4f}")
        remaining /= step
    result = subprocess.run(
        [tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw),
         "-af", ",".join(filters), "-ar", "48000", "-ac", "1",
         "-c:a", "libmp3lame", "-b:a", "192k", str(target)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed on {raw}:\n{result.stderr}")


def download(url: str, path: Path, headers: dict[str, str] | None = None) -> Path:
    request = urllib.request.Request(url, headers={"User-Agent": "cartoon-video", **(headers or {})})
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    if path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded an empty file from {url}")
    return path


class LocalVoice:
    """VoxCPM2 running in this process (needs a CUDA GPU)."""

    def __init__(self, voice: dict[str, str], cfg: float, steps: int) -> None:
        import torch
        from voxcpm import VoxCPM

        if not torch.cuda.is_available():
            print("Warning: no CUDA GPU; VoxCPM2 on CPU is very slow.", file=sys.stderr)
        self.torch = torch
        url = voice["sample_url"]
        suffix = Path(urllib.parse.urlparse(url).path).suffix or ".wav"
        self.reference = CACHE / f"reference{suffix}"
        if not self.reference.is_file():
            download(url, self.reference)
        self.prompt_text = voice["sample_text"].strip()
        self.cfg = cfg
        self.steps = steps
        print("Loading VoxCPM2 (first run downloads the model)...")
        self.model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
        self.sample_rate = int(getattr(getattr(self.model, "tts_model", None), "sample_rate", 48000))

    def speak(self, text: str, path: Path) -> Path:
        import numpy as np
        import soundfile as sf

        with self.torch.no_grad():
            wav = self.model.generate(
                text=text + " ",
                prompt_wav_path=str(self.reference),
                prompt_text=self.prompt_text,
                cfg_value=self.cfg,
                inference_timesteps=self.steps,
            )
        if isinstance(wav, self.torch.Tensor):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 0.99:
            wav *= 0.99 / peak
        sf.write(str(path), wav, self.sample_rate, subtype="PCM_16")
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return path


class ApiVoice:
    """Client for app_api.py (POST /api/v1/generate, poll status, download)."""

    HEADERS = {"ngrok-skip-browser-warning": "1"}

    def __init__(self, base_url: str, voice: dict[str, str], cfg: float, steps: int) -> None:
        self.base = base_url.rstrip("/")
        self.voice = voice
        self.cfg = cfg
        self.steps = steps

    def _json(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"User-Agent": "cartoon-video", **self.HEADERS}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{url} -> HTTP {exc.code}: {detail}") from exc

    def speak(self, text: str, path: Path, timeout: float = 900.0) -> Path:
        job = self._json(
            f"{self.base}/api/v1/generate",
            {
                "text_input": text,
                "prompt_text": self.voice["sample_text"],
                "audio_path": self.voice["sample_url"],
                "cfg_value": self.cfg,
                "inference_timesteps": self.steps,
            },
        )
        name = job["file_name"]
        started = time.time()
        while True:
            status = self._json(f"{self.base}/api/v1/status/{name}")
            if status.get("status") == "done":
                break
            if status.get("status") == "error":
                raise RuntimeError(f"Server error for {name}: {status.get('error')}")
            if time.time() - started > timeout:
                raise TimeoutError(f"{name} not ready after {timeout:.0f}s")
            time.sleep(3.0)
        return download(f"{self.base}/api/v1/download/{name}", path, self.HEADERS)


def subtitle_window(data: dict[str, Any], cue: dict[str, Any]) -> float:
    """Time the line may take: its subtitle's span, else the cue's own duration."""
    start = float(cue.get("start", 0.0))
    for subtitle in data.get("subtitles", []) or []:
        if abs(float(subtitle.get("start", -99.0)) - start) <= 0.6:
            return max(0.3, float(subtitle.get("end", start)) - start)
    return max(0.3, float(cue.get("window", cue.get("duration", 2.0))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Narrate a storyboard with a cloned Myanmar voice (VoxCPM2).")
    parser.add_argument("--storyboard", required=True)
    parser.add_argument("--output-storyboard", default=None, help="Default: overwrite --storyboard")
    parser.add_argument("--voice", default="male", help="Key in the voices file")
    parser.add_argument("--voices-file", default="assets/voice/voices.json")
    parser.add_argument("--api", default=None, help="app_api.py server URL; omit to run VoxCPM2 locally")
    parser.add_argument("--out-dir", default="assets/voice")
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-speed", type=float, default=1.25,
                        help="Largest speed-up used to fit a line into its subtitle window")
    parser.add_argument("--only", default=None, help="Comma-separated line numbers to redo, e.g. 2,5")
    args = parser.parse_args(argv)

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    storyboard_path = resolve(args.storyboard)
    output_path = resolve(args.output_storyboard) if args.output_storyboard else storyboard_path
    voices = json.loads(resolve(args.voices_file).read_text(encoding="utf-8"))
    if args.voice not in voices:
        print(f"Voice '{args.voice}' not in {args.voices_file}: {sorted(voices)}", file=sys.stderr)
        return 1
    voice = voices[args.voice]
    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    cues = (data.get("audio", {}) or {}).get("voiceover", []) or []
    if not cues:
        print("Storyboard has no audio.voiceover cues", file=sys.stderr)
        return 1
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    only = {int(item) for item in args.only.split(",")} if args.only else None

    engine = (
        ApiVoice(args.api, voice, args.cfg, args.steps)
        if args.api
        else LocalVoice(voice, args.cfg, args.steps)
    )
    stem = storyboard_path.stem.removesuffix("_ai")
    for index, cue in enumerate(cues, start=1):
        text = str(cue.get("text", "")).strip()
        if not text or (only is not None and index not in only):
            continue
        window = subtitle_window(data, cue)
        raw = CACHE / f"{stem}_{args.voice}_{index:02d}_raw.wav"
        target = out_dir / f"{stem}_{args.voice}_line_{index:02d}.mp3"
        t0 = time.time()
        engine.speak(text, raw)
        finish_audio(raw, target, 1.0)
        natural = probe_duration(target)
        speed = 1.0
        if natural > window - 0.05:
            speed = min(args.max_speed, natural / max(0.1, window - 0.1))
            finish_audio(raw, target, speed)
        duration = probe_duration(target)
        note = "" if duration <= window else f"  WARNING: {duration - window:.2f}s longer than its subtitle"
        cue["source"] = target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target)
        cue.pop("words", None)  # word timings from another voice would be wrong; captions fall back to estimates
        cue["duration"] = round(duration, 3)
        cue["voice"] = f"voxcpm2:{args.voice}"
        cue.pop("rate", None)
        print(f"line {index:02d}: {duration:5.2f}s  window={window:5.2f}s  speed=x{speed:.2f}  "
              f"({time.time() - t0:4.1f}s){note}")

    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"updated {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
