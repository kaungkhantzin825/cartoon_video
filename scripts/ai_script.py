"""Write a story spec (scenes, Burmese narration, actions) from a plain story with Gemini.

The output is the spec format that ``spec_to_storyboard.py`` converts into a
renderable storyboard. The API key comes from ``--api-key``, the
``GEMINI_API_KEY`` environment variable, a ``.env`` file in the project
root (``GEMINI_API_KEY=...``), or the built-in DEFAULT_API_KEY.

    python scripts/ai_script.py --story-file my_story.txt --name my_story --duration 60
    python scripts/spec_to_storyboard.py storyboards/my_story.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-flash-latest"
# Built-in key (the owner chose to publish it). GEMINI_API_KEY in the environment or .env overrides it.
DEFAULT_API_KEY = "AIzaSyCC1R38SEFYutxBiF1QvKgOs8bVxNAvoJ4"
MODELS = ["gemini-flash-latest", "gemini-pro-latest", "gemini-2.5-flash", "gemini-2.5-pro"]

PROMPT = """You are a storyboard writer for short vertical Burmese cartoon videos (stickman style, TikTok/Facebook reels).
Turn the user's story into a {duration:.0f}-second video with {scenes} scenes.

Return ONLY JSON in exactly this shape:
{{
  "title": "<short Burmese title>",
  "scenes": [
    {{
      "background": "<english_snake_case place + time/weather>",
      "characters": [
        {{"id": "<english_snake_case role>", "position": "<position>", "action": "<english_snake_case action>", "expression": "<english_snake_case feeling>"}}
      ],
      "narration": "<Burmese narration for this scene>",
      "impact_word": "<1-2 Burmese words copied exactly from narration>",
      "sfx": ["<english_snake_case sound>"]
    }}
  ]
}}

Rules:
- narration: natural spoken Burmese (Myanmar Unicode), storyteller voice, one or two sentences,
  {min_chars}-{max_chars} characters. No English words, no digits, no emoji.
  Write Burmese normally: NO space between syllables. Put a space only between short phrases (every 2-4 words),
  like this example: "ငယ်ငယ်တုန်းက မိုးရာသီ ကျောင်းဆင်းချိန်ဟာ အပျော်ဆုံး အချိန်တစ်ခုပါပဲ"
  Together the scenes tell the whole story with a clear beginning, a twist, and a warm or funny ending.
- impact_word must appear exactly inside that scene's narration.
- background must contain one of: village, school, market, road, kitchen, home, room, camp, tent, city_gate, castle,
  hill, mountain, forest, clinic, river, sea, boat. Add time/weather words when useful: morning, sunset, night, rain, storm, after_rain.
- characters: 1-3 per scene, keep the same id for the same person in every scene.
  id should contain a role word: child, boy, girl, student, friend, friends (a pair), mother, grandma, man, woman,
  king, commander, soldier, guard, chubby, brute, teacher, farmer, monk.
- position: far_left, left, center_left, center, center_right, right, far_right. Do not put two characters in the same position.
- action must contain one of: idle, talk, walk, run, jump, sneak, push, pull, point, wave, scold, offer, give, eat,
  drink, cheer, laugh, shocked, look_down, hold, dismiss, blasted.
- expression must contain one of: happy, excited, laughing, calm, sad, worried, nervous, shocked, scared, angry, annoyed,
  smug, proud, sneaky, greedy.
- sfx: 0-2 sounds, each containing one of: rain, thunder, splash, bell, coin, drum, explosion, fire, door, wind, whoosh,
  sparkle, laugh, roll, grumble.
"""

WHITEBOARD_RULES = """
This video uses the WHITEBOARD explainer look: black hand-drawn stickmen on white paper, simple line-art furniture and
pop-up icons that make each idea instantly clear (like popular stickman explainer channels). For every scene ALSO add:
  "icons": 1-2 objects {"icon": "<name>", "word": "<the Burmese word in this scene's narration when it should appear>"},
           icon names: lightbulb, question, exclaim, clock, heart, money, coin, arrow_up, arrow_down, trophy, star,
           check, cross, zzz, sweat, chart, book, phone, list, calendar, fire, angry, music.
           "word" must be copied exactly from the narration. The first icon appears in a thought bubble when the
           main character is thinking, worried or sitting.
  "furniture": 0-2 items from: desk, chair, board, stairs, door, window, bed, tree, house, shelf, plant, podium.
and per character optionally "color": "#rrggbb" to give ONE important character a coloured shirt (e.g. a red hoodie).
Prefer these actions: think, sit_at_desk_writing, sit_at_desk_stressed, facepalm, shrug, present_at_board, read_list,
look_at_phone, point, cheer, walk, run, talk, wave, shocked. Keep 1-2 characters per scene, positions left/center_left/right.
"""


# ---------------------------------------------------------------- key / API


def load_api_key(explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return DEFAULT_API_KEY


def save_api_key(key: str) -> None:
    env_file = ROOT / ".env"
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.is_file() else []
    lines = [line for line in lines if not line.strip().startswith("GEMINI_API_KEY=")]
    lines.append(f"GEMINI_API_KEY={key.strip()}")
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def call_gemini(prompt: str, api_key: str, model: str = DEFAULT_MODEL, temperature: float = 0.9) -> str:
    """Call Gemini; on busy errors (429/500/503) wait and retry, then fall back to other models."""
    models = [model] + [m for m in MODELS if m != model]
    last: Exception | None = None
    for name in models[:3]:
        for attempt in range(3):
            try:
                return _call_gemini_once(prompt, api_key, name, temperature)
            except _Busy as exc:
                last = exc
                print(f"  {name} is busy, retrying ({attempt + 1}/3)...", file=sys.stderr)
                time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"Gemini is busy, try again in a minute. ({last})")


class _Busy(RuntimeError):
    pass


def _call_gemini_once(prompt: str, api_key: str, model: str, temperature: float) -> str:
    if not api_key:
        raise RuntimeError("No Gemini API key. Put GEMINI_API_KEY=... in .env or pass --api-key.")
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    request = urllib.request.Request(
        API_URL.format(model=model),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except Exception:  # noqa: BLE001 - keep the raw text
            pass
        if exc.code == 403 and "leak" in str(detail).lower():
            raise RuntimeError("Google blocked this Gemini key because it was published (leaked). Make a new key at "
                               "aistudio.google.com and paste it in the UI (it is saved to .env, not to git).") from exc
        if exc.code in (429, 500, 503):
            raise _Busy(f"{exc.code}: {detail}") from exc
        raise RuntimeError(f"Gemini error {exc.code}: {detail}") from exc
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no answer: {data.get('promptFeedback', data)}")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


# ----------------------------------------------------------------- building


def _clean_narration(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9]+", "", str(text))
    text = text.replace('"', "").replace("“", "").replace("”", "")
    return re.sub(r"\s+", " ", text).strip()


def _syllable_spaced(text: str) -> bool:
    tokens = _clean_narration(text).split()
    return bool(tokens) and sum(len(tok) for tok in tokens) / len(tokens) < 4.5


def build_spec(draft: dict[str, Any], duration: float, style: str = "stickman") -> dict[str, Any]:
    """Turn Gemini's draft into a timed spec. Scene length follows narration length."""
    scenes_in = [s for s in draft.get("scenes", []) if _clean_narration(s.get("narration", ""))]
    if not scenes_in:
        raise RuntimeError("The AI answer has no scenes with narration.")
    lengths = [max(20, len(_clean_narration(s["narration"]))) for s in scenes_in]
    total = float(sum(lengths))
    raw = [duration * n / total for n in lengths]
    # keep every scene between 5 and 14 seconds, then rescale to the exact duration
    raw = [min(14.0, max(5.0, d)) for d in raw]
    scale = duration / sum(raw)
    spans = [d * scale for d in raw]

    spec: dict[str, Any] = {
        "title": _clean_narration(draft.get("title", "")) or "ကာတွန်း",
        "character_style": style,
        "format": {"width": 1080, "height": 1920, "fps": 30, "target_duration_sec": float(duration), "language": "my"},
        "audio_mix": {"target_lufs": -14.0, "true_peak_dbtp": -2.0},
        "scenes": [],
    }
    t = 0.0
    zooms = [(1.0, 1.10), (1.05, 1.16), (1.0, 1.08), (1.08, 1.18)]
    for index, (scene, span) in enumerate(zip(scenes_in, spans), start=1):
        start, end = round(t, 2), round(t + span, 2) if index < len(scenes_in) else float(duration)
        t += span
        narration = _clean_narration(scene["narration"])
        impact = _clean_narration(scene.get("impact_word", ""))
        if not impact or impact not in narration:
            impact = ""
        characters = []
        used = set()
        for char in (scene.get("characters") or [])[:3]:
            position = str(char.get("position", "center"))
            if position in used:
                position = next(p for p in ("left", "right", "center", "center_left", "center_right") if p not in used)
            used.add(position)
            entry = {
                "id": re.sub(r"[^a-z0-9_]+", "_", str(char.get("id", "person")).lower()).strip("_") or "person",
                "position": position,
                "action": str(char.get("action", "idle")),
                "expression": str(char.get("expression", "calm")),
            }
            if re.match(r"^#[0-9a-fA-F]{6}$", str(char.get("color", ""))):
                entry["color"] = char["color"]
            characters.append(entry)
        sfx = []
        for k, cue in enumerate((scene.get("sfx") or [])[:2]):
            at = start + 0.5 + k * max(1.0, (end - start) * 0.4)
            if at < end - 0.3:
                sfx.append({"time_sec": round(at, 2), "cue": str(cue), "gain_db": -9.0})
        z0, z1 = zooms[(index - 1) % len(zooms)]
        spec["scenes"].append({
            "scene_id": f"scene_{index:02d}",
            "start_sec": start,
            "end_sec": end,
            "background": str(scene.get("background", "village")),
            "camera": {"type": "zoom_in", "start_scale": z0, "end_scale": z1},
            "characters": characters,
            "subtitle": {"start_sec": round(start + 0.3, 2), "end_sec": round(end - 0.4, 2),
                         "text": narration, "impact_word": impact},
            "sfx": sfx,
            **({"icons": [i if isinstance(i, dict) else str(i) for i in scene.get("icons", [])][:2]} if scene.get("icons") else {}),
            **({"furniture": [str(f) for f in scene.get("furniture", [])][:2]} if scene.get("furniture") else {}),
        })
    return spec


STYLES = ("whiteboard", "stickman", "cartoon")


def write_script(story: str, duration: float = 60.0, api_key: str | None = None, model: str = DEFAULT_MODEL,
                 style: str = "whiteboard") -> dict[str, Any]:
    scenes = max(3, min(10, round(duration / 9.0)))
    seconds_per_scene = duration / scenes
    prompt = PROMPT.format(duration=duration, scenes=scenes,
                           # Burmese TTS speaks ~13 characters a second; fill most of each scene with voice
                           min_chars=int(seconds_per_scene * 9), max_chars=int(seconds_per_scene * 12))
    if style == "whiteboard":
        prompt += WHITEBOARD_RULES
    prompt += "\nStory:\n" + story.strip()
    key = load_api_key(api_key)
    last_error: Exception | None = None
    for _ in range(3):
        try:
            draft = _parse_json(call_gemini(prompt, key, model))
            spaced = sum(_syllable_spaced(s.get("narration", "")) for s in draft.get("scenes", []))
            if spaced > len(draft.get("scenes", [])) // 2:
                raise ValueError("narration has a space between every syllable")
            return build_spec(draft, duration, style=style)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"Could not read the AI answer as a script: {last_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a cartoon story spec with Gemini.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--story", help="Story text")
    source.add_argument("--story-file", help="UTF-8 text file with the story")
    parser.add_argument("--name", required=True, help="File name (English letters), e.g. lazy_cat")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--style", choices=STYLES, default="whiteboard",
                        help="whiteboard = black stickmen on white paper (default); stickman = stickmen in drawn scenes; cartoon = clothed")
    args = parser.parse_args(argv)
    story = args.story or Path(args.story_file).read_text(encoding="utf-8")
    spec = write_script(story, args.duration, args.api_key, args.model, style=args.style)
    out = ROOT / "storyboards" / f"{args.name}.json"
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote storyboards/{out.name}: {len(spec['scenes'])} scenes")
    for scene in spec["scenes"]:
        print(f"  {scene['scene_id']} {scene['start_sec']:5.1f}-{scene['end_sec']:5.1f}s  {scene['subtitle']['text']}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
