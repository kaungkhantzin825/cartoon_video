"""Convert a high-level story spec into a renderable storyboard.

The spec format is the one in ``storyboards/thread_ball_siege.json``:
``format``, ``audio_mix`` and ``scenes`` with ``start_sec``/``end_sec``,
``background``, ``camera``, ``characters`` (id, position, action,
expression), ``subtitle`` (text, impact_word) and ``sfx`` (time_sec, cue).

The output has everything ``main.py`` needs: phrase captions with impact
words, voiceover cues (then run generate_myanmar_voice.py or
generate_clone_voice.py), synthesized SFX, 2-3 s shots that frame the
characters, an animated cast and an AI background prompt per location.
Words in the spec (e.g. "running", "laughing", "rain", "kitchen") choose
the actions, expressions, weather and fallback drawn scene, so the result
is a good first draft to fine-tune by hand.

    python scripts/spec_to_storyboard.py storyboards/rainy_school.json --out storyboards/rainy_school_render.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def words(text: str) -> set[str]:
    return set(re.split(r"[^a-z0-9]+", str(text).lower())) - {""}


def has(text: str, *keys: str) -> bool:
    lowered = str(text).lower()
    return any(key in lowered for key in keys)


# ----------------------------------------------------------------- mapping

SFX_RULES: list[tuple[tuple[str, ...], str, float]] = [
    (("rain",), "rain", 6.0),
    (("thunder",), "thunder", 2.5),
    (("splash", "puddle"), "splash", 1.0),
    (("bell", "ring"), "bell", 1.6),
    (("coin", "gold"), "coin", 0.6),
    (("drum",), "drum", 2.0),
    (("explosion", "boom", "blast"), "impact", 1.6),
    (("fire", "crackle", "campfire"), "fire", 3.0),
    (("creak", "door", "taut"), "creak", 1.2),
    (("hiss", "fuse", "spark"), "hiss", 1.6),
    (("roll", "rumble"), "roll", 2.0),
    (("grumble", "growl"), "grumble", 1.2),
    (("wind", "breeze", "leaves"), "wind", 3.0),
    (("whoosh", "swish", "swoosh", "debris", "flap", "zip", "unravel"), "whoosh", 0.7),
    (("chime", "sting", "piano", "chord", "sparkle", "magic"), "sparkle", 1.2),
    (("laugh", "crinkle", "sip", "pop"), "sparkle", 0.6),
]


def sfx_type(cue: str) -> tuple[str, float]:
    for keys, kind, duration in SFX_RULES:
        if has(cue, *keys):
            return kind, duration
    return "whoosh", 0.7


ACTION_RULES: list[tuple[tuple[str, ...], str]] = [
    (("blast", "blown", "flying"), "blasted"),
    (("jump", "hop", "leap"), "jump"),
    (("run", "rush", "race", "chase"), "run"),
    (("sneak", "creep", "tiptoe"), "sneak"),
    (("facepalm", "stress", "frustrat", "overwhelm", "headache", "panic"), "facepalm"),
    (("shrug",), "shrug"),
    (("present", "teach", "pitch", "explain_board", "lecture_board"), "present"),
    (("phone", "scroll", "texting", "mobile"), "phone"),
    (("think", "wonder", "confus", "ponder", "idea", "imagin", "dream"), "think"),
    (("read", "clipboard", "todo", "to_do", "list"), "read"),
    (("pull", "tug", "drag"), "pull"),
    (("push", "rolling", "roll"), "push"),
    (("wrap", "wind", "knit"), "wrap"),
    (("scold", "lecture"), "scold"),
    (("point",), "point"),
    (("dismiss", "waving_away", "shoo"), "dismiss"),
    (("wave", "waving"), "wave"),
    (("sip", "drink", "coffee", "tea"), "sip"),
    (("share", "sharing", "offer", "give", "snack", "eat"), "offer"),
    (("check", "looking_down", "count"), "look_down"),
    (("cheer", "celebrat", "shout", "laugh", "bet"), "cheer"),
    (("shock", "scared", "surpris", "reveal"), "shocked"),
    (("walk", "march"), "walk"),
    (("hold", "carry"), "hold"),
    (("talk", "say", "explain", "tell", "pretend"), "talk"),
]


def action_for(text: str) -> str:
    for keys, action in ACTION_RULES:
        if has(text, *keys):
            return action
    return "idle"


def face_for(expression: str) -> tuple[str, str]:
    """Return (mouth, expression) for the rig from a free-text expression."""
    e = expression.lower()
    if has(e, "angry", "furious", "menac", "annoyed", "skeptic"):
        return "frown", "angry" if has(e, "angry", "furious", "menac") else "annoyed"
    if has(e, "shock", "scared", "surpris"):
        return "o", "shocked"
    if has(e, "sneaky", "sly", "mischiev"):
        return "smirk", "sneaky"
    if has(e, "smug", "confident", "proud"):
        return "smirk", "smug"
    if has(e, "greed", "eager"):
        return "grin", "greedy"
    if has(e, "sheepish", "worried", "nervous", "innocent"):
        return "smile", "worried"
    if has(e, "laugh", "joy", "cheer", "playful", "excited", "delight", "happy", "carefree", "amused"):
        return "grin", "neutral"
    if has(e, "sad", "nostalg", "peace", "calm", "loving", "warm"):
        return "smile", "neutral"
    return "smile", "neutral"


POSITIONS = {
    "far_left": 0.20, "left": 0.28, "center_left": 0.38, "center": 0.50,
    "center_right": 0.62, "right": 0.72, "far_right": 0.80,
}

SCENE_RULES: list[tuple[tuple[str, ...], str, str | None]] = [
    (("explosion", "blast"), "explosion", None),
    (("tent",), "tent", None),
    (("camp",), "camp", "sneak"),
    (("city_gate", "castle", "fort", "siege"), "city_gate", None),
    (("hill", "mountain", "cliff"), "hill", None),
    (("kitchen", "home", "house", "veranda", "room"), "kitchen", None),
    (("clinic", "hospital", "doctor"), "clinic", None),
    (("sea", "ship", "boat", "river"), "ship", None),
    (("map",), "map", None),
]


def scene_kind(background: str) -> tuple[str, str | None]:
    for keys, environment, variant in SCENE_RULES:
        if has(background, *keys):
            return environment, variant
    return "village", "intro"


def palette_for(text: str) -> dict[str, str]:
    raining = has(text, "rain", "storm", "drizzle") and not has(text, "cleared", "after_rain", "stopped")
    if raining and not has(text, "night"):
        return {"sky_top": "#3a4656", "sky_mid": "#6a7888", "horizon": "#a8b4ba", "ground": "#4a4e48",
                "mid": "#5e665a", "accent": "#e8e2c8", "water": "#5a7080"}
    if has(text, "night", "dark", "moon"):
        return {"sky_top": "#0a1424", "sky_mid": "#1d3448", "horizon": "#4a5a6a", "ground": "#22262a",
                "mid": "#3a3a3a", "accent": "#ffcf7a", "water": "#2a4a5a"}
    if has(text, "sunset", "dusk", "evening"):
        return {"sky_top": "#2a2448", "sky_mid": "#c46a5a", "horizon": "#ffc27a", "ground": "#4a3a2e",
                "mid": "#7a5a42", "accent": "#ffd28a", "water": "#6a7a8a"}
    if has(text, "rain", "cloud", "storm"):
        return {"sky_top": "#3a4656", "sky_mid": "#6a7888", "horizon": "#a8b4ba", "ground": "#4a4e48",
                "mid": "#5e665a", "accent": "#e8e2c8", "water": "#5a7080"}
    if has(text, "dawn", "morning"):
        return {"sky_top": "#2a3a5a", "sky_mid": "#d98a6a", "horizon": "#ffd8a0", "ground": "#5a4a3a",
                "mid": "#7a6a52", "accent": "#ffe2a0", "water": "#7a9aaa"}
    return {"sky_top": "#5a8ab8", "sky_mid": "#a8c8e0", "horizon": "#f0e0b8", "ground": "#6a5a42",
            "mid": "#7a8a5a", "accent": "#ffe8a8", "water": "#6a9ab8"}


def weather_for(text: str) -> str | None:
    if has(text, "cleared", "after_rain", "stopped"):
        return None
    if has(text, "storm", "thunder"):
        return "storm"
    if has(text, "rain", "drizzle"):
        return "drizzle" if has(text, "cleared", "after", "stop") else "rain"
    return None


def style_for(char_id: str) -> tuple[str, dict[str, Any], float]:
    """Return (style name, style dict, body height) for a spec character id."""
    c = char_id.lower()
    if has(c, "mother", "mom", "aunt", "woman", "girl", "grandma"):
        return "mother", {"shirt": "#f2e6d2", "pattern": "#c86a4a", "longyi": "#8a3a5a", "hat": "bun"}, 0.25
    if has(c, "child", "kid", "boy", "student", "narrator", "friend"):
        return "student", {"shirt": "#ffffff", "pattern": "#e6e6e6", "longyi": "#2f6a46", "hat": "hair", "bag": "#3a5aa0"}, 0.19
    if has(c, "commander", "king", "general", "chief"):
        return "commander", {"shirt": "#b8262a", "pattern": "#e8b83c", "longyi": "#5a2020", "hat": "crown", "moustache": True, "width": 1.25}, 0.25
    if has(c, "chubby", "fat"):
        return "chubby", {"shirt": "#5a4e46", "pattern": "#2e2622", "longyi": "#3a332e", "hat": "helmet", "hat_color": "#4a3f38", "width": 1.45}, 0.21
    if has(c, "brute", "bruiser", "strong", "giant"):
        return "brute", {"shirt": "#3c3f47", "pattern": "#8a2a22", "longyi": "#25272c", "hat": "helmet", "hat_color": "#2a2c32", "width": 1.35, "moustache": True}, 0.24
    if has(c, "enemy", "soldier", "guard", "army"):
        return "guard", {"shirt": "#4a4e58", "pattern": "#2a2c32", "longyi": "#33363e", "hat": "helmet", "hat_color": "#3a3e48", "hold": "spear"}, 0.20
    hue = zlib.crc32(c.encode()) % 6
    shirts = ["#e07a28", "#3a8ac8", "#5aa04a", "#c84a8a", "#d8b03a", "#7a5ac8"]
    return c, {"shirt": shirts[hue], "pattern": "#3a2a22", "longyi": "#3f6a4a", "hat": "topknot"}, 0.22


def is_group(char_id: str) -> bool:
    c = char_id.lower()
    return c.endswith("s") and not c.endswith("ss") or has(c, "group", "crowd", "army", "friends")


# ----------------------------------------------------------------- build


def build_shots(duration: float, cast: list[dict[str, Any]], camera: dict[str, Any]) -> list[dict[str, Any]]:
    count = max(2, min(5, round(duration / 2.6)))
    leads = cast[:2] if cast else []
    shots: list[dict[str, Any]] = []
    start_scale = float(camera.get("start_scale", 1.0))
    end_scale = float(camera.get("end_scale", 1.08))
    lowest = max((member["y"] for member in cast), default=0.84)
    for index in range(count):
        is_last = index == count - 1
        if index == 0 or not leads:
            shot = {"focus": [0.5, min(0.66, lowest - 0.22)], "zoom": [start_scale, max(start_scale, end_scale) * 1.02]}
        else:
            lead = leads[(index - 1) % len(leads)]
            face_y = lead["y"] - lead["h"] * 0.80
            close = index % 2 == 0
            zoom = 2.1 if close else 1.65
            shot = {"focus": [lead["x"], round(face_y, 3)], "zoom": [zoom, zoom * 1.06], "screen_y": 0.40}
            if index == 1 or (close and is_last):
                shot["punch"] = True
        if not is_last:
            shot = {"duration": round(duration / count, 2), **shot}
        shots.append(shot)
    return shots


# --------------------------------------------------------------- whiteboard

THOUGHT_ICONS = {"question", "clock", "lightbulb", "heart", "money", "coin", "list", "calendar", "phone", "book",
                 "trophy", "chart", "fire", "music", "star"}
HEAD_ICONS = {"sweat": [-0.05, -0.02], "angry": [0.05, -0.08], "exclaim": [0.0, -0.13], "zzz": [0.06, -0.09],
              "lightbulb": [0.0, -0.13], "question": [0.05, -0.12]}
SEATED = {"idle": "sit", "talk": "sit", "think": "sit_think", "read": "sit_read", "facepalm": "sit_stress",
          "look_down": "sit_write", "sip": "sit_sip"}
WB_FLOOR = 0.84


def _icon_name(text: str) -> str | None:
    from src.whiteboard import ICONS

    t = re.sub(r"[^a-z_]", "", str(text).lower())
    aliases = {"idea": "lightbulb", "bulb": "lightbulb", "light_bulb": "lightbulb", "time": "clock", "cash": "money",
               "dollar": "money", "love": "heart", "todo": "list", "to_do": "list", "checklist": "list", "growth": "arrow_up",
               "up": "arrow_up", "down": "arrow_down", "loss": "arrow_down", "sleep": "zzz", "alert": "exclaim",
               "exclamation": "exclaim", "win": "trophy", "success": "trophy", "graph": "chart", "tick": "check", "wrong": "cross"}
    t = aliases.get(t, t)
    return t if t in ICONS else None


def whiteboard_scene(entry: dict[str, Any], scene: dict[str, Any]) -> None:
    """Turn a converted scene into the hand-drawn whiteboard look (paper, line-art furniture, icons)."""
    for key in ("palette", "background", "background_only", "weather", "variant"):
        entry.pop(key, None)
    entry["environment"] = "whiteboard"
    cast = entry["cast"]
    text = " ".join(str(c.get("action", "")) for c in scene.get("characters", []) or [])
    background = str(scene.get("background", "")).lower()
    furniture: list[dict[str, Any]] = []
    wanted = [str(f).lower() for f in scene.get("furniture", []) or []]
    for member in cast:
        member["x"] = 0.5 + (member["x"] - 0.5) * 0.6
    ordered = sorted(cast, key=lambda m: m["x"])
    for a, b in zip(ordered, ordered[1:]):
        if b["x"] - a["x"] < 0.20:
            shift = (0.20 - (b["x"] - a["x"])) / 2
            a["x"] -= shift
            b["x"] += shift
    for member in cast:
        member["x"] = round(min(0.70, max(0.30, member["x"])), 3)
    for member, char in zip(cast, (scene.get("characters") or [])):
        member["y"] = WB_FLOOR
        member.pop("move", None) if member["action"] not in ("walk", "run") else None
        words_ = str(char.get("action", "")).lower()
        if has(words_, "sit", "desk", "seated", "chair") or (has(words_, "write", "study", "work") and "desk" in wanted):
            base = "look_down" if has(words_, "write", "study", "work", "homework") else member["action"]
            member["action"] = SEATED.get(base, "sit")
            facing = 1 if member["face"] == "right" else -1
            furniture.append({"type": "chair", "x": round(member["x"] - facing * 0.005, 3), "seat": round(member["h"] * 0.17, 3),
                              "back": "left" if facing > 0 else "right"})
            if "desk" in wanted or has(words_, "desk", "write", "study", "work", "computer", "laptop"):
                furniture.append({"type": "desk", "x": round(member["x"] + facing * 0.13, 3), "w": 0.20,
                                  "top": round(member["h"] * 0.40, 3),
                                  "on": ["laptop"] if has(words_, "computer", "laptop") else ["papers"]})
        if member["action"] == "present":
            facing = 1 if member["face"] == "right" else -1
            furniture.append({"type": "board", "x": round(min(0.66, max(0.34, member["x"] + facing * 0.21)), 3), "w": 0.14})
    used = {f["type"] for f in furniture}
    centre = sum(m["x"] for m in cast) / len(cast) if cast else 0.5
    taken = [m["x"] for m in cast] + [f["x"] for f in furniture]

    def free_spot() -> float:
        return max((0.36, 0.43, 0.5, 0.57, 0.64), key=lambda x: min((abs(x - o) for o in taken), default=1.0))

    free_x = free_spot()
    extra = [w for w in wanted if w not in used and w != "chair"]
    if not extra and not furniture:
        for keys, kinds in ((("stair", "goal", "climb", "success"), ["stairs"]), (("office", "work", "company"), ["desk", "plant"]),
                            (("class", "school", "meeting", "present"), ["board"]), (("bed", "sleep", "night"), ["bed"]),
                            (("home", "house", "room", "kitchen"), ["plant"]), (("shop", "store", "market"), ["shelf"]),
                            (("park", "street", "village", "outside", "road", "garden"), ["tree", "house"])):
            if has(background, *keys) and not used & set(kinds):
                extra = kinds
                break
    for k, kind in enumerate(extra[:2]):
        side_x = 0.65 if centre <= 0.5 else 0.35
        item: dict[str, Any] = {"type": kind, "x": round(side_x + (0.0 if k == 0 else (0.08 if side_x > 0.5 else -0.08)), 3)}
        if kind in ("window", "house", "tree"):
            item["x"] = round(side_x + (0.03 if side_x > 0.5 else -0.03), 3)
        furniture.append(item)
        taken.append(item["x"])
    if has(text, "stress", "frustrat", "overwhelm", "panic") and not any(f["type"] == "papers" for f in furniture):
        furniture.append({"type": "papers", "x": round(centre + 0.08, 3), "y": 0.86})
    entry["furniture"] = furniture

    props: list[dict[str, Any]] = []
    icons: list[str] = []
    icon_words: dict[int, str] = {}
    for item in scene.get("icons", []) or []:
        name = _icon_name(item.get("icon", "") if isinstance(item, dict) else item)
        if name:
            if isinstance(item, dict) and item.get("word"):
                icon_words[len(icons)] = str(item["word"])
            icons.append(name)
    lead = cast[0] if cast else None
    first_prop = len(props)
    for k, icon in enumerate(icons[:3]):
        if lead is not None and k == 0 and icon in THOUGHT_ICONS and (
                lead["action"] in ("think", "sit_think", "facepalm", "sit_stress", "sit", "sit_read", "read", "idle", "shrug", "phone")
                or lead.get("expression") in ("worried", "shocked")):
            props.append({"type": "thought", "from": lead["id"], "icon": icon, "size": 0.042,
                          "side": 1 if lead["face"] == "right" else -1})
        elif lead is not None and icon in HEAD_ICONS and not any(p.get("from") == lead["id"] and p["type"] == "icon"
                                                                   and HEAD_ICONS.get(p["icon"]) == HEAD_ICONS[icon] for p in props):
            off = list(HEAD_ICONS[icon])
            if lead["face"] == "left":
                off[0] = -off[0]
            bubble = next((p for p in props if p["type"] == "thought"), None)
            if bubble is not None:  # keep clear of the thought bubble
                off = [-bubble["side"] * max(0.055, abs(off[0])), max(off[1], -0.06)]
            props.append({"type": "icon", "from": lead["id"], "icon": icon, "offset": off,
                          "size": 0.025 if icon == "sweat" else 0.04, "delay": 0.15 + 0.2 * k})
        else:
            free_x = free_spot()
            props.append({"type": "icon", "icon": icon, "x": free_x, "y": round(0.57 + 0.07 * (k % 2), 3), "size": 0.042,
                          "delay": 0.2 + 0.25 * k})
            taken.append(free_x)
    for k, prop in enumerate(props[first_prop:]):
        prop.pop("delay", None)  # timing comes from the spoken words (see SceneRenderer)
        if k in icon_words:
            prop["word"] = icon_words[k]
    entry["props"] = props
    entry["draw_on"] = round(min(2.0, max(1.0, entry["duration"] * 0.22)), 2)
    entry["shots"] = whiteboard_shots(entry["duration"], cast)


def whiteboard_shots(duration: float, cast: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calm explainer framing: the floor stays at ~76% of the screen so captions sit below the feet."""
    def focus(zoom: float, x: float) -> dict[str, Any]:
        visible = 0.645 / zoom
        return {"focus": [round(x, 3), round(WB_FLOOR - 0.26 * visible, 3)], "zoom": [zoom, zoom * 1.03], "screen_y": 0.5}

    count = max(1, min(3, round(duration / 3.5)))
    lead_x = min(0.6, max(0.4, cast[0]["x"])) if cast else 0.5
    plan = [focus(1.3, 0.5), focus(1.45, lead_x), focus(1.34, 0.5)]
    shots = []
    for index in range(count):
        shot = dict(plan[index % len(plan)])
        if index < count - 1:
            shot = {"duration": round(duration / count, 2), **shot}
        shots.append(shot)
    return shots


def convert(spec: dict[str, Any], story_id: str, stickman: bool = False) -> dict[str, Any]:
    fmt = spec.get("format", {}) or {}
    scenes_in = spec.get("scenes", []) or []
    duration = float(fmt.get("target_duration_sec", max((float(s.get("end_sec", 0)) for s in scenes_in), default=10.0)))
    out: dict[str, Any] = {
        "version": 1,
        "title": spec.get("title", story_id),
        "width": int(fmt.get("width", 1080)),
        "height": int(fmt.get("height", 1920)),
        "fps": int(fmt.get("fps", 30)),
        "duration": duration,
        "safe_zone": {"top": 160, "bottom": 240, "left": 96, "right": 96},
        "subtitle_mode": "phrase",
        "characters": {},
        "ai_style": {
            "style": "3D rendered cartoon background, Unreal Engine style, cinematic lighting, highly detailed, Myanmar, empty scene, no people",
            "negative": "people, person, man, woman, child, character, crowd, face, text, letters, watermark, logo",
            "backgrounds": {},
            "seed": zlib.crc32(story_id.encode()) % 10000,
        },
        "scenes": [],
        "subtitles": [],
        "audio": {"voiceover": [], "sfx": [], "bgm": {"start": 0.0, "duration": duration, "type": "ambient", "gain_db": -20.0, "seed": 700}},
    }
    look = str(spec.get("character_style", "")).lower()
    whiteboard = look == "whiteboard"
    for index, scene in enumerate(scenes_in, start=1):
        start = float(scene.get("start_sec", 0.0))
        end = float(scene.get("end_sec", start + 5.0))
        background = str(scene.get("background", f"scene_{index}"))
        environment, variant = scene_kind(background)
        context = f"{background} {scene.get('visual_style', '')}"
        cast: list[dict[str, Any]] = []
        characters = scene.get("characters", []) or []
        for char in characters:
            char_id = str(char.get("id", "character"))
            style_name, style, height = style_for(char_id)
            out["characters"].setdefault(style_name, style)
            position = str(char.get("position", "center")).lower()
            x = next((value for key, value in sorted(POSITIONS.items(), key=lambda kv: -len(kv[0])) if key in position), 0.5)
            y, h = 0.84, height
            if has(position, "background", "behind", "distance") or position.strip() in ("far", "far_away"):
                y, h = 0.74, height * 0.6
            action = action_for(str(char.get("action", "")))
            mouth, expression = face_for(str(char.get("expression", "")))
            face = "right" if x <= 0.5 else "left"
            members = 2 if is_group(char_id) else 1
            for k in range(members):
                member_style = style_name
                if style_name == "student" and members > 1 and k == 0:
                    # vary a group of children: one girl with long hair and a pink bag
                    member_style = "student_girl"
                    out["characters"].setdefault(member_style, {**style, "hat": "long", "bag": "#d0507a"})
                member = {
                    "id": f"{char_id}{k + 1 if members > 1 else ''}",
                    "style": member_style,
                    "x": round(min(0.72, max(0.24, x + k * 0.11 * (-1 if x > 0.5 else 1))), 3),
                    "y": round(y - k * 0.01, 3),
                    "h": round(h * (0.96 if k else 1.0), 3),
                    "face": face,
                    # in a group only the first member repeats a hand action; the rest react
                    "action": "cheer" if k and action in {"offer", "point", "hold"} else action,
                    "mouth": mouth,
                    "expression": expression,
                }
                if action in {"run", "walk", "sneak", "push"}:
                    # drift toward the centre so movers never leave the frame
                    member["move"] = [0.006 if member["x"] < 0.5 else -0.006, 0.0]
                    member["face"] = "right" if member["move"][0] > 0 else "left"
                cast.append(member)
        props: list[dict[str, Any]] = []
        if has(context, "puddle", "rain") and not has(context, "kitchen", "home", "veranda"):
            props += [{"type": "puddle", "x": 0.42, "y": 0.87, "w": 0.16, "layer": "back", "seed": index},
                      {"type": "puddle", "x": 0.66, "y": 0.90, "w": 0.12, "layer": "back", "seed": index + 7}]
        action_text = " ".join(str(c.get("action", "")) for c in characters)
        if re.search(r"\b(coins?|gold|bet|betting)\b", action_text.lower()):
            props.append({"type": "coins", "x": 0.5, "y": 0.86, "count": 10, "spread": 0.05})
        if has(action_text, "fire") or has(background, "campfire"):
            props.append({"type": "campfire", "x": 0.55, "y": 0.80, "size": 0.05})

        name = re.sub(r"[^a-z0-9]+", "_", background.lower()).strip("_") or f"scene_{index}"
        out["ai_style"]["backgrounds"][name] = background.replace("_", " ") + ", open ground in the foreground"
        entry: dict[str, Any] = {
            "id": str(scene.get("scene_id", f"scene_{index:02d}")),
            "start": start,
            "duration": round(end - start, 3),
            "environment": environment,
            "seed": 500 + index,
            "palette": palette_for(context),
            "background": name,
            "background_only": True,
            "cast": cast,
            "props": props,
            "shots": build_shots(end - start, cast, scene.get("camera", {}) or {}),
        }
        if variant:
            entry["variant"] = variant
        weather = weather_for(context)
        if weather:
            entry["weather"] = weather
        if whiteboard:
            whiteboard_scene(entry, scene)
        out["scenes"].append(entry)

        subtitle = scene.get("subtitle", {}) or {}
        if subtitle.get("text"):
            s_start = float(subtitle.get("start_sec", start + 0.4))
            s_end = float(subtitle.get("end_sec", end - 0.5))
            out["subtitles"].append({"start": s_start, "end": s_end, "text": subtitle["text"], "style": "default",
                                     "impact": subtitle.get("impact_word", "")})
            out["audio"]["voiceover"].append({"start": s_start, "duration": round(s_end - s_start, 3),
                                              "text": subtitle["text"], "gain_db": -1.5, "synth": "voice"})
        for k, cue in enumerate(scene.get("sfx", []) or []):
            kind, length = sfx_type(str(cue.get("cue", "")))
            at = float(cue.get("time_sec", start))
            length = min(length, max(0.2, end - at))
            out["audio"]["sfx"].append({"start": at, "duration": round(length, 2), "type": kind,
                                        "gain_db": float(cue.get("gain_db", -8.0)) - 2.0, "seed": 900 + index * 10 + k,
                                        "cue": cue.get("cue", "")})
    if whiteboard:
        out["phrase_center_y"] = 0.855
        out["ai_style"]["backgrounds"] = {}
        out["audio"]["bgm"]["gain_db"] = -22.0
        colours = {str(c.get("id")): str(c.get("color")) for s in scenes_in for c in s.get("characters", []) or [] if c.get("color")}
        for name, style in out["characters"].items():
            female = style.get("hat") in ("bun", "long")
            style.clear()
            style.update({"body": "stick", "longyi": False, "skin": "#ffffff", "hat": "long" if female else "none",
                          "hat_color": "#1d1b18"})
            colour = next((c for cid, c in colours.items() if name.startswith(cid) or cid.startswith(name)), None)
            if colour and re.match(r"^#[0-9a-fA-F]{6}$", colour):
                style.update({"body": "clothed", "shirt": colour, "pattern": colour})
    elif stickman or look == "stickman":
        for style in out["characters"].values():
            style["body"] = "stick"
            style["longyi"] = False
            if not any("school" in str(s.get("background", "")).lower() for s in scenes_in):
                style.pop("bag", None)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a story spec into a renderable storyboard.")
    parser.add_argument("spec")
    parser.add_argument("--out", default=None, help="Default: <spec>_render.json next to the spec")
    parser.add_argument("--stickman", action="store_true", help="Plain stick bodies (also: \"character_style\": \"stickman\" in the spec)")
    args = parser.parse_args(argv)
    spec_path = Path(args.spec)
    if not spec_path.is_absolute():
        spec_path = ROOT / spec_path
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if "scenes" not in spec or not spec["scenes"] or "start_sec" not in spec["scenes"][0]:
        print("This does not look like a spec (scenes need start_sec/end_sec).", file=sys.stderr)
        return 1
    out_path = Path(args.out) if args.out else spec_path.with_name(f"{spec_path.stem}_render.json")
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    data = convert(spec, spec_path.stem, stickman=args.stickman)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shots = sum(len(scene["shots"]) for scene in data["scenes"])
    print(f"wrote {out_path.relative_to(ROOT).as_posix() if out_path.is_relative_to(ROOT) else out_path}: "
          f"{len(data['scenes'])} scenes, {shots} shots, {len(data['audio']['sfx'])} sfx")
    for scene in data["scenes"]:
        cast = ", ".join(f"{m['id']}:{m['action']}" for m in scene["cast"])
        print(f"  {scene['id']}: {scene['environment']}{'/' + scene.get('weather', '') if scene.get('weather') else ''}  {cast}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
