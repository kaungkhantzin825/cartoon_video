# cartoon_video

A local Python pipeline for rendering vertical Burmese cartoon/story videos from JSON storyboards.

It renders 9:16 frames, draws Burmese subtitles with proper shaping, mixes real Myanmar narration/SFX/BGM, encodes with FFmpeg, and runs automated video/audio QA.

> **Style status:** the renderer is now a stylized procedural 2D cartoon with outlined big-head characters, expressive faces, layered backgrounds, subtitle outlines, and camera-style motion. It is closer to the reference but is still not a painted, fully animated match. See [Roadmap](#roadmap).

## Features

- JSON storyboards with scene timing, environment, dialogue, and audio cues
- 1080x1920 vertical output at 30fps (configurable per storyboard)
- Burmese text shaping fallback using `uharfbuzz` + `freetype-py` when Pillow lacks Raqm
- Phrase captions like the reference videos: one Burmese phrase at a time, big outlined text at ~70% height, timed to the narration, impact word in yellow with a pop-in
- Shot-based camera: each scene splits into 2–3 s shots that frame a face or prop, with punch-in cuts and camera shake
- Fallback font for characters the Myanmar font lacks (Latin, digits, `.`), so they never show as boxes
- Real Myanmar narration using pre-generated `edge-tts` MP3 lines, plus SFX/BGM and FFmpeg loudness normalization
- Automated QA for black frames, duplicate frames, clipping, audio drift, and peaks
- Preview mode for fast 540x960 / 15fps / 3s tests

## Requirements

- Python 3.10+
- FFmpeg and FFprobe in `PATH`
- The bundled fonts in `fonts/`

Python packages:

```bash
pip install -r requirements.txt
```

On Kaggle, use `requirements-kaggle.txt` instead. It leaves Kaggle's preinstalled NumPy and Pillow untouched and avoids dependency conflicts with Kaggle's own packages.

Voiceover regeneration is optional. The ready-to-render MP3 files are committed under `assets/voice/`, so you do not need `edge-tts` to render. To regenerate narration:

```bash
pip install -r requirements-voice.txt
```

## Quick start (Windows)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, call the interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install FFmpeg if needed, then reopen the terminal:

```powershell
winget install Gyan.FFmpeg
```

## Stickman Video Studio (UI)

Double-click `run_ui.bat`. It creates `.venv` on first run, installs the packages and opens http://127.0.0.1:7860.

1. Paste a Gemini API key from aistudio.google.com (saved to `.env`, which git ignores).
2. Write a story, choose length and style (Stickman or Cartoon), press **AI script**. Gemini writes the scenes, Burmese narration, impact words, actions and sounds.
3. Edit the narration if needed, then:
   - **Fast draft** – 540x960 / 15 fps, about 3 minutes for a 45 s video.
   - **Full HD** – 1080x1920 / 30 fps, about 13 minutes per minute of video.
   - **Send to Kaggle** – commits `storyboards/<name>.json`, `<name>_render.json` and the voice MP3s, then `git push`. In the notebook: `git pull`, `STORY = "<name>_render"`, then AI backgrounds, render and download.

Command-line version of the same steps:

```bash
python scripts/ai_script.py --story-file story.txt --name lazy_boy --duration 60   # --style whiteboard|stickman|cartoon
python scripts/spec_to_storyboard.py storyboards/lazy_boy.json
python scripts/generate_myanmar_voice.py --storyboard storyboards/lazy_boy_render.json
python main.py --storyboard storyboards/lazy_boy_render.json --full
```

### Whiteboard stickman style

The default UI style (`--style whiteboard` in `scripts/ai_script.py`, or `"character_style": "whiteboard"` in a spec): black hand-drawn stickmen on white paper, line-art furniture and pop-in icons, like stickman explainer videos. No AI backgrounds are needed, and it renders about 4x faster than the drawn cartoon scenes. Example: `storyboards/time_management.json`.

Spec scenes can add `"icons"` (lightbulb, question, exclaim, clock, heart, money, coin, arrow_up, arrow_down, trophy, star, check, cross, zzz, sweat, chart, book, phone, list, calendar, fire, angry, music) and `"furniture"` (desk, chair, board, stairs, door, window, bed, tree, house, shelf, plant, podium). A character can have `"color": "#d8342c"` for a coloured shirt. New actions: think, facepalm, shrug, present, read, phone, sit, sit_think, sit_write, sit_stress, sit_read.

Timing follows the voice:

- **Word captions:** `generate_myanmar_voice.py` saves edge-tts word timings in each cue's `"words"`, and captions change exactly when each word is spoken. A cloned voice has no word timings, so it falls back to proportional timing.
- **Word-timed icons:** write an icon as `{"icon": "clock", "word": "အချိန်က"}` and it pops in when that word is heard. Use `"at": 2.5` (seconds from scene start) to set the time by hand. A plain icon name is spread across the scene.
- **Draw-on:** each whiteboard scene draws its furniture stroke by stroke for `"draw_on"` seconds (the converter sets about 22% of the scene, 1–2 s), and icons draw themselves in 0.6 s.

## Render commands

Preview (fast, 3 seconds):

```bash
python main.py --storyboard storyboards/foe_tote.json --preview
```

Thread-ball siege story (60 s, 26 shots):

```bash
python main.py --storyboard storyboards/thread_ball_siege_render.json --output output/thread_ball_siege.mp4
```

Full 66-second storyboard:

```bash
python main.py --storyboard storyboards/foe_tote.json --output output/foe_tote.mp4
```

Original 10-second sample:

```bash
python main.py --storyboard storyboards/sample_story.json --output output/final.mp4
```

Run QA on an existing video:

```bash
python src/qa_checker.py output/foe_tote.mp4 --report output/foe_tote_qa.json
```

Or use the CLI wrapper:

```bash
python main.py --qa-only --output output/foe_tote.mp4 --qa-report output/foe_tote_qa.json
```

## Voiceover

The 11 Burmese lines for `foe_tote.json` are already generated with `edge-tts` and stored in `assets/voice/`. Normal renders use those files directly.

To regenerate all lines with the male Myanmar voice:

```bash
python scripts/generate_myanmar_voice.py --storyboard storyboards/foe_tote.json --voice my-MM-ThihaNeural
```

To use the female voice:

```bash
python scripts/generate_myanmar_voice.py --storyboard storyboards/foe_tote.json --voice my-MM-NilarNeural
```

The script rewrites each voice cue's `source`, `duration`, `voice`, and `rate` fields. It fits each line inside the original cue duration and speeds it up in steps of `+4%` only when needed; the current lines all use `+0%`. Requires `ffprobe` in `PATH` and internet access for `edge-tts`.

### Cloned Myanmar voice (VoxCPM2)

`scripts/generate_clone_voice.py` narrates the storyboard in a cloned voice defined in `assets/voice/voices.json` (a reference recording URL plus its exact Burmese text). It needs a GPU (Kaggle/Colab T4):

```bash
pip install voxcpm soundfile
python scripts/generate_clone_voice.py --storyboard storyboards/thread_ball_siege_render.json --voice male
```

Add `--api https://<your-server>` to use a running VoxCPM2 server (`app_api.py`) instead of loading the model locally. Lines longer than their subtitle are sped up (up to `--max-speed`, default 1.25x); `--only 2,5` redoes single lines. Keep server tokens (ngrok) in Kaggle Secrets, never in this repository. Only clone voices you have the right to use.

## Outputs

- `output/*.mp4` - rendered videos
- `output/*_qa.json` - QA reports
- `cache/` - intermediate silent video, soundtrack, and debug frames

`output/` and `cache/` are excluded from Git. Generated videos stay local unless you upload them separately.

## Storyboards

Storyboards live in `storyboards/`:

- `sample_story.json` - short demo story
- `foe_tote.json` - 66-second Burmese story with 11 scenes
- `thread_ball_siege.json` - high-level spec for the thread-ball story (characters, actions, impact words). Not renderable directly.
- `thread_ball_siege_render.json` - the renderable version of that spec, with shots, impact words and narration
- `rainy_school.json` / `rainy_school_render.json` - rainy walk home from school (spec and its converted version)

### New story from a spec

A spec (`scene_id`, `start_sec`/`end_sec`, `background`, `characters` with `position`/`action`/`expression`, `subtitle` with `impact_word`, `sfx` cues) is not renderable directly. Convert it, add narration, then render:

```bash
python scripts/spec_to_storyboard.py storyboards/my_story.json          # writes storyboards/my_story_render.json
python scripts/generate_myanmar_voice.py --storyboard storyboards/my_story_render.json
python main.py --storyboard storyboards/my_story_render.json --full
```

The converter maps keywords to actions, faces, weather, sound effects, character styles and camera shots. It gives a good first draft; edit the `_render.json` to fine-tune (positions, shot `act` overrides). Re-running the converter overwrites the `_render.json`.

Each storyboard sets `width`, `height`, `fps`, `duration`, and a list of scenes. Scene timing is in seconds. Keep dialogue inside the configured safe zone.

Optional keys:

- `"subtitle_mode": "phrase"` (default) or `"sentence"` (whole line at the bottom).
- `"impact"` on a subtitle cue: the word to show in yellow.
- `"shots"` on a scene: short camera shots instead of `camera.keyframes`. Positions are 0–1 in world space; the last shot fills the rest of the scene.

```json
"shots": [
  {"duration": 2.4, "focus": [0.50, 0.62], "zoom": [1.0, 1.06]},
  {"duration": 2.0, "focus": [0.70, 0.58], "zoom": [1.75, 1.85], "screen_y": 0.40, "punch": true},
  {"focus": [0.72, 0.58], "zoom": [2.1, 2.25], "shake": 0.012}
]
```

`focus` is the point to frame (usually a face), `screen_y` is where it lands on screen (0.42 keeps faces above the captions), `drift` moves the camera over the shot, `punch` zooms in briefly at the cut, and `shake` adds camera shake.

For a faster Kaggle test, copy a storyboard and lower the resolution:

```python
import json
from pathlib import Path

source = Path("storyboards/foe_tote.json")
data = json.loads(source.read_text(encoding="utf-8"))
data["width"] = 576
data["height"] = 1024
data["fps"] = 30
Path("storyboards/foe_tote_576.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
```

Then render `storyboards/foe_tote_576.json`.

## Animated characters

Characters are 2D cut-out figures in the style of the reference video (round white heads, dot eyes, stick limbs, patterned clothes) drawn by `src/character_rig.py`. They move every frame: walking, gestures, blinking, mouths that open while talking.

```json
"characters": {"hero": {"shirt": "#e07a28", "pattern": "#7a3418", "longyi": "#3f6a4a", "hat": "topknot"}},
"scenes": [{
  "background_only": true,
  "cast":  [{"id": "hero", "style": "hero", "x": 0.30, "y": 0.84, "h": 0.235, "face": "right",
             "action": "wrap", "mouth": "smile", "expression": "neutral", "move": [0.01, 0]}],
  "props": [{"type": "thread_ball", "x": 0.48, "y": 0.84, "r": 0.045},
            {"type": "thread_link", "from": "hero", "x": 0.47, "y": 0.80}],
  "shots": [{"duration": 2.4, "focus": [0.5, 0.62], "zoom": [1.0, 1.06],
             "act": {"hero": {"action": "talk", "mouth": "talk"}}}]
}]
```

- Positions are 0–1 in world space: `x`, `y` = where the feet touch the ground, `h` = body height. `move` is world units per second over the whole scene, so motion continues across cuts.
- `action`: idle, talk, walk, run, jump, sneak, push, pull, wrap, point, dismiss, cheer, wave, scold, offer, look_down, shocked, sip, sit_sip, hold, blasted.
- `mouth`: smile, smirk, grin, frown, flat, open, shout, o, talk (animated), shout_talk. `expression`: neutral, angry, annoyed, worried, shocked, smug, sneaky, greedy.
- Style keys: `body` (`stick` for a plain stickman), `shirt`, `pattern`, `longyi` (or `false`), `hat` (topknot, hair, long, bun, cap, helmet, cone, crown), `hat_color`, `moustache`, `width`, `hold` (spear, cup, snack), `bag` (school bag colour).
- A shot's `act` changes characters for that shot only (`{"hidden": true}` hides one); `hide_props` hides named props.
- Props: `thread_ball` (`roll`, `spin`, `thread` 0–1), `thread_link` (yellow thread from a character's hand), `coins`, `keg` (sparking fuse), `puddle` (rain ripples), `campfire`, `explosion`.
- Scene `"weather"`: `drizzle`, `rain` or `storm` (rain streaks; storm adds lightning). SFX types include `rain`, `splash`, `thunder`, `wind`, `bell`.
- `background_only: true` removes the people and props painted into the drawn background, so the animated cast replaces them.

## AI backgrounds (GPU)

For a richer look like the reference videos, paint each location with Stable Diffusion XL on a GPU (Kaggle/Colab **T4**) and draw the animated characters on top:

```bash
pip install -r requirements-ai.txt
python scripts/generate_ai_keyframes.py --storyboard storyboards/thread_ball_siege_render.json
python main.py --storyboard storyboards/thread_ball_siege_render_ai.json --output output/thread_ball_siege_ai.mp4
```

- `ai_style.backgrounds` maps a name to a prompt for an empty place; scenes pick one with `"background": "<name>"`. One picture per place keeps it identical across shots.
- Default `--mode base` (30 steps) uses `ai_style.negative` to keep people out of backgrounds; `--mode lightning` is faster but ignores it.

## AI still keyframes (optional)


A shot with a `prompt` can instead get a whole AI picture (characters included). These do not animate, so prefer AI backgrounds plus the animated cast.

```bash
pip install -r requirements-ai.txt
python scripts/generate_ai_keyframes.py --storyboard storyboards/thread_ball_siege_render.json
python main.py --storyboard storyboards/thread_ball_siege_render_ai.json --output output/thread_ball_siege_ai.mp4
```

- Each shot's `prompt` describes its picture; `{hero}`, `{commander}` and so on are filled from `ai_style.characters`, and `ai_style.style` is added to every prompt.
- Pictures go to `assets/ai/<storyboard>/s<scene>_<shot>.png`; the script writes `<storyboard>_ai.json` pointing at them and leaves the original untouched.
- `--only s01_3,s07_2` redoes single shots, `--mode base` gives more detail (about 4x slower), `--dry-run` writes placeholders without a GPU.
- With a picture, the camera does a slow push-in (`image_zoom`, default `[1.0, 1.08]`) plus the shot's `punch`/`shake`. Shots without a picture fall back to the drawn scene.
- Characters can look slightly different between shots, and they do not move; the motion comes from the camera, captions and effects.

## Kaggle

See [KAGGLE.md](KAGGLE.md) for a complete step-by-step guide and a ready-to-import notebook: [`kaggle_notebook.ipynb`](kaggle_notebook.ipynb).

Kaggle quick version:

```bash
git clone https://github.com/kaungkhantzin825/cartoon_video.git
cd cartoon_video
pip install -q -r requirements-kaggle.txt
python main.py --storyboard storyboards/foe_tote.json --preview
python main.py --storyboard storyboards/foe_tote.json --output output/foe_tote.mp4
python src/qa_checker.py output/foe_tote.mp4 --report output/foe_tote_qa.json
```

## Project structure

```text
cartoon_video/
  main.py                 CLI entry point
  config.py               Resolution, audio, subtitle, QA settings
  requirements.txt        Python dependencies
  requirements-kaggle.txt Kaggle-only dependencies (no NumPy/Pillow upgrade)
  requirements-voice.txt  Optional edge-tts dependency for narration regeneration
  fonts/                  Bundled Noto Sans Myanmar fonts
  assets/voice/           Pre-generated Myanmar narration MP3s
  storyboards/            JSON story and scene definitions
  scripts/
    generate_myanmar_voice.py  Generate narration with edge-tts
  src/
    scene_renderer.py     Procedural scene and character rendering
    subtitle_engine.py    Burmese shaping and subtitle compositing
    audio_mixer.py        Voice/SFX/BGM mixing
    qa_checker.py         Video/audio QA
  output/                 Rendered videos and reports (Git-ignored)
  cache/                  Intermediate files (Git-ignored)
```

## Roadmap

The reference video uses a more polished, painted 2D cartoon look than the current procedural renderer. Remaining improvements:

1. More expressive character poses, gestures, and simple limb animation
2. Denser, hand-painted-style background detail and stronger parallax
3. More frequent scene cuts, impact words, and comic-style timing
4. Manual voice direction or recorded narration for more natural delivery
5. Optional cloud AI keyframe/video generation for a closer match to the reference

## Notes

- Pillow may warn that Raqm is unavailable. This is expected; the subtitle engine falls back to HarfBuzz + FreeType.
- FFmpeg/FFprobe must be in `PATH`; the renderer checks for them before starting.
- `assets/voice/*.mp3` is committed, so Kaggle does not need `edge-tts` unless you regenerate narration.
- The reference video in `example video/` is intentionally excluded from Git.
