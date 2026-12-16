# cartoon_video

A local Python pipeline for rendering vertical Burmese cartoon/story videos from JSON storyboards.

It renders 9:16 frames, draws Burmese subtitles with proper shaping, generates a synthetic voice/SFX/BGM mix, encodes with FFmpeg, and runs automated video/audio QA.

> **Style status:** the current renderer is a procedural 2D vector/cartoon style. It can already produce outlined characters, layered scenery, subtitle burn-in, and camera-style motion. Matching the reference video's painted, big-head character animation is the next upgrade; see [Roadmap](#roadmap).

## Features

- JSON storyboards with scene timing, environment, dialogue, and audio cues
- 1080x1920 vertical output at 30fps (configurable per storyboard)
- Burmese text shaping fallback using `uharfbuzz` + `freetype-py` when Pillow lacks Raqm
- Subtitle pill, outline, fade, safe-area placement
- Synthetic narration-like voice, SFX, and BGM; FFmpeg loudness normalization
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

## Render commands

Preview (fast, 3 seconds):

```bash
python main.py --storyboard storyboards/foe_tote.json --preview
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

## Outputs

- `output/*.mp4` - rendered videos
- `output/*_qa.json` - QA reports
- `cache/` - intermediate silent video, soundtrack, and debug frames

`output/` and `cache/` are excluded from Git. Generated videos stay local unless you upload them separately.

## Storyboards

Storyboards live in `storyboards/`:

- `sample_story.json` - short demo story
- `foe_tote.json` - 66-second Burmese story with 11 scenes

Each storyboard sets `width`, `height`, `fps`, `duration`, and a list of scenes. Scene timing is in seconds. Keep dialogue inside the configured safe zone.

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
  fonts/                  Bundled Noto Sans Myanmar fonts
  storyboards/            JSON story and scene definitions
  src/
    scene_renderer.py     Procedural scene and character rendering
    subtitle_engine.py    Burmese shaping and subtitle compositing
    audio_mixer.py        Voice/SFX/BGM generation and mixing
    qa_checker.py         Video/audio QA
  output/                 Rendered videos and reports (Git-ignored)
  cache/                  Intermediate files (Git-ignored)
```

## Roadmap

The reference video uses a more polished 2D cartoon look than the current renderer. Planned improvements:

1. Outlined big-head character sprites with expressive faces and simple limb rigs
2. Layered, hand-painted-style backgrounds with parallax and camera moves
3. More frequent scene cuts, impact words, and comic-style timing
4. Better synthetic voice/SFX and optional recorded narration
5. Optional cloud AI keyframe/video generation for a closer match to the reference

## Notes

- Pillow may warn that Raqm is unavailable. This is expected; the subtitle engine falls back to HarfBuzz + FreeType.
- FFmpeg must be in `PATH`; the renderer checks for it before starting.
- The reference video in `example video/` is intentionally excluded from Git.
