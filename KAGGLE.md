# Running cartoon_video on Kaggle

This guide runs the renderer in a Kaggle Notebook using the free CPU runtime. GPU is not required; the renderer uses Pillow, NumPy, HarfBuzz, FreeType, and FFmpeg on the CPU. The pre-generated Myanmar narration MP3s are included in the repository, so `edge-tts` is not needed for a normal render.

## 1. Create the notebook

1. Sign in to [Kaggle](https://www.kaggle.com/).
2. Click **Create** -> **Notebook**.
3. Open **Settings**:
   - **Accelerator:** `None` (CPU is enough)
   - **Internet:** `On`
   - **Persistence:** `Files only` is fine
4. Keep the default Python 3 kernel.

## 2. Clone the repository

In the first code cell:

```python
!git clone https://github.com/kaungkhantzin825/cartoon_video.git
%cd cartoon_video
```

If the folder already exists in the same session:

```python
%cd /kaggle/working/cartoon_video
!git pull
```

## 3. Install dependencies

Kaggle already provides NumPy and Pillow. Installing the full `requirements.txt` can upgrade them and trigger dependency conflicts with Kaggle's preinstalled packages. Use the Kaggle-specific file instead:

```python
!command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg)
!pip install -q -r requirements-kaggle.txt
```

If you already ran the full `requirements.txt` and saw resolver conflicts, restart the Kaggle session, then use `requirements-kaggle.txt`.

Verify the tools:

```python
!ffmpeg -version | head -n 1
!python -c "import numpy, PIL, uharfbuzz, freetype; print('dependencies OK')"
```

Expected: an FFmpeg version line and `dependencies OK`.

### Voiceover (optional)

The 11 Burmese lines are already in `assets/voice/`. Only run this if you change the dialogue or want a different Myanmar voice:

```python
!pip install -q -r requirements-voice.txt
!python scripts/generate_myanmar_voice.py --storyboard storyboards/foe_tote.json --voice my-MM-ThihaNeural
```

Use `my-MM-NilarNeural` for the female voice. This requires Internet access and rewrites the storyboard's voice cue metadata.

## 4. Run a fast preview

The preview renders 3 seconds at 540x960 / 15fps:

```python
!python main.py --storyboard storyboards/foe_tote.json --preview
```

Check the preview with QA:

```python
!python src/qa_checker.py output/preview.mp4 --report output/preview_qa.json
```

## 5. Render the full video

```python
!python main.py --storyboard storyboards/foe_tote.json --output output/foe_tote.mp4
```

This is CPU-heavy at 1080x1920 / 30fps. Start with the preview, then run the full render when it looks correct.

For a faster full-length test, use a 576x1024 copy of the storyboard:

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

```python
!python main.py --storyboard storyboards/foe_tote_576.json --output output/foe_tote_576.mp4
```

## 6. Run QA

```python
!python src/qa_checker.py output/foe_tote.mp4 --report output/foe_tote_qa.json
```

A passing report has `"passed": true` and no critical failures. Read the report:

```python
import json

report = json.load(open("output/foe_tote_qa.json", encoding="utf-8"))
print("passed:", report["passed"])
print("failures:", len(report.get("failures", [])))
print("warnings:", len(report.get("warnings", [])))
```

## 7. Watch and download

Display the video inside the notebook:

```python
from IPython.display import Video

Video("output/foe_tote.mp4", embed=True, width=360)
```

Download it from the Kaggle **Output** panel on the right side of the notebook, under `/kaggle/working/cartoon_video/output/`.

## Recommended workflow

1. Preview render and QA
2. Fix any story/subtitle/timing issues
3. Render at 576x1024 for a full timing check
4. Render final at 1080x1920
5. Run QA and download the MP4

## Troubleshooting

### `pip's dependency resolver does not currently take into account...`

This comes from Kaggle's preinstalled packages, not from this project. `numpy` and `pillow` were upgraded beyond versions required by Kaggle libraries.

Fix:

1. Use **Run -> Restart & Clear Cell Outputs**.
2. Install with:

```python
!pip install -q -r requirements-kaggle.txt
```

If the imports still work, you can also continue without restarting:

```python
!python -c "import numpy, PIL, uharfbuzz, freetype; print('dependencies OK')"
```

### `ffmpeg and ffprobe must be available in PATH`

Run:

```python
!apt-get update -qq && apt-get install -y -qq ffmpeg
```

Then retry the render.

### `Storyboard not found`

Make sure the notebook is inside the cloned repo:

```python
%cd /kaggle/working/cartoon_video
!ls storyboards
```

### Font or Myanmar shaping warnings

Pillow may warn that Raqm is unavailable. This is expected; `src/subtitle_engine.py` uses HarfBuzz + FreeType as a fallback. The bundled fonts are in `fonts/`.

### Voiceover is missing or silent

Make sure the clone includes `assets/voice/` and that the storyboard cues point to those files:

```python
!ls assets/voice
```

If you regenerated the narration, re-run the render so the updated cue timings and paths are used.

### Render is slow or the session times out

- Use `--preview` first.
- Use the 576x1024 storyboard copy above.
- Lower `fps` to 24 in the storyboard copy for a draft.
- Kaggle sessions have a limited runtime; save/download intermediate renders before starting a long final render.

### Git authentication

The repository is public, so cloning needs no token. If you push changes from Kaggle, use a GitHub personal access token; never paste tokens into a notebook cell that you share publicly.
