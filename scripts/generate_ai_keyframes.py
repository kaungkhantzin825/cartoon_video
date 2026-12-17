"""Generate AI pictures for a storyboard (run on a GPU, e.g. Kaggle/Colab T4).

Two kinds of picture, both from Stable Diffusion XL:

* Backgrounds (recommended): ``ai_style.backgrounds`` maps a name to a prompt
  for an empty location; every scene with ``"background": "<name>"`` uses
  that picture behind its animated 2D characters (``cast``). One picture per
  location keeps the place identical across shots.
* Full keyframes: a shot with a ``prompt`` gets its own still picture
  (no animated characters).

The script writes a copy of the storyboard (``<name>_ai.json`` by default)
pointing at the pictures, so the original storyboard is left unchanged.

Storyboard keys used:

    "ai_style": {
        "style": "appended to every prompt",
        "negative": "negative prompt (used by --mode base)",
        "characters": {"hero": "description used as {hero} in prompts"},
        "seed": 1234
    }
    scenes[].shots[].prompt   e.g. "{hero} wrapping yellow thread around an iron ball"

Usage (Kaggle, GPU T4):

    pip install -r requirements-ai.txt
    python scripts/generate_ai_keyframes.py --storyboard storyboards/thread_ball_siege_render.json

``--dry-run`` writes plain placeholder images without a GPU, to test the
pipeline end to end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
FP16_VAE = "madebyollin/sdxl-vae-fp16-fix"
LIGHTNING_REPO = "ByteDance/SDXL-Lightning"
LIGHTNING_LORA = "sdxl_lightning_8step_lora.safetensors"


def build_prompt(shot: dict[str, Any], ai_style: dict[str, Any]) -> str:
    characters = {key: str(value) for key, value in (ai_style.get("characters", {}) or {}).items()}
    prompt = str(shot["prompt"]).format(**characters)
    style = str(ai_style.get("style", "")).strip()
    return f"{prompt}, {style}" if style else prompt


def load_pipeline(mode: str):
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU found. On Kaggle set Settings -> Accelerator -> GPU T4, "
            "or use --dry-run to test without a GPU."
        )
    vae = AutoencoderKL.from_pretrained(FP16_VAE, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE_MODEL,
        vae=vae,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    if mode == "lightning":
        from huggingface_hub import hf_hub_download

        pipe.load_lora_weights(hf_hub_download(LIGHTNING_REPO, LIGHTNING_LORA))
        pipe.fuse_lora()
        pipe.scheduler = EulerDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_image(pipe, prompt: str, negative: str, seed: int, args: argparse.Namespace):
    import torch

    generator = torch.Generator("cuda").manual_seed(seed)
    if args.mode == "lightning":
        # Lightning is distilled for guidance 0, so the negative prompt has no effect.
        return pipe(
            prompt=prompt,
            num_inference_steps=args.steps or 8,
            guidance_scale=0.0,
            width=args.width,
            height=args.height,
            generator=generator,
        ).images[0]
    return pipe(
        prompt=prompt,
        negative_prompt=negative or None,
        num_inference_steps=args.steps or 30,
        guidance_scale=6.0,
        width=args.width,
        height=args.height,
        generator=generator,
    ).images[0]


def placeholder_image(prompt: str, seed: int, width: int, height: int):
    from PIL import Image, ImageDraw

    hue = (seed * 37) % 255
    image = Image.new("RGB", (width, height), (40 + hue // 3, 50, 90 + hue // 4))
    draw = ImageDraw.Draw(image)
    for index in range(0, height, 48):
        draw.line((0, index, width, index), fill=(70, 80, 120), width=2)
    draw.ellipse((width * 0.3, height * 0.25, width * 0.7, height * 0.47), fill=(240, 220, 190), outline=(20, 20, 20), width=6)
    words = prompt.split()
    lines = [" ".join(words[i : i + 5]) for i in range(0, min(len(words), 30), 5)]
    for index, line in enumerate(lines):
        draw.text((24, 40 + index * 22), line, fill=(255, 255, 255))
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AI keyframes for storyboard shots.")
    parser.add_argument("--storyboard", required=True)
    parser.add_argument("--output-storyboard", default=None, help="Default: <storyboard>_ai.json")
    parser.add_argument("--out-dir", default=None, help="Default: assets/ai/<storyboard name>")
    parser.add_argument("--mode", choices=("lightning", "base"), default="base",
                        help="base: 30 steps with the negative prompt (keeps people out of backgrounds), ~40 s per image on a T4. "
                             "lightning: 8 steps, ~6 s per image, ignores the negative prompt.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1344)
    parser.add_argument("--only", default=None, help="Comma-separated shot names to regenerate, e.g. s01_2,s03_1")
    parser.add_argument("--force", action="store_true", help="Regenerate images that already exist")
    parser.add_argument("--dry-run", action="store_true", help="Write placeholder images without a GPU")
    args = parser.parse_args(argv)

    storyboard_path = Path(args.storyboard)
    if not storyboard_path.is_absolute():
        storyboard_path = ROOT / storyboard_path
    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    ai_style = data.get("ai_style", {}) or {}
    base_seed = int(ai_style.get("seed", 1234))
    stem = storyboard_path.stem
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "assets" / "ai" / stem
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    output_storyboard = Path(args.output_storyboard) if args.output_storyboard else storyboard_path.with_name(f"{stem}_ai.json")
    if not output_storyboard.is_absolute():
        output_storyboard = ROOT / output_storyboard
    only = {name.strip() for name in args.only.split(",")} if args.only else None

    jobs: list[tuple[str, dict[str, Any], str, int, Path]] = []
    style = str(ai_style.get("style", "")).strip()
    backgrounds = ai_style.get("backgrounds", {}) or {}
    used = {str(scene.get("background")) for scene in data.get("scenes", []) if scene.get("background")}
    background_paths: dict[str, Path] = {}
    for index, (name, prompt) in enumerate(backgrounds.items(), start=1):
        if name not in used:
            continue
        path = out_dir / f"bg_{name}.png"
        background_paths[name] = path
        full = f"{prompt}, {style}" if style else str(prompt)
        jobs.append((f"bg_{name}", {}, full, base_seed + index * 7, path))
    for scene_index, scene in enumerate(data.get("scenes", []), start=1):
        for shot_index, shot in enumerate(scene.get("shots", []) or [], start=1):
            if not shot.get("prompt"):
                continue
            name = f"s{scene_index:02d}_{shot_index}"
            seed = int(shot.get("seed", base_seed + scene_index * 100 + shot_index))
            path = out_dir / f"{name}.png"
            jobs.append((name, shot, build_prompt(shot, ai_style), seed, path))
    if not jobs:
        # e.g. whiteboard stories draw their own paper background; write the copy so "<story>_ai" still renders
        output_storyboard.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("No AI backgrounds needed for this story (drawn style). Wrote "
              f"{output_storyboard.relative_to(ROOT).as_posix() if output_storyboard.is_relative_to(ROOT) else output_storyboard}")
        return 0

    pipe = None
    started = time.time()
    for count, (name, shot, prompt, seed, path) in enumerate(jobs, start=1):
        wanted = (only is None or name in only) and (args.force or not path.is_file() or only is not None)
        if wanted:
            t0 = time.time()
            if args.dry_run:
                image = placeholder_image(prompt, seed, args.width, args.height)
            else:
                if pipe is None:
                    print(f"Loading SDXL ({args.mode})... first run downloads ~7 GB")
                    pipe = load_pipeline(args.mode)
                image = generate_image(pipe, prompt, str(ai_style.get("negative", "")), seed, args)
            image.save(path)
            print(f"[{count}/{len(jobs)}] {name} {time.time() - t0:5.1f}s  {prompt[:90]}")
        else:
            print(f"[{count}/{len(jobs)}] {name} exists, skipped")
        if not name.startswith("bg_"):
            shot["image"] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

    for scene in data.get("scenes", []):
        path = background_paths.get(str(scene.get("background")))
        if path is not None and path.is_file():
            scene["background_image"] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

    output_storyboard.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - started:.0f}s. Images: {out_dir}")
    print(f"Render with: python main.py --storyboard {output_storyboard.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
