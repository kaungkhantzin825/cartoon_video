"""Local web UI: story -> AI script (Gemini) -> stickman video, or send to Kaggle.

Start it with ``run_ui.bat`` (Windows) or ``python ui/server.py``; it opens
http://127.0.0.1:7860 in the browser. Everything runs on this computer; the
Gemini key is kept in ``.env`` (ignored by git).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ai_script  # noqa: E402

HOST, PORT = "127.0.0.1", int(os.environ.get("CARTOON_UI_PORT", "7860"))
NAME_RE = re.compile(r"^[a-z0-9_]{2,40}$")
VOICES = {"male": "my-MM-ThihaNeural", "female": "my-MM-NilarNeural"}


class Job:
    """One pipeline run at a time; its log is polled by the page."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.title = ""
        self.log: list[str] = []
        self.video: str | None = None
        self.error: str | None = None
        self.kaggle_story: str | None = None
        self.started = 0.0

    def add(self, line: str) -> None:
        with self.lock:
            self.log.append(line.rstrip())
            del self.log[:-400]

    def state(self) -> dict[str, Any]:
        with self.lock:
            return {"running": self.running, "title": self.title, "log": "\n".join(self.log), "video": self.video,
                    "error": self.error, "kaggle_story": self.kaggle_story,
                    "elapsed": round(time.time() - self.started) if self.started else 0}


JOB = Job()


def _run(cmd: list[str]) -> None:
    JOB.add("$ " + " ".join(Path(c).name if c == sys.executable else c for c in cmd))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert proc.stdout is not None
    for line in proc.stdout:
        JOB.add(line)
    if proc.wait() != 0:
        raise RuntimeError(f"step failed (exit {proc.returncode}): {' '.join(cmd[1:3])}")


def _prepare(name: str, voice: str) -> Path:
    spec = ROOT / "storyboards" / f"{name}.json"
    if not spec.is_file():
        raise RuntimeError(f"storyboards/{name}.json not found - write or save the script first")
    py = sys.executable
    _run([py, "scripts/spec_to_storyboard.py", f"storyboards/{name}.json"])
    render = ROOT / "storyboards" / f"{name}_render.json"
    _run([py, "scripts/generate_myanmar_voice.py", "--storyboard", f"storyboards/{name}_render.json",
          "--voice", VOICES.get(voice, voice)])
    return render


def _render(name: str, quality: str) -> str:
    render = ROOT / "storyboards" / f"{name}_render.json"
    if not render.is_file():
        raise RuntimeError("prepare the story first")
    storyboard = f"storyboards/{name}_render.json"
    output = f"output/{name}.mp4"
    if quality == "draft":
        data = json.loads(render.read_text(encoding="utf-8"))
        data.update(width=540, height=960, fps=15)
        (ROOT / "cache").mkdir(exist_ok=True)
        draft = ROOT / "cache" / f"{name}_draft.json"
        draft.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        storyboard, output = f"cache/{name}_draft.json", f"output/{name}_draft.mp4"
    (ROOT / "output").mkdir(exist_ok=True)
    _run([sys.executable, "main.py", "--storyboard", storyboard, "--full", "--output", output])
    return output


def _send_to_kaggle(name: str) -> None:
    files = [f"storyboards/{name}.json", f"storyboards/{name}_render.json"]
    files += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "assets" / "voice").glob(f"{name}_render_line_*.mp3"))
    missing = [f for f in files[:2] if not (ROOT / f).is_file()]
    if missing:
        raise RuntimeError("prepare the story first: " + ", ".join(missing))
    _run(["git", "add", "--", *files])
    status = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *files], cwd=ROOT)
    if status.returncode != 0:
        _run(["git", "commit", "-m", f"Add story {name}", "--", *files])
    else:
        JOB.add("(no changes to commit)")
    _run(["git", "push", "origin", "HEAD"])


def start_job(name: str, steps: list[str], voice: str) -> None:
    def work() -> None:
        try:
            for step in steps:
                JOB.title = {"prepare": "Storyboard + voice", "draft": "Fast draft render", "full": "Full HD render",
                             "kaggle": "Send to Kaggle (git push)"}.get(step, step)
                JOB.add(f"=== {JOB.title} ===")
                if step == "prepare":
                    _prepare(name, voice)
                elif step in ("draft", "full"):
                    JOB.video = _render(name, step)
                elif step == "kaggle":
                    _send_to_kaggle(name)
                    JOB.kaggle_story = f"{name}_render"
            JOB.add("=== done ===")
        except Exception as exc:  # noqa: BLE001 - shown in the page
            JOB.error = str(exc)
            JOB.add(f"ERROR: {exc}")
        finally:
            JOB.running = False

    with JOB.lock:
        if JOB.running:
            raise RuntimeError("another job is still running")
        JOB.running, JOB.log, JOB.video, JOB.error, JOB.kaggle_story = True, [], None, None, None
        JOB.started = time.time()
    threading.Thread(target=work, daemon=True).start()


def list_stories() -> list[dict[str, Any]]:
    stories = []
    for path in sorted((ROOT / "storyboards").glob("*.json"), key=lambda p: -p.stat().st_mtime):
        if path.stem.endswith(("_render", "_ai")):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        scenes = data.get("scenes") or []
        if scenes and "start_sec" in scenes[0]:
            stories.append({"name": path.stem, "title": data.get("title", path.stem),
                            "rendered": (ROOT / "output" / f"{path.stem}.mp4").is_file()})
    return stories


# ------------------------------------------------------------------ server


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # keep the console quiet
        return

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = (ROOT / "ui" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/state":
            self._json({"has_key": bool(ai_script.load_api_key()), "models": ai_script.MODELS,
                        "stories": list_stories(), "job": JOB.state()})
        elif path == "/api/job":
            self._json(JOB.state())
        elif path.startswith("/api/story/"):
            name = path.rsplit("/", 1)[-1]
            spec = ROOT / "storyboards" / f"{name}.json"
            if not NAME_RE.match(name) or not spec.is_file():
                self._json({"error": "not found"}, 404)
            else:
                self._json(json.loads(spec.read_text(encoding="utf-8")))
        elif path.startswith("/video/"):
            self._send_video(path[len("/video/"):])
        else:
            self._json({"error": "not found"}, 404)

    def _send_video(self, name: str) -> None:
        file = (ROOT / "output" / Path(name).name)
        if file.suffix != ".mp4" or not file.is_file():
            self._json({"error": "not found"}, 404)
            return
        size = file.stat().st_size
        start, end = 0, size - 1
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match:
            if match.group(1):
                start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), size - 1)
            elif match.group(2):
                start = max(0, size - int(match.group(2)))
        self.send_response(HTTPStatus.PARTIAL_CONTENT if match else HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if match:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with file.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = handle.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self) -> None:  # noqa: N802
        try:
            data = self._body()
            if self.path == "/api/key":
                key = str(data.get("key", "")).strip()
                if not key:
                    raise ValueError("empty key")
                ai_script.save_api_key(key)
                self._json({"ok": True})
            elif self.path == "/api/script":
                story = str(data.get("story", "")).strip()
                if len(story) < 10:
                    raise ValueError("ပုံပြင် ပိုရေးပေးပါ (story is too short)")
                spec = ai_script.write_script(story, float(data.get("duration", 60)), None,
                                              str(data.get("model") or ai_script.DEFAULT_MODEL),
                                              stickman=data.get("style", "stickman") == "stickman")
                self._json({"spec": spec})
            elif self.path == "/api/save":
                name = str(data.get("name", "")).strip().lower()
                if not NAME_RE.match(name):
                    raise ValueError("Name: English small letters, numbers and _ only (e.g. lazy_cat)")
                spec = data.get("spec")
                if not isinstance(spec, dict) or not spec.get("scenes"):
                    raise ValueError("no script to save")
                path = ROOT / "storyboards" / f"{name}.json"
                path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                self._json({"ok": True, "path": f"storyboards/{name}.json"})
            elif self.path == "/api/run":
                name = str(data.get("name", "")).strip().lower()
                steps = [s for s in data.get("steps", []) if s in ("prepare", "draft", "full", "kaggle")]
                if not NAME_RE.match(name) or not steps:
                    raise ValueError("bad name or steps")
                start_job(name, steps, str(data.get("voice", "male")))
                self._json({"ok": True})
            elif self.path == "/api/open_output":
                if sys.platform == "win32":
                    os.startfile(ROOT / "output")  # noqa: S606 - local folder
                self._json({"ok": True})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001 - shown in the page
            self._json({"error": str(exc)}, 400)


def main() -> int:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"Stickman Video Studio: {url}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
