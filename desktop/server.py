#!/usr/bin/env python3
"""
CineFree AI Studio — Free Online HD AI Video Generator Backend
Connects directly to verified public Hugging Face ZeroGPU Spaces (no paid API key required)
and proxies free Pollinations Classic image generation for the Storyboard Video Studio.

Zero heavy dependencies: only Python standard library + `gradio_client` (for AI video generation).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import random
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
UPLOADS_DIR = ROOT / "uploads"
GALLERY_FILE = OUTPUTS_DIR / "gallery.json"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

PORT = int(os.environ.get("PORT", "7860"))
HF_TOKEN = os.environ.get("HF_TOKEN") or None

try:
    from gradio_client import Client, handle_file  # type: ignore

    HAS_GRADIO_CLIENT = True
except ImportError:
    Client = None  # type: ignore
    handle_file = None  # type: ignore
    HAS_GRADIO_CLIENT = False

# Verified live ZeroGPU Spaces (checked Dec 2026)
MODELS: dict[str, dict[str, Any]] = {
    "ltx-2.5": {
        "id": "ltx-2.5",
        "name": "LTX-2.5 HD + Audio",
        "space": "Lightricks/LTX-2.5",
        "badge": "HD + Sound",
        "modes": ["t2v", "i2v"],
        "api_name": "/run",
        "max_duration": 5.0,
        "resolutions": {
            "16:9": (1472, 832),
            "9:16": (832, 1472),
            "1:1": (1024, 1024),
        },
        "description": "Latest official Lightricks model — crisp HD video with synchronized AI audio.",
    },
    "ltx-2.3": {
        "id": "ltx-2.3",
        "name": "LTX-2.3 Cinema HD",
        "space": "Lightricks/LTX-2-3",
        "badge": "1536×1024",
        "modes": ["t2v", "i2v"],
        "api_name": "/generate_video",
        "max_duration": 5.0,
        "resolutions": {
            "16:9": (1536, 1024),
            "9:16": (1024, 1536),
            "1:1": (1024, 1024),
        },
        "description": "Official Lightricks high-resolution cinematic generator (T2V & I2V).",
    },
    "ltx-distilled": {
        "id": "ltx-distilled",
        "name": "LTX Distilled Fast",
        "space": "Lightricks/ltx-video-distilled",
        "badge": "Fast",
        "modes": ["t2v", "i2v"],
        "api_name": "/text_to_video",
        "max_duration": 5.0,
        "resolutions": {
            "16:9": (768, 512),
            "9:16": (512, 768),
            "1:1": (640, 640),
        },
        "description": "Ultra-fast distilled LTX-Video model — great when queues are busy.",
    },
    "wan-2.2-fast": {
        "id": "wan-2.2-fast",
        "name": "Wan 2.2 Lightning (I2V)",
        "space": "zerogpu-aoti/wan2-2-fp8da-aoti-faster",
        "badge": "Best I2V",
        "modes": ["i2v"],
        "api_name": "/generate_video",
        "max_duration": 5.0,
        "resolutions": {
            "16:9": (1280, 720),
            "9:16": (720, 1280),
            "1:1": (960, 960),
        },
        "description": "6-step Lightning Wan 2.2 — animates any photo with ultra-smooth realistic motion.",
    },
}

DEFAULT_NEGATIVE = (
    "worst quality, blurry, jittery, distorted, static, watermark, text overlay, "
    "deformed limbs, low resolution, compression artifacts"
)

_gallery_lock = threading.Lock()
_clients_cache: dict[str, Any] = {}
_clients_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def load_gallery() -> list[dict[str, Any]]:
    if not GALLERY_FILE.exists():
        return []
    try:
        data = json.loads(GALLERY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if (OUTPUTS_DIR / item.get("filename", "")).exists()]
    except Exception:
        pass
    return []


def save_gallery_entry(entry: dict[str, Any]) -> None:
    with _gallery_lock:
        items = load_gallery()
        items.insert(0, entry)
        GALLERY_FILE.write_text(json.dumps(items[:100], indent=2), encoding="utf-8")


def get_gradio_client(space_id: str, token: str | None = None) -> Any:
    cache_key = f"{space_id}::{bool(token)}"
    with _clients_lock:
        if cache_key in _clients_cache:
            return _clients_cache[cache_key]
        kwargs: dict[str, Any] = {}
        effective_token = token or HF_TOKEN
        if effective_token:
            kwargs["token"] = effective_token
        client = Client(space_id, **kwargs)
        _clients_cache[cache_key] = client
        return client


def extract_video_path(result: Any) -> str:
    """Gradio Video output can be a str path or a dict {'video': path_or_dict}."""
    first = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(first, str):
        return first
    if isinstance(first, dict):
        video_val = first.get("video") or first.get("path") or first.get("url")
        if isinstance(video_val, str):
            return video_val
        if isinstance(video_val, dict):
            return str(video_val.get("path") or video_val.get("url") or "")
    raise RuntimeError(f"Unexpected Gradio video output format: {type(first).__name__} ({first})")


def decode_data_url_to_file(data_url: str) -> Path:
    if "," not in data_url:
        raise ValueError("Invalid image data URL")
    header, b64_data = data_url.split(",", 1)
    ext = ".png"
    if "image/jpeg" in header or "image/jpg" in header:
        ext = ".jpg"
    elif "image/webp" in header:
        ext = ".webp"
    out_path = UPLOADS_DIR / f"upload_{uuid.uuid4().hex[:12]}{ext}"
    out_path.write_bytes(base64.b64decode(b64_data))
    return out_path


def run_generation_job(job_id: str, payload: dict[str, Any]) -> None:
    def update(status: str, message: str, **extra: Any) -> None:
        with _jobs_lock:
            job = _jobs.get(job_id, {})
            job.update({"status": status, "message": message, "updated_at": time.time(), **extra})
            _jobs[job_id] = job

    temp_image_path: Path | None = None
    try:
        model_id = str(payload.get("model", "ltx-2.5"))
        model = MODELS.get(model_id)
        if not model:
            raise ValueError(f"Unknown model: {model_id}")

        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty")

        mode = str(payload.get("mode", "t2v"))
        if mode not in model["modes"]:
            raise ValueError(f"{model['name']} only supports: {', '.join(model['modes']).upper()}")

        aspect = str(payload.get("aspect", "16:9"))
        width, height = model["resolutions"].get(aspect, model["resolutions"]["16:9"])
        duration = max(1.5, min(float(model["max_duration"]), float(payload.get("duration", 3.0))))
        seed_raw = payload.get("seed")
        randomize_seed = seed_raw is None or str(seed_raw).strip() == "" or int(seed_raw) < 0
        seed = random.randint(1, 2_147_483_647) if randomize_seed else int(seed_raw)
        enhance_prompt = bool(payload.get("enhance_prompt", True))
        negative_prompt = str(payload.get("negative_prompt") or DEFAULT_NEGATIVE).strip()
        hf_token = str(payload.get("hf_token") or "").strip() or None

        if mode == "i2v":
            image_data = payload.get("image_data")
            if not image_data:
                raise ValueError("Image-to-Video mode requires an uploaded image.")
            temp_image_path = decode_data_url_to_file(str(image_data))

        update("connecting", f"Connecting to free ZeroGPU Space ({model['space']})...")
        client = get_gradio_client(model["space"], token=hf_token)

        update("generating", f"Generating {width}×{height} AI video on {model['name']}... (ZeroGPU queue may take 30–120s)")
        used_prompt = prompt
        used_seed = seed

        if model_id == "ltx-2.5":
            result = client.predict(
                prompt=prompt,
                image_path=handle_file(str(temp_image_path)) if temp_image_path else None,
                height=height,
                width=width,
                duration_s=duration,
                seed=seed,
                decoder="conv",
                auto_len=False,
                randomize_seed=randomize_seed,
                do_enhance=enhance_prompt,
                api_name="/run",
            )
            video_src = extract_video_path(result)
            if isinstance(result, (list, tuple)):
                if len(result) > 1 and result[1]:
                    used_prompt = str(result[1])
                if len(result) > 2 and result[2] is not None:
                    used_seed = int(result[2])

        elif model_id == "ltx-2.3":
            result = client.predict(
                input_image=handle_file(str(temp_image_path)) if temp_image_path else None,
                prompt=prompt,
                duration=duration,
                enhance_prompt=enhance_prompt,
                seed=seed,
                randomize_seed=randomize_seed,
                height=height,
                width=width,
                api_name="/generate_video",
            )
            video_src = extract_video_path(result)
            if isinstance(result, (list, tuple)) and len(result) > 1 and result[1] is not None:
                used_seed = int(result[1])

        elif model_id == "ltx-distilled":
            ep = "/image_to_video" if temp_image_path else "/text_to_video"
            result = client.predict(
                prompt=prompt,
                negative_prompt=negative_prompt,
                input_image_filepath=handle_file(str(temp_image_path)) if temp_image_path else None,
                input_video_filepath=None,
                height_ui=height,
                width_ui=width,
                mode="image-to-video" if temp_image_path else "text-to-video",
                duration_ui=duration,
                ui_frames_to_use=9,
                seed_ui=seed,
                randomize_seed=randomize_seed,
                ui_guidance_scale=1,
                improve_texture_flag=True,
                api_name=ep,
            )
            video_src = extract_video_path(result)
            if isinstance(result, (list, tuple)) and len(result) > 1 and result[1] is not None:
                used_seed = int(result[1])

        elif model_id == "wan-2.2-fast":
            result = client.predict(
                input_image=handle_file(str(temp_image_path)),
                prompt=prompt,
                steps=6,
                negative_prompt=negative_prompt,
                duration_seconds=duration,
                guidance_scale=1,
                guidance_scale_2=1,
                seed=seed,
                randomize_seed=randomize_seed,
                api_name="/generate_video",
            )
            video_src = extract_video_path(result)
            if isinstance(result, (list, tuple)) and len(result) > 1 and result[1] is not None:
                used_seed = int(result[1])
        else:
            raise ValueError(f"Unsupported model handler: {model_id}")

        filename = f"cinefree_{model_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4"
        dest_path = OUTPUTS_DIR / filename

        if video_src.startswith("http://") or video_src.startswith("https://"):
            urllib.request.urlretrieve(video_src, dest_path)
        else:
            shutil.copyfile(video_src, dest_path)

        entry = {
            "id": uuid.uuid4().hex[:10],
            "filename": filename,
            "url": f"/outputs/{filename}",
            "model": model["name"],
            "model_id": model_id,
            "space": model["space"],
            "mode": mode,
            "prompt": prompt,
            "used_prompt": used_prompt,
            "aspect": aspect,
            "width": width,
            "height": height,
            "duration": duration,
            "seed": used_seed,
            "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_gallery_entry(entry)
        update("done", "HD AI Video ready!", result=entry)

    except Exception as exc:
        err_msg = str(exc)
        if "ZeroGPU" in err_msg or "quota" in err_msg.lower():
            err_msg += " — Tip: Add a free Hugging Face token (Settings or HF_TOKEN env) or try another free model!"
        update("error", err_msg, error=err_msg)
    finally:
        if temp_image_path and temp_image_path.exists():
            try:
                temp_image_path.unlink()
            except OSError:
                pass


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean
        if "/api/jobs/" not in (args[0] if args else ""):
            super().log_message(format, *args)

    def _send_json(self, code: int, data: Any) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            return self._send_json(
                200,
                {
                    "ok": True,
                    "gradio_client": HAS_GRADIO_CLIENT,
                    "hf_token_env": bool(HF_TOKEN),
                    "models": list(MODELS.values()),
                },
            )

        if path == "/api/gallery":
            return self._send_json(200, {"items": load_gallery()})

        if path.startswith("/api/jobs/"):
            job_id = path.split("/api/jobs/", 1)[1].strip("/")
            with _jobs_lock:
                job = _jobs.get(job_id)
            if not job:
                return self._send_json(404, {"error": "Job not found"})
            return self._send_json(200, job)

        if path.startswith("/outputs/"):
            filename = os.path.basename(path[len("/outputs/"):])
            file_path = OUTPUTS_DIR / filename
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404, "File not found")
                return
            mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)
            return

        if path in ("/", "/index.html"):
            index_file = ROOT / "index.html"
            if not index_file.exists():
                self.send_error(404, "index.html missing")
                return
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # Serve static assets safely inside ROOT
        safe_path = (ROOT / path.lstrip("/")).resolve()
        if str(safe_path).startswith(str(ROOT)) and safe_path.is_file():
            mime = mimetypes.guess_type(str(safe_path))[0] or "application/octet-stream"
            data = safe_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/generate-video":
            if not HAS_GRADIO_CLIENT:
                return self._send_json(
                    503,
                    {
                        "error": "gradio_client is not installed. Run: pip install gradio_client",
                    },
                )
            try:
                payload = self._read_json()
            except Exception as exc:
                return self._send_json(400, {"error": f"Invalid JSON: {exc}"})

            job_id = uuid.uuid4().hex[:12]
            with _jobs_lock:
                _jobs[job_id] = {
                    "id": job_id,
                    "status": "queued",
                    "message": "Queued for free ZeroGPU generation...",
                    "started_at": time.time(),
                    "updated_at": time.time(),
                }
            thread = threading.Thread(target=run_generation_job, args=(job_id, payload), daemon=True)
            thread.start()
            return self._send_json(202, {"job_id": job_id})

        if path == "/api/generate-image":
            try:
                payload = self._read_json()
                prompt = str(payload.get("prompt", "")).strip()
                if not prompt:
                    return self._send_json(400, {"error": "Prompt is required"})
                width = min(768, max(256, int(payload.get("width", 768))))
                height = min(768, max(256, int(payload.get("height", 432))))
                seed = int(payload.get("seed", random.randint(1, 999999)))
                encoded = urllib.parse.quote(prompt, safe="")
                url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
                req = urllib.request.Request(url, headers={"User-Agent": "CineFreeAIStudio/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    img_bytes = resp.read()
                    content_type = resp.headers.get("Content-Type", "image/jpeg")
                b64 = base64.b64encode(img_bytes).decode("ascii")
                return self._send_json(200, {"data_url": f"data:{content_type};base64,{b64}", "seed": seed})
            except urllib.error.HTTPError as exc:
                return self._send_json(
                    exc.code,
                    {"error": f"Pollinations Classic rate limit or error ({exc.code}). Wait ~45s and retry."},
                )
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})

        self._send_json(404, {"error": "Endpoint not found"})


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), StudioHandler)
    print("=" * 56)
    print("  CineFree AI Studio — Free Online HD AI Video Generator")
    print("=" * 56)
    print(f"  URL:           http://localhost:{PORT}")
    print(f"  gradio_client: {'OK (Ready!)' if HAS_GRADIO_CLIENT else 'MISSING — run: pip install gradio_client'}")
    print(f"  HF_TOKEN:      {'Configured' if HF_TOKEN else 'Not set (anonymous free quota)'}")
    print(f"  Outputs dir:   {OUTPUTS_DIR}")
    print("=" * 56)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
