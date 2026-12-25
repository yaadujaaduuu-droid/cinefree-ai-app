# CineFree AI Studio — Free Online HD AI Video Generator

No paid subscriptions, no heavy GPU needed on your PC or phone.

## What's inside
1. **Real Free AI Video (Text-to-Video & Image-to-Video)** powered by live public **Hugging Face ZeroGPU** Spaces:
   - `Lightricks/LTX-2.5` — HD video **with native audio** (up to 1472×832)
   - `Lightricks/LTX-2-3` — Cinema HD video (up to 1536×1024)
   - `Lightricks/ltx-video-distilled` — Fast distilled clip generation
   - `zerogpu-aoti/wan2-2-fp8da-aoti-faster` — Wan 2.2 6-step Image-to-Video
2. **Instant HD Storyboard Studio (Browser-Only, Zero Queue)**:
   - Generates free AI scene images via Pollinations Classic (no API key, 1 image / 45s per IP) or accepts your own uploaded images.
   - Animates scenes at **720p HD** or **1080p Full HD (30fps)** with Ken Burns camera motion, color grading, atmospheric particles, transitions, and animated captions.
   - Exports real `.webm` / `.mp4` videos directly in your browser via `MediaRecorder`.

## How to run

### Option A — Instant (No Install)
Just double-click `index.html` in Chrome, Edge, or Safari!
- The **HD Storyboard Studio** works instantly right in your browser.
- The **AI Video** tab enhances your prompt, copies it, and opens the exact live free Hugging Face ZeroGPU Space.

### Option B — Full Connected App (AI Video inside this UI)
Requires Python 3.10+ (no GPU needed — runs in the cloud for free!):

**Linux / macOS:**
```bash
bash start.sh
```

**Windows:**
Double-click `start.bat` (or run `pip install -r requirements.txt && python server.py`).

Then open `http://localhost:7860`!

> **Optional tip for more free daily clips:** Set `HF_TOKEN=hf_...` (free Hugging Face account token) in your environment or paste it into the app's Settings drawer. You get a much larger daily ZeroGPU allowance than anonymous users.
