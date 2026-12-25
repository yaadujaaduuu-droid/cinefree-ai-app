#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Setting up CineFree AI Studio..."
if ! python3 -c "import gradio_client" 2>/dev/null; then
  echo "Installing gradio_client (one-time, tiny download)..."
  python3 -m pip install -r requirements.txt
fi
python3 server.py
