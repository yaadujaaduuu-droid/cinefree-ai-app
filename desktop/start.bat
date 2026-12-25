@echo off
cd /d "%~dp0"
echo Setting up CineFree AI Studio...
python -c "import gradio_client" 2>nul || pip install -r requirements.txt
python server.py
pause
