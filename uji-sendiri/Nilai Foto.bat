@echo off
cd /d "%~dp0"
python -m uv run --no-project --with onnxruntime --with numpy --with pillow --with pillow-heif python nilai.py
pause
