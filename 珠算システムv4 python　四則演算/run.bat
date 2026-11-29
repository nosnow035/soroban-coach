@echo off
rem Soroban coach v3 (Python version) - start.
rem MediaPipe cannot load its models from a folder whose path has Japanese characters,
rem so the Python environment is made in %LOCALAPPDATA%\soroban_coach_v3\venv (ASCII only).
rem Options are passed on, e.g.  run.bat --snapshot 10
cd /d "%~dp0"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\soroban_coach_v3\venv"
uv run --python 3.12 main.py %*
if errorlevel 1 pause
