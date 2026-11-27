@echo off
REM Windows: double-click this file, or run Annotate.bat from a terminal.
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" annotate.py %*
) else (
    python annotate.py %*
)

if errorlevel 1 pause
