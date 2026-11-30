@echo off
REM Reruns all reproduction notebooks of the article.
REM Double-click this file, or run it from Anaconda Prompt:  RUN_ALL.bat [notebook numbers]
REM Example: RUN_ALL.bat 02 04     or     RUN_ALL.bat --check
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Open "Anaconda Prompt", change to this folder, and run:
    echo     python run_all.py
    pause
    exit /b 1
)
python run_all.py %*
pause
