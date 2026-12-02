@echo off
setlocal
cd /d "%~dp0rgbd_hand\rgbd_hand"
if not exist ".venv\Scripts\python.exe" (
    echo Local Python environment not found: .venv\Scripts\python.exe
    echo See README.md for environment setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 main.py %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
