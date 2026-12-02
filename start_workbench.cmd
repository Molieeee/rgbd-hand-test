@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%rgbd_hand\rgbd_hand"
if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo Local Python environment not found: %ROOT%.venv\Scripts\python.exe
    echo See README.md for environment setup.
    pause
    exit /b 1
)
"%ROOT%.venv\Scripts\python.exe" -B -X utf8 main.py %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
