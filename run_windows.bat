@echo off
setlocal
cd /d "%~dp0src"

if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "main.py"
    exit /b 0
)

if exist "C:\OMA279_ENV\Scripts\pythonw.exe" (
    start "" "C:\OMA279_ENV\Scripts\pythonw.exe" "main.py"
    exit /b 0
)

where py >nul 2>&1
if %errorlevel%==0 (
    start "" pyw -3 "main.py"
    exit /b 0
)

python "main.py"
if errorlevel 1 pause
