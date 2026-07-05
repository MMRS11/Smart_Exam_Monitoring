@echo off
title Smart Exam Monitor - Tapo C500
cd /d "%~dp0"

echo ========================================
echo  Smart Exam Monitor - Tapo C500
echo ========================================
echo.

echo Stopping old server on port 5000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000 ^| findstr LISTENING') do (
    taskkill /F /PID %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul

call venv312\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: venv312 not found. Run: python -m venv venv312
    pause
    exit /b 1
)

echo Opening firewall for mobile access (port 5000)...
netsh advfirewall firewall add rule name="Smart Exam Monitor" dir=in action=allow protocol=TCP localport=5000 >nul 2>&1

echo Starting...
python desktop_app.py
if errorlevel 1 (
    echo.
    echo Application closed with error.
    pause
)
