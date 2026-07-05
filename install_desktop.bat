@echo off
cd /d "%~dp0"
call venv312\Scripts\activate.bat
echo Creating assets and desktop shortcut...
python create_assets.py
pip install pillow -q 2>nul
python create_assets.py
python install_desktop.py
echo.
echo Done! Look for "Smart Exam Monitor" on your Desktop.
pause
