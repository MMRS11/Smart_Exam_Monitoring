"""Create Desktop shortcut — launches START.bat (reliable on laptop)."""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import config


def create_shortcut():
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    start_bat = os.path.join(ROOT, "START.bat")
    icon = config.APP_ICON if os.path.exists(config.APP_ICON) else start_bat
    shortcut_path = os.path.join(desktop, "Smart Exam Monitor.lnk")

    ps = f'''
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("{shortcut_path}")
$Shortcut.TargetPath = "{start_bat}"
$Shortcut.WorkingDirectory = "{ROOT}"
$Shortcut.IconLocation = "{icon}"
$Shortcut.Description = "Smart Exam Monitor - Tapo C500"
$Shortcut.Save()
'''
    subprocess.run(["powershell", "-Command", ps], check=True)
    print(f"Shortcut: {shortcut_path}")
    print(f"Camera: {config.CAMERA_MODEL}")
    return shortcut_path


if __name__ == "__main__":
    create_shortcut()
