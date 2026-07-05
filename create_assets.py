"""Generate app icon and default student photo."""

import os

import cv2
import numpy as np

import config

os.makedirs(config.ASSETS_DIR, exist_ok=True)

# Default student placeholder
student_path = os.path.join(config.ASSETS_DIR, "default_student.png")
img = np.zeros((200, 200, 3), dtype=np.uint8)
img[:] = (30, 60, 100)
cv2.circle(img, (100, 80), 45, (200, 200, 200), -1)
cv2.ellipse(img, (100, 200), (70, 90), 0, 0, 360, (200, 200, 200), -1)
cv2.putText(img, "STUDENT", (35, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
cv2.imwrite(student_path, img)

# App icon — shield with eye motif
icon_path = os.path.join(config.ASSETS_DIR, "app_icon.png")
icon = np.zeros((256, 256, 3), dtype=np.uint8)
icon[:] = (15, 23, 42)
pts = np.array([[128, 20], [230, 70], [200, 220], [128, 240], [56, 220], [26, 70]], np.int32)
cv2.fillPoly(icon, [pts], (59, 130, 246))
cv2.circle(icon, (128, 120), 40, (255, 255, 255), 3)
cv2.circle(icon, (128, 120), 15, (239, 68, 68), -1)
cv2.putText(icon, "SEM", (88, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(icon_path, icon)

try:
    from PIL import Image
    im = Image.open(icon_path)
    im.save(config.APP_ICON, format="ICO", sizes=[(256, 256), (64, 64), (32, 32)])
    print(f"Icon: {config.APP_ICON}")
except ImportError:
    print(f"PNG icon: {icon_path} (install pillow for .ico)")

print(f"Student photo: {student_path}")
