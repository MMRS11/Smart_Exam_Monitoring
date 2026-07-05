import mediapipe as mp

print("Version:", mp.__version__)
print("File:", mp.__file__)

try:
    import mediapipe.python.solutions.face_mesh as face_mesh
    print("FACE MESH OK")
except Exception as e:
    print("ERROR:", e)