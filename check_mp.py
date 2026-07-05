import mediapipe as mp

print("Version:", mp.__version__)
print("Tasks Exists:", hasattr(mp, "tasks"))

if hasattr(mp, "tasks"):
    print(dir(mp.tasks))