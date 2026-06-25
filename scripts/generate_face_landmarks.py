#!/usr/bin/env python3
"""
generate_face_landmarks.py
--------------------------------------------------------------------------------
Generates the dense face-landmark model bundled at:
    models/face_landmarks.onnx

This is MediaPipe **Face Mesh V2 "with attention"** (the FaceLandmarker model in
Google's `face_landmarker.task`). Its eye/lip/iris attention sub-models refine
those regions, so the eyelid points converge on blink and the lips separate on
jaw-open — which the base 468 mesh and the old 2d106det model could NOT do.

There is no public ONNX of it, so we download the official `.task` bundle, pull
out `face_landmarks_detector.tflite`, and convert it with tf2onnx. The result:
    input  [1,256,256,3] float32, RGB 0-1, **NHWC**
    output [1,1,1,1434] (478 x,y,z in 256-px) + presence score

Requirements (use Python 3.10–3.12; TensorFlow has no 3.13 wheel):
    python3.12 -m venv venv-tf
    ./venv-tf/bin/pip install tensorflow tf2onnx "onnx==1.16.2"
    ./venv-tf/bin/python scripts/generate_face_landmarks.py

(Keep this in its OWN venv — TensorFlow/tf2onnx and the torch deps used by
generate_liveness.py pin conflicting onnx/numpy versions.)
"""
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
TFLITE_NAME = "face_landmarks_detector.tflite"
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))


def main() -> int:
    # Fail early with a clear message if tf2onnx isn't available.
    try:
        import tf2onnx  # noqa: F401
    except ImportError:
        sys.exit('tf2onnx is required: pip install tensorflow tf2onnx "onnx==1.16.2"')

    os.makedirs(MODELS_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix="mpface-")
    try:
        task = os.path.join(work, "face_landmarker.task")
        print("Downloading face_landmarker.task …")
        urllib.request.urlretrieve(TASK_URL, task)

        with zipfile.ZipFile(task) as z:  # a .task is a zip of .tflite models
            if TFLITE_NAME not in z.namelist():
                sys.exit(f"{TFLITE_NAME} not in bundle: {z.namelist()}")
            z.extract(TFLITE_NAME, work)
        tflite = os.path.join(work, TFLITE_NAME)

        out = os.path.join(MODELS_DIR, "face_landmarks.onnx")
        print("Converting tflite → onnx (tf2onnx, opset 17) …")
        subprocess.run(
            [
                sys.executable, "-m", "tf2onnx.convert",
                "--tflite", tflite,
                "--output", out,
                "--opset", "17",
            ],
            check=True,
        )
        print(f"  ✓ face_landmarks.onnx ({os.path.getsize(out) // 1024} KB)")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("Done. face_landmarks.onnx written to models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
