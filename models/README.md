# Bundled ONNX models

These seven `.onnx` files are the on-device inference models. They are **not
committed to git** (`.gitignore` excludes `models/*.onnx`; only this README is
tracked) — see the root README → *Getting the models* for how to obtain them.
They **are** shipped inside the npm tarball: `npm publish` packs whatever is in
this folder, so download/convert all seven here before publishing and end users
get them bundled (fully offline, no runtime download).

| File                  | Real source                                                        | Input                | Output                                  | Size   |
| --------------------- | ------------------------------------------------------------------ | -------------------- | --------------------------------------- | ------ |
| `face_detector.onnx`  | YOLOv8n-face (`deepghs/yolo-face`)                                 | `[1,3,640,640]`      | `[1,5,8400]` boxes+conf                 | 11.6MB |
| `face_embedding.onnx` | ArcFace MBF (`immich-app/buffalo_s`)                              | `[1,3,112,112]`      | `[1,512]` embedding                     | 13 MB  |
| `face_landmarks.onnx` | MediaPipe Face Mesh V2 **with attention** (`face_landmarker.task`) | `[1,256,256,3]` NHWC | `[1,1,1,1434]` = 478 (x,y,z) (+ score)  | 4.7 MB |
| `age.onnx`            | FairFace ViT int8 (`onnx-community/fairface_age`)                  | `[1,3,224,224]`      | `[1,9]` age buckets                     | 83 MB  |
| `gender.onnx`         | InsightFace genderage (`buffalo_l`)                               | `[1,3,96,96]`        | `[1,3]` gender+age                      | 1.3 MB |
| `liveness_1.onnx`     | MiniFASNetV2 (`minivision-ai/Silent-Face-Anti-Spoofing`)         | `[1,3,80,80]`        | `[1,3]` spoof/real/undef                | 1.7 MB |
| `liveness_2.onnx`     | MiniFASNetV1SE (`minivision-ai/Silent-Face-Anti-Spoofing`)       | `[1,3,80,80]`        | `[1,3]` spoof/real/undef                | 1.7 MB |

## How to (re)generate them

From the repo root, in this order:

```bash
# 1. The four ready-made ONNX models (detector, embedding, age, gender):
node scripts/download-models.js

# 2. Face Mesh "with attention"  → face_landmarks.onnx  (tflite → ONNX)
python3.12 -m venv venv-tf && ./venv-tf/bin/pip install tensorflow tf2onnx "onnx==1.16.2"
./venv-tf/bin/python scripts/generate_face_landmarks.py

# 3. MiniFASNet anti-spoofing    → liveness_1.onnx + liveness_2.onnx  (.pth → ONNX)
python3.12 -m venv venv-torch && ./venv-torch/bin/pip install "numpy<2" torch onnx
./venv-torch/bin/python scripts/generate_liveness.py
```

All **seven** `.onnx` files must exist here before `npm publish` (they are packed
into the tarball). Consumers of the package never run these — the binaries are
already in the published tarball. Use **Python 3.10–3.12** (TensorFlow/torch have
no 3.13 wheels) and a separate venv per script (conflicting onnx/numpy pins).

## Regenerating `face_landmarks.onnx` (MediaPipe Face Mesh V2 — with attention)

This is the MediaPipe **FaceLandmarker "with attention"** model from Google's
`face_landmarker.task`. Its eye/lip/iris attention sub-models refine those regions
at high resolution, so the eyelid landmarks genuinely converge when the eye closes
— enabling reliable EAR/blink detection. (The earlier base 468 mesh and the
2d106det alignment model both had coarse eyelids that did **not** move on blink,
so blink was impossible with them.)

`scripts/generate_face_landmarks.py` does the whole thing — downloads the
`.task`, extracts `face_landmarks_detector.tflite`, and converts it with tf2onnx
(see *How to (re)generate them* above for the venv + command).

Input `[1,256,256,3]` **NHWC**, RGB 0-1. Outputs: a `[1,1,1,1434]` landmark tensor
(478 x,y,z in **256-crop pixel** coordinates) plus a presence score and a flag.
`FaceLandmarksModel` picks the 1434-length tensor and uses the coords directly
(`cropSize = 256`).

> The same `.task` also contains `face_blendshapes.tflite` (input `[1,146,2]`,
> output 52 ARKit-style scores incl. eyeBlink/jawOpen/mouthSmile). It is **not**
> bundled — geometric EAR/MAR on the attention mesh is sufficient — but it can be
> converted the same way (`--tflite face_blendshapes.tflite`) if a trained
> end-to-end expression head is ever preferred.
