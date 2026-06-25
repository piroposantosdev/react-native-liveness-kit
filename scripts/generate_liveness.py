#!/usr/bin/env python3
"""
generate_liveness.py
--------------------------------------------------------------------------------
Generates the two anti-spoofing models bundled at:
    models/liveness_1.onnx   (MiniFASNetV2,   scale 2.7, 80x80)
    models/liveness_2.onnx   (MiniFASNetV1SE, scale 4.0, 80x80)

There is no public ONNX of the MiniFASNet anti-spoofing models — only the PyTorch
weights from minivision-ai/Silent-Face-Anti-Spoofing. This script clones that
repo (code + bundled .pth weights), loads them, and exports ONNX with the exact
[1,3,80,80] -> [1,3] (spoof / real / undefined) contract the package expects.

Requirements (use Python 3.10–3.12; torch has no 3.13 wheel on some setups):
    python3.12 -m venv venv
    ./venv/bin/pip install "numpy<2" torch onnx
    ./venv/bin/python scripts/generate_liveness.py

Output is written straight into ../models/.
"""
import os
import sys
import shutil
import subprocess
import tempfile
from collections import OrderedDict

REPO = "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git"
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

# (weights file in the repo, factory name, output file)
JOBS = [
    ("2.7_80x80_MiniFASNetV2.pth", "MiniFASNetV2", "liveness_1.onnx"),
    ("4_0_0_80x80_MiniFASNetV1SE.pth", "MiniFASNetV1SE", "liveness_2.onnx"),
]
# 80x80 input → conv6 kernel (80+15)//16 = 5  (see Silent-Face src/utility.get_kernel)
CONV6_KERNEL = (5, 5)


def main() -> int:
    try:
        import torch
    except ImportError:
        sys.exit("torch is required: pip install \"numpy<2\" torch onnx")

    os.makedirs(MODELS_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix="sfas-")
    try:
        print(f"Cloning {REPO} …")
        subprocess.run(["git", "clone", "--depth", "1", REPO, work], check=True)
        sys.path.insert(0, work)
        from src.model_lib.MiniFASNet import (  # noqa: E402
            MiniFASNetV1SE,
            MiniFASNetV2,
        )

        factories = {"MiniFASNetV2": MiniFASNetV2, "MiniFASNetV1SE": MiniFASNetV1SE}
        weights_dir = os.path.join(work, "resources", "anti_spoof_models")

        for pth, factory, out_name in JOBS:
            model = factories[factory](conv6_kernel=CONV6_KERNEL)
            model.eval()
            state = torch.load(os.path.join(weights_dir, pth), map_location="cpu")
            # weights were saved from a DataParallel wrapper → strip "module."
            if next(iter(state)).startswith("module."):
                state = OrderedDict((k[7:], v) for k, v in state.items())
            model.load_state_dict(state)

            dst = os.path.join(MODELS_DIR, out_name)
            torch.onnx.export(
                model,
                torch.randn(1, 3, 80, 80),
                dst,
                input_names=["input"],
                output_names=["output"],
                opset_version=12,
            )
            print(f"  ✓ {out_name}  ({os.path.getsize(dst) // 1024} KB)")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("Done. liveness_1.onnx / liveness_2.onnx written to models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
