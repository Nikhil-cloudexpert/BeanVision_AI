# BeanVision AI — Raspberry Pi 5 Edge Deployment

A CPU-only edge implementation of BeanVision AI using ONNX Runtime. It is isolated under
`edge/raspberry_pi_5/`; it does not replace the original `src/`, `templates/`, or training notebooks.

## Hardware target
- Raspberry Pi 5 Model B, 4 GB RAM
- Raspberry Pi OS 64-bit (Debian Trixie)
- CPU inference through ONNX Runtime; no CUDA, PyTorch, Ultralytics, or Transformers required at runtime

## Pipeline
1. YOLOv8n-seg ONNX detects and segments individual beans.
2. Masks suppress the background; each bean crop is resized to 224 × 224.
3. DINOv2-base ONNX generates a 768-dimensional CLS embedding.
4. CoffeeMLP ONNX predicts one of seven classes.
5. A provisional sample-level visual summary is calculated.
6. Flask serves the browser interface and JSON API.

Class order is fixed and must not be changed:
`cut`, `good`, `husk`, `immature`, `parchment`, `partial-black`, `shell`.

## Model files required
Place the already-exported ONNX files at these exact paths:

```text
models/
├── segmentation/best_verified_1024.onnx
├── dinov2/dinov2_base_cls.onnx
└── mlp/mlp_classifier.onnx
```

The ZIP intentionally does not duplicate the three large model binaries. They are already tracked with Git LFS in your `edge/rpi5` branch / local working copy. When extracting this ZIP into the existing `edge/raspberry_pi_5/` folder, keep the existing `models/` directory and its ONNX files.

**Important Git LFS check:** GitHub's ordinary file API shows LFS pointer text for large ONNX files. On your Windows clone, confirm the files are real binaries (YOLO ~13 MB, DINOv2 ~330 MB, MLP ~2 MB), not 100–150 byte pointer files. If needed, run `git lfs pull` from the repository root.

## Install on Raspberry Pi

From the repository root:

```bash
cd edge/raspberry_pi_5
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:5000` on the Pi, or `http://PI_IP_ADDRESS:5000` from a device on the same trusted network.

For remote access, the server binds to `0.0.0.0` by default. Do not expose it directly to the public internet. Use a trusted LAN, VPN, or authenticated tunnel.

## Windows smoke-test (optional)
Create a Python 3.11/3.12 virtual environment and install `requirements.txt`. Install the Windows CPU ONNX Runtime wheel with `pip install onnxruntime`. Then run `python run.py`. Runtime speed and memory use on Windows do not predict Raspberry Pi performance.

## API
- `GET /api/health` — service and model readiness
- `GET /api/models` — model metadata and reported research metrics
- `POST /api/predict` — multipart upload field `image`
- `GET /api/session/summary` — in-memory session statistics
- `POST /api/session/reset` — reset session statistics

## Validation status and caveats
- The YOLO ONNX model was previously tested on a Raspberry Pi using a square test image; this is not a full-dataset validation.
- DINOv2 ONNX and CoffeeMLP ONNX were numerically compared with their PyTorch exports on synthetic/random inputs. That is not an end-to-end image validation.
- This package is a first integrated implementation and must be validated against the original PyTorch pipeline on a representative image set before claiming parity.
- The DINOv2 preprocessing deliberately reproduces the supplied Hugging Face image-processor configuration: RGB, resize shortest edge to 256 with bicubic interpolation, center crop 224 × 224, rescale to [0,1], then ImageNet normalization.
- YOLO output decoding assumes the exported model has outputs `(1, 43, 21504)` and `(1, 32, 256, 256)` at 1024 × 1024. The runtime checks these shapes and fails clearly if they differ.
- Softmax scores are model confidence scores, not calibrated probabilities.
- Quality penalties and thresholds are experimental engineering assumptions, not an official or validated coffee grading standard.

## Troubleshooting
- `Model file not found`: verify the exact model names and that Git LFS downloaded actual binaries.
- `Unexpected YOLO output shape`: verify the 1024-pixel segmentation ONNX export, not the 640-pixel model.
- Slow first prediction: ONNX Runtime CPU inference on Pi 5 is expected to be slower than a desktop GPU.
- Out of memory: test one image at a time; do not increase the number of simultaneous workers or batch sizes.
- `onnxruntime` import error: recreate the virtual environment and install the ARM64 wheel using the Pi's system Python.

## Project layout
See the package tree. All code here is specific to the Pi edge deployment; the original research implementation remains untouched.
