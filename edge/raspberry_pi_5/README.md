 <div align="center">

# ☕ BeanVisionAI — Edge Deployment

### Raspberry Pi 5 | On-Device Coffee Bean Quality Inspection

**Capture · Segment · Extract · Classify · Inspect**

Bringing deep-learning-based coffee bean quality assessment to edge hardware through an integrated ONNX inference pipeline and browser-based inspection interface.

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Raspberry%20Pi-5-C51A4A?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="Raspberry Pi 5">
  <img src="https://img.shields.io/badge/ONNX-Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/JavaScript-Frontend-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript">
  <img src="https://img.shields.io/badge/Edge%20AI-On--Device%20Inference-16A34A?style=for-the-badge" alt="Edge AI">
</p>

<p>
  <a href="#-overview">Overview</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-hardware--software">Hardware</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-web-interface">Interface</a> ·
  <a href="#-roadmap">Roadmap</a>
</p>

</div>

---

## 📖 Overview

**BeanVisionAI Edge** extends the original coffee bean quality assessment research pipeline into a standalone edge computing application running on a Raspberry Pi 5.

The deployment integrates three deep-learning components into a unified local inference workflow:

1. **YOLOv8n-seg** identifies individual coffee beans and generates segmentation masks.
2. **DINOv2-base** extracts deep visual representations from the processed bean images.
3. **CoffeeMLP** classifies the extracted features into seven predefined quality categories.

The models are deployed using **ONNX Runtime**, eliminating the need to execute the original PyTorch research pipeline on the Raspberry Pi.

A Flask backend connects the inference engine to a responsive web interface, allowing users to upload images or capture photographs directly through a browser.

> **Project status:** The Raspberry Pi 5 deployment is operational. The ONNX inference pipeline, Flask application, browser-based image upload, and camera preview functionality have been integrated. Further edge benchmarking and automated inspection improvements remain in development.

## ✨ Highlights

- 🍓 Raspberry Pi 5-based edge AI deployment
- 🧠 Three-stage deep-learning inference pipeline
- 📦 ONNX-based model execution
- 📷 Browser-based camera access and image capture
- 🖼️ Image upload and prediction workflow
- 🌐 Flask-powered web application
- 📱 Responsive interface accessible from mobile and desktop browsers
- 🔒 Private remote access through Tailscale HTTPS
- ⚙️ Modular inference components
- 🚀 Designed for future real-time coffee bean inspection

## 🧭 Architecture

The edge deployment separates the application into three major layers: frontend, backend, and inference.

### System architecture

```mermaid
flowchart TD
    A["📷 Camera / Image Upload"] --> B["Browser Interface"]
    B --> C["Flask Backend"]
    C --> D["Inference Pipeline"]

    D --> E["YOLOv8n-seg ONNX"]
    E --> F["Segmentation Masks"]
    F --> G["Bean Extraction & Preprocessing"]

    G --> H["DINOv2-base ONNX"]
    H --> I["768-D Feature Embeddings"]

    I --> J["CoffeeMLP ONNX"]
    J --> K["Seven-Class Prediction"]

    K --> L["Prediction Response"]
    L --> B

    classDef input fill:#f7e7c6,stroke:#9a6b22,color:#2b2112;
    classDef frontend fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef backend fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef inference fill:#ffedd5,stroke:#ea580c,color:#431407;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;

    class A input;
    class B,L frontend;
    class C,D backend;
    class E,F,G,H,I,J inference;
    class K output;
```

### Inference pipeline

| Stage | Component | Responsibility |
|---|---|---|
| 1 | YOLOv8n-seg ONNX | Detect and segment individual beans |
| 2 | Mask processing | Validate masks and isolate bean regions |
| 3 | Image preprocessing | Prepare extracted bean images |
| 4 | DINOv2-base ONNX | Generate 768-dimensional visual embeddings |
| 5 | CoffeeMLP ONNX | Predict the bean quality category |
| 6 | Flask backend | Return prediction results to the frontend |

### Application architecture

```mermaid
flowchart LR
    A["User Device"] --> B["Browser Frontend"]
    B --> C["Flask API"]
    C --> D["Inference Engine"]
    D --> E["ONNX Models"]
    E --> D
    D --> C
    C --> B

    F["Raspberry Pi 5"] --- C
    G["Tailscale HTTPS"] -. Private Access .-> B
```

The Raspberry Pi performs model inference locally. Tailscale provides an optional private HTTPS access path for connected devices.

## 🏷️ Supported Classes

The classification model predicts seven coffee bean categories:

| ID | Class |
|---:|---|
| `0` | `cut` |
| `1` | `good` |
| `2` | `husk` |
| `3` | `immature` |
| `4` | `parchment` |
| `5` | `partial-black` |
| `6` | `shell` |

## 🖥️ Hardware & Software

### Hardware configuration

| Component | Configuration |
|---|---|
| Edge device | Raspberry Pi 5 |
| Memory | 4 GB RAM |
| Storage | microSD card |
| Operating system | Raspberry Pi OS 64-bit |
| Inference hardware | ARM CPU |
| Camera input | Browser camera / image upload |
| Network | Local network or Tailscale |

### Software stack

| Technology | Purpose |
|---|---|
| Python | Backend and inference implementation |
| ONNX Runtime | Neural network inference |
| Flask | Backend web framework |
| NumPy | Numerical operations |
| Pillow | Image processing |
| PyYAML | Configuration management |
| HTML5 / CSS3 | Web interface |
| JavaScript | Camera interaction and frontend logic |
| Tailscale | Private remote connectivity |

## 📂 Repository Structure

```text
edge/
└── raspberry_pi_5/
    │
    ├── backend/
    │   └── app.py
    │
    ├── benchmarks/
    │   └── benchmark_inference.py
    │
    ├── frontend/
    │   ├── templates/
    │   │   └── index.html
    │   │
    │   └── static/
    │       ├── css/
    │       │   └── style.css
    │       └── js/
    │           └── app.js
    │
    ├── inference/
    │   ├── pipeline.py
    │   ├── segmentation.py
    │   ├── feature_extraction.py
    │   └── classification.py
    │
    ├── models/
    │   ├── best_verified_1024.onnx
    │   ├── dinov2_base_cls.onnx
    │   └── mlp_classifier.onnx
    │
    ├── tests/
    │
    ├── utils/
    │
    ├── config.yaml
    ├── requirements.txt
    └── run.py
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Nikhil-cloudexpert/BeanVision_AI.git
cd BeanVision_AI
```

Switch to the edge deployment branch:

```bash
git switch edge/rpi5
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r edge/raspberry_pi_5/requirements.txt
```

### 4. Verify model availability

Ensure the following ONNX models are present in the deployment model directory:

```text
models/
├── best_verified_1024.onnx
├── dinov2_base_cls.onnx
└── mlp_classifier.onnx
```

Check the model paths and inference configuration in:

```text
edge/raspberry_pi_5/config.yaml
```

### 5. Start the application

From the repository root:

```bash
python edge/raspberry_pi_5/run.py
```

The application starts on port `5000`.

Access the interface from a browser:

```text
http://<RASPBERRY_PI_IP>:5000
```

For remote browser camera access, use an HTTPS address. Modern browsers generally require a secure context for camera access.

## 🌐 Web Interface

The application provides a browser-based inspection environment that can be accessed from a laptop or smartphone.

### Interface capabilities

| Feature | Description |
|---|---|
| Image upload | Select an image for inspection |
| Live camera preview | Access a supported device camera |
| Camera switching | Switch between available cameras where supported |
| Image capture | Capture a photograph directly through the browser |
| Prediction | Submit an
