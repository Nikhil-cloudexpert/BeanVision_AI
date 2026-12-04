 <div align="center">

# ☕ BeanVisionAI — Edge Deployment

### Raspberry Pi 5 | AI-Powered Coffee Bean Quality Inspection

**Segment · Extract · Classify · Inspect**

Extending the BeanVisionAI computer-vision pipeline to edge hardware through ONNX-based inference, a Flask backend, and a browser-based camera inspection interface.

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
  <a href="#-models--classes">Models</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-roadmap">Roadmap</a>
</p>

</div>

---

## 📖 Overview

**BeanVisionAI Edge** extends the original coffee bean quality assessment research project into a locally deployed AI application running on a Raspberry Pi 5.

The deployment brings together three deep-learning components in a sequential inference pipeline:

1. **YOLOv8n-seg** identifies individual coffee beans and generates segmentation masks.
2. **Mask-based preprocessing** validates segmentation outputs and isolates individual bean regions.
3. **DINOv2-base** extracts 768-dimensional visual embeddings from processed bean images.
4. A custom **Multi-Layer Perceptron (MLP)** classifies the extracted features into seven predefined categories.
5. A **Flask backend** connects the inference pipeline to a responsive browser-based inspection interface.

The original PyTorch-based research models have been exported to ONNX for deployment through ONNX Runtime, enabling inference on the Raspberry Pi without requiring a dedicated GPU.

> **Project status:** The Raspberry Pi 5 deployment is operational. The ONNX models load successfully, the Flask application runs locally, and the browser interface supports image upload and camera preview/capture. Comprehensive edge-performance benchmarking and automated physical sorting remain future development objectives.

## ✨ Highlights

- Raspberry Pi 5-based edge AI deployment
- Three-stage deep-learning inference pipeline
- ONNX-based model execution through ONNX Runtime
- Individual coffee bean segmentation and extraction
- DINOv2-based visual feature extraction
- Seven-class coffee bean quality classification
- Flask-powered web application
- Browser-based live camera preview and image capture
- Image upload and prediction workflow
- Responsive interface accessible from mobile and desktop browsers
- Private remote connectivity through Tailscale HTTPS
- Modular inference components for easier maintenance and testing

## 🔄 Hardware Evolution

BeanVisionAI explored multiple hardware platforms while investigating the feasibility of deploying its computer-vision pipeline on edge devices.

| Platform | Role in Project |
|---|---|
| Arduino UNO Q | Earlier exploration of edge deployment |
| Raspberry Pi 5 (4 GB) | Current operational edge deployment |

The project initially explored the Arduino UNO Q before the deployment architecture evolved toward Raspberry Pi 5.

The Raspberry Pi 5 became the target platform for the current ONNX inference pipeline, Flask backend, and browser-based inspection application.

This progression reflects the project's development from exploring edge-computing hardware to implementing a locally accessible AI inspection system.

## 🧭 Architecture

The edge deployment separates the application into three primary layers: frontend, backend, and inference.

### System architecture

```mermaid
flowchart TD
    A["☕ Input Image / Camera Capture"] --> B["Browser Interface"]
    B --> C["Flask Backend"]
    C --> D["Inference Pipeline"]

    D --> E["YOLOv8n-seg ONNX"]
    E --> F["Segmentation Masks"]
    F --> G["Mask Validation & Bean Extraction"]

    G --> H["Image Preprocessing"]
    H --> I["DINOv2-base ONNX"]
    I --> J["768-D Feature Embeddings"]

    J --> K["CoffeeMLP ONNX"]
    K --> L["Seven-Class Prediction"]

    L --> M["Prediction Response"]
    M --> B

    classDef input fill:#f7e7c6,stroke:#9a6b22,color:#2b2112;
    classDef frontend fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef backend fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef inference fill:#ffedd5,stroke:#ea580c,color:#431407;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;

    class A input;
    class B,M frontend;
    class C,D backend;
    class E,F,G,H,I,J,K inference;
    class L output;
```

### Model components

| Stage | Component | Purpose |
|---|---|---|
| 1 | YOLOv8n-seg ONNX | Detect and segment individual coffee beans |
| 2 | Mask processing | Validate masks and isolate bean regions |
| 3 | Image preprocessing | Prepare extracted images for feature extraction |
| 4 | DINOv2-base ONNX | Generate 768-dimensional visual embeddings |
| 5 | CoffeeMLP ONNX | Classify extracted features into seven categories |
| 6 | Flask backend
