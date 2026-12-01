# BeanVision AI — Raspberry Pi 5 Edge Deployment

This directory contains the Raspberry Pi 5-specific implementation
of BeanVision AI.

## Objective

Deploy the coffee bean quality assessment pipeline on Raspberry Pi 5
using CPU-compatible inference runtimes.

## Hardware

- Raspberry Pi 5 Model B
- 4 GB RAM
- Raspberry Pi OS 64-bit

## Deployment Architecture

1. Image acquisition
2. YOLOv8n segmentation using ONNX Runtime
3. Mask processing and bean extraction
4. DINOv2 feature extraction
5. CoffeeMLP classification
6. Quality assessment
7. Web-based interface

## Project Structure

- `backend/` — Flask API
- `frontend/` — Web interface
- `inference/` — Edge inference pipeline
- `models/` — Deployment model files
- `utils/` — Supporting utilities
- `tests/` — Validation and testing
- `benchmarks/` — Performance measurements

## Deployment Status

- [x] Raspberry Pi 5 environment setup
- [x] YOLOv8 ONNX model inference test
- [ ] DINOv2 edge inference
- [ ] CoffeeMLP integration
- [ ] Complete pipeline integration
- [ ] Web application deployment
- [ ] Performance benchmarking