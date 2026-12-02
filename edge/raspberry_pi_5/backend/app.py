"""Flask API for the BeanVision AI Raspberry Pi edge runtime."""
from collections import defaultdict
from pathlib import Path
import io
import logging
import threading
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

log = logging.getLogger("beanvision")

def create_app(config):
    root = Path(__file__).resolve().parents[1]
    app = Flask(
        __name__,
        template_folder=str(root / "frontend" / "templates"),
        static_folder=str(root / "frontend" / "static"),
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = int(config["app"]["max_upload_mb"]) * 1024 * 1024

    # Resolve all model paths relative to the deployment directory.
    cfg = config.copy()
    cfg["models"] = {
        name: str((root / path).resolve())
        for name, path in config["models"].items()
    }
    state = {"status": "loading", "error": None, "pipeline": None}
    stats = {
        "images": 0, "failed": 0, "beans": 0,
        "class_counts": {c: 0 for c in config["classes"]},
        "times_ms": [],
    }
    lock = threading.Lock()

    def load_models():
        try:
            import onnxruntime as ort
            from inference.pipeline import BeanVisionPipeline
            state["pipeline"] = BeanVisionPipeline(cfg, ort)
            state["status"] = "ready"
            log.info("BeanVision models ready. Providers: %s", ort.get_available_providers())
        except Exception as exc:
            log.exception("Unable to load ONNX models")
            state["error"] = str(exc)
            state["status"] = "error"

    threading.Thread(target=load_models, name="model-loader", daemon=True).start()

    def error(message, code):
        return jsonify({"success": False, "error": message}), code

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({
            "app": "up", "models": state["status"], "error": state["error"],
            "device": "CPUExecutionProvider", "offline": True,
        })

    @app.get("/api/models")
    def models():
        return jsonify({
            "segmentation": Path(cfg["models"]["segmentation"]).name,
            "dinov2": Path(cfg["models"]["dinov2"]).name,
            "classifier": Path(cfg["models"]["classifier"]).name,
            "feature_extractor": "DINOv2-base CLS token (768-D)",
            "classifier_architecture": "CoffeeMLP 768-512-256-7",
            "classes": config["classes"],
            "device": "CPUExecutionProvider",
            "reported_metrics": config.get("reported_metrics", {}),
            "status": state["status"],
        })

    @app.errorhandler(413)
    def too_large(_):
        return error(f"File too large (maximum {config['app']['max_upload_mb']} MB).", 413)

    @app.post("/api/predict")
    def predict():
        if state["status"] != "ready":
            return error("Models are not ready: " + (state["error"] or "still loading"), 503)
        uploaded = request.files.get("image")
        if uploaded is None:
            return error("No image uploaded. Use multipart field 'image'.", 400)
        raw = uploaded.read()
        if not raw:
            return error("Uploaded file is empty.", 400)
        try:
            image = Image.open(io.BytesIO(raw))
            image.verify()
            image = Image.open(io.BytesIO(raw))
            image_format = image.format
            image = image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            return error("File is not a valid supported image.", 400)

        allowed = {"JPEG", "PNG", "WEBP"}
        if image_format and image_format.upper() not in allowed:
            return error("Unsupported image format. Use JPG, PNG, or WEBP.", 415)
        max_side = int(config["app"]["max_side_px"])
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        try:
            result = state["pipeline"].predict(image)
        except Exception:
            log.exception("Inference failed")
            with lock:
                stats["failed"] += 1
            return error("Inference failed. Check the Raspberry Pi terminal logs.", 500)

        with lock:
            stats["images"] += 1
            stats["beans"] += result["summary"]["beans_detected"]
            stats["times_ms"].append(result["inference"]["duration_ms"])
            for name, count in result["class_counts"].items():
                stats["class_counts"][name] += count
        return jsonify(result)

    @app.get("/api/session/summary")
    def session_summary():
        with lock:
            times = list(stats["times_ms"])
            return jsonify({
                **stats,
                "times_ms": times,
                "average_inference_ms": round(sum(times) / len(times), 2) if times else None,
            })

    @app.post("/api/session/reset")
    def reset_session():
        with lock:
            stats.update(images=0, failed=0, beans=0, times_ms=[])
            stats["class_counts"] = {c: 0 for c in config["classes"]}
        return jsonify({"ok": True})

    return app
