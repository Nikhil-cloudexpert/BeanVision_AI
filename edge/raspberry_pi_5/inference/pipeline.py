"""End-to-end ONNX inference pipeline."""
import base64
import io
import logging
import threading
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inference.segmentation import YOLOSegmentationONNX
from inference.feature_extraction import DinoV2ONNX
from inference.classification import CoffeeMLPONNX
from utils.quality import assess_quality

log = logging.getLogger(__name__)

PALETTE = [
    (230, 150, 20), (20, 190, 110), (255, 120, 60),
    (220, 80, 200), (230, 190, 0), (255, 50, 50), (0, 190, 220)
]

class BeanVisionPipeline:
    def __init__(self, config, ort):
        self.cfg = config
        self.ort = ort
        self.classes = list(config["classes"])
        self.lock = threading.Lock()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        paths = config["models"]
        providers = ["CPUExecutionProvider"]
        self.seg_session = ort.InferenceSession(
            paths["segmentation"], sess_options=opts, providers=providers
        )
        self.dino_session = ort.InferenceSession(
            paths["dinov2"], sess_options=opts, providers=providers
        )
        self.mlp_session = ort.InferenceSession(
            paths["classifier"], sess_options=opts, providers=providers
        )

        seg = config["segmentation"]
        self.segmenter = YOLOSegmentationONNX(
            self.seg_session,
            input_size=seg["input_size"],
            confidence=seg["confidence"],
            iou=seg["iou"],
            max_detections=seg["max_detections"],
            mask_threshold=seg["mask_threshold"],
        )
        dino = config["dinov2"]
        self.extractor = DinoV2ONNX(
            self.dino_session, dino["mean"], dino["std"],
            dino["resize_shortest_edge"], dino["input_size"]
        )
        self.classifier = CoffeeMLPONNX(self.mlp_session, self.classes)
        self.low_conf = float(config["classification"]["low_confidence_threshold"])
        self.batch_size = max(1, int(dino.get("batch_size", 4)))
        self._validate_model_io()
        log.info("All three ONNX models loaded with CPUExecutionProvider.")

    def _validate_model_io(self):
        seg_inputs = self.seg_session.get_inputs()
        seg_outputs = self.seg_session.get_outputs()
        if len(seg_inputs) != 1 or len(seg_outputs) < 2:
            raise RuntimeError("Unexpected YOLO ONNX input/output signature.")
        if len(self.dino_session.get_inputs()) != 1 or len(self.dino_session.get_outputs()) != 1:
            raise RuntimeError("Unexpected DINOv2 ONNX input/output signature.")
        if len(self.mlp_session.get_inputs()) != 1 or len(self.mlp_session.get_outputs()) != 1:
            raise RuntimeError("Unexpected CoffeeMLP ONNX input/output signature.")

    @staticmethod
    def _make_bean_crop(image, mask, box):
        x1, y1, x2, y2 = box
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        crop = rgb[y1:y2, x1:x2].copy()
        mask_crop = mask[y1:y2, x1:x2]
        if crop.size == 0 or mask_crop.size == 0:
            return None
        crop[~mask_crop] = 0
        return Image.fromarray(crop, mode="RGB").resize((224, 224), Image.Resampling.BILINEAR)

    def _annotate(self, image, detections):
        canvas = image.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        for item in detections:
            mask = item.pop("_mask", None)
            color = PALETTE[item["class_id"] % len(PALETTE)]
            if mask is not None:
                overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
                rgba[mask] = (*color, 75)
                overlay = Image.alpha_composite(overlay, Image.fromarray(rgba, "RGBA"))
                canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
                draw = ImageDraw.Draw(canvas)
            x1, y1, x2, y2 = item["bbox"]
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
            label = f'{item["predicted_class"]} {item["score"]:.2f}'
            draw.text((x1, max(0, y1 - 18)), label, fill=color, font=font)
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def predict(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError("predict expects a PIL Image.")
        image = image.convert("RGB")
        started = time.perf_counter()
        with self.lock:
            t0 = time.perf_counter()
            instances = self.segmenter.predict(image)
            segmentation_ms = (time.perf_counter() - t0) * 1000

            crops, metas = [], []
            w, h = image.size
            for inst in instances:
                x1, y1, x2, y2 = inst.box
                if x2 <= x1 or y2 <= y1:
                    continue
                box_area = (x2 - x1) * (y2 - y1)
                mask_area = int(inst.mask.sum())
                if box_area <= 0 or mask_area <= 0:
                    continue
                if (x2 - x1) < 12 or (y2 - y1) < 12:
                    continue
                if mask_area / max(1, box_area) < 0.20:
                    continue
                if mask_area / max(1, w * h) < 0.0003:
                    continue
                crop = self._make_bean_crop(image, inst.mask, inst.box)
                if crop is None:
                    continue
                crops.append(crop)
                metas.append(inst)

            detections = []
            dino_ms = 0.0
            mlp_ms = 0.0
            if crops:
                t1 = time.perf_counter()
                feature_chunks = []
                for start in range(0, len(crops), self.batch_size):
                    feature_chunks.append(self.extractor.extract(crops[start:start+self.batch_size]))
                features = np.concatenate(feature_chunks, axis=0)
                dino_ms = (time.perf_counter() - t1) * 1000

                t2 = time.perf_counter()
                class_ids, probabilities = self.classifier.predict(features)
                mlp_ms = (time.perf_counter() - t2) * 1000

                for idx, (inst, class_id, probs) in enumerate(zip(metas, class_ids, probabilities)):
                    class_id = int(class_id)
                    score = float(probs[class_id])
                    detections.append({
                        "id": idx + 1,
                        "predicted_class": self.classes[class_id],
                        "class_id": class_id,
                        "score": score,
                        "low_confidence": score < self.low_conf,
                        "detector_confidence": float(inst.confidence),
                        "detector_label": "coffee_bean",
                        "bbox": [int(v) for v in inst.box],
                        "_mask": inst.mask,
                    })

            quality = assess_quality(
                detections, self.classes,
                self.cfg["quality"]["defect_penalties"], self.low_conf
            )
            counts = {name: 0 for name in self.classes}
            for item in detections:
                counts[item["predicted_class"]] += 1

            # Build a separate public detection list before masks are removed for annotation.
            public_detections = [
                {k: v for k, v in item.items() if not k.startswith("_")}
                for item in detections
            ]
            annotated = self._annotate(image, detections)
            elapsed = (time.perf_counter() - started) * 1000

        return {
            "success": True,
            "summary": {"beans_detected": len(public_detections), "image_width": w, "image_height": h},
            "class_counts": counts,
            "detections": public_detections,
            "quality_assessment": quality,
            "annotated_image": annotated,
            "inference": {
                "duration_ms": round(elapsed, 2),
                "segmentation_ms": round(segmentation_ms, 2),
                "feature_extraction_ms": round(dino_ms, 2),
                "classification_ms": round(mlp_ms, 2),
                "device": "CPUExecutionProvider",
            },
        }
