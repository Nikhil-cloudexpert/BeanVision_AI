"""YOLOv8-seg ONNX decoding for the exported 1024x1024 model.

Expected outputs:
  predictions: (1, 43, 21504) = 4 box values + 7 class scores + 32 mask coeffs
  prototypes:  (1, 32, 256, 256)

The model is CPU-only and uses ONNX Runtime. This module uses NumPy/Pillow only.
"""
from dataclasses import dataclass
import logging
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

@dataclass
class LetterboxMeta:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    input_size: int
    scale: float

@dataclass
class Instance:
    box: tuple
    confidence: float
    class_id: int
    mask: np.ndarray  # bool mask in original image coordinates

def letterbox_rgb(image: Image.Image, size: int):
    """Ultralytics-style centered letterbox with 114-valued padding."""
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(resized, (left, top))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    meta = LetterboxMeta(w, h, nw, nh, left, top, size, scale)
    return tensor, meta

def _xywh_to_xyxy(boxes):
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out

def _nms(boxes, scores, class_ids, iou_threshold, max_det):
    """Greedy class-aware NMS; returns indices into boxes."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-9
        iou = inter / union
        same_class = class_ids[rest] == class_ids[i]
        order = rest[~((iou > iou_threshold) & same_class)]
    return np.asarray(keep, dtype=np.int64)

def _decode_outputs(prediction, proto, conf_threshold, iou_threshold, max_det):
    pred = np.asarray(prediction)
    protos = np.asarray(proto)
    if pred.ndim == 3:
        pred = pred[0]
    if protos.ndim == 4:
        protos = protos[0]
    if pred.shape[0] == 43:
        pass
    elif pred.shape[1] == 43:
        pred = pred.T
    else:
        raise ValueError(f"Unexpected YOLO prediction tensor shape: {pred.shape}")
    if protos.shape != (32, 256, 256):
        raise ValueError(f"Unexpected YOLO prototype shape: {protos.shape}")

    boxes_xywh = pred[:4, :].T
    class_scores = pred[4:11, :].T
    mask_coeffs = pred[11:43, :].T
    class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    valid = np.isfinite(boxes_xywh).all(axis=1) & np.isfinite(scores) & (scores >= conf_threshold)
    boxes_xywh, scores, class_ids, mask_coeffs = (
        boxes_xywh[valid], scores[valid], class_ids[valid], mask_coeffs[valid]
    )
    if not len(scores):
        return [], protos
    boxes = _xywh_to_xyxy(boxes_xywh)
    # Clip boxes to the model input canvas before NMS.
    boxes = np.clip(boxes, 0, 1024)
    keep = _nms(boxes, scores, class_ids, iou_threshold, max_det)
    return [(boxes[i], float(scores[i]), int(class_ids[i]), mask_coeffs[i]) for i in keep], protos

def _make_original_mask(coeff, proto, box, meta, threshold):
    """Reconstruct one mask, remove letterbox padding, and map to source size."""
    ph, pw = proto.shape[1:]
    logits = np.matmul(coeff.astype(np.float32), proto.reshape(32, -1).astype(np.float32))
    logits = logits.reshape(ph, pw)
    logits = np.clip(logits, -30, 30)
    mask_proto = 1.0 / (1.0 + np.exp(-logits))

    # Crop in prototype coordinates using the network-space box.
    sx, sy = pw / meta.input_size, ph / meta.input_size
    x1, y1, x2, y2 = box
    px1, py1 = int(np.floor(x1 * sx)), int(np.floor(y1 * sy))
    px2, py2 = int(np.ceil(x2 * sx)), int(np.ceil(y2 * sy))
    px1, py1 = max(0, px1), max(0, py1)
    px2, py2 = min(pw, px2), min(ph, py2)
    crop_gate = np.zeros((ph, pw), dtype=np.float32)
    if px2 > px1 and py2 > py1:
        crop_gate[py1:py2, px1:px2] = 1.0
    mask_proto *= crop_gate

    # Upsample probability map to the model canvas.
    pil_mask = Image.fromarray(np.uint8(np.clip(mask_proto, 0, 1) * 255))
    full = np.asarray(pil_mask.resize(
        (meta.input_size, meta.input_size), Image.Resampling.BILINEAR
    ), dtype=np.float32) / 255.0

    # Undo letterbox. Account for integer rounding used by letterbox_rgb.
    x0, y0 = meta.pad_left, meta.pad_top
    x1p, y1p = x0 + meta.resized_width, y0 + meta.resized_height
    unpadded = full[y0:y1p, x0:x1p]
    if unpadded.size == 0:
        return np.zeros((meta.original_height, meta.original_width), dtype=bool)
    source = Image.fromarray(np.uint8(np.clip(unpadded, 0, 1) * 255))
    source = source.resize(
        (meta.original_width, meta.original_height), Image.Resampling.BILINEAR
    )
    return np.asarray(source, dtype=np.float32) / 255.0 >= threshold

class YOLOSegmentationONNX:
    def __init__(self, session, input_size=1024, confidence=0.25,
                 iou=0.35, max_detections=100, mask_threshold=0.5):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [x.name for x in session.get_outputs()]
        self.input_size = int(input_size)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.max_detections = int(max_detections)
        self.mask_threshold = float(mask_threshold)

    def predict(self, image: Image.Image):
        tensor, meta = letterbox_rgb(image, self.input_size)
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        if len(outputs) < 2:
            raise RuntimeError("YOLO segmentation ONNX must return prediction and prototype outputs.")
        raw, proto = outputs[0], outputs[1]
        candidates, protos = _decode_outputs(
            raw, proto, self.confidence, self.iou, self.max_detections
        )
        instances = []
        for box, score, class_id, coeff in candidates:
            mask = _make_original_mask(
                coeff, protos, box, meta, self.mask_threshold
            )
            # Map the detector's letterboxed box back to original-image coordinates.
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = int(np.floor((x1 - meta.pad_left) / meta.scale))
            y1 = int(np.floor((y1 - meta.pad_top) / meta.scale))
            x2 = int(np.ceil((x2 - meta.pad_left) / meta.scale))
            y2 = int(np.ceil((y2 - meta.pad_top) / meta.scale))
            x1 = int(np.clip(x1, 0, meta.original_width))
            x2 = int(np.clip(x2, 0, meta.original_width))
            y1 = int(np.clip(y1, 0, meta.original_height))
            y2 = int(np.clip(y2, 0, meta.original_height))
            if x2 <= x1 or y2 <= y1 or not np.any(mask):
                continue
            instances.append(Instance((x1, y1, x2, y2), score, class_id, mask))
        return instances
