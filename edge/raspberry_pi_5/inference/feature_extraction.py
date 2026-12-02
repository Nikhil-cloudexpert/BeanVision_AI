"""DINOv2-base ONNX CLS feature extraction.

Preprocessing mirrors the repository's preprocessor_config.json:
RGB conversion, resize shortest edge to 256 using bicubic resampling,
center crop 224x224, rescale by 1/255, ImageNet normalization.
"""
import numpy as np
from PIL import Image

class DinoV2ONNX:
    def __init__(self, session, mean, std, resize_shortest_edge=256, crop_size=224):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.short_edge = int(resize_shortest_edge)
        self.crop_size = int(crop_size)

    def preprocess_one(self, image: Image.Image):
        image = image.convert("RGB")
        w, h = image.size
        if w <= h:
            new_w = self.short_edge
            new_h = int(round(h * self.short_edge / w))
        else:
            new_h = self.short_edge
            new_w = int(round(w * self.short_edge / h))
        image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = max(0, (new_w - self.crop_size) // 2)
        top = max(0, (new_h - self.crop_size) // 2)
        image = image.crop((left, top, left + self.crop_size, top + self.crop_size))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return ((arr - self.mean) / self.std).astype(np.float32)

    def extract(self, images):
        if not images:
            return np.empty((0, 768), dtype=np.float32)
        batch = np.concatenate([self.preprocess_one(im) for im in images], axis=0)
        output = self.session.run([self.output_name], {self.input_name: batch})[0]
        output = np.asarray(output, dtype=np.float32)
        if output.ndim != 2 or output.shape[1] != 768:
            raise RuntimeError(f"Expected DINOv2 CLS features (N,768), got {output.shape}")
        return output
