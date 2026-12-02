import unittest
import numpy as np
from PIL import Image
from inference.feature_extraction import DinoV2ONNX

class DummySession:
    def get_inputs(self):
        class X: name = "pixel_values"
        return [X()]
    def get_outputs(self):
        class X: name = "cls_embedding"
        return [X()]

class DinoPreprocessingTests(unittest.TestCase):
    def test_preprocess_shape_and_finiteness(self):
        model = DinoV2ONNX(DummySession(), [0.485,0.456,0.406], [0.229,0.224,0.225])
        image = Image.new("RGB", (224, 224), (128, 90, 40))
        tensor = model.preprocess_one(image)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertTrue(np.isfinite(tensor).all())

    def test_landscape_and_portrait(self):
        model = DinoV2ONNX(DummySession(), [0.485,0.456,0.406], [0.229,0.224,0.225])
        for size in [(400, 200), (200, 400)]:
            tensor = model.preprocess_one(Image.new("RGB", size, "white"))
            self.assertEqual(tensor.shape, (1, 3, 224, 224))

if __name__ == "__main__":
    unittest.main()
