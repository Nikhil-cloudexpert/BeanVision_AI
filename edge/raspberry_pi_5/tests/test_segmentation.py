import unittest
import numpy as np
from PIL import Image
from inference.segmentation import letterbox_rgb, _decode_outputs

class SegmentationHelperTests(unittest.TestCase):
    def test_letterbox_square_and_wide_image(self):
        tensor, meta = letterbox_rgb(Image.new("RGB", (400, 200), "white"), 1024)
        self.assertEqual(tensor.shape, (1, 3, 1024, 1024))
        self.assertEqual(meta.resized_width, 1024)
        self.assertEqual(meta.resized_height, 512)
        self.assertEqual(meta.pad_top, 256)

    def test_expected_export_tensor_layout(self):
        pred = np.zeros((1, 43, 21504), dtype=np.float32)
        proto = np.zeros((1, 32, 256, 256), dtype=np.float32)
        pred[0, 0:4, 0] = [512, 512, 120, 120]
        pred[0, 4, 0] = 0.95
        pred[0, 11, 0] = 1.0
        candidates, decoded_proto = _decode_outputs(pred, proto, 0.25, 0.35, 100)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][2], 0)
        self.assertEqual(decoded_proto.shape, (32, 256, 256))

if __name__ == "__main__":
    unittest.main()
