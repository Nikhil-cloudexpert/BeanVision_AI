import unittest
from utils.quality import assess_quality

CLASSES = ["cut", "good", "husk", "immature", "parchment", "partial-black", "shell"]

class QualityTests(unittest.TestCase):
    def test_empty_predictions(self):
        result = assess_quality([], CLASSES)
        self.assertFalse(result["available"])
        self.assertIsNone(result["quality_score"])

    def test_counts_and_score(self):
        detections = [
            {"predicted_class": "good", "score": 0.95},
            {"predicted_class": "cut", "score": 0.90},
            {"predicted_class": "husk", "score": 0.40},
        ]
        result = assess_quality(detections, CLASSES)
        self.assertTrue(result["available"])
        self.assertEqual(result["classified_beans"], 3)
        self.assertEqual(result["good_beans"], 1)
        self.assertEqual(result["defective_beans"], 2)
        self.assertEqual(result["low_confidence_count"], 1)

if __name__ == "__main__":
    unittest.main()
