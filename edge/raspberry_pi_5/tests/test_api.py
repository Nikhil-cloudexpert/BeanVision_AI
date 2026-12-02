import unittest
from pathlib import Path
import yaml
from backend.app import create_app

class ApiTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        self.app = create_app(cfg)
        self.client = self.app.test_client()

    def test_home_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"BeanVision", response.data)

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn("models", response.get_json())

    def test_missing_upload_is_rejected_when_models_ready_or_loading(self):
        response = self.client.post("/api/predict", data={})
        self.assertIn(response.status_code, (400, 503))

if __name__ == "__main__":
    unittest.main()
