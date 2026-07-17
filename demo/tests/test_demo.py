import unittest
import json

from demo.app import create_app


class DemoRoutesTest(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_main_routes_are_available(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 200)
        response = self.client.get("/api/demo-data")
        self.assertEqual(response.status_code, 200)
        payload = json.loads(response.data)
        self.assertIn("audit_context", payload)
        self.assertEqual(set(payload["audit_context"]), {"validation", "holdout"})
        self.assertEqual(len(payload["strategy_validation"]), 6)
        self.assertEqual(len(payload["umap"]["feature_sets"]), 3)
        self.assertEqual(payload["umap"]["sample_size"], 3600)
