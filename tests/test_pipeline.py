"""End-to-end tests for LeafCare AI image processing, ML pipeline, and REST API."""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leafcare.config import PipelineConfig
from leafcare.dataset import generate_synthetic_benchmark
from leafcare.features import extract_all_features, split_feature_groups
from leafcare.inference import LeafCarePredictor
from leafcare.models import train_and_evaluate
from leafcare.preprocessing import preprocess_image
from leafcare.segmentation import run_segmentation_pipeline


class TestLeafCarePipeline(unittest.TestCase):
    """Integration tests covering segmentation, features, training, inference, and API."""

    def test_segmentation_and_feature_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "mini_ds"
            generate_synthetic_benchmark(ds_dir, samples_per_class=3, seed=7)

            healthy_img = next((ds_dir / "Healthy_Leaf").glob("*.png"))
            blight_img = next((ds_dir / "Early_Blight").glob("*.png"))

            cfg = PipelineConfig()
            orig_h, norm_h = preprocess_image(healthy_img, config=cfg)
            seg_h = run_segmentation_pipeline(orig_h, norm_h, config=cfg)

            orig_b, norm_b = preprocess_image(blight_img, config=cfg)
            seg_b = run_segmentation_pipeline(orig_b, norm_b, config=cfg)

            self.assertGreater(seg_h.leaf_area_px, 2000)
            self.assertGreater(seg_b.leaf_area_px, 2000)
            self.assertGreater(seg_b.severity_pct, seg_h.severity_pct)

            feats = extract_all_features(norm_b, seg_b, config=cfg)
            self.assertGreaterEqual(len(feats), 60)
            self.assertTrue(all(np.isfinite(v) for v in feats.values()))

            groups = split_feature_groups(list(feats.keys()))
            self.assertGreater(len(groups["Color"]), 0)
            self.assertGreater(len(groups["Texture"]), 0)
            self.assertGreater(len(groups["Morphology"]), 0)

    def test_training_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "train_ds"
            generate_synthetic_benchmark(ds_dir, samples_per_class=12, seed=11)

            models_dir = tmp_path / "models"
            reports_dir = tmp_path / "reports"

            cfg = PipelineConfig(cv_folds=3)
            summary = train_and_evaluate(
                data_dir=ds_dir,
                config=cfg,
                models_dir=models_dir,
                reports_dir=reports_dir,
                include_ablation=True,
            )

            self.assertTrue(summary.model_path.exists())
            self.assertEqual(len(summary.classes), 6)
            self.assertFalse(summary.model_comparison.empty)
            self.assertFalse(summary.ablation_results.empty)
            self.assertGreaterEqual(float(summary.model_comparison.iloc[0]["Test_Accuracy"]), 70.0)

            predictor = LeafCarePredictor(summary.model_path)
            sample_img = next((ds_dir / "Leaf_Rust").glob("*.png"))
            res = predictor.predict(sample_img)
            self.assertTrue(res.is_valid_leaf)
            self.assertIn(res.predicted_class, summary.classes)
            self.assertGreaterEqual(res.confidence, 0.0)
            self.assertLessEqual(res.confidence, 1.0)
            self.assertIn("immediate_action", res.advisory)

            # Crop filter restricts predictions strictly to matching crop classes
            rice_filtered = predictor.predict(sample_img, crop_filter="Rice")
            self.assertTrue(rice_filtered.predicted_class.startswith("Rice"))

            # Non-leaf image (e.g., portrait/cowboy colors: sky, brown hat, skin, denim) must be rejected
            non_leaf = np.zeros((256, 256, 3), dtype=np.uint8)
            non_leaf[:, :] = (210, 175, 130)      # bright sky / background
            non_leaf[140:, :] = (120, 75, 45)     # denim blue clothing
            non_leaf[60:140, 80:176] = (115, 145, 195)  # skin tones
            non_leaf[30:70, 65:190] = (45, 70, 110)     # brown cowboy hat
            non_leaf_res = predictor.predict(non_leaf)
            self.assertFalse(non_leaf_res.is_valid_leaf)
            self.assertEqual(non_leaf_res.predicted_class, "Not_A_Plant_Leaf")

    def test_flask_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "api_ds"
            generate_synthetic_benchmark(ds_dir, samples_per_class=10, seed=99)
            models_dir = tmp_path / "models"
            reports_dir = tmp_path / "reports"
            cfg = PipelineConfig(cv_folds=2)
            summary = train_and_evaluate(
                data_dir=ds_dir,
                config=cfg,
                models_dir=models_dir,
                reports_dir=reports_dir,
                include_ablation=False,
            )

            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))
            from api import server as api_server

            orig_models_dir = api_server.MODELS_DIR
            orig_predictor = api_server._predictor
            try:
                api_server.MODELS_DIR = models_dir
                api_server._predictor = LeafCarePredictor(summary.model_path)

                client = api_server.app.test_client()
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertTrue(r_health.get_json()["model_loaded"])

                r_dis = client.get("/diseases")
                self.assertEqual(r_dis.status_code, 200)
                self.assertGreaterEqual(len(r_dis.get_json()["diseases"]), 6)

                sample_path = next((ds_dir / "Powdery_Mildew").glob("*.png"))
                with open(sample_path, "rb") as f:
                    r_pred = client.post(
                        "/predict?include_images=true",
                        data={"image": (io.BytesIO(f.read()), "leaf.png")},
                        content_type="multipart/form-data",
                    )
                self.assertEqual(r_pred.status_code, 200)
                payload = r_pred.get_json()
                self.assertIn("predicted_class", payload)
                self.assertIn("severity_pct", payload)
                self.assertIn("visuals_base64", payload)
            finally:
                api_server.MODELS_DIR = orig_models_dir
                api_server._predictor = orig_predictor


if __name__ == "__main__":
    unittest.main(verbosity=2)
