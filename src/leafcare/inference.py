"""Production inference engine for single-leaf and batch-field diagnosis."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np

from .advisory import build_farmer_report
from .config import MODELS_DIR, PipelineConfig
from .dataset import IMAGE_EXTENSIONS
from .features import extract_all_features
from .models import apply_temperature_scaling
from .preprocessing import preprocess_image
from .segmentation import SegmentationResult, run_segmentation_pipeline


@dataclass
class DiagnosisResult:
    """Complete diagnostic output for one leaf image."""

    predicted_class: str
    confidence: float
    top_predictions: List[Tuple[str, float]]
    severity_pct: float
    leaf_area_px: int
    lesion_area_px: int
    processing_ms: float
    is_valid_leaf: bool
    rejection_reason: str
    ood_rms_z: float
    advisory: Dict[str, str]
    original_bgr: np.ndarray
    normalized_bgr: np.ndarray
    segmentation: SegmentationResult
    features: Dict[str, float]

    def to_json_dict(self) -> Dict[str, Any]:
        """Serialize diagnostic metrics (without raw image arrays) for REST API / CSV."""
        return {
            "is_valid_leaf": self.is_valid_leaf,
            "rejection_reason": self.rejection_reason,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "top_predictions": [
                {"class": cls, "probability": round(prob, 4)}
                for cls, prob in self.top_predictions
            ],
            "severity_pct": self.severity_pct,
            "leaf_area_px": self.leaf_area_px,
            "lesion_area_px": self.lesion_area_px,
            "processing_ms": round(self.processing_ms, 2),
            "ood_rms_z": round(self.ood_rms_z, 3),
            "advisory": self.advisory,
        }


def extract_crop_name(class_name: str) -> str:
    """Extract clean human-readable crop name from a dataset class identifier."""
    if "___" in class_name:
        crop = class_name.split("___", 1)[0]
    else:
        crop = class_name.split("_", 1)[0]
    crop = crop.replace("_(including_sour)", "").replace("_(maize)", "").replace(",_bell", " Bell").replace("_bell", " Bell")
    return crop.replace("_", " ").replace(",", "").strip().title()


class LeafCarePredictor:
    """Loads a trained LeafCare bundle and runs real-time leaf disease inference."""

    def __init__(self, model_path: Path = MODELS_DIR / "leafcare_model.joblib") -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run training first."
            )
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.model_name: str = bundle["model_name"]
        self.temperature: float = float(bundle.get("temperature", 1.0))
        self.label_encoder = bundle["label_encoder"]
        self.feature_names: List[str] = bundle["feature_names"]
        self.config: PipelineConfig = bundle.get("config", PipelineConfig())
        self.classes: List[str] = list(bundle["classes"])
        self.ood_scaler = bundle.get("ood_scaler")
        self.ood_iso = bundle.get("ood_iso")
        self.ood_rms_threshold: float = float(bundle.get("ood_rms_threshold", 5.5))

    def _validate_leaf_image(
        self,
        seg: SegmentationResult,
        vec: np.ndarray,
    ) -> Tuple[bool, str, float]:
        """Verify that the input image contains a valid plant leaf without rejecting real field leaves."""
        rms_z = 0.0
        if self.ood_scaler is not None:
            vec_scaled = self.ood_scaler.transform(vec)
            rms_z = float(np.sqrt(np.mean(np.square(vec_scaled))))

        if seg.used_fallback or seg.leaf_area_ratio < self.config.min_leaf_area_ratio:
            return (
                False,
                "No plant leaf detected in the image. Please upload a clear photo of a plant leaf.",
                rms_z,
            )

        if seg.foliar_green_ratio < 0.08:
            return (
                False,
                "Insufficient foliar/chlorophyll plant tissue detected (image appears to be a non-leaf object or scene).",
                rms_z,
            )

        # Only reject extreme mathematical anomalies (>25 std RMS) so real-world leaves across cameras always pass
        if self.ood_scaler is not None and rms_z > 25.0:
            return (
                False,
                "Image features are severely out-of-range for plant leaf photography.",
                rms_z,
            )

        return True, "", rms_z

    def available_crops(self) -> List[str]:
        """Return sorted unique crop names supported by this model."""
        return sorted({extract_crop_name(c) for c in self.classes})

    def predict(
        self,
        source: Union[str, Path, np.ndarray],
        crop_filter: Optional[str] = None,
    ) -> DiagnosisResult:
        """Analyze one leaf image (path or BGR numpy array) end-to-end."""
        t0 = time.perf_counter()
        orig_bgr, norm_bgr = preprocess_image(source, config=self.config)
        seg = run_segmentation_pipeline(orig_bgr, norm_bgr, config=self.config)
        feats = extract_all_features(norm_bgr, seg, config=self.config)

        vec = np.array([[feats[k] for k in self.feature_names]], dtype=np.float64)
        is_valid, rejection_reason, rms_z = self._validate_leaf_image(seg, vec)

        if not is_valid:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            invalid_advisory = {
                "display_name": "Not a Plant Leaf",
                "crop": "N/A",
                "pathogen_type": "N/A",
                "severity_grade": "Invalid Input",
                "urgency": "Upload a Plant Leaf Photo",
                "confidence_label": "0.0%",
                "symptoms": rejection_reason,
                "immediate_action": "Please capture a close-up photo centered on a single crop leaf against a plain or soil background.",
                "treatment_organic": "N/A",
                "treatment_chemical": "N/A",
                "prevention": "N/A",
                "is_healthy": "No",
            }
            return DiagnosisResult(
                predicted_class="Not_A_Plant_Leaf",
                confidence=0.0,
                top_predictions=[],
                severity_pct=0.0,
                leaf_area_px=0 if seg.used_fallback else seg.leaf_area_px,
                lesion_area_px=0,
                processing_ms=elapsed_ms,
                is_valid_leaf=False,
                rejection_reason=rejection_reason,
                ood_rms_z=rms_z,
                advisory=invalid_advisory,
                original_bgr=orig_bgr,
                normalized_bgr=norm_bgr,
                segmentation=seg,
                features=feats,
            )

        raw_probs = self.pipeline.predict_proba(vec)
        probs = apply_temperature_scaling(raw_probs, self.temperature)[0].copy()

        # Optional farmer crop filter: restrict probabilities strictly to the selected crop
        if crop_filter and crop_filter.lower() not in {"all", "all crops", "auto-detect"}:
            mask = np.array([
                extract_crop_name(c).lower() == crop_filter.lower()
                for c in self.classes
            ], dtype=bool)
            if np.any(mask):
                filtered_probs = np.where(mask, probs, 0.0)
                total_mass = float(np.sum(filtered_probs))
                if total_mass > 1e-12:
                    probs = filtered_probs / total_mass
                else:
                    probs = np.where(mask, 1.0 / float(np.sum(mask)), 0.0)

        pred_idx = int(np.argmax(probs))
        pred_class = str(self.classes[pred_idx])
        confidence = float(probs[pred_idx])

        top_order = np.argsort(probs)[::-1]
        if crop_filter and crop_filter.lower() not in {"all", "all crops", "auto-detect"}:
            top_order = [i for i in top_order if extract_crop_name(self.classes[i]).lower() == crop_filter.lower()][:3]
        else:
            top_order = top_order[:3]
        top_preds = [(str(self.classes[i]), float(probs[i])) for i in top_order]

        advisory = build_farmer_report(
            predicted_class=pred_class,
            confidence=confidence,
            severity_pct=seg.severity_pct,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return DiagnosisResult(
            predicted_class=pred_class,
            confidence=confidence,
            top_predictions=top_preds,
            severity_pct=seg.severity_pct,
            leaf_area_px=seg.leaf_area_px,
            lesion_area_px=seg.lesion_area_px,
            processing_ms=elapsed_ms,
            is_valid_leaf=True,
            rejection_reason="",
            ood_rms_z=rms_z,
            advisory=advisory,
            original_bgr=orig_bgr,
            normalized_bgr=norm_bgr,
            segmentation=seg,
            features=feats,
        )

    def predict_folder(self, folder_path: Union[str, Path]) -> List[Tuple[Path, DiagnosisResult]]:
        """Run batch diagnosis over every image in a folder."""
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")
        img_files = [
            p for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        return [(p, self.predict(p)) for p in img_files]
