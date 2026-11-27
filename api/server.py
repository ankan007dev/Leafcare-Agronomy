"""Production Flask REST API for LeafCare AI Plant Disease Detection.

Author: Ankan Basu
"""

import base64
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leafcare.config import DISEASE_KNOWLEDGE_BASE, MODELS_DIR
from leafcare.inference import LeafCarePredictor


app = Flask(__name__)
_predictor: Optional[LeafCarePredictor] = None


def get_predictor() -> LeafCarePredictor:
    global _predictor
    if _predictor is None:
        _predictor = LeafCarePredictor(MODELS_DIR / "leafcare_model.joblib")
    return _predictor


def _encode_bgr_to_base64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_request_image() -> np.ndarray:
    if "image" in request.files:
        raw_bytes = request.files["image"].read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return img

    payload = request.get_json(silent=True) or {}
    if "image_base64" in payload:
        b64_str = payload["image_base64"].split(",")[-1]
        raw_bytes = base64.b64decode(b64_str)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return img

    raise ValueError("Provide an image via multipart form field 'image' or JSON 'image_base64'.")


@app.route("/health", methods=["GET"])
def health() -> tuple:
    model_exists = (MODELS_DIR / "leafcare_model.joblib").exists()
    return jsonify({
        "status": "ok" if model_exists else "model_missing",
        "service": "LeafCare AI Plant Disease API",
        "model_loaded": model_exists,
    }), 200


@app.route("/diseases", methods=["GET"])
def list_diseases() -> tuple:
    items = [
        {
            "key": k,
            "display_name": v.display_name,
            "crop": v.crop,
            "pathogen_type": v.pathogen_type,
            "immediate_action": v.immediate_action,
        }
        for k, v in DISEASE_KNOWLEDGE_BASE.items()
    ]
    return jsonify({"diseases": items}), 200


@app.route("/predict", methods=["POST"])
def predict() -> tuple:
    try:
        img_bgr = _decode_request_image()
        predictor = get_predictor()
        res = predictor.predict(img_bgr)
        response = res.to_json_dict()
        if request.args.get("include_images", "false").lower() == "true":
            response["visuals_base64"] = {
                "leaf_only_png": _encode_bgr_to_base64(res.segmentation.leaf_only_bgr),
                "lesion_heatmap_png": _encode_bgr_to_base64(res.segmentation.lesion_heatmap_bgr),
                "overlay_png": _encode_bgr_to_base64(res.segmentation.overlay_bgr),
            }
        return jsonify(response), 200
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
