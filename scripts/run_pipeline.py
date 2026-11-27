"""Command-line interface for LeafCare AI training, evaluation, and prediction.

Author: Ankan Basu
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leafcare.config import DATA_DIR, MODELS_DIR, PipelineConfig
from leafcare.dataset import generate_synthetic_benchmark
from leafcare.inference import LeafCarePredictor
from leafcare.models import train_and_evaluate


def cmd_generate_demo(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    counts = generate_synthetic_benchmark(
        output_dir=out_dir,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    print(f"Generated benchmark dataset at: {out_dir}")
    for cls_name, n in counts.items():
        print(f"  - {cls_name}: {n} images")


def cmd_train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    config = PipelineConfig(cv_folds=args.cv_folds)
    summary = train_and_evaluate(
        data_dir=data_dir,
        max_per_class=args.max_per_class,
        config=config,
        include_ablation=not args.skip_ablation,
    )
    print("\n=== Training Complete ===")
    print(f"Best Model       : {summary.best_model_name}")
    print(f"Model Saved To   : {summary.model_path}")
    print(f"Total Samples    : {summary.num_samples} ({len(summary.classes)} classes)")
    print(f"Extracted Feats  : {summary.num_features}")
    print("\n--- Model Benchmark ---")
    print(summary.model_comparison.to_string(index=False))

    if not summary.ablation_results.empty:
        print("\n--- Feature & Segmentation Ablation ---")
        print(summary.ablation_results.to_string(index=False))


def cmd_predict(args: argparse.Namespace) -> None:
    predictor = LeafCarePredictor(model_path=Path(args.model_path))
    target = Path(args.input)

    if target.is_dir():
        results = predictor.predict_folder(target)
        payload = [{"file": str(p), **res.to_json_dict()} for p, res in results]
        print(json.dumps(payload, indent=2))
    else:
        res = predictor.predict(target)
        print(json.dumps(res.to_json_dict(), indent=2))
        if args.save_overlay:
            out_path = Path(args.save_overlay)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            panel = cv2.hconcat([
                res.original_bgr,
                res.segmentation.leaf_only_bgr,
                res.segmentation.lesion_heatmap_bgr,
                res.segmentation.overlay_bgr,
            ])
            cv2.imwrite(str(out_path), panel)
            print(f"\nSaved visual diagnostic panel to: {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LeafCare AI: Plant Disease Detection Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("generate-demo", help="Generate realistic 6-class benchmark leaf dataset")
    p_demo.add_argument("--output-dir", default=str(DATA_DIR / "demo_leaves"))
    p_demo.add_argument("--samples-per-class", type=int, default=80)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=cmd_generate_demo)

    p_train = sub.add_parser("train", help="Train models and evaluate benchmark metrics")
    p_train.add_argument("--data-dir", default=str(DATA_DIR / "demo_leaves"))
    p_train.add_argument("--max-per-class", type=int, default=None, help="Cap images per class (useful for huge PlantVillage runs)")
    p_train.add_argument("--cv-folds", type=int, default=5)
    p_train.add_argument("--skip-ablation", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Predict disease & farmer advisory on an image or folder")
    p_pred.add_argument("--input", required=True, help="Path to leaf image or folder of images")
    p_pred.add_argument("--model-path", default=str(MODELS_DIR / "leafcare_model.joblib"))
    p_pred.add_argument("--save-overlay", default="", help="Optional output PNG for 4-panel visual diagnosis")
    p_pred.set_defaults(func=cmd_predict)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
