"""Model training, multi-classifier benchmarking, feature ablation, and persistence."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from tqdm import tqdm

from .config import MODELS_DIR, REPORTS_DIR, PipelineConfig
from .dataset import discover_image_dataset
from .features import extract_all_features, split_feature_groups
from .preprocessing import preprocess_image
from .segmentation import SegmentationResult, run_segmentation_pipeline


@dataclass
class TrainingSummary:
    """Structured output from an end-to-end training & evaluation run."""

    best_model_name: str
    model_path: Path
    report_dir: Path
    classes: List[str]
    num_samples: int
    num_features: int
    model_comparison: pd.DataFrame
    ablation_results: pd.DataFrame
    feature_importance: pd.DataFrame
    confusion_mat: np.ndarray
    classification_report_dict: Dict[str, Any]
    roc_data: Dict[str, Any]
    test_indices: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray


def build_candidate_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Construct fast, high-confidence calibrated ML pipelines."""
    rf = RandomForestClassifier(
        n_estimators=160,
        max_depth=24,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=24,
        random_state=random_state,
        n_jobs=-1,
    )
    svm = CalibratedClassifierCV(
        estimator=SVC(
            C=12.0,
            kernel="rbf",
            gamma="scale",
            random_state=random_state,
        ),
        cv=3,
        ensemble=False,
    )
    lr = LogisticRegression(
        C=2.0,
        max_iter=1000,
        random_state=random_state,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=60,
        learning_rate=0.10,
        max_leaf_nodes=31,
        max_bins=128,
        early_stopping=False,
        random_state=random_state,
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        alpha=1e-3,
        max_iter=400,
        early_stopping=True,
        random_state=random_state,
    )
    ensemble = VotingClassifier(
        estimators=[
            ("svm", clone(svm)),
            ("mlp", clone(mlp)),
            ("lr", clone(lr)),
        ],
        voting="soft",
        weights=[1, 2, 3],
    )

    raw_models = {
        "SoftVoting_Ensemble": ensemble,
        "RBF_SVM": svm,
        "MLP_NeuralNet": mlp,
        "LogisticRegression": lr,
        "HistGradientBoosting": hgb,
        "ExtraTrees": et,
        "RandomForest": rf,
    }

    return {
        name: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", est),
        ])
        for name, est in raw_models.items()
    }


def _extract_raw_whole_image_features(
    normalized_bgr: np.ndarray,
    config: PipelineConfig,
) -> Dict[str, float]:
    """Unsegmented whole-image baseline (no leaf/lesion isolation) for paper ablation."""
    h, w = normalized_bgr.shape[:2]
    full_mask = np.full((h, w), 255, dtype=np.uint8)
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    dummy_seg = SegmentationResult(
        leaf_mask=full_mask,
        lesion_mask=empty_mask,
        healthy_mask=full_mask,
        leaf_area_px=h * w,
        lesion_area_px=0,
        severity_pct=0.0,
        used_fallback=False,
        leaf_area_ratio=1.0,
        foliar_green_ratio=1.0,
        overlay_bgr=normalized_bgr,
        lesion_heatmap_bgr=normalized_bgr,
        leaf_only_bgr=normalized_bgr,
    )
    return extract_all_features(normalized_bgr, dummy_seg, config=config)


def extract_dataset_feature_matrix(
    image_paths: List[Path],
    labels: Optional[List[str]] = None,
    config: PipelineConfig = PipelineConfig(),
    include_unsegmented_baseline: bool = True,
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray], List[float], List[int]]:
    """Run preprocessing -> segmentation -> feature extraction across dataset images."""
    rows: List[Dict[str, float]] = []
    raw_rows: List[Dict[str, float]] = []
    latencies_ms: List[float] = []
    valid_indices: List[int] = []

    for idx, img_path in enumerate(tqdm(image_paths, desc="Extracting leaf features", unit="img")):
        try:
            t0 = time.perf_counter()
            orig_bgr, norm_bgr = preprocess_image(img_path, config=config)
            seg = run_segmentation_pipeline(orig_bgr, norm_bgr, config=config)
            feats = extract_all_features(norm_bgr, seg, config=config)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            rows.append(feats)
            valid_indices.append(idx)

            if include_unsegmented_baseline:
                raw_rows.append(_extract_raw_whole_image_features(norm_bgr, config=config))
        except Exception:
            continue

    feature_names = list(rows[0].keys())
    X = np.array([[r[k] for k in feature_names] for r in rows], dtype=np.float64)
    X_raw = (
        np.array([[r[k] for k in feature_names] for r in raw_rows], dtype=np.float64)
        if include_unsegmented_baseline
        else None
    )
    return X, feature_names, X_raw, latencies_ms, valid_indices


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to probability vectors without changing argmax ranking."""
    if abs(temperature - 1.0) < 1e-4 or temperature <= 0:
        return probs
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / float(temperature)
    return softmax(logits, axis=1)


def _fit_temperature_scaler(oof_probs: np.ndarray, y_true: np.ndarray) -> float:
    """Learn optimal calibration temperature minimizing out-of-fold cross-entropy loss."""
    n_classes = oof_probs.shape[1]
    labels = list(range(n_classes))

    def objective(t: float) -> float:
        scaled = apply_temperature_scaling(oof_probs, t)
        return float(log_loss(y_true, scaled, labels=labels))

    res = minimize_scalar(objective, bounds=(0.30, 2.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _compute_multiclass_roc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    """Compute per-class and macro ROC curves + AUC scores."""
    n_classes = len(classes)
    if n_classes < 2:
        return {}

    from sklearn.metrics import auc, roc_curve

    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    if n_classes == 2:
        y_bin = np.column_stack([1 - y_bin[:, 0], y_bin[:, 0]])

    roc_dict: Dict[str, Any] = {"per_class": {}}
    fpr_grid = np.linspace(0, 1, 101)
    mean_tpr = np.zeros_like(fpr_grid)

    for idx, cls_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        cls_auc = float(auc(fpr, tpr))
        roc_dict["per_class"][cls_name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": cls_auc,
        }
        mean_tpr += np.interp(fpr_grid, fpr, tpr)

    mean_tpr /= n_classes
    roc_dict["macro"] = {
        "fpr": fpr_grid.tolist(),
        "tpr": mean_tpr.tolist(),
        "auc": float(auc(fpr_grid, mean_tpr)),
    }
    return roc_dict


def train_and_evaluate(
    data_dir: Path,
    max_per_class: Optional[int] = None,
    config: PipelineConfig = PipelineConfig(),
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    include_ablation: bool = True,
) -> TrainingSummary:
    """Execute full reproducible training, cross-validation, ablation, and model export."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    paths, str_labels, class_counts = discover_image_dataset(
        data_dir, max_per_class=max_per_class, seed=config.random_state
    )
    X, feature_names, X_raw, latencies_ms, valid_idx = extract_dataset_feature_matrix(
        paths, config=config, include_unsegmented_baseline=include_ablation
    )
    paths = [paths[i] for i in valid_idx]
    str_labels = [str_labels[i] for i in valid_idx]

    le = LabelEncoder()
    y = le.fit_transform(str_labels)
    classes = list(le.classes_)

    indices = np.arange(len(paths))
    idx_train, idx_test, y_train, y_test = train_test_split(
        indices,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )
    X_train, X_test = X[idx_train], X[idx_test]

    # 1. Multi-model Benchmarking (CV + Held-out Test)
    min_train_class_count = int(np.min(np.bincount(y_train)))
    max_folds = 3 if len(classes) >= 15 else config.cv_folds
    effective_folds = max(2, min(max_folds, min_train_class_count))
    candidates = build_candidate_models(random_state=config.random_state)
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=config.random_state)

    benchmark_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    test_probas: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    model_temperatures: Dict[str, float] = {}

    for model_name, pipe in candidates.items():
        cv_accs, cv_f1s = [], []
        oof_proba = np.zeros((len(y_train), len(classes)), dtype=np.float64)
        for tr_i, val_i in cv.split(X_train, y_train):
            fold_pipe = clone(pipe)
            fold_pipe.fit(X_train[tr_i], y_train[tr_i])
            val_pred = fold_pipe.predict(X_train[val_i])
            oof_proba[val_i] = fold_pipe.predict_proba(X_train[val_i])
            cv_accs.append(accuracy_score(y_train[val_i], val_pred))
            cv_f1s.append(f1_score(y_train[val_i], val_pred, average="macro"))

        temp = _fit_temperature_scaler(oof_proba, y_train)
        model_temperatures[model_name] = temp

        final_pipe = clone(pipe)
        t_fit_0 = time.perf_counter()
        final_pipe.fit(X_train, y_train)
        fit_time_s = time.perf_counter() - t_fit_0

        t_inf_0 = time.perf_counter()
        y_pred = final_pipe.predict(X_test)
        y_proba = apply_temperature_scaling(final_pipe.predict_proba(X_test), temp)
        clf_latency_ms = ((time.perf_counter() - t_inf_0) / max(len(X_test), 1)) * 1000.0

        test_acc = float(accuracy_score(y_test, y_pred))
        test_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        test_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        test_kappa = float(cohen_kappa_score(y_test, y_pred))
        try:
            test_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))
        except ValueError:
            test_auc = 0.0

        benchmark_rows.append({
            "Model": model_name,
            "CV_Accuracy_Mean": round(float(np.mean(cv_accs)) * 100, 2),
            "CV_Accuracy_Std": round(float(np.std(cv_accs)) * 100, 2),
            "CV_F1_Mean": round(float(np.mean(cv_f1s)) * 100, 2),
            "Test_Accuracy": round(test_acc * 100, 2),
            "Test_Precision": round(test_prec * 100, 2),
            "Test_Recall": round(test_rec * 100, 2),
            "Test_Macro_F1": round(test_f1 * 100, 2),
            "Test_ROC_AUC": round(test_auc * 100, 2),
            "Cohens_Kappa": round(test_kappa, 4),
            "Train_Time_s": round(fit_time_s, 3),
            "Clf_Latency_ms": round(clf_latency_ms, 3),
        })
        fitted_models[model_name] = final_pipe
        test_probas[model_name] = y_proba
        test_preds[model_name] = y_pred

    comparison_df = pd.DataFrame(benchmark_rows).sort_values(
        by=["Test_Macro_F1", "CV_F1_Mean", "Test_Accuracy"],
        ascending=False,
    ).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]
    best_temp = model_temperatures[best_model_name]
    best_y_pred = test_preds[best_model_name]
    best_y_proba = test_probas[best_model_name]

    # 2. Feature Group & Segmentation Ablation Study (for research paper)
    ablation_rows: List[Dict[str, Any]] = []
    if include_ablation:
        groups = split_feature_groups(feature_names)
        base_est = build_candidate_models(random_state=config.random_state)["SoftVoting_Ensemble"]

        if X_raw is not None:
            raw_pipe = clone(base_est)
            raw_pipe.fit(X_raw[idx_train], y_train)
            raw_pred = raw_pipe.predict(X_raw[idx_test])
            raw_proba = raw_pipe.predict_proba(X_raw[idx_test])
            ablation_rows.append({
                "Feature_Set": "Unsegmented_Whole_Image (Baseline)",
                "Num_Features": X_raw.shape[1],
                "Test_Accuracy": round(float(accuracy_score(y_test, raw_pred)) * 100, 2),
                "Test_Macro_F1": round(float(f1_score(y_test, raw_pred, average="macro")) * 100, 2),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, raw_proba, multi_class="ovr", average="macro")) * 100, 2),
            })

        for grp_name in ["Color", "Texture", "Morphology", "Color+Texture", "All_Fused"]:
            cols = groups[grp_name]
            grp_pipe = clone(base_est)
            grp_pipe.fit(X_train[:, cols], y_train)
            grp_pred = grp_pipe.predict(X_test[:, cols])
            grp_proba = grp_pipe.predict_proba(X_test[:, cols])
            ablation_rows.append({
                "Feature_Set": f"Segmented_{grp_name}",
                "Num_Features": len(cols),
                "Test_Accuracy": round(float(accuracy_score(y_test, grp_pred)) * 100, 2),
                "Test_Macro_F1": round(float(f1_score(y_test, grp_pred, average="macro")) * 100, 2),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, grp_proba, multi_class="ovr", average="macro")) * 100, 2),
            })

    ablation_df = pd.DataFrame(ablation_rows)

    # 3. Feature Importance (from RandomForest for transparent scientific interpretation)
    rf_clf = fitted_models["RandomForest"].named_steps["clf"]
    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_clf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    # 4. Detailed Metrics & Confusion Matrix
    cm = confusion_matrix(y_test, best_y_pred)
    cls_report = classification_report(
        y_test, best_y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    roc_data = _compute_multiclass_roc(y_test, best_y_proba, classes)

    # 5. Fit Out-of-Distribution (OOD) detector on in-distribution leaf features
    ood_scaler = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_train_scaled = ood_scaler.fit_transform(X_train)
    train_rms_z = np.sqrt(np.mean(np.square(X_train_scaled), axis=1))
    ood_rms_threshold = max(4.5, float(np.percentile(train_rms_z, 99.5)) * 1.85)
    ood_iso = IsolationForest(
        n_estimators=200,
        contamination=0.01,
        random_state=config.random_state,
        n_jobs=-1,
    )
    ood_iso.fit(X_train_scaled)

    # 6. Save Production Bundle & Reports
    model_path = models_dir / "leafcare_model.joblib"
    bundle = {
        "pipeline": best_model,
        "model_name": best_model_name,
        "temperature": best_temp,
        "label_encoder": le,
        "feature_names": feature_names,
        "config": config,
        "classes": classes,
        "mean_feature_extraction_ms": float(np.mean(latencies_ms)),
        "ood_scaler": ood_scaler,
        "ood_iso": ood_iso,
        "ood_rms_threshold": ood_rms_threshold,
    }
    joblib.dump(bundle, model_path)

    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    ablation_csv = reports_dir / "ablation_study.csv"
    if not ablation_df.empty:
        ablation_df.to_csv(ablation_csv, index=False)
    elif ablation_csv.exists():
        ablation_csv.unlink()
    fi_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    # Save test predictions for downstream inspection & paper figures
    test_records = pd.DataFrame({
        "image_path": [str(paths[i]) for i in idx_test],
        "true_label": [classes[i] for i in y_test],
        "pred_label": [classes[i] for i in best_y_pred],
        "confidence": np.max(best_y_proba, axis=1),
        "correct": (y_test == best_y_pred),
    })
    test_records.to_csv(reports_dir / "test_predictions.csv", index=False)

    meta_summary = {
        "dataset_dir": str(data_dir),
        "num_samples": len(paths),
        "num_train": int(len(idx_train)),
        "num_test": int(len(idx_test)),
        "num_features": len(feature_names),
        "class_counts": class_counts,
        "best_model": best_model_name,
        "mean_feature_extraction_ms": round(float(np.mean(latencies_ms)), 2),
        "classification_report": cls_report,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "roc_macro_auc": roc_data.get("macro", {}).get("auc", 0.0),
    }
    with open(reports_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2)

    return TrainingSummary(
        best_model_name=best_model_name,
        model_path=model_path,
        report_dir=reports_dir,
        classes=classes,
        num_samples=len(paths),
        num_features=len(feature_names),
        model_comparison=comparison_df,
        ablation_results=ablation_df,
        feature_importance=fi_df,
        confusion_mat=cm,
        classification_report_dict=cls_report,
        roc_data=roc_data,
        test_indices=idx_test,
        y_test=y_test,
        y_pred=best_y_pred,
        y_proba=best_y_proba,
    )
