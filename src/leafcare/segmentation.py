"""Multi-stage color segmentation for Leaf ROI isolation and Lesion detection."""

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np

from .config import PipelineConfig


@dataclass
class SegmentationResult:
    """Outputs of the two-stage leaf and lesion segmentation pipeline."""

    leaf_mask: np.ndarray        # Binary uint8 (0 or 255) mask of isolated leaf lamina
    lesion_mask: np.ndarray      # Binary uint8 (0 or 255) mask of diseased tissue inside leaf
    healthy_mask: np.ndarray     # Binary uint8 (0 or 255) mask of healthy tissue inside leaf
    leaf_area_px: int
    lesion_area_px: int
    severity_pct: float
    used_fallback: bool
    leaf_area_ratio: float
    foliar_green_ratio: float
    overlay_bgr: np.ndarray      # Visual diagnostic image highlighting leaf contour & lesions
    lesion_heatmap_bgr: np.ndarray
    leaf_only_bgr: np.ndarray


def _fill_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill internal holes inside a binary mask using flood-fill from image borders."""
    h, w = binary_mask.shape
    flood = binary_mask.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary_mask, flood_inv)


def _keep_primary_components(binary_mask: np.ndarray, min_rel_area: float = 0.08) -> np.ndarray:
    """Retain the dominant leaf component(s) and suppress isolated background speckles."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(np.max(areas)) if len(areas) > 0 else 0
    if max_area == 0:
        return binary_mask

    out = np.zeros_like(binary_mask)
    for idx, area in enumerate(areas, start=1):
        if area >= max_area * min_rel_area:
            out[labels == idx] = 255
    return out


def segment_leaf_roi(
    img_bgr: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
) -> tuple[np.ndarray, bool]:
    """Stage 1: Isolate the plant leaf from background clutter (soil, sky, studio gray).

    Combines vegetation indices (ExG and ExG-ExR) with HSV foliar chromaticity
    (capturing green, chlorotic yellow, necrotic brown, and powdery white patches
    bounded within the leaf) followed by morphological refinement.

    Returns:
        (leaf_mask, used_fallback): Binary mask and whether no true foliar ROI was found.
    """
    b, g, r = cv2.split(img_bgr.astype(np.float32) / 255.0)
    total = r + g + b + 1e-6
    rn, gn, bn = r / total, g / total, b / total

    # Excess Green Index (Woebbecke et al.) & ExG - ExR index
    exg = 2.0 * gn - rn - bn
    exr = 1.4 * rn - gn
    exg_exr = exg - exr

    # Only positive vegetation values may trigger Otsu; prevents stretching non-plant images!
    ex_pos = np.clip(exg_exr, 0.0, 1.5)
    if float(np.max(ex_pos)) > 0.04:
        ex_norm = np.clip(ex_pos * 255.0, 0, 255).astype(np.uint8)
        _, otsu_mask = cv2.threshold(ex_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_mask[ex_pos <= 0.02] = 0
    else:
        otsu_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)

    # HSV foliar mask covering healthy green & chlorotic yellow foliage
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    green_yellow_mask = cv2.inRange(hsv, np.array([18, 25, 25]), np.array([95, 255, 255]))
    rust_brown_mask = cv2.inRange(hsv, np.array([5, 45, 25]), np.array([24, 255, 210]))

    # Check whether image border is bright studio paper/sky; only then suppress bright low-sat pixels
    border_pixels = np.concatenate([
        hsv[0, :, :], hsv[-1, :, :], hsv[:, 0, :], hsv[:, -1, :]
    ], axis=0)
    border_is_bright = float(np.median(border_pixels[:, 2])) > 165.0 and float(np.median(border_pixels[:, 1])) < 45.0

    combined = cv2.bitwise_or(otsu_mask, green_yellow_mask)
    # Include brown/rust/dark-edge lesions only if genuine green foliage exists nearby
    if np.count_nonzero(combined) > 50:
        dilated_green = cv2.dilate(
            combined,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
        )
        near_foliage_brown = cv2.bitwise_and(rust_brown_mask, dilated_green)
        combined = cv2.bitwise_or(combined, near_foliage_brown)

        if not border_is_bright:
            bright_mildew_candidate = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 115, 255]))
            combined = cv2.bitwise_or(combined, cv2.bitwise_and(bright_mildew_candidate, dilated_green))
        else:
            low_sat_bright = cv2.inRange(hsv, np.array([0, 0, 195]), np.array([180, 32, 255]))
            combined = cv2.bitwise_and(combined, cv2.bitwise_not(low_sat_bright))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)
    cleaned = _keep_primary_components(cleaned, min_rel_area=0.12)
    cleaned = _fill_holes(cleaned)

    leaf_ratio = float(np.count_nonzero(cleaned)) / cleaned.size
    if leaf_ratio < config.min_leaf_area_ratio:
        h, w = img_bgr.shape[:2]
        fallback = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(fallback, (w // 2, h // 2), (int(w * 0.42), int(h * 0.42)), 0, 0, 360, 255, -1)
        return fallback, True

    return cleaned, False


def segment_lesions(
    img_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
) -> np.ndarray:
    """Stage 2: Segment diseased lesions inside the leaf ROI using CIELAB + HSV scoring.

    Detects:
      1. Chlorosis / Necrosis / Blight / Spot: elevated LAB a* (shift away from green
         toward red/brown), elevated b* yellowing, or depressed luminance L*.
      2. Leaf Rust: high a* + high b* orange/rust chromaticity.
      3. Powdery Mildew: high L* + very low saturation (whitish mycelial coating inside leaf).
    """
    leaf_bool = leaf_mask > 0
    if np.count_nonzero(leaf_bool) < 25:
        return np.zeros_like(leaf_mask)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Run K-Means in (a*, b*) chromaticity space on leaf pixels to find dominant tissue clusters.
    leaf_ab = np.column_stack([a_ch[leaf_bool], b_ch[leaf_bool]]).astype(np.float32)
    k = min(config.kmeans_clusters, len(leaf_ab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(leaf_ab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Identify healthy green reference cluster (lowest a* = most green in CIELAB)
    green_cluster_idx = int(np.argmin(centers[:, 0]))
    healthy_a = float(centers[green_cluster_idx, 0])
    healthy_b = float(centers[green_cluster_idx, 1])

    # Compute per-pixel disease anomaly map relative to healthy leaf green
    # Healthy foliage in OpenCV LAB typically has a* in [95, 120] (since 128 is neutral).
    delta_a = np.maximum(0.0, a_ch - min(healthy_a, 118.0))
    # Dark necrotic spots (low luminance L* and low V)
    leaf_l_median = float(np.median(l_ch[leaf_bool]))
    dark_necrosis = (l_ch < max(45.0, leaf_l_median * 0.58)) & (a_ch > 116.0)
    # Brown / yellow / rust chromatic shift (hue < 24 in OpenCV [0..180] or high a*)
    chromatic_lesion = ((h_ch < 26.0) | (h_ch > 160.0)) & (s_ch > 45.0)
    lab_shift_lesion = delta_a > 12.0
    # Powdery mildew (bright + low-to-moderate saturation inside leaf interior)
    eroded_leaf = cv2.erode(leaf_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    powdery_lesion = eroded_leaf & (l_ch > 165.0) & (s_ch < 105.0) & (a_ch > 116.0)

    # Cluster-level verification: mark clusters significantly shifted from healthy green
    cluster_lesion = np.zeros_like(leaf_bool)
    full_labels = np.full(leaf_mask.shape, -1, dtype=np.int32)
    full_labels[leaf_bool] = labels.flatten()
    for cid in range(k):
        if cid == green_cluster_idx:
            continue
        ca, cb = centers[cid]
        dist_ab = np.hypot(ca - healthy_a, cb - healthy_b)
        if ca > 125.0 or dist_ab > 22.0:
            cluster_lesion |= (full_labels == cid) & ((a_ch > 122.0) | (l_ch < 75.0))

    raw_lesion = leaf_bool & (
        dark_necrosis | chromatic_lesion | lab_shift_lesion | powdery_lesion | cluster_lesion
    )

    lesion_mask = (raw_lesion.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel)
    lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)
    return lesion_mask


def run_segmentation_pipeline(
    original_bgr: np.ndarray,
    normalized_bgr: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
) -> SegmentationResult:
    """Execute full two-stage segmentation and generate diagnostic visualizations."""
    leaf_mask, used_fallback = segment_leaf_roi(normalized_bgr, config=config)
    lesion_mask = segment_lesions(normalized_bgr, leaf_mask, config=config)
    healthy_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(lesion_mask))

    leaf_area_px = int(np.count_nonzero(leaf_mask))
    lesion_area_px = int(np.count_nonzero(lesion_mask))
    leaf_area_ratio = float(leaf_area_px) / max(leaf_mask.size, 1)
    severity_pct = round((lesion_area_px / max(leaf_area_px, 1)) * 100.0, 2)

    # Measure genuine chlorophyll/foliar presence inside segmented leaf ROI
    hsv = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(normalized_bgr.astype(np.float32) / 255.0)
    total = r + g + b + 1e-6
    exg = (2.0 * g - r - b) / total
    green_hsv = cv2.inRange(hsv, np.array([18, 22, 22]), np.array([95, 255, 255])) > 0
    foliar_pixels = (leaf_mask > 0) & (green_hsv | (exg > 0.02))
    foliar_green_ratio = float(np.count_nonzero(foliar_pixels)) / max(leaf_area_px, 1)

    # Leaf-only cutout on dark slate background for clean visual inspection
    leaf_only_bgr = np.full_like(original_bgr, 24)
    leaf_only_bgr[leaf_mask > 0] = original_bgr[leaf_mask > 0]

    # Diagnostic overlay: green contour for leaf boundary, semi-transparent red for lesions
    overlay_bgr = original_bgr.copy()
    lesion_bool = lesion_mask > 0
    if np.any(lesion_bool):
        red_layer = np.zeros_like(original_bgr)
        red_layer[:, :] = (40, 40, 235)
        blended = cv2.addWeighted(original_bgr, 0.45, red_layer, 0.55, 0)
        overlay_bgr[lesion_bool] = blended[lesion_bool]
    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_bgr, leaf_contours, -1, (60, 220, 90), 2)
    lesion_contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_bgr, lesion_contours, -1, (0, 215, 255), 1)

    # Severity heatmap (continuous chromatic distance inside leaf)
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_score = np.clip((lab[:, :, 1] - 110.0) * 4.5, 0, 255).astype(np.uint8)
    a_score[leaf_mask == 0] = 0
    lesion_heatmap_bgr = cv2.applyColorMap(a_score, cv2.COLORMAP_JET)
    lesion_heatmap_bgr[leaf_mask == 0] = 20

    return SegmentationResult(
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
        healthy_mask=healthy_mask,
        leaf_area_px=leaf_area_px,
        lesion_area_px=lesion_area_px,
        severity_pct=severity_pct,
        used_fallback=used_fallback,
        leaf_area_ratio=leaf_area_ratio,
        foliar_green_ratio=foliar_green_ratio,
        overlay_bgr=overlay_bgr,
        lesion_heatmap_bgr=lesion_heatmap_bgr,
        leaf_only_bgr=leaf_only_bgr,
    )


def get_feature_group_masks(seg: SegmentationResult) -> Dict[str, np.ndarray]:
    """Return named masks for downstream feature extraction."""
    return {
        "leaf": seg.leaf_mask,
        "lesion": seg.lesion_mask,
        "healthy": seg.healthy_mask,
    }
