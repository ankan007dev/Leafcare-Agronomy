"""Interpretable color, texture (GLCM + Uniform LBP), and morphological feature extraction."""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.stats import skew

from .config import PipelineConfig
from .segmentation import SegmentationResult


# Precomputed Gabor filter bank (4 orientations x 2 wavelengths) for foliar texture
def _build_gabor_kernels() -> List[np.ndarray]:
    kernels = []
    for lambd in (4.0, 8.0):
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
            k = cv2.getGaborKernel((11, 11), sigma=2.5, theta=theta, lambd=lambd, gamma=0.5, psi=0)
            k = k / (np.sum(np.abs(k)) + 1e-8)
            kernels.append(k)
    return kernels


_GABOR_KERNELS = _build_gabor_kernels()
_LEAF_HOG = cv2.HOGDescriptor(
    _winSize=(64, 64),
    _blockSize=(32, 32),
    _blockStride=(32, 32),
    _cellSize=(16, 16),
    _nbins=6,
)


# Precomputed lookup table mapping 8-bit LBP codes (0..255) to 10 rotation-invariant uniform bins.
def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = sum(bits)  # 0..8
        else:
            lut[code] = 9          # non-uniform bin
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def _masked_channel_stats(values: np.ndarray, prefix: str) -> Dict[str, float]:
    """Compute mean, std, skewness, and 25th/75th percentiles on masked pixels."""
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_skew": 0.0,
            f"{prefix}_q25": 0.0,
            f"{prefix}_q75": 0.0,
        }
    v = values.astype(np.float64)
    std_val = float(np.std(v))
    skew_val = float(skew(v)) if std_val > 1e-6 and v.size > 3 else 0.0
    return {
        f"{prefix}_mean": float(np.mean(v)),
        f"{prefix}_std": std_val,
        f"{prefix}_skew": skew_val,
        f"{prefix}_q25": float(np.percentile(v, 25)),
        f"{prefix}_q75": float(np.percentile(v, 75)),
    }


def extract_color_features(
    img_bgr: np.ndarray,
    seg: SegmentationResult,
) -> Dict[str, float]:
    """Extract color statistics and histograms across RGB, HSV, and CIELAB spaces."""
    feats: Dict[str, float] = {}
    leaf_bool = seg.leaf_mask > 0
    lesion_bool = seg.lesion_mask > 0
    healthy_bool = seg.healthy_mask > 0

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    spaces = {
        "rgb": (img_rgb, ("R", "G", "B")),
        "hsv": (img_hsv, ("H", "S", "V")),
        "lab": (img_lab, ("L", "a", "b")),
    }

    for space_name, (arr, ch_names) in spaces.items():
        for c_idx, ch in enumerate(ch_names):
            channel = arr[:, :, c_idx]
            feats.update(_masked_channel_stats(channel[leaf_bool], f"color_leaf_{space_name}_{ch}"))
            # Lesion-specific color moments capture pathogen pigmentation directly
            lesion_vals = channel[lesion_bool] if np.any(lesion_bool) else np.array([], dtype=np.float32)
            feats.update(_masked_channel_stats(lesion_vals, f"color_lesion_{space_name}_{ch}"))

    # Healthy vs whole-leaf greenness contrast
    if np.any(healthy_bool) and np.any(lesion_bool):
        feats["color_delta_a_lesion_vs_healthy"] = float(
            np.mean(img_lab[:, :, 1][lesion_bool]) - np.mean(img_lab[:, :, 1][healthy_bool])
        )
        feats["color_delta_b_lesion_vs_healthy"] = float(
            np.mean(img_lab[:, :, 2][lesion_bool]) - np.mean(img_lab[:, :, 2][healthy_bool])
        )
        feats["color_delta_L_lesion_vs_healthy"] = float(
            np.mean(img_lab[:, :, 0][lesion_bool]) - np.mean(img_lab[:, :, 0][healthy_bool])
        )
    else:
        feats["color_delta_a_lesion_vs_healthy"] = 0.0
        feats["color_delta_b_lesion_vs_healthy"] = 0.0
        feats["color_delta_L_lesion_vs_healthy"] = 0.0

    # Vegetation index summaries on leaf ROI
    rgb_f = img_rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    exg = 2.0 * g - r - b
    ndi = (g - r) / (g + r + 1e-6)
    feats["color_leaf_exg_mean"] = float(np.mean(exg[leaf_bool])) if np.any(leaf_bool) else 0.0
    feats["color_leaf_ndi_mean"] = float(np.mean(ndi[leaf_bool])) if np.any(leaf_bool) else 0.0

    # Compact Hue (12 bins) & a* (8 bins) normalized histograms inside leaf ROI
    if np.any(leaf_bool):
        h_hist = cv2.calcHist([img_hsv], [0], seg.leaf_mask, [12], [0, 180]).flatten()
        h_hist = h_hist / (np.sum(h_hist) + 1e-8)
        a_hist = cv2.calcHist([img_lab], [1], seg.leaf_mask, [8], [0, 256]).flatten()
        a_hist = a_hist / (np.sum(a_hist) + 1e-8)
    else:
        h_hist = np.zeros(12, dtype=np.float32)
        a_hist = np.zeros(8, dtype=np.float32)

    for idx, val in enumerate(h_hist):
        feats[f"color_hue_bin_{idx}"] = float(val)
    for idx, val in enumerate(a_hist):
        feats[f"color_lab_a_bin_{idx}"] = float(val)

    return feats


def _compute_glcm_metrics(
    gray: np.ndarray,
    mask: np.ndarray,
    levels: int = 16,
    distances: Tuple[int, ...] = (1, 2),
) -> Dict[str, float]:
    """Compute rotation-averaged GLCM texture properties strictly within the leaf mask."""
    quantized = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1)
    valid = mask > 0

    directions = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff_abs = np.abs(i_idx - j_idx)
    diff_sq = (i_idx - j_idx) ** 2
    hom_weight = 1.0 / (1.0 + diff_sq)

    feats: Dict[str, float] = {}
    for d in distances:
        contrasts, dissims, homs, energies, asms, corrs = [], [], [], [], [], []
        for dy, dx in directions:
            h, w = quantized.shape
            y_src = slice(max(0, -dy * d), min(h, h - dy * d))
            x_src = slice(max(0, -dx * d), min(w, w - dx * d))
            y_dst = slice(max(0, dy * d), min(h, h + dy * d))
            x_dst = slice(max(0, dx * d), min(w, w + dx * d))

            pair_mask = valid[y_src, x_src] & valid[y_dst, x_dst]
            if not np.any(pair_mask):
                continue

            src_vals = quantized[y_src, x_src][pair_mask]
            dst_vals = quantized[y_dst, x_dst][pair_mask]

            glcm = np.zeros((levels, levels), dtype=np.float64)
            np.add.at(glcm, (src_vals, dst_vals), 1.0)
            glcm = glcm + glcm.T  # Symmetric GLCM
            total = np.sum(glcm)
            if total <= 0:
                continue
            p = glcm / total

            contrasts.append(float(np.sum(p * diff_sq)))
            dissims.append(float(np.sum(p * diff_abs)))
            homs.append(float(np.sum(p * hom_weight)))
            asm = float(np.sum(p * p))
            asms.append(asm)
            energies.append(float(np.sqrt(asm)))

            mu_i = float(np.sum(i_idx * p))
            mu_j = float(np.sum(j_idx * p))
            sig_i = float(np.sqrt(np.sum(((i_idx - mu_i) ** 2) * p)))
            sig_j = float(np.sqrt(np.sum(((j_idx - mu_j) ** 2) * p)))
            if sig_i > 1e-8 and sig_j > 1e-8:
                corr = float(np.sum(((i_idx - mu_i) * (j_idx - mu_j)) * p) / (sig_i * sig_j))
            else:
                corr = 1.0
            corrs.append(corr)

        prefix = f"glcm_d{d}"
        feats[f"{prefix}_contrast"] = float(np.mean(contrasts)) if contrasts else 0.0
        feats[f"{prefix}_dissimilarity"] = float(np.mean(dissims)) if dissims else 0.0
        feats[f"{prefix}_homogeneity"] = float(np.mean(homs)) if homs else 0.0
        feats[f"{prefix}_energy"] = float(np.mean(energies)) if energies else 0.0
        feats[f"{prefix}_asm"] = float(np.mean(asms)) if asms else 0.0
        feats[f"{prefix}_correlation"] = float(np.mean(corrs)) if corrs else 0.0

    return feats


def _compute_uniform_lbp(gray: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Compute 10-bin rotation-invariant Uniform LBP histogram (P=8, R=1) on leaf ROI."""
    padded = np.pad(gray, pad_width=1, mode="edge")
    center = padded[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    h, w = gray.shape
    lbp_code = np.zeros((h, w), dtype=np.uint8)
    for bit_idx, (dy, dx) in enumerate(offsets):
        neighbor = padded[1 + dy: 1 + dy + h, 1 + dx: 1 + dx + w]
        lbp_code |= ((neighbor >= center).astype(np.uint8) << bit_idx)

    uniform_map = _UNIFORM_LBP_LUT[lbp_code]
    valid_codes = uniform_map[mask > 0]
    if valid_codes.size == 0:
        hist = np.zeros(10, dtype=np.float64)
    else:
        hist = np.bincount(valid_codes, minlength=10).astype(np.float64)
        hist /= np.sum(hist) + 1e-8

    return {f"lbp_u_bin_{idx}": float(val) for idx, val in enumerate(hist)}


def extract_texture_features(
    img_bgr: np.ndarray,
    seg: SegmentationResult,
    config: PipelineConfig = PipelineConfig(),
) -> Dict[str, float]:
    """Extract GLCM + Uniform LBP + Laplacian edge sharpness texture features."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    feats = _compute_glcm_metrics(
        gray,
        seg.leaf_mask,
        levels=config.glcm_levels,
        distances=config.glcm_distances,
    )
    feats.update(_compute_uniform_lbp(gray, seg.leaf_mask))

    # Gradient / high-frequency roughness inside leaf and inside lesion
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    leaf_bool = seg.leaf_mask > 0
    lesion_bool = seg.lesion_mask > 0
    feats["texture_leaf_laplacian_mean"] = float(np.mean(lap[leaf_bool])) if np.any(leaf_bool) else 0.0
    feats["texture_lesion_laplacian_mean"] = float(np.mean(lap[lesion_bool])) if np.any(lesion_bool) else 0.0

    # Multi-scale Gabor texture responses inside leaf ROI
    gray_f = gray.astype(np.float32)
    for g_idx, kernel in enumerate(_GABOR_KERNELS):
        resp = np.abs(cv2.filter2D(gray_f, cv2.CV_32F, kernel))
        vals = resp[leaf_bool]
        feats[f"texture_gabor_{g_idx}_mean"] = float(np.mean(vals)) if vals.size > 0 else 0.0
        feats[f"texture_gabor_{g_idx}_std"] = float(np.std(vals)) if vals.size > 0 else 0.0

    # Compact Leaf-ROI HOG (96 dims) capturing leaf venation, margins, and lesion structure
    ys, xs = np.where(leaf_bool)
    if ys.size > 16 and xs.size > 16:
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        crop = cv2.cvtColor(seg.leaf_only_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        crop_64 = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        hog_vec = _LEAF_HOG.compute(crop_64).flatten()
    else:
        hog_vec = np.zeros(96, dtype=np.float32)
    for h_idx, val in enumerate(hog_vec):
        feats[f"texture_hog_{h_idx}"] = float(val)

    return feats


def extract_spatial_color_features(
    img_bgr: np.ndarray,
    seg: SegmentationResult,
) -> Dict[str, float]:
    """Extract 2x2 leaf-quadrant color means in LAB and HSV for spatial pathology distribution."""
    feats: Dict[str, float] = {}
    ys, xs = np.where(seg.leaf_mask > 0)
    if ys.size < 16 or xs.size < 16:
        for q in range(4):
            for ch in ("L", "a", "b", "H", "S", "V"):
                feats[f"color_quad{q}_{ch}_mean"] = 0.0
        return feats

    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    ym, xm = (y0 + y1) // 2, (x0 + x1) // 2

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    quads = [
        (slice(y0, ym), slice(x0, xm)),
        (slice(y0, ym), slice(xm, x1)),
        (slice(ym, y1), slice(x0, xm)),
        (slice(ym, y1), slice(xm, x1)),
    ]
    for q_idx, (sy, sx) in enumerate(quads):
        q_mask = seg.leaf_mask[sy, sx] > 0
        q_lab = lab[sy, sx]
        q_hsv = hsv[sy, sx]
        has_px = np.any(q_mask)
        for c_i, ch in enumerate(("L", "a", "b")):
            feats[f"color_quad{q_idx}_{ch}_mean"] = float(np.mean(q_lab[:, :, c_i][q_mask])) if has_px else 0.0
        for c_i, ch in enumerate(("H", "S", "V")):
            feats[f"color_quad{q_idx}_{ch}_mean"] = float(np.mean(q_hsv[:, :, c_i][q_mask])) if has_px else 0.0
    return feats


def extract_morphological_features(seg: SegmentationResult) -> Dict[str, float]:
    """Extract lesion severity, count, geometry, and spatial dispersion descriptors."""
    leaf_area = max(float(seg.leaf_area_px), 1.0)
    lesion_area = float(seg.lesion_area_px)

    contours, _ = cv2.findContours(seg.lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 4.0]

    areas: List[float] = []
    circularities: List[float] = []
    solidities: List[float] = []
    perimeters: List[float] = []

    for cnt in valid_contours:
        area = float(cv2.contourArea(cnt))
        perim = float(cv2.arcLength(cnt, True))
        hull = cv2.convexHull(cnt)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)

        areas.append(area)
        perimeters.append(perim)
        circularities.append(float((4.0 * np.pi * area) / (perim * perim + 1e-6)))
        solidities.append(float(area / hull_area))

    # Spatial dispersion of lesions relative to leaf bounding box
    ys, xs = np.where(seg.lesion_mask > 0)
    ly, lx = np.where(seg.leaf_mask > 0)
    if ys.size > 0 and ly.size > 0:
        leaf_span = np.hypot(np.ptp(lx) + 1.0, np.ptp(ly) + 1.0)
        spatial_spread = float(np.hypot(np.std(xs), np.std(ys)) / leaf_span)
    else:
        spatial_spread = 0.0

    # Leaf aspect ratio & solidity
    leaf_cnts, _ = cv2.findContours(seg.leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if leaf_cnts:
        main_leaf = max(leaf_cnts, key=cv2.contourArea)
        _, _, bw, bh = cv2.boundingRect(main_leaf)
        leaf_aspect = float(bw) / max(float(bh), 1.0)
    else:
        leaf_aspect = 1.0

    return {
        "morph_severity_ratio": lesion_area / leaf_area,
        "morph_lesion_count": float(len(valid_contours)),
        "morph_lesion_density": float(len(valid_contours)) / (leaf_area / 1000.0),
        "morph_mean_lesion_rel_area": (float(np.mean(areas)) / leaf_area) if areas else 0.0,
        "morph_max_lesion_rel_area": (float(np.max(areas)) / leaf_area) if areas else 0.0,
        "morph_std_lesion_rel_area": (float(np.std(areas)) / leaf_area) if areas else 0.0,
        "morph_mean_circularity": float(np.mean(circularities)) if circularities else 0.0,
        "morph_mean_solidity": float(np.mean(solidities)) if solidities else 0.0,
        "morph_total_perim_ratio": float(np.sum(perimeters)) / np.sqrt(leaf_area),
        "morph_spatial_spread": spatial_spread,
        "morph_leaf_aspect_ratio": leaf_aspect,
    }


def extract_all_features(
    normalized_bgr: np.ndarray,
    seg: SegmentationResult,
    config: PipelineConfig = PipelineConfig(),
) -> Dict[str, float]:
    """Extract unified interpretable feature dictionary (Color + Spatial + Texture/HOG + Morphology)."""
    features: Dict[str, float] = {}
    features.update(extract_color_features(normalized_bgr, seg))
    features.update(extract_spatial_color_features(normalized_bgr, seg))
    features.update(extract_texture_features(normalized_bgr, seg, config=config))
    features.update(extract_morphological_features(seg))
    return features


def split_feature_groups(feature_names: List[str]) -> Dict[str, List[int]]:
    """Return column indices for each feature family (used for research ablation studies)."""
    groups: Dict[str, List[int]] = {
        "Color": [],
        "Texture": [],
        "Morphology": [],
        "All_Fused": list(range(len(feature_names))),
    }
    for idx, name in enumerate(feature_names):
        if name.startswith("color_"):
            groups["Color"].append(idx)
        elif name.startswith(("glcm_", "lbp_", "texture_")):
            groups["Texture"].append(idx)
        elif name.startswith("morph_"):
            groups["Morphology"].append(idx)
    groups["Color+Texture"] = sorted(groups["Color"] + groups["Texture"])
    return groups
