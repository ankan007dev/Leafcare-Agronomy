"""Dataset discovery for PlantVillage/PlantDoc/Rice Leaf & synthetic benchmark generator."""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def discover_image_dataset(
    data_dir: Path,
    max_per_class: Optional[int] = None,
    min_per_class: int = 5,
    seed: int = 42,
) -> Tuple[List[Path], List[str], Dict[str, int]]:
    """Scan a directory-per-class image dataset (PlantVillage, PlantDoc, Rice Leaf).

    Supports both flat `<data_dir>/<class_name>/*.jpg` and split `<data_dir>/train|test/<class_name>/*.jpg`.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    # Handle PlantDoc-style train/test or Train/Val/Test wrappers transparently
    candidate_roots = [data_dir]
    split_subdirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.lower() in {"train", "test", "val", "valid"}]
    if split_subdirs:
        candidate_roots = split_subdirs

    class_to_paths: Dict[str, List[Path]] = {}
    for root in candidate_roots:
        for class_dir in sorted(root.iterdir()):
            if not class_dir.is_dir():
                continue
            imgs = [
                p for p in sorted(class_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if imgs:
                class_to_paths.setdefault(class_dir.name, []).extend(imgs)

    if not class_to_paths:
        raise ValueError(
            f"No class subdirectories with images found in {data_dir}. "
            "Expected structure: <data_dir>/<ClassName>/*.jpg"
        )

    rng = np.random.default_rng(seed)
    paths: List[Path] = []
    labels: List[str] = []
    counts: Dict[str, int] = {}

    for cls_name in sorted(class_to_paths.keys()):
        cls_imgs = class_to_paths[cls_name]
        if len(cls_imgs) < min_per_class:
            continue
        if max_per_class is not None and len(cls_imgs) > max_per_class:
            idx = rng.choice(len(cls_imgs), size=max_per_class, replace=False)
            cls_imgs = [cls_imgs[i] for i in sorted(idx)]
        paths.extend(cls_imgs)
        labels.extend([cls_name] * len(cls_imgs))
        counts[cls_name] = len(cls_imgs)

    return paths, labels, counts


def _draw_leaf_base(
    size: int,
    rng: np.random.Generator,
    is_rice_leaf: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic natural background, leaf silhouette, and venation."""
    # Natural background: soil, blurred field foliage, or neutral studio surface
    bg_mode = int(rng.integers(0, 3))
    bg = np.zeros((size, size, 3), dtype=np.float32)
    if bg_mode == 0:  # Soil / earth background (BGR)
        base_color = np.array([42, 58, 78], dtype=np.float32) + rng.uniform(-10, 10, 3)
    elif bg_mode == 1:  # Studio neutral gray-beige (PlantVillage style)
        val = float(rng.uniform(135, 195))
        base_color = np.array([val - 8, val - 2, val + 4], dtype=np.float32)
    else:  # Dark field shadow background
        base_color = np.array([32, 42, 36], dtype=np.float32) + rng.uniform(-8, 8, 3)

    bg[:, :] = base_color
    bg += rng.normal(0, 6.0, (size, size, 3))
    bg = cv2.GaussianBlur(np.clip(bg, 0, 255).astype(np.uint8), (7, 7), 0).astype(np.float32)

    # Leaf shape mask
    mask = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2 + int(rng.integers(-12, 13)), size // 2 + int(rng.integers(-12, 13))
    if is_rice_leaf:
        major = int(size * rng.uniform(0.38, 0.44))
        minor = int(size * rng.uniform(0.09, 0.13))
    else:
        major = int(size * rng.uniform(0.32, 0.39))
        minor = int(size * rng.uniform(0.21, 0.28))

    angle = float(rng.uniform(-40, 40))
    cv2.ellipse(mask, (cx, cy), (minor, major), angle, 0, 360, 255, -1)

    # Organic serrated/wavy edge perturbation
    noise_edge = rng.normal(0, 1.0, (size, size)).astype(np.float32)
    noise_edge = cv2.GaussianBlur(noise_edge, (15, 15), 0)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    mask = ((dist + noise_edge * 2.5) > 2.0).astype(np.uint8) * 255

    # Natural green leaf coloration with subtle illumination gradient & veins
    green_b = float(rng.uniform(28, 56))
    green_g = float(rng.uniform(115, 165))
    green_r = float(rng.uniform(40, 82))
    leaf_tex = np.zeros((size, size, 3), dtype=np.float32)
    leaf_tex[:, :, 0] = green_b
    leaf_tex[:, :, 1] = green_g
    leaf_tex[:, :, 2] = green_r

    yy, xx = np.mgrid[0:size, 0:size]
    grad = ((xx - cx) * float(rng.uniform(-0.15, 0.15)) + (yy - cy) * float(rng.uniform(-0.15, 0.15)))
    leaf_tex += grad[:, :, None]
    leaf_tex += rng.normal(0, 4.5, (size, size, 3))

    # Draw central midrib and lateral veins slightly lighter green
    vein_mask = np.zeros((size, size), dtype=np.uint8)
    rad = np.deg2rad(angle + 90.0)
    dx, dy = int(np.cos(rad) * major * 0.9), int(np.sin(rad) * major * 0.9)
    cv2.line(vein_mask, (cx - dx, cy - dy), (cx + dx, cy + dy), 255, 2)
    if not is_rice_leaf:
        for frac in np.linspace(-0.6, 0.6, 6):
            vx = int(cx + dx * frac)
            vy = int(cy + dy * frac)
            for side in (-1, 1):
                lx = int(vx + side * minor * 0.75 * np.cos(rad - side * 0.9))
                ly = int(vy + side * minor * 0.75 * np.sin(rad - side * 0.9))
                cv2.line(vein_mask, (vx, vy), (lx, ly), 255, 1)

    vein_blur = cv2.GaussianBlur(vein_mask, (5, 5), 0).astype(np.float32) / 255.0
    leaf_tex[:, :, 1] += vein_blur * 22.0
    leaf_tex[:, :, 2] += vein_blur * 14.0

    canvas = bg.copy()
    leaf_bool = mask > 0
    canvas[leaf_bool] = leaf_tex[leaf_bool]
    return np.clip(canvas, 0, 255).astype(np.uint8), mask


def _apply_disease_pathology(
    img: np.ndarray,
    leaf_mask: np.ndarray,
    disease_name: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render realistic visual lesion patterns for each benchmark plant disease."""
    out = img.copy().astype(np.float32)
    ys, xs = np.where(leaf_mask > 0)
    if len(ys) == 0:
        return img

    def pick_centers(n: int) -> List[Tuple[int, int]]:
        idx = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
        return [(int(xs[i]), int(ys[i])) for i in idx]

    if disease_name == "Healthy_Leaf":
        # Subtle natural variation only
        pass

    elif disease_name == "Early_Blight":
        # Concentric dark brown target rings with yellow chlorotic halo
        for cx, cy in pick_centers(int(rng.integers(5, 11))):
            r_outer = int(rng.integers(11, 22))
            halo = np.zeros(img.shape[:2], dtype=np.float32)
            cv2.circle(halo, (cx, cy), r_outer + 5, 1.0, -1)
            halo = cv2.GaussianBlur(halo, (9, 9), 0)
            out[:, :, 0] = out[:, :, 0] * (1 - 0.55 * halo) + 35 * (0.55 * halo)
            out[:, :, 1] = out[:, :, 1] * (1 - 0.55 * halo) + 175 * (0.55 * halo)
            out[:, :, 2] = out[:, :, 2] * (1 - 0.55 * halo) + 195 * (0.55 * halo)

            cv2.circle(out, (cx, cy), r_outer, (28, 42, 74), -1)
            cv2.circle(out, (cx, cy), max(4, r_outer // 2), (20, 28, 52), 2)
            cv2.circle(out, (cx, cy), max(2, r_outer // 4), (34, 48, 80), -1)

    elif disease_name == "Bacterial_Spot":
        # Many small dark water-soaked circular specks with faint yellow edge
        for cx, cy in pick_centers(int(rng.integers(18, 36))):
            rad = int(rng.integers(3, 7))
            cv2.circle(out, (cx, cy), rad + 2, (42, 130, 145), -1)
            cv2.circle(out, (cx, cy), rad, (22, 26, 34), -1)

    elif disease_name == "Leaf_Rust":
        # Dense orange-reddish-brown pustules scattered across leaf
        for cx, cy in pick_centers(int(rng.integers(24, 48))):
            rad = int(rng.integers(3, 6))
            # Rust orange-brown in BGR: low B, mid G, high R
            rust_color = (float(rng.uniform(18, 38)), float(rng.uniform(68, 108)), float(rng.uniform(165, 215)))
            cv2.circle(out, (cx, cy), rad + 1, (38, 138, 158), -1)
            cv2.circle(out, (cx, cy), rad, rust_color, -1)

    elif disease_name == "Powdery_Mildew":
        # White/light-gray fuzzy talcum patches across leaf surface
        mildew_map = np.zeros(img.shape[:2], dtype=np.float32)
        for cx, cy in pick_centers(int(rng.integers(6, 13))):
            rx = int(rng.integers(12, 26))
            ry = int(rng.integers(9, 20))
            angle = float(rng.uniform(0, 180))
            cv2.ellipse(mildew_map, (cx, cy), (rx, ry), angle, 0, 360, float(rng.uniform(0.7, 0.95)), -1)
        mildew_map = cv2.GaussianBlur(mildew_map, (11, 11), 0)
        # Add fine powdery speckle texture
        speck = rng.uniform(0.75, 1.15, img.shape[:2]).astype(np.float32)
        alpha = np.clip(mildew_map * speck, 0, 0.88)[:, :, None]
        white = np.array([225.0, 232.0, 230.0], dtype=np.float32)
        out = out * (1.0 - alpha) + white * alpha

    elif disease_name == "Rice_Brown_Spot":
        # Oval brown spots with pale gray centers and yellow borders
        for cx, cy in pick_centers(int(rng.integers(8, 16))):
            rx = int(rng.integers(8, 15))
            ry = int(rng.integers(4, 7))
            angle = float(rng.uniform(-25, 25))
            cv2.ellipse(out, (cx, cy), (rx + 3, ry + 2), angle, 0, 360, (42, 165, 195), -1)
            cv2.ellipse(out, (cx, cy), (rx, ry), angle, 0, 360, (32, 52, 102), -1)
            cv2.ellipse(out, (cx, cy), (max(2, rx // 2), max(2, ry // 2)), angle, 0, 360, (128, 135, 145), -1)

    # Restore exact background outside leaf mask & add realistic camera lighting/noise
    leaf_bool = leaf_mask > 0
    final = img.astype(np.float32).copy()
    final[leaf_bool] = out[leaf_bool]
    final += rng.normal(0, 2.5, final.shape)
    return cv2.GaussianBlur(np.clip(final, 0, 255).astype(np.uint8), (3, 3), 0)


def generate_synthetic_benchmark(
    output_dir: Path,
    samples_per_class: int = 80,
    image_size: int = 256,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate a reproducible 6-class agricultural leaf dataset for immediate benchmarking."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    classes = [
        "Healthy_Leaf",
        "Early_Blight",
        "Bacterial_Spot",
        "Leaf_Rust",
        "Powdery_Mildew",
        "Rice_Brown_Spot",
    ]

    counts: Dict[str, int] = {}
    manifest_rows = []

    for cls_name in classes:
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        is_rice = cls_name == "Rice_Brown_Spot"

        for i in range(samples_per_class):
            base_img, leaf_mask = _draw_leaf_base(image_size, rng, is_rice_leaf=is_rice)
            diseased_img = _apply_disease_pathology(base_img, leaf_mask, cls_name, rng)
            img_path = cls_dir / f"{cls_name.lower()}_{i:04d}.png"
            cv2.imwrite(str(img_path), diseased_img)
            manifest_rows.append((str(img_path), cls_name))

        counts[cls_name] = samples_per_class

    manifest_path = output_dir / "dataset_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label"])
        writer.writerows(manifest_rows)

    return counts
