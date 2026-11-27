"""Image loading, denoising, white-balance, and illumination normalization."""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np

from .config import PipelineConfig


def load_image_bgr(source: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Load an image from disk or validate an existing BGR numpy array."""
    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError(f"Expected 3- or 4-channel image array, got shape {source.shape}")
        if source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        return source.copy()

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return img


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Apply Gray-World color constancy to reduce ambient lighting color cast."""
    img_f = img_bgr.astype(np.float32)
    channel_means = np.mean(img_f, axis=(0, 1)) + 1e-6
    gray_mean = float(np.mean(channel_means))
    scale = np.clip(gray_mean / channel_means, 0.75, 1.35)
    balanced = np.clip(img_f * scale, 0, 255).astype(np.uint8)
    return balanced


def preprocess_image(
    source: Union[str, Path, np.ndarray],
    config: PipelineConfig = PipelineConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize, denoise, white-balance, and CLAHE-normalize a leaf image.

    Returns:
        (resized_bgr, normalized_bgr): Original resized BGR and illumination-normalized BGR.
    """
    img_bgr = load_image_bgr(source)
    resized_bgr = cv2.resize(
        img_bgr,
        config.image_size,
        interpolation=cv2.INTER_AREA if img_bgr.shape[0] > config.image_size[0] else cv2.INTER_CUBIC,
    )

    # Edge-preserving denoising keeps lesion boundaries crisp while smoothing sensor noise.
    denoised = cv2.bilateralFilter(
        resized_bgr,
        d=config.bilateral_d,
        sigmaColor=config.bilateral_sigma_color,
        sigmaSpace=config.bilateral_sigma_space,
    )

    balanced = gray_world_white_balance(denoised)

    # Apply CLAHE only to the luminance (L*) channel in CIELAB to preserve true hue/chroma.
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=config.clahe_grid_size,
    )
    l_eq = clahe.apply(l_chan)
    normalized_bgr = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
    return resized_bgr, normalized_bgr
