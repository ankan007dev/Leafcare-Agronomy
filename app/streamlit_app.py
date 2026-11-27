"""LeafCare Agronomy: Simple Farmer-Friendly Plant Disease Detection & Care Guide.

Author: Ankan Basu
"""

import base64
import hashlib
import html
import io
import sys
import textwrap
import time
import urllib.parse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leafcare.config import DATA_DIR, MODELS_DIR
from leafcare.dataset import IMAGE_EXTENSIONS
from leafcare.inference import LeafCarePredictor, extract_crop_name


LEAF_ICON_PATH = PROJECT_ROOT / "app" / "assets" / "leaf_icon.png"
_page_icon = Image.open(LEAF_ICON_PATH) if LEAF_ICON_PATH.exists() else None

st.set_page_config(
    page_title="LeafCare Agronomy | Crop Disease Check",
    page_icon=_page_icon,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def _load_logo_base64() -> str:
    if not LEAF_ICON_PATH.exists():
        return ""
    return base64.b64encode(LEAF_ICON_PATH.read_bytes()).decode("ascii")


def _build_leaf_doodle_bg() -> str:
    """Create a subtle seamless botanical leaf doodle SVG data URI."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240">'
        '<g fill="none" stroke="#15803D" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.11">'
        '<path d="M36 74 C22 44, 46 18, 72 24 C74 52, 54 72, 36 74 Z"/>'
        '<path d="M36 74 C48 54, 58 40, 72 24 M47 56 L38 46 M56 44 L66 44"/>'
        '<path d="M168 38 C196 22, 218 42, 208 68 C184 74, 166 56, 168 38 Z"/>'
        '<path d="M168 38 C182 48, 194 58, 208 68 M183 48 L192 38 M194 57 L186 66"/>'
        '<path d="M114 146 C96 116, 118 86, 146 92 C152 122, 134 142, 114 146 Z"/>'
        '<path d="M114 146 C125 126, 135 110, 146 92 M125 128 L115 116 M135 114 L145 114"/>'
        '<path d="M44 196 C26 176, 36 150, 62 152 C70 174, 58 192, 44 196 Z"/>'
        '<path d="M44 196 C50 180, 56 166, 62 152 M50 178 L42 170"/>'
        '<path d="M188 214 C172 186, 192 158, 218 164 C224 192, 206 210, 188 214 Z"/>'
        '<path d="M188 214 C198 196, 208 180, 218 164 M198 196 L188 186 M208 182 L217 182"/>'
        '<path d="M108 42 Q122 24 136 32 Q126 48 108 42 Z"/>'
        '<path d="M140 202 Q156 184 168 194 Q156 210 140 202 Z"/>'
        '</g></svg>'
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def _build_css() -> str:
    doodle_uri = _build_leaf_doodle_bg()
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

.stApp {{
    background-color: #F7FBF8;
    background-image: url("{doodle_uri}");
    background-repeat: repeat;
    background-size: 240px 240px;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
}}

[data-testid="stAppViewBlockContainer"],
.main .block-container {{
    max-width: 100% !important;
    width: 100% !important;
    padding: 0.65rem 2.4rem 2.2rem 2.4rem !important;
    background: transparent !important;
}}

div[data-testid="element-container"]:has(> div[data-testid="stMarkdown"] > div[data-testid="stMarkdownContainer"] .lc-card-mark) {{
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 0 !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div[data-testid="element-container"] > div[data-testid="stMarkdown"] > div[data-testid="stMarkdownContainer"] .lc-card-mark) {{
    background-color: rgba(255, 255, 255, 0.97) !important;
    border: 1.5px solid #DCE7E0 !important;
    border-radius: 18px !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05) !important;
    padding: 1.45rem 1.75rem !important;
    transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] > div[data-testid="element-container"] > div[data-testid="stMarkdown"] > div[data-testid="stMarkdownContainer"] .lc-card-mark):hover {{
    border-color: #86EFAC !important;
    box-shadow: 0 10px 28px rgba(21, 128, 61, 0.11) !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetricValue"]):has(> div > div[data-testid="stVerticalBlock"] > div[data-testid="element-container"] > div[data-testid="stMarkdown"] > div[data-testid="stMarkdownContainer"] .lc-card-mark):hover {{
    transform: translateY(-3px) !important;
}}

div[data-baseweb="tab-list"] {{
    background-color: #FFFFFF !important;
    border: 1.5px solid #DCE7E0 !important;
    border-radius: 14px !important;
    padding: 6px 10px !important;
    gap: 8px !important;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05) !important;
    width: fit-content !important;
    margin: 2px auto 14px auto !important;
}}

button[data-baseweb="tab"] {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: #334155 !important;
    border-radius: 10px !important;
    padding: 10px 26px !important;
    transition: background-color 0.18s ease, color 0.18s ease !important;
}}

button[data-baseweb="tab"]:hover {{
    background-color: #F0FDF4 !important;
    color: #15803D !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    background-color: #DCFCE7 !important;
    color: #14532D !important;
    font-weight: 800 !important;
}}

[data-testid="stFileUploader"] section {{
    background-color: #F8FAFC !important;
    border: 1.5px dashed #94A3B8 !important;
    border-radius: 14px !important;
    padding: 1.45rem 1.25rem !important;
    transition: background-color 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}}

[data-testid="stFileUploader"] section:hover {{
    background-color: #F0FDF4 !important;
    border-color: #15803D !important;
    box-shadow: 0 4px 14px rgba(21, 128, 61, 0.09) !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.08rem !important;
    font-weight: 600 !important;
    color: #0F172A !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] small {{
    font-size: 0.96rem !important;
    font-weight: 500 !important;
    color: #475569 !important;
}}

div[data-testid="stButton"] button,
div[data-testid="stDownloadButton"] button,
[data-testid="stFileUploader"] button {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.06rem !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 0.62rem 1.35rem !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease, background-color 0.18s ease, color 0.18s ease !important;
}}

div[data-testid="stButton"] button:hover,
div[data-testid="stDownloadButton"] button:hover,
[data-testid="stFileUploader"] button:hover {{
    transform: translateY(-1px) !important;
    border-color: #15803D !important;
    color: #14532D !important;
    background-color: #F0FDF4 !important;
    box-shadow: 0 4px 12px rgba(21, 128, 61, 0.15) !important;
}}

div[data-baseweb="select"] > div {{
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 10px !important;
    min-height: 50px !important;
    font-size: 1.08rem !important;
    font-weight: 600 !important;
    color: #0F172A !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
}}

div[data-baseweb="select"] > div:hover {{
    border-color: #15803D !important;
    box-shadow: 0 0 0 3px rgba(21, 128, 61, 0.10) !important;
}}

div[data-testid="stImage"] img {{
    border-radius: 12px !important;
    transition: transform 0.22s ease, box-shadow 0.22s ease !important;
}}

div[data-testid="stImage"] img:hover {{
    transform: scale(1.015) !important;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10) !important;
}}

div[data-testid="stCaptionContainer"] p {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
    color: #1E293B !important;
    text-align: center !important;
}}

div[data-testid="stAlert"] p {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.10rem !important;
    font-weight: 600 !important;
}}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {{
    font-size: 1.14rem !important;
    line-height: 1.65 !important;
    color: #1E293B !important;
}}

[data-testid="stWidgetLabel"] p {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.12rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}}

[data-testid="stMetricLabel"] p {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    color: #475569 !important;
}}

[data-testid="stMetricValue"] {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 2.25rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    line-height: 1.2 !important;
}}

[data-testid="stMetricDelta"] {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
}}

h1, h2, h3, h4 {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    letter-spacing: -0.02em;
}}

.lc-card-heading {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.34rem;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 12px;
}}

.lc-tip-box {{
    background-color: #F4FBF6;
    border: 1.5px solid #BBF7D0;
    border-radius: 14px;
    padding: 16px 18px;
    margin-top: 14px;
}}

.lc-tip-title {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.08rem;
    font-weight: 800;
    color: #14532D;
    margin-bottom: 8px;
}}

.lc-tip-list {{
    margin: 0;
    padding-left: 20px;
    font-size: 1.04rem;
    font-weight: 600;
    color: #1E293B;
    line-height: 1.7;
}}

.lc-health-strip {{
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 14px;
}}

.lc-health-row {{
    display: flex;
    justify-content: space-between;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.04rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 8px;
}}

.lc-health-bar {{
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background-color: #DCFCE7;
    overflow: hidden;
    display: flex;
    margin-bottom: 8px;
}}

.lc-health-damaged {{
    background: linear-gradient(90deg, #EF4444 0%, #F97316 100%);
    height: 100%;
}}

.lc-health-legend {{
    font-size: 0.96rem;
    font-weight: 600;
    color: #475569;
}}

.lc-advice-block {{
    background-color: #F8FAFC;
    border-left: 4px solid #15803D;
    border-radius: 10px;
    padding: 11px 15px;
    margin-bottom: 10px;
}}

.lc-advice-label {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.04rem;
    font-weight: 800;
    color: #14532D;
    margin-bottom: 3px;
}}

.lc-advice-text {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.08rem;
    font-weight: 500;
    color: #0F172A;
    line-height: 1.55;
}}

.lc-stage-badge {{
    display: inline-block;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 0.86rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    color: #14532D;
    background-color: #ECFDF5;
    border: 1px solid #86EFAC;
    border-radius: 8px;
    padding: 3px 10px;
    margin-bottom: 8px;
}}

.lc-match-row {{
    margin-bottom: 14px;
}}

.lc-match-head {{
    display: flex;
    justify-content: space-between;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.04rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 5px;
}}

.lc-match-track {{
    width: 100%;
    height: 11px;
    border-radius: 999px;
    background-color: #E2E8F0;
    overflow: hidden;
}}

.lc-match-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #15803D 0%, #22C55E 100%);
}}

.lc-evidence-box {{
    background-color: #F4FBF6;
    border: 1.5px solid #BBF7D0;
    border-radius: 14px;
    padding: 14px 16px;
    margin-top: 16px;
}}

.lc-evidence-item {{
    display: flex;
    justify-content: space-between;
    padding: 7px 0;
    border-bottom: 1px dashed #CBD5E1;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.04rem;
    color: #1E293B;
}}

.lc-evidence-item:last-child {{
    border-bottom: none;
}}

.lc-evidence-item strong {{
    color: #0F172A;
    font-weight: 800;
}}

.lc-header {{
    background: transparent;
    border: none;
    text-align: center;
    padding: 4px 12px 10px 12px;
    margin: 0 auto 4px auto;
}}

.lc-eyebrow-row {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 6px;
}}

.lc-eyebrow {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #15803D;
}}

.lc-title {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 3.0rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.14;
    margin: 0 auto 8px auto;
}}

.lc-subtitle {{
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.22rem;
    font-weight: 500;
    color: #334155;
    line-height: 1.5;
    margin: 0 auto;
    max-width: 880px;
}}

.lc-badge {{
    display: inline-block;
    padding: 7px 18px;
    border-radius: 999px;
    font-size: 0.98rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 14px;
}}

.lc-badge-ok {{ background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }}
.lc-badge-warn {{ background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }}
.lc-badge-crit {{ background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }}

.lc-footer {{
    width: fit-content;
    margin: 18px auto 4px auto;
    padding: 9px 24px;
    border-radius: 999px;
    background-color: #FFFFFF;
    border: 1.5px solid #DCE7E0;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    font-size: 1.0rem;
    font-weight: 600;
    color: #475569;
    text-align: center;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
}}

.lc-footer:hover {{
    transform: translateY(-1px);
    border-color: #86EFAC;
    box-shadow: 0 4px 12px rgba(21, 128, 61, 0.10);
}}

.lc-footer strong {{
    color: #0F172A;
    font-weight: 800;
}}
</style>
"""


def _simple_card():
    """Return a clean white bordered card container with hover support."""
    card = st.container(border=True)
    card.markdown('<span class="lc-card-mark"></span>', unsafe_allow_html=True)
    return card


@st.cache_resource
def load_predictor(_model_mtime: float) -> LeafCarePredictor:
    return LeafCarePredictor(MODELS_DIR / "leafcare_model.joblib")


def _get_available_crops(predictor: LeafCarePredictor) -> List[str]:
    fn = getattr(predictor, "available_crops", None)
    if callable(fn):
        return fn()
    return sorted({extract_crop_name(c) for c in predictor.classes})


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_predict(
    _predictor: LeafCarePredictor,
    cache_key: str,
    img_bytes: Optional[bytes],
    sample_path_str: Optional[str],
    crop_filter: Optional[str],
):
    import inspect
    source = Path(sample_path_str) if sample_path_str else _decode_bytes(img_bytes)
    if source is None:
        return None
    if "crop_filter" in inspect.signature(_predictor.predict).parameters:
        return _predictor.predict(source, crop_filter=crop_filter)
    return _predictor.predict(source)


def _decode_bytes(raw: Optional[bytes]) -> Optional[np.ndarray]:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _format_class_label(raw_name: str) -> str:
    """Convert internal class folder names into readable crop and disease labels."""
    if "___" in raw_name:
        crop, cond = raw_name.split("___", 1)
        crop_clean = crop.replace("_(including_sour)", "").replace("_(maize)", "").replace("_", " ").replace(",", "").strip()
        cond_clean = cond.replace("_", " ").strip()
        return f"{crop_clean} - {cond_clean.title()}"
    return raw_name.replace("_", " ").strip().title()


def _decode_uploaded_file(uploaded_file) -> Optional[np.ndarray]:
    """Safely decode an uploaded image across Streamlit reruns."""
    raw = uploaded_file.getvalue()
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _build_spots_overlay(
    original_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
) -> np.ndarray:
    """Highlight detected disease spots clearly for visual inspection."""
    out = original_bgr.copy()
    lesion_bool = lesion_mask > 0
    if np.any(lesion_bool):
        red_layer = np.zeros_like(original_bgr)
        red_layer[:, :] = (38, 38, 225)
        blended = cv2.addWeighted(original_bgr, 0.45, red_layer, 0.55, 0)
        out[lesion_bool] = blended[lesion_bool]
    leaf_cnts, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, leaf_cnts, -1, (34, 168, 83), 2)
    lesion_cnts, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, lesion_cnts, -1, (0, 195, 255), 1)
    return out


def _load_pdf_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_treatment_pdf_bytes(
    source_name: str,
    res,
    highlighted_bgr: np.ndarray,
) -> bytes:
    """Render a clean one-page printable PDF report with leaf images and treatment advice."""
    adv = res.advisory
    w, h = 1240, 1754
    page = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(page)

    f_eyebrow = _load_pdf_font(22, bold=True)
    f_title = _load_pdf_font(40, bold=True)
    f_sub = _load_pdf_font(24, bold=False)
    f_h2 = _load_pdf_font(26, bold=True)
    f_body = _load_pdf_font(22, bold=False)
    f_small = _load_pdf_font(19, bold=False)

    draw.rectangle([(0, 0), (w, 138)], fill=(240, 253, 244))
    draw.line([(0, 138), (w, 138)], fill=(134, 239, 172), width=3)
    draw.text((70, 30), "LEAFCARE AGRONOMY  |  CROP CARE REPORT", fill=(21, 128, 61), font=f_eyebrow)
    draw.text((70, 68), f"{adv['display_name']} ({adv['crop']})", fill=(15, 23, 42), font=f_title)

    # Summary strip
    draw.rounded_rectangle([(70, 168), (w - 70, 276)], radius=16, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
    draw.text((98, 188), f"Photo: {Path(source_name).name}", fill=(51, 65, 85), font=f_sub)
    draw.text(
        (98, 224),
        f"Leaf Damage: {res.severity_pct:.1f}% ({adv['severity_grade']})   |   Urgency: {adv['urgency']}",
        fill=(15, 23, 42),
        font=f_h2,
    )

    # Embedded Leaf Photo, Blue-Red Heatmap, and Highlighted Spots side by side
    img_y = 304
    box_w, box_h = 346, 315
    for idx, (bgr_img, caption, x0) in enumerate([
        (res.original_bgr, "1. Uploaded Leaf", 70),
        (res.segmentation.lesion_heatmap_bgr, "2. Severity Map (Blue-Red)", 447),
        (highlighted_bgr, "3. Highlighted Spots", 824),
    ]):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
        pil_im.thumbnail((box_w - 20, box_h - 48), Image.Resampling.LANCZOS)
        draw.rounded_rectangle([(x0, img_y), (x0 + box_w, img_y + box_h)], radius=14, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
        px = x0 + (box_w - pil_im.width) // 2
        py = img_y + 12
        page.paste(pil_im, (px, py))
        draw.text((x0 + 16, img_y + box_h - 36), caption, fill=(15, 23, 42), font=f_body)

    y = img_y + box_h + 32
    sections = [
        ("Cause & Type", adv["pathogen_type"]),
        ("Signs on Leaf", adv["symptoms"]),
        ("Do This Now (Immediate Action)", adv["immediate_action"]),
        ("Organic / Natural Treatment", adv["treatment_organic"]),
        ("Recommended Spray / Control", adv["treatment_chemical"]),
        ("How To Prevent Returning", adv["prevention"]),
    ]
    for heading, body in sections:
        draw.text((70, y), heading, fill=(21, 128, 61), font=f_h2)
        y += 34
        for line in textwrap.wrap(str(body), width=86):
            if y > h - 90:
                break
            draw.text((70, y), line, fill=(30, 41, 59), font=f_body)
            y += 28
        y += 14

    draw.line([(70, h - 68), (w - 70, h - 68)], fill=(226, 232, 240), width=2)
    draw.text((70, h - 50), "LeafCare Agronomy  |  Developed by Ankan Basu", fill=(100, 116, 139), font=f_small)

    buf = io.BytesIO()
    page.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


def _format_advice_text(source_name: str, res) -> str:
    adv = res.advisory
    return "\n".join([
        "LeafCare Agronomy - Crop Care Report",
        "====================================",
        f"Photo: {source_name}",
        f"Condition Found: {adv['display_name']}",
        f"Affected Crop: {adv['crop']}",
        f"Leaf Damage: {res.severity_pct:.1f}% ({adv['severity_grade']})",
        f"Urgency: {adv['urgency']}",
        "",
        f"Cause: {adv['pathogen_type']}",
        f"Signs on Leaf: {adv['symptoms']}",
        "",
        f"What To Do Now: {adv['immediate_action']}",
        f"Organic / Natural Care: {adv['treatment_organic']}",
        f"Recommended Treatment: {adv['treatment_chemical']}",
        f"How To Prevent: {adv['prevention']}",
        "",
        "Prepared by LeafCare Agronomy | Developed by Ankan Basu",
    ])


def render_hero() -> None:
    logo_b64 = _load_logo_base64()
    logo_html = (
        f'<img src="data:image/png;base64,{logo_b64}" width="26" height="26" '
        f'style="border-radius:6px; vertical-align:middle;" alt="LeafCare logo" />'
        if logo_b64
        else ""
    )

    st.markdown(
        f"""
        <div class="lc-header">
            <div class="lc-eyebrow-row">
                {logo_html}
                <div class="lc-eyebrow">LeafCare Agronomy</div>
            </div>
            <div class="lc-title">Crop Disease Detection &amp; Care Guide</div>
            <p class="lc-subtitle">
                Upload a photo of your crop leaf to identify the problem, check how much leaf area is affected,
                and get practical field treatment advice right away.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _predict_leaf(
    predictor: LeafCarePredictor,
    source,
    crop_filter: Optional[str] = None,
):
    import inspect
    if "crop_filter" in inspect.signature(predictor.predict).parameters:
        return predictor.predict(source, crop_filter=crop_filter)
    return predictor.predict(source)


@st.cache_data(ttl=300, show_spinner=False)
def _collect_verification_samples() -> List[Tuple[str, Path]]:
    sample_root = next(
        (
            d for d in (
                DATA_DIR / "All_Crop_Diseases",
                DATA_DIR / "PlantVillage",
                DATA_DIR / "RiceLeaf",
                PROJECT_ROOT / "samples",
            )
            if d.exists()
        ),
        PROJECT_ROOT / "samples",
    )
    items: List[Tuple[str, Path]] = []
    if sample_root.exists():
        for cls_dir in sorted(sample_root.iterdir()):
            if cls_dir.is_dir():
                imgs = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS]
                if imgs:
                    items.append((_format_class_label(cls_dir.name), imgs[0]))
    return items


def render_single_diagnosis(predictor: LeafCarePredictor, model_mtime: float) -> None:
    sample_items = _collect_verification_samples()
    crop_options = ["Auto-Detect (All Crops)"] + _get_available_crops(predictor)

    with _simple_card():
        col_up, col_sample = st.columns(2, gap="large")
        with col_up:
            st.markdown('<div class="lc-card-heading">1. Upload Your Leaf Photo</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Choose a clear photo of a single leaf",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
            )
            selected_crop = st.selectbox(
                "Select Your Crop (Optional, Helps Accuracy)",
                options=crop_options,
                index=0,
            )

        selected_sample_path: Optional[Path] = None
        with col_sample:
            st.markdown('<div class="lc-card-heading">2. Or Try a Sample Leaf</div>', unsafe_allow_html=True)
            if sample_items:
                label_to_path = {lbl: path for lbl, path in sample_items}
                choice = st.selectbox(
                    "Pick a sample crop & condition",
                    options=["-- Select Sample Leaf --"] + list(label_to_path.keys()),
                )
                if choice != "-- Select Sample Leaf --":
                    selected_sample_path = label_to_path[choice]
            else:
                st.info("No sample leaf photos found.")

            st.markdown(
                """
                <div class="lc-tip-box">
                    <div class="lc-tip-title">Quick Tips for Best Accuracy</div>
                    <ul class="lc-tip-list">
                        <li>Hold camera close to a single leaf in bright daylight.</li>
                        <li>Keep the spots clearly visible without heavy shadows.</li>
                        <li>Select your crop on the left if you already know it.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    raw_bytes: Optional[bytes] = None
    sample_str: Optional[str] = None
    source_name = "uploaded_leaf"
    cache_key = ""

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if not raw_bytes or _decode_bytes(raw_bytes) is None:
            st.error(f"Could not open '{uploaded.name}'. Please try a clear JPG or PNG leaf photo.")
            return
        source_name = uploaded.name
        cache_key = f"up:{hashlib.sha1(raw_bytes).hexdigest()}:{model_mtime}"
    elif selected_sample_path is not None:
        sample_str = str(selected_sample_path)
        source_name = selected_sample_path.name
        cache_key = f"sp:{sample_str}:{selected_sample_path.stat().st_mtime}:{model_mtime}"
    else:
        st.info("Upload a crop leaf photo on the left or choose a sample leaf on the right to see your diagnosis and treatment report.")
        return

    crop_arg = None if selected_crop.startswith("Auto-Detect") else selected_crop
    res = _cached_predict(predictor, cache_key, raw_bytes, sample_str, crop_arg)
    if res is None:
        st.error("Unable to read image. Please upload another leaf photograph.")
        return
    adv = res.advisory

    if not res.is_valid_leaf:
        st.error("Please upload a clearer photo focused closely on a plant leaf.")
        col_img, col_msg = st.columns([1, 1.8], gap="large")
        with col_img:
            with _simple_card():
                st.image(bgr_to_rgb(res.original_bgr), caption="Uploaded Photo", use_column_width=True)
        with col_msg:
            with _simple_card():
                st.markdown('<span class="lc-badge lc-badge-crit">Leaf Not Detected Clearly</span>', unsafe_allow_html=True)
                st.markdown("**How to take a good photo:**")
                st.markdown("- Hold the camera close to a single leaf in bright natural daylight.")
                st.markdown("- Avoid blurry shots, soil-only photos, people, or distant wide scenes.")
        return

    is_healthy = adv["is_healthy"] == "Yes"
    match_note = "Good Match" if res.confidence >= 0.50 else "Select Crop Type Above If Unsure"

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with _simple_card():
            st.metric("Condition Found", adv["display_name"], adv["crop"])
    with k2:
        with _simple_card():
            st.metric("Affected Leaf Area", f"{res.severity_pct:.1f}%", adv["severity_grade"])
    with k3:
        with _simple_card():
            st.metric("Match Confidence", f"{res.confidence * 100:.0f}%", match_note)

    if res.confidence < 0.50:
        st.warning(
            "The match confidence is moderate. If you know your crop (for example Tomato or Rice), "
            "pick it in the crop selector above for a more accurate result."
        )

    highlighted = _build_spots_overlay(
        res.original_bgr,
        res.segmentation.leaf_mask,
        res.segmentation.lesion_mask,
    )
    healthy_pct = max(0.0, 100.0 - res.severity_pct)

    with _simple_card():
        st.markdown('<div class="lc-card-heading">Visual Leaf Scan &amp; Disease Severity Maps</div>', unsafe_allow_html=True)
        v1, v2, v3, v4 = st.columns(4, gap="medium")
        with v1:
            st.markdown('<span class="lc-stage-badge">STEP 1 · ORIGINAL</span>', unsafe_allow_html=True)
            st.image(bgr_to_rgb(res.original_bgr), caption="Your Uploaded Photo", use_column_width=True)
        with v2:
            st.markdown('<span class="lc-stage-badge">STEP 2 · LEAF ISOLATION</span>', unsafe_allow_html=True)
            st.image(bgr_to_rgb(res.segmentation.leaf_only_bgr), caption="Isolated Leaf Only", use_column_width=True)
        with v3:
            st.markdown('<span class="lc-stage-badge">STEP 3 · SEVERITY MAP</span>', unsafe_allow_html=True)
            st.image(bgr_to_rgb(res.segmentation.lesion_heatmap_bgr), caption="Blue-to-Red Disease Heatmap", use_column_width=True)
        with v4:
            st.markdown('<span class="lc-stage-badge">STEP 4 · SPOT OVERLAY</span>', unsafe_allow_html=True)
            st.image(bgr_to_rgb(highlighted), caption="Highlighted Disease Spots", use_column_width=True)

        st.markdown(
            f"""
            <div class="lc-health-strip">
                <div class="lc-health-row">
                    <span>Healthy Leaf Tissue: {healthy_pct:.1f}%</span>
                    <span>Affected Spot Area: {res.severity_pct:.1f}%</span>
                </div>
                <div class="lc-health-bar">
                    <div class="lc-health-damaged" style="width: {min(100.0, res.severity_pct):.1f}%;"></div>
                </div>
                <div class="lc-health-legend">
                    <strong>Heatmap Guide:</strong> Blue = Healthy green area &nbsp;&middot;&nbsp;
                    Yellow / Orange = Early stress &nbsp;&middot;&nbsp;
                    Red = Active disease spots &nbsp;&middot;&nbsp;
                    Green Outline = Detected leaf boundary
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_trust, col_plan = st.columns([0.92, 1.28], gap="large")
    with col_trust:
        with _simple_card():
            st.markdown('<div class="lc-card-heading">Diagnosis Check &amp; Closest Matches</div>', unsafe_allow_html=True)
            top_rows = []
            for cls_name, prob in res.top_predictions[:4]:
                pct = max(0.0, min(100.0, float(prob) * 100.0))
                lbl = html.escape(_format_class_label(cls_name))
                top_rows.append(
                    f'<div class="lc-match-row">'
                    f'<div class="lc-match-head"><span>{lbl}</span><span>{pct:.1f}%</span></div>'
                    f'<div class="lc-match-track"><div class="lc-match-fill" style="width:{pct:.1f}%;"></div></div>'
                    f'</div>'
                )
            st.markdown("".join(top_rows), unsafe_allow_html=True)

            spot_count = int(res.features.get("morph_lesion_count", 0))
            green_pct = res.segmentation.foliar_green_ratio * 100.0
            roi_status = "Clear Single Leaf Detected" if not res.segmentation.used_fallback else "Full Frame Scanned"
            st.markdown(
                f"""
                <div class="lc-evidence-box">
                    <div class="lc-tip-title">Leaf Inspection Proof</div>
                    <div class="lc-evidence-item"><span>Leaf Detection</span><strong>{roi_status}</strong></div>
                    <div class="lc-evidence-item"><span>Visible Spots Found</span><strong>{spot_count} distinct spots</strong></div>
                    <div class="lc-evidence-item"><span>Healthy Green Leaf Area</span><strong>{green_pct:.1f}%</strong></div>
                    <div class="lc-evidence-item"><span>Severity Grade</span><strong>{html.escape(adv['severity_grade'])}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_plan:
        with _simple_card():
            st.markdown('<div class="lc-card-heading">Recommended Treatment &amp; Field Care</div>', unsafe_allow_html=True)
            if is_healthy:
                badge_cls = "lc-badge-ok"
            elif "Severe" in adv["severity_grade"] or "Moderate" in adv["severity_grade"]:
                badge_cls = "lc-badge-crit"
            else:
                badge_cls = "lc-badge-warn"

            st.markdown(f'<span class="lc-badge {badge_cls}">{html.escape(adv["urgency"])}</span>', unsafe_allow_html=True)

            care_sections = [
                ("Cause & Signs", f"{adv['pathogen_type']} - {adv['symptoms']}"),
                ("Do This Now", adv["immediate_action"]),
                ("Organic / Natural Care", adv["treatment_organic"]),
                ("Spray / Field Control", adv["treatment_chemical"]),
                ("How To Prevent Returning", adv["prevention"]),
            ]
            blocks_html = "".join(
                f'<div class="lc-advice-block">'
                f'<div class="lc-advice-label">{html.escape(title)}</div>'
                f'<div class="lc-advice-text">{html.escape(text)}</div>'
                f'</div>'
                for title, text in care_sections
            )
            st.markdown(blocks_html, unsafe_allow_html=True)

            dl1, dl2 = st.columns(2, gap="medium")
            with dl1:
                st.download_button(
                    "Download Full Report (.pdf)",
                    data=_build_treatment_pdf_bytes(source_name, res, highlighted),
                    file_name=f"{Path(source_name).stem}_treatment_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "Download Care Notes (.txt)",
                    data=_format_advice_text(source_name, res).encode("utf-8"),
                    file_name=f"{Path(source_name).stem}_care_notes.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


def render_batch_scanner(predictor: LeafCarePredictor) -> None:
    crop_options = ["Auto-Detect (All Crops)"] + _get_available_crops(predictor)
    with _simple_card():
        st.markdown('<div class="lc-card-heading">Check Multiple Leaf Photos Together</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1], gap="large")
        with c1:
            files = st.file_uploader(
                "Upload several leaf photos from your field",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                key="batch_upload",
            )
        with c2:
            batch_crop = st.selectbox(
                "Crop Type (Optional)",
                options=crop_options,
                index=0,
                key="batch_crop_select",
            )
    if not files:
        st.info("Upload two or more leaf photos above to check several plants together and save a summary list.")
        return

    crop_arg = None if batch_crop.startswith("Auto-Detect") else batch_crop
    rows = []
    progress = st.progress(0)
    for idx, f in enumerate(files):
        img = _decode_uploaded_file(f)
        if img is None:
            continue
        res = _predict_leaf(predictor, img, crop_filter=crop_arg)
        if not res.is_valid_leaf:
            rows.append({
                "Photo": f.name,
                "Status": "Retake Needed",
                "Condition Found": "Leaf Not Clear",
                "Damage (%)": 0.0,
                "Severity": "-",
                "What To Do Now": "Take a clearer close-up photo focused on a single leaf.",
            })
        else:
            rows.append({
                "Photo": f.name,
                "Status": "Healthy" if res.advisory["is_healthy"] == "Yes" else "Needs Care",
                "Condition Found": res.advisory["display_name"],
                "Damage (%)": res.severity_pct,
                "Severity": res.advisory["severity_grade"],
                "What To Do Now": res.advisory["immediate_action"],
            })
        progress.progress((idx + 1) / len(files))

    if not rows:
        return

    df = pd.DataFrame(rows)
    valid_df = df[df["Status"] != "Retake Needed"]

    b1, b2, b3, b4 = st.columns(4, gap="medium")
    with b1:
        with _simple_card():
            st.metric("Photos Checked", str(len(df)))
    with b2:
        with _simple_card():
            healthy_cnt = int((valid_df["Status"] == "Healthy").sum()) if not valid_df.empty else 0
            st.metric("Healthy Leaves", str(healthy_cnt))
    with b3:
        with _simple_card():
            diseased_cnt = int((valid_df["Status"] == "Needs Care").sum()) if not valid_df.empty else 0
            st.metric("Leaves Needing Care", str(diseased_cnt))
    with b4:
        with _simple_card():
            avg_sev = f"{valid_df['Damage (%)'].mean():.1f}%" if not valid_df.empty else "0.0%"
            st.metric("Average Leaf Damage", avg_sev)

    with _simple_card():
        st.markdown('<div class="lc-card-heading">Field Inspection Summary</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Field Summary (.csv)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="leafcare_field_summary.csv",
            mime="text/csv",
        )


def _render_startup_loader(model_path: Path) -> None:
    """Display a boxless full-screen loader for 3 seconds on initial visit."""
    logo_b64 = _load_logo_base64()
    logo_tag = (
        f'<img src="data:image/png;base64,{logo_b64}" width="72" height="72" alt="LeafCare Agronomy Logo" />'
        if logo_b64
        else ""
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"] {
            display: none !important;
        }
        .stApp {
            background: #FFFFFF !important;
        }
        @keyframes lcPulse {
            0%, 100% { transform: scale(1); box-shadow: 0 10px 28px rgba(21, 128, 61, 0.16); }
            50% { transform: scale(1.05); box-shadow: 0 14px 36px rgba(21, 128, 61, 0.28); }
        }
        .lc-loader-screen {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            z-index: 999999;
            background: radial-gradient(circle at 50% 42%, #FFFFFF 0%, #F0FDF4 58%, #E6F7ED 100%);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 32px 24px;
            text-align: center;
        }
        .lc-loader-logo-ring {
            width: 112px;
            height: 112px;
            border-radius: 28px;
            margin: 0 auto 24px auto;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #ECFDF5 0%, #DCFCE7 100%);
            border: 2px solid #86EFAC;
            animation: lcPulse 1.8s ease-in-out infinite;
        }
        .lc-loader-brand {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
            font-size: 2.55rem;
            font-weight: 800;
            color: #09111E;
            letter-spacing: -0.025em;
            margin-bottom: 8px;
        }
        .lc-loader-tag {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: #15803D;
            margin-bottom: 30px;
        }
        .lc-loader-track {
            width: min(440px, 86vw);
            height: 10px;
            border-radius: 999px;
            background: #DCEFE3;
            overflow: hidden;
            margin: 0 auto 14px auto;
        }
        .lc-loader-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #15803D 0%, #22C55E 100%);
            transition: width 0.3s ease;
        }
        .lc-loader-status {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
            font-size: 0.96rem;
            font-weight: 600;
            color: #1E293B;
            margin-bottom: 24px;
        }
        .lc-loader-credit {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
            font-size: 0.86rem;
            font-weight: 600;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    def _splash_html(pct: int, status_msg: str) -> str:
        return f"""
        <div class="lc-loader-screen">
            <div class="lc-loader-logo-ring">{logo_tag}</div>
            <div class="lc-loader-brand">LeafCare Agronomy</div>
            <div class="lc-loader-tag">Crop Disease Detection &amp; Farmer Care Guide</div>
            <div class="lc-loader-track">
                <div class="lc-loader-fill" style="width: {pct}%;"></div>
            </div>
            <div class="lc-loader-status">{status_msg}</div>
            <div class="lc-loader-credit">Developed by Ankan Basu</div>
        </div>
        """

    slot = st.empty()
    slot.markdown(_splash_html(28, "Starting LeafCare Agronomy..."), unsafe_allow_html=True)
    time.sleep(0.95)

    slot.markdown(_splash_html(68, "Loading plant disease guide..."), unsafe_allow_html=True)
    t_load = time.perf_counter()
    load_predictor(model_path.stat().st_mtime)
    remaining = max(0.0, 1.05 - (time.perf_counter() - t_load))
    if remaining > 0:
        time.sleep(remaining)

    slot.markdown(_splash_html(100, "Ready to check your crops."), unsafe_allow_html=True)
    time.sleep(1.0)
    slot.empty()


def main() -> None:
    model_path = MODELS_DIR / "leafcare_model.joblib"
    if not model_path.exists():
        st.markdown(_build_css(), unsafe_allow_html=True)
        st.error(
            "Disease detection model is missing. Please run `LAUNCH_APP.bat` to complete setup."
        )
        return

    if not st.session_state.get("lc_initialized", False):
        _render_startup_loader(model_path)
        st.session_state["lc_initialized"] = True
        st.rerun()

    st.markdown(_build_css(), unsafe_allow_html=True)
    predictor = load_predictor(model_path.stat().st_mtime)
    render_hero()

    tab1, tab2 = st.tabs([
        "Check a Leaf",
        "Check Multiple Leaves",
    ])
    with tab1:
        render_single_diagnosis(predictor, model_path.stat().st_mtime)
    with tab2:
        render_batch_scanner(predictor)

    st.markdown(
        '<div class="lc-footer">LeafCare Agronomy &nbsp;&middot;&nbsp; Developed by <strong>Ankan Basu</strong></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
