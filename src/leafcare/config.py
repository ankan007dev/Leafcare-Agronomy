"""Central configuration and agronomic knowledge base for LeafCare AI."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for preprocessing, segmentation, features, and training."""

    image_size: Tuple[int, int] = (256, 256)
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    bilateral_d: int = 5
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    min_leaf_area_ratio: float = 0.03
    kmeans_clusters: int = 3
    glcm_levels: int = 16
    glcm_distances: Tuple[int, ...] = (1, 2)
    lbp_radius: int = 1
    lbp_points: int = 8
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 5


@dataclass(frozen=True)
class DiseaseAdvisory:
    """Agronomic guidance associated with a detected plant condition."""

    display_name: str
    crop: str
    pathogen_type: str
    symptoms: str
    immediate_action: str
    treatment_organic: str
    treatment_chemical: str
    prevention: str
    is_healthy: bool = False


DISEASE_KNOWLEDGE_BASE: Dict[str, DiseaseAdvisory] = {
    "Healthy_Leaf": DiseaseAdvisory(
        display_name="Healthy Leaf",
        crop="General / Multi-crop",
        pathogen_type="None",
        symptoms="Uniform chlorophyll-rich green coloration with intact leaf margins and no necrotic lesions.",
        immediate_action="No curative action required. Continue routine field scouting every 7 days.",
        treatment_organic="Maintain balanced compost and foliar micronutrient schedule.",
        treatment_chemical="None needed. Avoid unnecessary fungicide sprays.",
        prevention="Ensure proper plant spacing, drip irrigation, and soil drainage.",
        is_healthy=True,
    ),
    "Early_Blight": DiseaseAdvisory(
        display_name="Early Blight",
        crop="Tomato / Potato (Solanaceae)",
        pathogen_type="Fungal (Alternaria solani)",
        symptoms="Dark brown concentric target-like rings surrounded by a yellow chlorotic halo on older leaves.",
        immediate_action="Prune and destroy heavily infected lower leaves immediately; avoid overhead watering.",
        treatment_organic="Apply neem oil (3 ml/L) or Bacillus subtilis bio-fungicide every 7-10 days.",
        treatment_chemical="Spray Mancozeb 75% WP (2.5 g/L) or Azoxystrobin per label interval.",
        prevention="Practice 2-3 year crop rotation, mulch soil to stop splash dispersal, use resistant varieties.",
    ),
    "Bacterial_Spot": DiseaseAdvisory(
        display_name="Bacterial Leaf Spot",
        crop="Pepper / Tomato",
        pathogen_type="Bacterial (Xanthomonas spp.)",
        symptoms="Small, dark, water-soaked circular spots that turn necrotic black with yellow margins.",
        immediate_action="Isolate affected rows and sanitize pruning tools; avoid working in wet foliage.",
        treatment_organic="Apply Copper hydroxide or copper octanoate foliar spray at early onset.",
        treatment_chemical="Fixed copper + Mancozeb tank mix (consult local agricultural extension limits).",
        prevention="Use certified disease-free seeds, hot-water seed treatment, and drip irrigation.",
    ),
    "Leaf_Rust": DiseaseAdvisory(
        display_name="Leaf Rust",
        crop="Wheat / Corn / Bean / Coffee",
        pathogen_type="Fungal (Puccinia / Uromyces spp.)",
        symptoms="Raised orange-brown to reddish-rust powdery pustules scattered across the leaf lamina.",
        immediate_action="Flag outbreak zone and begin protective spraying before pustules rupture windward.",
        treatment_organic="Apply wettable sulfur (2-3 g/L) or potassium bicarbonate spray in cool hours.",
        treatment_chemical="Apply Propiconazole or Tebuconazole triazole fungicide as per agronomic dosage.",
        prevention="Plant rust-resistant cultivars and eliminate volunteer host weeds around field borders.",
    ),
    "Powdery_Mildew": DiseaseAdvisory(
        display_name="Powdery Mildew",
        crop="Cucurbits / Grape / Tomato / Rose",
        pathogen_type="Fungal (Erysiphales)",
        symptoms="White to grayish talcum-like powdery fungal patches on upper leaf surfaces causing curling.",
        immediate_action="Remove severely coated shoots and improve canopy airflow.",
        treatment_organic="Spray diluted milk solution (1:9), potassium bicarbonate, or horticultural neem oil.",
        treatment_chemical="Apply wettable sulfur or Myclobutanil / Trifloxystrobin rotation.",
        prevention="Avoid excessive nitrogen fertilization and overly dense planting.",
    ),
    "Rice_Brown_Spot": DiseaseAdvisory(
        display_name="Rice Brown Spot",
        crop="Rice (Oryza sativa)",
        pathogen_type="Fungal (Bipolaris oryzae)",
        symptoms="Oval to circular dark brown lesions with gray centers and bright yellow margins.",
        immediate_action="Test soil potassium/silicon levels; brown spot strongly correlates with nutrient stress.",
        treatment_organic="Foliar spray of Pseudomonas fluorescens and balanced potassium supplementation.",
        treatment_chemical="Spray Propiconazole (1 ml/L) or Carbendazim/Tricyclazole at booting stage if severe.",
        prevention="Correct soil nutrient deficiencies, treat seeds before sowing, maintain uniform water level.",
    ),
}


def get_severity_grade(severity_pct: float, is_healthy_pred: bool = False) -> Tuple[str, str]:
    """Map lesion percentage to an agronomic severity grade and urgency level."""
    if is_healthy_pred and severity_pct < 3.0:
        return "Healthy (Grade 0)", "Low - Routine Monitoring"
    if severity_pct < 5.0:
        return "Trace / Early (Grade 1)", "Moderate - Preventive Action"
    if severity_pct < 15.0:
        return "Mild (Grade 2)", "Elevated - Treat Within 48h"
    if severity_pct < 35.0:
        return "Moderate (Grade 3)", "High - Immediate Intervention"
    return "Severe / Critical (Grade 4)", "Critical - Urgent Containment & Spraying"
