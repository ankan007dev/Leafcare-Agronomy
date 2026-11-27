"""Farmer-facing agronomic decision support for PlantVillage, PlantDoc, and Rice Leaf classes."""

from typing import Dict

from .config import DISEASE_KNOWLEDGE_BASE, DiseaseAdvisory, get_severity_grade


def resolve_advisory(class_name: str) -> DiseaseAdvisory:
    """Resolve exact or Kaggle/GitHub dataset class names to actionable agronomic advice."""
    if class_name in DISEASE_KNOWLEDGE_BASE:
        return DISEASE_KNOWLEDGE_BASE[class_name]

    norm = class_name.lower().replace("-", "_").replace(" ", "_")
    pretty = class_name.replace("___", " - ").replace("_", " ").strip()
    crop_part = (
        class_name.split("___")[0].replace("_", " ")
        if "___" in class_name
        else class_name.split("_")[0]
    )

    if "healthy" in norm or norm.endswith("_leaf") or norm in {
        "apple_leaf", "blueberry_leaf", "cherry_leaf", "grape_leaf",
        "peach_leaf", "raspberry_leaf", "soyabean_leaf", "strawberry_leaf",
        "tomato_leaf", "bell_pepper_leaf",
    }:
        return DiseaseAdvisory(
            display_name=f"{pretty} (Healthy)",
            crop=crop_part,
            pathogen_type="None (Healthy)",
            symptoms="Healthy foliage without visible pathogenic lesions.",
            immediate_action="No treatment required. Continue scheduled scouting every 7 days.",
            treatment_organic="Maintain balanced nutrition and soil organic matter.",
            treatment_chemical="None needed.",
            prevention="Maintain good airflow, drip irrigation, and field sanitation.",
            is_healthy=True,
        )
    if "late_blight" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Oomycete (Phytophthora infestans)",
            symptoms="Water-soaked dark greenish-black irregular lesions with pale borders and white underside mold.",
            immediate_action="Destroy infected plants immediately to prevent rapid airborne spread in humid weather.",
            treatment_organic="Apply copper hydroxide spray preventively before rain events.",
            treatment_chemical="Spray Metalaxyl + Mancozeb or Cymoxanil + Mancozeb immediately.",
            prevention="Plant certified blight-free seed tubers/seedlings and avoid evening overhead irrigation.",
        )
    if "early_blight" in norm or "leaf_blight" in norm:
        if "rice" in norm or "bacterial" in norm:
            return DiseaseAdvisory(
                display_name=pretty,
                crop="Rice (Oryza sativa)" if "rice" in norm else crop_part,
                pathogen_type="Bacterial (Xanthomonas oryzae)" if "bacterial" in norm else "Fungal Leaf Blight",
                symptoms="Water-soaked yellow-to-straw stripes starting from leaf tips and margins.",
                immediate_action="Drain standing excess water and avoid excessive nitrogen top-dressing.",
                treatment_organic="Spray Pseudomonas fluorescens or fresh cow-dung extract (20 g/L).",
                treatment_chemical="Apply Streptocycline + Copper oxychloride per local agronomy limits.",
                prevention="Use resistant rice varieties, clean bunds, and balanced potash fertilization.",
            )
        return DISEASE_KNOWLEDGE_BASE["Early_Blight"]
    if "leaf_smut" in norm or "smut" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop="Rice (Oryza sativa)",
            pathogen_type="Fungal (Entyloma oryzae)",
            symptoms="Small, slightly raised black angular spots scattered on both leaf surfaces.",
            immediate_action="Inspect nitrogen levels and remove heavily infected lower leaves.",
            treatment_organic="Foliar spray of Trichoderma viride or neem oil formulation.",
            treatment_chemical="Apply Propiconazole or Hexaconazole if infection spreads past lower canopy.",
            prevention="Avoid excess nitrogen, ensure proper spacing, and clean crop residue post-harvest.",
        )
    if "bacterial" in norm or ("spot" in norm and "brown" not in norm):
        return DISEASE_KNOWLEDGE_BASE["Bacterial_Spot"]
    if "rust" in norm:
        return DISEASE_KNOWLEDGE_BASE["Leaf_Rust"]
    if "powdery" in norm or "mildew" in norm:
        return DISEASE_KNOWLEDGE_BASE["Powdery_Mildew"]
    if "brown_spot" in norm or "blast" in norm:
        return DISEASE_KNOWLEDGE_BASE["Rice_Brown_Spot"]
    if "scab" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Fungal (Venturia inaequalis)",
            symptoms="Olive-green to dark velvety spots on leaves causing puckering and premature defoliation.",
            immediate_action="Prune infected shoots and collect fallen leaves to stop overwintering spores.",
            treatment_organic="Apply wettable sulfur or potassium bicarbonate spray.",
            treatment_chemical="Apply Captan or Myclobutanil at green-tip and petal-fall stages.",
            prevention="Ensure open canopy pruning and mulch/remove leaf litter in autumn.",
        )
    if "black_rot" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Fungal (Guignardia bidwellii)",
            symptoms="Circular reddish-brown leaf lesions with dark margins and tiny black pycnidia dots.",
            immediate_action="Remove mummified fruit and infected leaves from the vine/canopy.",
            treatment_organic="Spray copper-based fungicide early in the growing season.",
            treatment_chemical="Apply Mancozeb or Myclobutanil prior to wet weather.",
            prevention="Maximize canopy sun exposure and air circulation via proper trellising.",
        )
    if "mosaic" in norm or "yellow_virus" in norm or "virus" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Viral (transmitted by whiteflies / aphids)",
            symptoms="Yellow-green mottling, leaf curling, vein clearing, and stunted upper growth.",
            immediate_action="Rogue (uproot & bag) severely infected plants and control insect vectors immediately.",
            treatment_organic="Deploy yellow sticky traps and spray neem oil (3 ml/L) to suppress whiteflies/aphids.",
            treatment_chemical="Apply vector-targeted systemic insecticide (e.g., Imidacloprid) per label.",
            prevention="Use virus-resistant hybrids, insect-proof nursery nets, and weed-free field borders.",
        )
    if "mold" in norm or "septoria" in norm or "gray_leaf" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Fungal Foliar Pathogen",
            symptoms="Chlorotic spots with gray/tan centers or olive-gray velvety mold on lower leaf surfaces.",
            immediate_action="Remove lower affected leaves and improve greenhouse/row ventilation.",
            treatment_organic="Apply copper soap or Bacillus subtilis bio-fungicide.",
            treatment_chemical="Spray Chlorothalonil or Azoxystrobin per agronomic schedule.",
            prevention="Avoid wetting leaves during irrigation and rotate away from host crops.",
        )
    if "spider_mite" in norm or "mite" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Pest (Tetranychus urticae)",
            symptoms="Fine yellow stippling, bronzing, and webbing on leaf undersides in hot dry weather.",
            immediate_action="Wash leaf undersides with strong water mist and isolate infested hotspots.",
            treatment_organic="Apply insecticidal soap or horticultural neem oil covering leaf undersides.",
            treatment_chemical="Apply targeted miticide (Abamectin or Spiromesifen) if threshold exceeded.",
            prevention="Avoid drought stress and preserve natural predatory mites.",
        )
    if "haunglongbing" in norm or "citrus_greening" in norm:
        return DiseaseAdvisory(
            display_name="Citrus Greening (HLB)",
            crop="Citrus / Orange",
            pathogen_type="Bacterial (Candidatus Liberibacter)",
            symptoms="Asymmetric blotchy yellow mottling across leaf veins and stunted shoots.",
            immediate_action="Control Asian citrus psyllid vectors immediately and notify local extension.",
            treatment_organic="Apply horticultural mineral oil + neem to suppress psyllid vectors.",
            treatment_chemical="Use vector-targeted systemic insecticide per citrus extension schedule.",
            prevention="Plant certified HLB-free nursery stock and maintain aggressive psyllid monitoring.",
        )
    if "esca" in norm or "black_measles" in norm:
        return DiseaseAdvisory(
            display_name="Grape Esca (Black Measles)",
            crop="Grape",
            pathogen_type="Fungal Wood-Decay Complex",
            symptoms="Interveinal tiger-stripe chlorosis and reddish-brown necrotic bands on leaves.",
            immediate_action="Mark affected vines for trunk surgery or delayed pruning in dry weather.",
            treatment_organic="Protect pruning wounds with Trichoderma bio-paste immediately after cuts.",
            treatment_chemical="Apply registered wound-sealant fungicide on large pruning cuts.",
            prevention="Avoid pruning during wet conditions and remove dead wood from vineyard.",
        )
    if "scorch" in norm or "target_spot" in norm:
        return DiseaseAdvisory(
            display_name=pretty,
            crop=crop_part,
            pathogen_type="Fungal Foliar Pathogen",
            symptoms="Purplish-brown irregular blotches or target-like concentric necrotic spots.",
            immediate_action="Remove severely infected lower leaves and reduce overhead leaf wetness.",
            treatment_organic="Apply copper fungicide or Bacillus subtilis bio-fungicide.",
            treatment_chemical="Spray Azoxystrobin or Chlorothalonil per label interval.",
            prevention="Improve spacing, mulch soil, and rotate out of susceptible hosts.",
        )

    return DiseaseAdvisory(
        display_name=pretty,
        crop=crop_part,
        pathogen_type="Fungal / Bacterial / Stress (verify locally)",
        symptoms=f"Visual symptomatic lesions matching {pretty} patterns.",
        immediate_action="Isolate affected plants, remove heavily symptomatic leaves, and avoid overhead irrigation.",
        treatment_organic="Apply broad-spectrum bio-fungicide (Trichoderma / Bacillus subtilis) or neem extract.",
        treatment_chemical="Consult local agronomy extension for targeted fungicide/bactericide active ingredients.",
        prevention="Use resistant cultivars, balanced fertilization, and 2-3 year crop rotation.",
        is_healthy=False,
    )


def build_farmer_report(
    predicted_class: str,
    confidence: float,
    severity_pct: float,
) -> Dict[str, str]:
    """Build a structured, actionable advisory payload for farmers and field dashboards."""
    advisory = resolve_advisory(predicted_class)
    effective_severity = 0.0 if (advisory.is_healthy and severity_pct < 3.0) else severity_pct
    grade, urgency = get_severity_grade(effective_severity, is_healthy_pred=advisory.is_healthy)

    return {
        "display_name": advisory.display_name,
        "crop": advisory.crop,
        "pathogen_type": advisory.pathogen_type,
        "severity_grade": grade,
        "urgency": urgency,
        "confidence_label": f"{confidence * 100:.1f}%",
        "symptoms": advisory.symptoms,
        "immediate_action": advisory.immediate_action,
        "treatment_organic": advisory.treatment_organic,
        "treatment_chemical": advisory.treatment_chemical,
        "prevention": advisory.prevention,
        "is_healthy": "Yes" if advisory.is_healthy else "No",
    }
