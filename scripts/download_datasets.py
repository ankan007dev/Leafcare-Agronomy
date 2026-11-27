"""Download and organize public PlantDoc, Rice Leaf Disease, and PlantVillage datasets."""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PUBLIC_SOURCES = {
    "rice_leaf": "https://github.com/AveyBD/rice-leaf-diseases-detection/raw/master/rice-leaf.zip",
    "plantdoc": "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip",
}


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def download_rice_leaf(target_dir: Path = DATA_DIR / "RiceLeaf") -> Dict[str, int]:
    """Download and extract Rice Leaf Disease dataset into class folders."""
    tmp_zip = DATA_DIR / "_tmp_rice_leaf.zip"
    tmp_extract = DATA_DIR / "_tmp_rice_extract"
    _download_file(PUBLIC_SOURCES["rice_leaf"], tmp_zip)

    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(tmp_extract)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for img_path in tmp_extract.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
            cls_name = img_path.parent.name.strip().replace(" ", "_")
            if not cls_name.lower().startswith("rice"):
                cls_name = f"Rice___{cls_name}"
            cls_dir = target_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, cls_dir / img_path.name)
            counts[cls_name] = counts.get(cls_name, 0) + 1

    tmp_zip.unlink(missing_ok=True)
    shutil.rmtree(tmp_extract, ignore_errors=True)
    return counts


def download_plantdoc(target_dir: Path = DATA_DIR / "PlantDoc") -> Dict[str, int]:
    """Download and extract PlantDoc real-field leaf disease dataset into class folders."""
    tmp_zip = DATA_DIR / "_tmp_plantdoc.zip"
    tmp_extract = DATA_DIR / "_tmp_plantdoc_extract"
    _download_file(PUBLIC_SOURCES["plantdoc"], tmp_zip)

    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(tmp_extract)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for split_name in ("train", "test"):
        for candidate in tmp_extract.rglob(split_name):
            if not candidate.is_dir():
                continue
            for cls_dir in candidate.iterdir():
                if not cls_dir.is_dir():
                    continue
                norm_cls = cls_dir.name.strip().replace(" ", "_")
                out_cls_dir = target_dir / norm_cls
                out_cls_dir.mkdir(parents=True, exist_ok=True)
                for img_path in cls_dir.iterdir():
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                        dest_name = f"{split_name}_{img_path.name}"
                        shutil.copy2(img_path, out_cls_dir / dest_name)
                        counts[norm_cls] = counts.get(norm_cls, 0) + 1

    tmp_zip.unlink(missing_ok=True)
    shutil.rmtree(tmp_extract, ignore_errors=True)
    return counts


def download_plantvillage(
    target_dir: Path = DATA_DIR / "PlantVillage",
    max_per_class: int = 80,
) -> Dict[str, int]:
    """Download PlantVillage 38-class clean leaf dataset from HuggingFace Parquet."""
    import pandas as pd

    info_url = "https://datasets-server.huggingface.co/info?dataset=BrandonFors/Plant-Diseases-PlantVillage-Dataset"
    parquet_url = "https://huggingface.co/api/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset/parquet"

    info_resp = requests.get(info_url, timeout=30)
    info_resp.raise_for_status()
    label_names = info_resp.json()["dataset_info"]["default"]["features"]["label"]["names"]

    pq_resp = requests.get(parquet_url, timeout=30)
    pq_resp.raise_for_status()
    shard_url = pq_resp.json()["default"]["test"][0]

    tmp_pq = DATA_DIR / "_tmp_plantvillage_test.parquet"
    _download_file(shard_url, tmp_pq)

    df = pd.read_parquet(tmp_pq)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for row in df.itertuples(index=False):
        lbl_idx = int(row.label)
        raw_cls = label_names[lbl_idx]
        clean_cls = raw_cls.replace(" ", "_").replace(",", "")
        cur_count = counts.get(clean_cls, 0)
        if cur_count >= max_per_class:
            continue

        img_entry = row.image
        img_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
        if not img_bytes:
            continue

        cls_dir = target_dir / clean_cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        out_file = cls_dir / f"pv_{cur_count:04d}.jpg"
        out_file.write_bytes(img_bytes)
        counts[clean_cls] = cur_count + 1

    tmp_pq.unlink(missing_ok=True)
    return counts


def build_combined_real_dataset(
    sources: list[Path],
    output_dir: Path = DATA_DIR / "Real_Plant_Diseases",
) -> Dict[str, int]:
    """Merge multiple downloaded datasets into one unified directory-per-class dataset."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for src_root in sources:
        if not src_root.exists():
            continue
        for cls_dir in sorted(src_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            out_cls = output_dir / cls_dir.name
            out_cls.mkdir(parents=True, exist_ok=True)
            for idx, img_path in enumerate(sorted(cls_dir.iterdir())):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    shutil.copy2(img_path, out_cls / f"{src_root.name}_{idx:04d}{img_path.suffix.lower()}")
                    counts[cls_dir.name] = counts.get(cls_dir.name, 0) + 1
    return counts


def build_unified_all_crops(
    output_dir: Path = DATA_DIR / "All_Crop_Diseases",
) -> Dict[str, int]:
    """Unify PlantVillage + PlantDoc + RiceLeaf into aligned crop-disease folders.

    Merging real internet/field PlantDoc leaves into the matching PlantVillage crop-disease
    classes prevents the classifier from associating internet camera textures exclusively
    with RiceLeaf.
    """
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plantdoc_to_canonical = {
        "Apple_Scab_Leaf": "Apple___Apple_scab",
        "Apple_leaf": "Apple___healthy",
        "Apple_rust_leaf": "Apple___Cedar_apple_rust",
        "Bell_pepper_leaf": "Pepper_bell___healthy",
        "Bell_pepper_leaf_spot": "Pepper_bell___Bacterial_spot",
        "Blueberry_leaf": "Blueberry___healthy",
        "Cherry_leaf": "Cherry_(including_sour)___healthy",
        "Corn_Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
        "Corn_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_rust_leaf": "Corn_(maize)___Common_rust_",
        "Peach_leaf": "Peach___healthy",
        "Potato_leaf_early_blight": "Potato___Early_blight",
        "Potato_leaf_late_blight": "Potato___Late_blight",
        "Raspberry_leaf": "Raspberry___healthy",
        "Soyabean_leaf": "Soybean___healthy",
        "Squash_Powdery_mildew_leaf": "Squash___Powdery_mildew",
        "Strawberry_leaf": "Strawberry___healthy",
        "Tomato_Early_blight_leaf": "Tomato___Early_blight",
        "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
        "Tomato_leaf": "Tomato___healthy",
        "Tomato_leaf_bacterial_spot": "Tomato___Bacterial_spot",
        "Tomato_leaf_late_blight": "Tomato___Late_blight",
        "Tomato_leaf_mosaic_virus": "Tomato___Tomato_mosaic_virus",
        "Tomato_leaf_yellow_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato_mold_leaf": "Tomato___Leaf_Mold",
        "grape_leaf": "Grape___healthy",
        "grape_leaf_black_rot": "Grape___Black_rot",
    }

    counts: Dict[str, int] = {}

    def _copy_folder(src_dir: Path, dst_cls: str, prefix: str, cap: int = 120) -> None:
        if not src_dir.exists():
            return
        out_cls = output_dir / dst_cls
        out_cls.mkdir(parents=True, exist_ok=True)
        imgs = [p for p in sorted(src_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        for idx, p in enumerate(imgs[:cap]):
            shutil.copy2(p, out_cls / f"{prefix}_{idx:04d}{p.suffix.lower()}")
            counts[dst_cls] = counts.get(dst_cls, 0) + 1

    pv_dir = DATA_DIR / "PlantVillage"
    if pv_dir.exists():
        for cdir in sorted(pv_dir.iterdir()):
            if cdir.is_dir():
                _copy_folder(cdir, cdir.name, "pv", cap=80)

    pd_dir = DATA_DIR / "PlantDoc"
    if pd_dir.exists():
        for src_cls, canon_cls in plantdoc_to_canonical.items():
            _copy_folder(pd_dir / src_cls, canon_cls, f"pd_{src_cls[:6]}", cap=120)

    rice_dir = DATA_DIR / "RiceLeaf"
    if rice_dir.exists():
        for cdir in sorted(rice_dir.iterdir()):
            if cdir.is_dir():
                _copy_folder(cdir, cdir.name, "rice", cap=120)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public plant disease datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["rice_leaf", "plantdoc", "plantvillage"],
        choices=["rice_leaf", "plantdoc", "plantvillage"],
        help="Which public datasets to fetch",
    )
    parser.add_argument(
        "--plantvillage-max-per-class",
        type=int,
        default=80,
        help="Maximum images per PlantVillage class to extract",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge downloaded datasets into data/Real_Plant_Diseases",
    )
    args = parser.parse_args()

    downloaded_dirs = []
    if "rice_leaf" in args.datasets:
        c_rice = download_rice_leaf()
        print("RiceLeaf classes:", c_rice)
        downloaded_dirs.append(DATA_DIR / "RiceLeaf")

    if "plantdoc" in args.datasets:
        c_doc = download_plantdoc()
        print(f"PlantDoc classes ({len(c_doc)} total, {sum(c_doc.values())} images)")
        downloaded_dirs.append(DATA_DIR / "PlantDoc")

    if "plantvillage" in args.datasets:
        c_pv = download_plantvillage(max_per_class=args.plantvillage_max_per_class)
        print(f"PlantVillage classes ({len(c_pv)} total, {sum(c_pv.values())} images)")
        downloaded_dirs.append(DATA_DIR / "PlantVillage")

    if args.merge and downloaded_dirs:
        merged = build_combined_real_dataset(downloaded_dirs)
        print(f"Merged dataset ready at {DATA_DIR / 'Real_Plant_Diseases'}: {len(merged)} classes, {sum(merged.values())} images")


if __name__ == "__main__":
    main()
