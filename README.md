# LeafCare AI — Smart Agriculture: Plant Disease Detection Using Leaf Image Processing

**LeafCare AI** is a production-ready image processing and machine learning system that identifies plant diseases from leaf images, quantifies infected leaf severity percentage, and delivers actionable agronomic treatment plans for farmers via a clean Web Dashboard, REST API, and CLI.

---

## 1. Key Capabilities

- **Two-Stage Color Segmentation Pipeline**:
  1. **Leaf ROI Isolation**: Combines Excess Green Index ($ExG = 2G - R - B$), $ExG - ExR$, HSV foliar chromaticity, Otsu thresholding, connected-component filtering, and morphological hole filling to cleanly separate the leaf from soil, shadows, or studio backgrounds.
  2. **Lesion Localization & Severity Grading**: Uses **CIELAB ($L^*a^*b^*$) chromaticity K-Means clustering** + HSV/luminance anomaly rules to segment necrotic spots, chlorotic halos, rust pustules, and powdery mildew colonies, computing exact **Infected Area %** and **Agronomic Severity Grade (0–4)**.
- **Multi-Scale Feature Extraction (286 Features)**:
  - **Color & Spatial Features**: RGB, HSV, and CIELAB moments across whole-leaf and lesion masks, 2x2 leaf quadrant color moments, Hue/$a^*$ histograms, and $ExG$/$NDI$ vegetation indices.
  - **Texture & Shape Features**: Multi-distance rotation-averaged **GLCM**, rotation-invariant **Uniform LBP** ($P=8, R=1$), **Gabor filter bank** (4 orientations $\times$ 2 scales), **Leaf-ROI HOG** (96 features), and Laplacian edge roughness.
  - **Morphological Features**: Lesion-to-leaf area ratio, lesion count, spatial dispersion, circularity, solidity, and perimeter-to-area ratio.
- **Calibrated Multi-Classifier Pipeline & Non-Leaf Validation**:
  - Benchmarks **Soft-Voting Ensemble** (`RBF-SVM + MLP + LogisticRegression` with out-of-fold Temperature Scaling), **HistGradientBoosting**, **Random Forest**, and **Extra Trees**.
  - Rejects non-leaf uploads (portraits, objects, unrelated scenes) before classification.
- **Business Interfaces**:
  - **One-Click Windows Launcher** (`LAUNCH_APP.bat`)
  - **Enterprise Web Dashboard** (`app/streamlit_app.py`)
  - **Production REST API** (`api/server.py` with `/health`, `/diseases`, `/predict`)
  - **CLI Tool** (`scripts/run_pipeline.py`)

---

## 2. Project Structure

```text
LeafCare-AI/
├── .streamlit/
│   └── config.toml                # Clean light theme configuration
├── api/
│   └── server.py                  # Flask REST API for mobile / edge / cloud integration
├── app/
│   ├── assets/leaf_icon.png       # Custom green leaf favicon & logo
│   └── streamlit_app.py           # Enterprise Farmer Dashboard & Model Analytics UI
├── artifacts/
│   ├── models/                    # Trained joblib model bundle (12.5 MB)
│   └── reports/                   # Benchmark CSVs & JSON summary
├── samples/                       # Lightweight verification leaf images for instant testing
├── scripts/
│   ├── download_datasets.py       # Downloads PlantVillage, PlantDoc, and RiceLeaf datasets
│   ├── launch.py                  # Process manager for one-click launch
│   └── run_pipeline.py            # Unified CLI (generate-demo, train, predict)
├── src/
│   └── leafcare/
│       ├── config.py              # Pipeline hyperparameters & agronomic knowledge base
│       ├── preprocessing.py       # Resize, Bilateral Filter, Gray-World WB, LAB-CLAHE
│       ├── segmentation.py        # Stage 1 Leaf ROI + Stage 2 CIELAB Lesion Segmentation
│       ├── features.py            # Color, Spatial, GLCM, LBP, Gabor, HOG & Morphology
│       ├── dataset.py             # Dataset loader + synthetic benchmark generator
│       ├── advisory.py            # Farmer severity grading & treatment plans
│       ├── models.py              # Training, CV, Temperature Scaling & Model export
│       └── inference.py           # Real-time inference + non-leaf validation gate
├── tests/
│   └── test_pipeline.py           # Automated unit & integration tests
├── LAUNCH_APP.bat                 # One-click Windows launcher
├── RUN_TESTS.bat                  # One-click automated test runner
├── LICENSE                        # MIT License
└── requirements.txt
```

---

## 3. Quickstart Guide

### One-Click Launch (Windows)
Double-click either file in Windows File Explorer:
- **`LAUNCH_APP.bat`** — Starts the Flask REST API (`localhost:8000`) and Streamlit Web Dashboard (`localhost:8501`) and opens your browser automatically.
- **`RUN_TESTS.bat`** — Runs the full automated test suite.

### Terminal Commands

1. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
2. **Download Public Datasets** (**Rice Leaf Disease**, **PlantDoc**, and **PlantVillage**):
   ```powershell
   python scripts/download_datasets.py --datasets rice_leaf plantdoc plantvillage
   ```
3. **Train / Retrain Model**:
   ```powershell
   python scripts/run_pipeline.py train --data-dir data/PlantVillage_RiceLeaf --skip-ablation
   ```
4. **Predict on a Single Image**:
   ```powershell
   python scripts/run_pipeline.py predict --input samples/Tomato___Early_blight/pv_0000.jpg --save-overlay artifacts/sample_diagnosis.png
   ```
5. **Run Automated Tests**:
   ```powershell
   python tests/test_pipeline.py
   ```

---

## 4. Uploading to GitHub

`data/` (~3 GB of raw datasets) is automatically excluded via `.gitignore`, while `samples/`, `artifacts/models/leafcare_model.joblib` (12.5 MB), and `artifacts/reports/` stay tracked so anyone cloning your repository can run it immediately.

```powershell
git init
git add .
git commit -m "Initial commit: LeafCare AI Plant Disease Detection"
git branch -M main
git remote add origin https://github.com/<your-username>/LeafCare-AI.git
git push -u origin main
```

---

**Author:** Ankan Basu
