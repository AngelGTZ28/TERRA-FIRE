# TERRA-FIRE Smart Solution Prototype — Environment Specification (`docs/environment.md`)

> **Reproducibility Standard:** Deterministic random seed (`RANDOM_STATE = 42`), pinned Python 3.12-slim container base images, read-only model/data volume mounts, and isolated container dependency manifests.

---

## 1. Runtime & Container Base Environments

| Component | Base Image / Runtime | Key Libraries |
| :--- | :--- | :--- |
| **Host Analytical Environment** | Python 3.10–3.14 (Windows 11 / Linux) | `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `joblib`, `shap`, `lime`, `matplotlib`, `seaborn`, `python-docx`, `latex2mathml`, `mathml2omml` |
| **Container 1 (`frontend`)** | `python:3.12-slim` | `streamlit>=1.38.0`, `httpx>=0.27.0`, `plotly>=5.22.0`, `pandas>=2.2.2`, `numpy>=1.26.4` |
| **Container 2 (`backend`)** | `python:3.12-slim` | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `pydantic>=2.9.0`, `httpx>=0.27.0`, `psycopg2-binary>=2.9.9` |
| **Container 3 (`prediction`)** | `python:3.12-slim` + `libgomp1` | `fastapi>=0.115.0`, `uvicorn>=0.30.0`, `pydantic>=2.9.0`, `scikit-learn>=1.5.0`, `joblib>=1.4.0`, `pandas>=2.2.2`, `pyarrow>=15.0.0` |
| **Container 4 (`explainability`)** | `python:3.12-slim` + `libgomp1` | `fastapi>=0.115.0`, `uvicorn>=0.30.0`, `pydantic>=2.9.0`, `scikit-learn>=1.5.0`, `shap>=0.45.0`, `lime>=0.2.0.1`, `pandas>=2.2.2`, `pyarrow>=15.0.0` |
| **Container 5 (`database`)** | `postgres:16-alpine` | PostgreSQL 16.x + `uuid-ossp` extension + `database/init.sql` |

---

## 2. Frozen Artifact Integrity Manifest

| Artifact Path | Origin Activity | Purpose in Prototype | Mount Mode |
| :--- | :---: | :--- | :---: |
| `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` | Activity 3 | Immutable 18,275 × 22 feature store & SHAP background reconstruction | Read-Only (`:ro`) |
| `models/mlp_ann_model.pkl` | Activity 7 | Primary 12D `MLPClassifier (64×32)`, `StandardScaler`, `PCA(3)`, $\tau^*=0.615$ | Read-Only (`:ro`) |
| `models/svm_rbf_model.pkl` | Activity 7 | Screening `SVC (RBF)` companion, $\tau_{\text{sens}}=0.0977$ | Read-Only (`:ro`) |
| `models/activity7_metrics_summary.json` | Activity 7 | Calibrated screening thresholds & benchmark audit metadata | Read-Only (`:ro`) |
| `models/kmeans_segmentation_model.pkl` | Activity 8 | Unsupervised `KMeans (K*=4)` & 3D PCA transformer for regime badges | Read-Only (`:ro`) |
| `models/activity10_xai_summary.json` | Activity 10 | Global SHAP/LIME attribution ranking & consistency reference ($\rho=0.9091$) | Read-Only (`:ro`) |

---

## 3. Local Virtual Environment Setup (Optional Non-Docker Development)

```bash
git clone https://github.com/AngelGTZ28/TERRA-FIRE.git
cd TERRA-FIRE
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Known Compatibility Notes

- **Scikit-Learn Pickle Version Alignment:** Models were serialized in `scikit-learn 1.8.0` and verified read-only in `1.9.1` (and `1.5+` inside `python:3.12-slim`). For TRL 6 pilot deployment, exporting models to ONNX (`skl2onnx`) is recommended to eliminate cross-version pickle warnings entirely.
- **Voxel ID Aliasing:** The immutable Parquet feature store stores nodes as `AGS_V01`–`AGS_V25`, while the operational TRL 5 UI and PostgreSQL catalog expose `AGS_VOX_01`–`AGS_VOX_25`. Both identifiers are bidirectionally normalized by `normalize_voxel_ids()` in `engine/prediction_service.py`.
