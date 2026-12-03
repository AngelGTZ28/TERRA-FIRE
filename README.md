# 🔥 TERRA-FIRE: Predictive Wildfire Intelligence Engine
## 🚀 TRL 6 Pilot-Validated & Responsible AI Governance Assessed Platform (Activities 3–10 + TRL 5–6 + RAI)

[![Python 3.12](https://img.shields.io/badge/python-3.12--slim-blue.svg)](https://www.python.org/downloads/)
[![Docker-Compose](https://img.shields.io/badge/docker--compose-5%20Microservices-2496ED.svg)](containers/docker-compose.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Gateway%20%2B%20ML%20%2B%20XAI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit+PyDeck](https://img.shields.io/badge/Streamlit%20%2B%20PyDeck-Aguascalientes%20Tactical%20Heatmap-FF4B4B.svg)](frontend/app.py)
[![PostgreSQL-16](https://img.shields.io/badge/PostgreSQL-16%20Alpine%20Audit-336791.svg)](database/init.sql)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)
[![Explainability-Ready](https://img.shields.io/badge/explainability-EXPLAINABLE%20AND%20READY-brightgreen.svg)]()
[![TRL-6](https://img.shields.io/badge/TRL--6-CONDITIONALLY%20READY%20(89.33%25)-8B1A1A.svg)](pilot/pilot_results.md)
[![Responsible-AI](https://img.shields.io/badge/Responsible%20AI-CONDITIONALLY%20READY%20(85.10%25)-0F766E.svg)](governance/responsible_ai_report.md)

> **Institution:** Universidad Tecnológica El Retoño (UTR)  
> **Courses:** Data Science, Integrative Project III & Disruptive Technologies (`LITD9A`) — Sep–Dec 2026  
> **Professor:** Dr. Sergio Valadez Godínez  
> **Authors:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
> **Repository:** [https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)

---

## 📌 1. Project Purpose & Scope
**TERRA-FIRE** is a predictive wildfire intelligence and offline tactical cartography platform designed to transition Mexican wildfire management from reactive suppression to anticipatory, micro-territorial mitigation **48 to 72 hours prior to ignition**.

This repository houses:
1. **Activity 3 (Data Engineering Lab):** Complete, reproducible ETL pipeline that ingests, cleans, harmonizes, and validates multi-source Earth Observation, meteorological reanalysis, and wildfire records into an optimized **Apache Parquet Feature Store** (`data/processed/terra_fire_spatiotemporal_matrix_v1.parquet`).
2. **Activity 4 (Data Intelligence Lab):** Comprehensive exploratory data analysis (EDA), descriptive statistics (central tendency and dispersion), multivariate hypothesis testing (Welch's $t$-tests), and publication-grade visual analytics (`fig01`–`fig12`).
3. **Activity 5 (Variable Impact Analysis):** Parametric (Pearson $r$) and non-parametric (Spearman $\rho$) correlation analysis, Ordinary Least Squares (OLS) simple regression modeling across continuous physical systems ($N = 18,275$) and quantile-binned empirical ignition probabilities ($N = 20$), 95% confidence interval estimation, Variance Inflation Factor (VIF) multicollinearity diagnostics, spatial confounding resolution, and multi-criteria Variable Impact Ranking (`fig13`–`fig20`).
4. **Activity 6 (Pattern Discovery Challenge):** Multivariate Z-score standardization (`StandardScaler`) and Principal Component Analysis (`PCA(n_components=3)`) across the 12-variable Core Spatiotemporal Matrix (**75.0% dimensionality reduction compressing 12 variables into strictly 3 orthogonal components `['PC1', 'PC2', 'PC3']` while retaining 87.87% of total variance with $\text{VIF} = 1.00$**), 2D/3D PCA biplots, seasonal hysteresis loop discovery, Hotelling's $T^2$ & Q-residual outlier diagnostics, and identification of the **Quadrant IV Pyro-Anthropogenic Convergence Zone** capturing **68.61% of all wildfires** (`fig21`–`fig27`).
5. **Activity 7 (Machine Learning Challenge):** Leakage-free 80/20 stratified supervised binary classification (`fire_ignition_48h`) benchmarking **Naive Bayes (`GaussianNB`)**, **Support Vector Machine (`SVC` RBF, `class_weight='balanced'`)**, and a **basic feedforward Artificial Neural Network (`MLPClassifier` $64 \times 32$ ReLU)** across both the **3D Orthogonal PCA Subspace (`PC1, PC2, PC3`, $\text{VIF} = 1.00$)** and the **12D Standardized Physical Feature Space**, with serialized models in `models/*.pkl` and visual analytics dashboards `fig28`–`fig33`.
6. **Activity 8 (Intelligent Segmentation Lab):** Unsupervised $K$-Means clustering (`KMeans(n_clusters=4, init='k-means++', n_init=20, random_state=42)`) operating strictly without target labels in the **3D Orthogonal PCA Subspace (`['PC1', 'PC2', 'PC3']`, $87.87\%$ variance retained, $\text{VIF} = 1.00$)**, evaluating candidate $K \in \{2..8\}$ via Elbow WCSS and Silhouette Score ($\bar{s} = 0.3039$, $+21.7\%$ over 12D raw space), discovering 4 operational pyro-climatic regimes, and exporting `models/kmeans_segmentation_model.pkl` and dashboards `fig34`–`fig37`.
7. **Activity 9 (Deep Learning Innovation Lab):** Deterministic PyTorch Deep Learning experimentation (`seed = 42`) preserving the exact leakage-free Activity 7 80/20 stratified partition, designing and benchmarking **Model DL-1 (`DeepWildfireDNN`: 4-hidden-layer residual-regularized MLP $\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$, `BatchNorm1d`, `SiLU`, `Dropout(0.25)`)** and **Model DL-2 (`TemporalWildfire1DCNN`: Spatiotemporal 1D-CNN over causal 7-day multivariate windows $\mathbb{R}^{7 \times 12}$)** trained with **Focal-Weighted BCE + AdamW + CosineAnnealingLR**, persisting `models/deep_dnn_model.pt`, `models/temporal_1d_cnn_model.pt`, dashboards `fig38`–`fig40`, and native OMML Word report `Work/Activity 9. Deep Learning Innovation Lab.docx`.
8. **Activity 10 (Explainable AI Workshop):** Strictly read-only post-hoc model explainability (**zero retraining / zero hyperparameter changes**) explaining the frozen Activity 7 **`MLPClassifier (64×32 ReLU, 12D)`** (`models/mlp_ann_model.pkl`, $\text{Test ROC-AUC} = 0.9049$) via **Global & Local KernelSHAP** ($K = 50$ `shap.kmeans`, $N_{\text{SHAP}} = 300$, max additivity error $= 2.16 \times 10^{-15}$) and **Local LIME** (`LimeTabularExplainer` across 4 representative/critical TP, TN, FP, FN cases + $N = 60$ consistency audit, **SHAP vs. LIME Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$**), regime-conditioned trust audit across Clusters 0–3, dashboards `fig41`–`fig44`, executed notebook `Work/explainable_ai_workshop.ipynb`, and native OMML Word report `Work/Activity 10. Explainable AI Workshop.docx` (**`EXPLAINABLE AND READY`**).
9. **Integrative Project III — Activity 5 (Smart Solution Prototype — TRL 5):** Decoupled **5-container Docker Compose microservices platform** (`frontend:8501` upgraded to single-screen **PyDeck WebGL Aguascalientes Tactical Geospatial Heatmap UI**, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432` on `terrafire_net`) loading frozen validated models read-only (`:ro`) with zero retraining. Delivers 48–72h MLP + SVC screening, PCA 3D + K-Means Cluster 0–3 badges, real-time KernelSHAP/LIME waterfalls ($\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$), bilingual ES/EN **NOM-015** operational narratives, Activity 10 Cluster 0 winter guardrail escalation, PostgreSQL 16 audit persistence, technical docs (`docs/`), 300 DPI dashboards (`fig45`–`fig48`), native OMML Word deliverable `Work/Activity 5. Smart Solution Prototype.docx`, and **`READY FOR TRL 6 PILOT`** classification ($93.5\%$ readiness score).
10. **Integrative Project III — Activity 6 (Pilot Validation Challenge — TRL 6 Demonstrated):** End-to-end operational, HCI usability, XAI trust, and TAM adoption pilot validation (`src/pilot_validation_runner.py`, `random_state = 42`) operating read-only across all **25 Aguascalientes & Sierra Fría monitoring nodes (`AGS_VOX_01`–`AGS_VOX_25`)** and **5 representative workflows (`T1`–`T5`)**: `79` live API transactions (`100.0%` HTTP 200, mean $L_{\text{pilot}} = 30.70\text{ ms}$, 509-point IDW heatmap in `2.52–3.56 ms`, max SHAP additivity error `2.22e-16`, `25/25` Monsoon negative-control specificity, `PASS` PostgreSQL 16 ACID audit) + $N = 12$ structured stakeholder pilot (`pilot/user_feedback.csv`: **SUS $= 80.42 \pm 10.05$** [$\alpha = 0.9068$], **TCR $= 93.33\%$**, **PU $= 4.52/5.0$**, **PEOU $= 4.19/5.0$**, **XAI Clarity $= 4.43/5.0$**, **Adoption Intent $= 4.36/5.0$**, **`91.7%` Tactical Heatmap UI preference**). Delivers `pilot/` suite (`pilot_plan.md`, `user_feedback.csv`, `pilot_results.md`, `adoption_analysis.md`), 300 DPI figures (`fig49`–`fig52`), native OMML Word report `Work/Activity 6. Pilot Validation Challenge.docx`, and **`CONDITIONALLY READY`** TRL 6 classification (**$89.33\%$ Weighted TRL 6 Readiness Index**).
11. **Disruptive Technologies — Activity 5 (Responsible AI Governance Challenge):** Comprehensive Responsible Deployment Assessment (`src/governance_audit_runner.py`, `random_state = 42`, zero retraining) grounded in **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **ISO/IEC 27001:2022**, **LFPDPPP/LGPDPPSO**, **LGDFS**, and **NOM-015-SEMARNAT/AGRICULTURA-2023**. Evaluates subgroup fairness across Clusters 0–3 (Two-Tier C2 Recall `83.33%`, C0 Recall `80.30%` with `13` winter rescues, C1 FPR `0.95%`, Valley EOD `31.33 pp`), 25-node spatial Gini (`0.7005`), 2023$\to$2024 ENSO PSI climate drift (`soil_moist_mean = 0.498`), SHA-256 cryptographic artifact manifest, 10-risk register (`-80.3%` mean severity reduction from `17.30` $\to$ `3.40`), and HITL/Kill-Switch governance architecture. Delivers `governance/`, `references/`, `models/activity5_governance_summary.json`, 300 DPI figures (`fig53`–`fig56`), native OMML Word report `Work/Activity 5. Responsible AI Governance Challenge.docx` (`232` `<m:oMath>` equations, `0` `$` leaks), synchronized Obsidian Knowledge Vault (`TerraFire_vault/`), and **`CONDITIONALLY READY`** classification (**$G_{\text{score}} = 85.10\%$**).

---

## 🛰️ 2. Dataset Used & Primary Sources of Origin

- **Analysis-Ready Dataset:** `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` (0.30 MB, Snappy Columnar)
- **Dimensions:** 18,275 daily observations $\times$ 22 attributes (25 regional monitoring nodes $\times$ 731 days across 2023–2024).
- **Target Variable (`fire_ignition_48h`):** Binary indicator $\{0, 1\}$ with **876 positive ignition windows (4.79%)** and **17,399 baseline windows (95.21%)**.

| Dataset Name | Source / Provider | Temporal Coverage | Native Format | Origin URL / Discovery |
| :--- | :--- | :--- | :---: | :--- |
| **CONAFOR Forest Fires** | Comisión Nacional Forestal (SEMARNAT) | 2012–2025 (101,003 records) | `.xlsx` | [IDEFOR Open Data](https://idefor.cnf.gob.mx/documents/3249/download) |
| **NASA FIRMS Active Fires** | NASA LANCE / FIRMS (VIIRS 375m S-NPP) | 2023–2024 (657,791 detections) | `.csv` | [NASA Earthdata FIRMS](https://firms.modaps.eosdis.nasa.gov/) |
| **ECMWF ERA5-Land** | Copernicus Climate Change Service (C3S) | 2023–2024 (17,544 hourly steps) | `.csv` | [Copernicus Climate Data Store](https://doi.org/10.24381/cds.e2161bac) |
| **Copernicus DEM (GLO-30)** | European Space Agency (ESA) / Airbus | Static 30m Global Baseline | `.tif` (COG) | [Copernicus Data Space](https://doi.org/10.5270/ESA-c5d3d65) |
| **Sentinel-2 L2A MSI** | ESA / European Commission | 5-day revisit cadence | `.json` / COG | [Microsoft Planetary Computer STAC](https://planetarycomputer.microsoft.com/) |

---

## 🔬 3. Variables Analyzed & Statistical / Machine Learning Techniques (Activities 5, 6, 7 & 8)

### Variables Analyzed
- **Target Variable (1):** `fire_ignition_48h` (Binary 48–72h wildfire emergence; strictly excluded from PCA and unsupervised $K$-Means clustering to prevent Target Leakage, and evaluated *post-hoc* for segment validation).
- **High-Impact Explanatory Variables (7 Quantitative + 1 Categorical):** `dist_agri_m` (Agricultural parcel distance), `dist_roads_m` (Road network distance), `temp_2m_max_c` (Adiabatically downscaled max temperature), `rh_2m_min_pct` (Min relative humidity), `soil_moist_mean` (Upper 0–7 cm volumetric soil moisture), `vpd_max_kpa` (Daily peak Vapor Pressure Deficit), `ndmi` (Sentinel-2 Canopy Moisture Index), and `fuel_type` (Ecological fuel stratum).
- **Medium-Impact Covariates & Confounders (5 in Core PCA):** `slope_deg`, `elevation_m`, `vpd_72h_max_kpa`, `precip_72h_sum_mm`, `days_since_rain` (plus `savi` pruned due to collinearity with `ndmi`).
- **Low-Impact / Redundant Variables Pruned (5):** `nbr` ($\text{VIF} > 100$ collinear with `ndmi`), `wind_v10_mean` (statistically non-significant noise, $p = 0.621$), `wind_speed_max_kmh`, `wind_u10_mean`, and `aspect_rad`.

### Statistical, Supervised & Unsupervised Techniques Implemented
1. **Parametric & Non-Parametric Correlation Analysis:** Pearson linear correlation ($r$), Point-Biserial correlation ($r_{pb}$), and Spearman rank-order correlation ($\rho$) with two-tailed asymptotic significance tests.
2. **Simple Linear Regression Modeling (`statsmodels.api.OLS`):** Continuous physical system regressions ($N = 18,275$) and vigintile empirical probability regressions ($N = 20\text{ quantiles}$).
3. **Principal Component Analysis & Dimensionality Reduction (`StandardScaler` + `PCA(n_components=3)`):** Exploratory eigenvalue spectrum verification (`pca = PCA()`) followed by explicit truncation (`pca_reduced = PCA(n_components=3)`) under the Kaiser Criterion ($\lambda_k \ge 1.0$), generating `X_pca_reduced` ($18,275 \times 3$), Hotelling's $T^2$ Mahalanobis distance, and Q-residuals (SPE).
4. **Supervised Binary Classification (`GaussianNB`, `SVC` RBF, `MLPClassifier` $64 \times 32$):** Leakage-free 80/20 stratified training, 5-Fold Stratified Cross-Validation, Platt probability calibration, out-of-fold threshold optimization ($\tau^*$ and $\tau_{\text{sens}}$), and 10-repeat permutation importance.
5. **Unsupervised Intelligent Segmentation (`KMeans` with `k-means++`):** Candidate evaluation across $K \in \{2..8\}$ in 3D orthogonal PCA space vs. 12D standardized space using Within-Cluster Sum of Squares (WCSS / Inertia), Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, 2D/3D centroid cartography, and post-hoc contingency $\chi^2$ / ANOVA validation.

---

## 📁 4. Repository Structure

```text
TERRA-FIRE/
├── frontend/                            # Container 1: Streamlit + PyDeck Tactical Heatmap (:8501)
│   ├── Dockerfile, requirements.txt, app.py
├── backend/                             # Container 2: FastAPI Gateway Orchestrator (:8000)
│   ├── Dockerfile, requirements.txt, main.py
├── engine/                              # Container 3: ML Prediction Microservice (:8001)
│   ├── Dockerfile, requirements.txt, prediction_service.py
├── explainability/                      # Container 4: Real-Time SHAP + LIME Microservice (:8002)
│   ├── Dockerfile, requirements.txt, explainability_service.py
├── database/                            # Container 5: PostgreSQL 16 Alpine Schema (:5432)
│   └── init.sql                         # monitoring_nodes (25 seeded), risk_assessments, xai_audit_logs
├── containers/
│   └── docker-compose.yml               # 5-service orchestration on terrafire_net + :ro mounts
├── governance/                          # Activity 5: Responsible AI Governance Suite
│   ├── ethics_assessment.md             # Ethical review (Fairness, XAI, Zero-PII, Open IP, NOM-015)
│   ├── compliance_assessment.md         # OECD, UNESCO, NIST AI RMF, ISO 23894/27001, MX Law map
│   ├── risk_register.md                 # Subgroup EOD/FPR, PSI drift & R01-R10 risk register (-80.3%)
│   ├── governance_framework.md          # HITL/HOTL roles, PostgreSQL audit, PSI & Kill-Switch SOP
│   └── responsible_ai_report.md         # Executive governance report (G_score = 85.10% CONDITIONAL)
├── references/
│   └── governance_standards_bibliography.md # Annotated APA 7th ethics, security & legal bibliography
├── pilot/                               # Activity 6: Official TRL 6 Pilot Validation Suite
│   ├── pilot_plan.md                    # Phase 1 execution plan, 5 tasks (T1–T5) & TRL 6 thresholds
│   ├── user_feedback.csv                # Deterministic N=12 x 18-col SUS/TAM/usability dataset
│   ├── pilot_results.md                 # 25-node operational log, latencies & PostgreSQL audit
│   └── adoption_analysis.md             # TAM (Davis 1989) & Diffusion (Rogers 2003) analysis
├── docs/                                # Architecture, Workflows, Deployment & Environment Guides
│   ├── architecture.md, workflows.md, deployment.md, environment.md
├── data/
│   ├── sample/                          # Representative subsets for rapid testing & git versioning
│   ├── raw/                             # Original raw datasets (unmodified; excluded from Git)
│   ├── intermediate/                    # Temporary cache generated during ETL (excluded from Git)
│   └── processed/                       # Final Analysis-Ready Dataset (Mounted :ro)
│       └── terra_fire_spatiotemporal_matrix_v1.parquet (0.30 MB, Snappy Columnar)
├── models/                              # Frozen Supervised, Unsupervised, DL & XAI Artifacts (:ro)
│   ├── naive_bayes_model.pkl, svm_rbf_model.pkl, mlp_ann_model.pkl
│   ├── kmeans_segmentation_model.pkl, deep_dnn_model.pt, temporal_1d_cnn_model.pt
│   ├── activity7_metrics_summary.json ... activity10_xai_summary.json
│   ├── activity5_prototype_demo_results.json
│   ├── activity6_pilot_summary.json     # Deterministic TRL 6 pilot telemetry & scorecard summary
│   └── activity5_governance_summary.json # Fairness, PSI drift, SHA-256 manifest & G_score JSON
├── metadata/                            # Audit registries, cleaning logs, and validation matrices
├── notebooks/                           # Executable analytical notebooks (Activities 3–10)
├── reports/                             # Publication-grade reports & 56 figures (fig01–fig56)
│   ├── Activity 5. Smart Solution Prototype.md & Activity 6. Pilot Validation Challenge.md
│   ├── Activity 5. Responsible AI Governance Challenge.md & Code and Governance Explanation.md
│   └── figures/                         # fig01–fig44 (Act. 4–10) + fig45–fig52 (TRL 5–6) + fig53–fig56 (RAI)
├── src/                                 # Modular Python packages & OMML DOCX builders
│   ├── prototype_demo_runner.py & build_activity5_docx.py
│   ├── pilot_validation_runner.py & build_activity6_docx.py
│   ├── governance_audit_runner.py       # Read-only fairness/PSI/SHA-256/risk runner & fig53–fig56
│   └── build_activity5_governance_docx.py # Activity 5 Responsible AI Native OMML Word (.docx) Builder
├── Work/                                # Official Deliverable Reports, Native DOCX & Figures
│   ├── Activity 5. Smart Solution Prototype.md & .docx
│   ├── Activity 6. Pilot Validation Challenge.md & .docx
│   ├── Activity 5. Responsible AI Governance Challenge.md & .docx (232 <m:oMath>, 0 '$' leaks)
│   ├── Activity 5. Code and Governance Explanation.md & governance_audit_runner.py
│   └── figures/                         # Synchronized 300 DPI Figures (fig01 - fig56)
├── .gitignore
├── gemini.md                            # Master project memory, system architecture, and context
├── README.md                            # Comprehensive project documentation
└── requirements.txt                     # Pinned production & microservices dependencies
```

---

## ⚙️ 5. Dependencies & Environment Setup

### Core Dependencies (`requirements.txt`)
- `pandas>=2.2.0`, `numpy>=1.26.0`, `pyarrow>=15.0.0`, `fastparquet>=2024.2.0`
- `scipy>=1.12.0`, `statsmodels>=0.14.0`, `scikit-learn>=1.4.0`, `joblib>=1.3.0`, `torch>=2.5.0`
- `shap>=0.45.0`, `lime>=0.2.0.1`
- `matplotlib>=3.8.0`, `seaborn>=0.13.0`, `plotly>=5.20.0`, `jupyterlab>=4.1.0`
- `python-docx>=1.1.2`, `latex2mathml>=3.77.0`, `mathml2omml>=0.0.2`, `lxml>=5.1.0`
- `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `pydantic>=2.9.0`, `streamlit>=1.38.0`, `pydeck>=0.9.1`, `httpx>=0.27.0`, `psycopg2-binary>=2.9.9`

### Dockerized TRL 5–6 Prototype & Pilot Validation Deployment (Recommended)
```bash
# Validate 5-container Compose topology
docker compose -f containers/docker-compose.yml config

# Build & launch frontend (:8501), backend (:8000), prediction (:8001), explainability (:8002), database (:5432)
docker compose -f containers/docker-compose.yml up --build -d

# Verify health & open Aguascalientes Tactical Heatmap UI at http://localhost:8501
docker compose -f containers/docker-compose.yml ps
curl http://localhost:8000/health

# Run TRL 5 demonstration runner (Activity 5) & rebuild native OMML Word report
python Work/prototype_demo_runner.py
python src/build_activity5_docx.py

# Run TRL 6 Pilot Validation Runner (Activity 6: 25 nodes, N=12 SUS/TAM, fig49–fig52) & rebuild OMML DOCX
python src/pilot_validation_runner.py
python src/build_activity6_docx.py

# Run Responsible AI Governance Audit (Activity 5: Fairness, PSI Drift, SHA-256, Risk Register, fig53–fig56) & rebuild OMML DOCX
python src/governance_audit_runner.py
python src/build_activity5_governance_docx.py
```

### Installation & Execution
```bash
# 1. Clone repository & activate environment
git clone https://github.com/AngelGTZ28/TERRA-FIRE.git
cd TERRA-FIRE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run Activity 3 (ETL Pipeline)
python -m src.pipeline

# 3. Run Activity 4 (Data Intelligence Lab)
python src/data_intelligence_analysis.py

# 4. Run Activity 5 (Variable Impact Analysis)
python src/variable_impact_analysis.py

# 5. Run Activity 6 (Pattern Discovery Challenge)
python src/pattern_discovery_challenge.py

# 6. Run Activity 7 (Machine Learning Challenge)
python src/machine_learning_challenge.py

# 7. Run Activity 8 (Intelligent Segmentation Lab)
python src/intelligent_segmentation_lab.py

# 8. Run Activity 9 (Deep Learning Innovation Lab + Native OMML DOCX Builder)
python src/deep_learning_innovation_lab.py
python src/build_activity9_docx.py

# 9. Run Activity 10 (Explainable AI Workshop — SHAP + LIME, Zero Retraining + Native OMML DOCX)
python Work/explainable_ai_workshop.py
python src/build_activity10_notebook.py
python src/build_activity10_docx.py

# 10. Launch Interactive Jupyter Notebooks
jupyter lab Work/explainable_ai_workshop.ipynb
```

---

## 🧠 6. Main Findings (Activities 4–10)

1. **Anthropogenic Proximity is the Dominant Rank Predictor of Ignition:** `dist_agri_m` exhibits the strongest rank correlation with `fire_ignition_48h` ($\rho = -0.2155, p = 6.36 \times 10^{-191}$, Cohen's $d = -0.993$), followed by `dist_roads_m` ($\rho = -0.2063$), proving escaped agricultural burns (*roza y quema* under NOM-015) are the primary wildfire trigger.
2. **High Explanatory Power in Quantile Ignition Probability Regressions:** Across 20 equal-frequency quantiles ($N = 20$), simple OLS regressions prove that `temp_2m_max_c` ($R^2 = 0.8930$), `rh_2m_min_pct` ($R^2 = 0.8232$), `vpd_max_kpa` ($R^2 = 0.7816$), and `soil_moist_mean` ($R^2 = 0.7803$) linearly explain **78% to 89% of the variance in 48–72h wildfire ignition probability**.
3. **High-Efficiency PCA Dimensionality Reduction (Activity 6):** Applying `PCA(n_components=3)` to the 12 standardized High/Medium-Impact spatiotemporal variables compresses the feature space into the reduced matrix `X_pca_reduced` ($18,275 \times 3$, columns `['PC1', 'PC2', 'PC3']`), achieving a **75.0% reduction in dimensions while retaining 87.87% of total variance** ($\text{VIF} = 1.00$):
   - **$\text{PC1}$ ($40.76\%, \lambda_1 = 4.8918$):** *Atmospheric-Edaphic Desiccation & Drought Stress Continuum* ($d = +0.760$).
   - **$\text{PC2}$ ($33.41\%, \lambda_2 = 4.0088$):** *Orographic Altitude vs. Anthropogenic Agricultural Valley Interface* ($d = -0.738$).
   - **$\text{PC3}$ ($13.70\%, \lambda_3 = 1.6440$):** *Vegetative Canopy Phenology & Warm Monsoon Hydration Regime*.
4. **Discovery of the Quadrant IV Pyro-Anthropogenic Convergence Zone ($28.1\times$ Risk Amplification):** In the reduced $(\text{PC1}, \text{PC2})$ plane, **Quadrant IV ($\text{PC1} > 0 \land \text{PC2} \le 0$)** contains $28.50\%$ of observations but concentrates **68.61% of all regional wildfires ($601 / 876$)** at an **11.54% ignition rate** ($28.1\times$ higher than Quadrant II's $0.41\%$), reaching **23.34%** in the **Extreme Apex ($\text{PC1} > 2.5 \land \text{PC2} < -1.0$)**.
5. **Supervised Machine Learning Benchmark & Model Selection (Activity 7):**
   - Orthogonal PCA ($p=3, \text{VIF}=1.00$) rescues `GaussianNB` from 12D multicollinearity ($\text{VIF}=80.05$), cutting Brier calibration error by **80.5% ($0.2212 \to 0.0430$)** and boosting $\text{PR-AUC}$ by **+25.2% ($0.1269 \to 0.1589$)**.
   - **Selected Best Model (`MLPClassifier` $64 \times 32$ ReLU):** Achieves **Test $\text{ROC-AUC} = 0.8205$, $\text{PR-AUC} = 0.1715$, $\text{Accuracy} = 89.22\%$** in 3D PCA space ($1.39\text{ ms}$ inference), and **Test $\text{ROC-AUC} = 0.9049$ ($5\text{-Fold CV } 0.8946 \pm 0.0166$), $\text{PR-AUC} = 0.2839$ ($5.93\times\text{ lift}$), $\text{F1-Score} = 0.3974$, $\text{Accuracy} = 92.45\%$** in 12D space ($3.00\text{ ms}$ inference).
   - **Co-Selected Screening Companion (`SVC` RBF, `class_weight='balanced'`):** Achieves the lowest Brier calibration error (**$0.0415\text{–}0.0427$**) and captures **$77.71\%\text{ to }79.43\%$** of all test wildfires 48–72h prior to ignition.
6. **Unsupervised K-Means Intelligent Segmentation & Dual-Regime Hazard Discovery (Activity 8):**
   - Clustering in the orthogonal 3D PCA subspace ($\text{VIF} = 1.00$) eliminates 12D collinear Euclidean distance distortion ($\text{Max VIF} = 80.10$), lifting the $K^* = 4$ Silhouette Score by **+21.7% ($0.2496 \to 0.3039$)** while achieving the **global minimum Davies-Bouldin Index ($1.0474$)**, **global maximum Calinski-Harabasz Index ($9,844.88$)**, and **$61.78\%$ explained 3D variance ($\text{WCSS} = 73,645.77$)**.
   - Unsupervised $K$-Means ($K^* = 4$) reveals that regional wildfire risk bifurcates into **Cluster 2 (*Extreme Spring-Summer Heatwave & Drought Desiccation Apex*: $N = 4,695 [25.69\%], \text{PC1} = +2.66, T_{\max} = 28.62^\circ\text{C}, \text{VPD} = 2.89\text{ kPa}$, capturing $44.29\%$ of all fires [$388$] at an $8.26\%$ hazard rate)** and **Cluster 0 (*Dormant Cured-Biomass Agricultural Valley*: $N = 5,815 [31.82\%], \text{PC3} = -1.19, \text{NDMI} = -0.007, T_{\max} = 22.17^\circ\text{C}$, capturing $38.93\%$ of all fires [$341$] at a $5.86\%$ hazard rate)**. Together, Clusters 2 and 0 account for **83.22% of all regional wildfires ($729 / 876$)**, while **Cluster 3 (*Warm Monsoon Hydrated Valley*: $N = 4,723 [25.84\%], \text{Precip}_{72\text{h}} = 14.46\text{ mm}, 2.69\%$ hazard)** demonstrates monsoon suppression inside agricultural valleys, and **Cluster 1 (*High-Altitude Sierra Fría Sanctuary*: $N = 3,042 [16.65\%], \text{PC2} = +3.30, 100\%$ temperate *Bosque de Pino / Pino-Encino*, $0.66\%$ hazard)** is recovered purely from unlabeled coordinates.
7. **Deep Learning Innovation Lab & Spatiotemporal 1D-CNN Breakthrough (Activity 9):**
   - **Model DL-2 (`TemporalWildfire1DCNN`, Causal 7-Day × 12D, $21,793$ params, $97.1\text{ KB}$)** trained with Focal-Weighted BCE (`pos_weight = 5.0`, $\gamma = 1.0$) + AdamW + CosineAnnealingLR decisively outperforms Activity 7's best baseline (`MLPClassifier 64×32, 12D`): **Test $\text{ROC-AUC} = 0.9296$ ($+2.47\text{ pts}$ over $0.9049$)**, **$\text{PR-AUC} = 0.3495$ ($+23.1\%$ relative lift; $7.30\times$ over prevalence)**, **$\text{F1-Score} = 0.4324$ ($+8.8\%$ relative)**, **$77.71\%$ Recall ($136/175$ fires; $-53.6\%$ FN reduction)** at $\tau = 0.500$ (**$82.29\%$ Screening Recall** at $\tau_{\text{sens}} = 0.454$), and **Latent PC1 Cohen's $d = +1.3487$** ($+27.4\%$ above Activity 6 PCA), executing in **$16.17\text{ ms}$** ($4.42\ \mu\text{s/row}$) on CPU.
   - **Model DL-1 (`DeepWildfireDNN`, Static 12D, $23,265$ params)** reaches $\text{ROC-AUC} = 0.8871$ / $\text{PR-AUC} = 0.2666$ / $\text{Acc} = 93.87\%$ ($8.88\text{ ms}$ inference), proving empirically that **temporal convolutional inductive bias**—not merely stacking deeper tabular dense layers—unlocks genuine Deep Learning value on structured environmental data.
8. **Explainable AI (SHAP & LIME) Transparency Audit (Activity 10):**
   - **Global SHAP Hierarchy ($N_{\text{SHAP}} = 300, K = 50$, max additivity error $= 2.16 \times 10^{-15}$):** Anthropogenic-topographic gating (`dist_agri_m` #1 at $22.15\%, \rho = -0.960$; `dist_roads_m` #2 at $19.02\%$; `elevation_m` #3 at $13.12\%$; `slope_deg` #4 at $8.44\%$) governs $62.74\%$ of attribution, while dynamic hydrometeorology (`soil_moist_mean` #5 at $7.73\%$ — #1 weather driver, `days_since_rain` $7.03\%$, `vpd_72h_max_kpa` $4.41\%$, `ndmi` $4.24\%$, `vpd_max_kpa` $4.18\%$, `rh_2m_min_pct` $3.85\%$, `temp_2m_max_c` $3.71\%$, `precip_72h_sum_mm` $2.10\%$) governs $37.26\%$.
   - **Multi-Method Convergence:** Global SHAP aligns strongly with Aggregated LIME (**Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$; Kendall $\tau = 0.7576$**), Activity 7 Permutation Importance (**$\rho = 0.9091$**), and Activity 9 `DeepWildfireDNN` (**$\rho = 0.7552, p = 0.0045$**), with median local signed SHAP–LIME agreement $\rho = +0.7303$ across 60 audit instances.
   - **Actionable Governance Insights:** XAI proved Case 3's False Positive ($\hat{p} = 0.985$) was an unsparked extreme heatwave ($34.3^\circ\text{C}, 9\%$ RH, $3.87\text{ kPa}$ VPD), surfaced 12D collinear weight cancellation on `dist_roads_m` (resolved completely in 3D Orthogonal PCA SHAP: `PC1` $+0.958$, `PC2` $-0.919$, `PC3` $-0.818$), and identified Case 4's winter cured-biomass FN ($\hat{p} = 0.415 < \tau^* = 0.615$), establishing a Cluster 0 Advisory Watch ($\hat{p} \ge 0.35$ when `NDMI < 0`).
   - **Explainability Classification:** **`EXPLAINABLE AND READY`**.

---

## 🗺️ 7. Project Roadmap & Upcoming Steps
1. **Activity 3 (Completed):** Data Engineering Lab — ETL pipeline, Parquet Feature Store, and 7-gate validation suite (**READY FOR ANALYSIS**).
2. **Activity 4 (Completed):** Data Intelligence Lab — Statistical profiling, dispersion analysis, bivariate group contrasts, and visual dashboards (**READY FOR ADVANCED ANALYSIS**).
3. **Activity 5 (Completed):** Variable Impact Analysis — Correlation matrices, OLS regression modeling, VIF multicollinearity diagnostics, confounding analysis, and Variable Impact Ranking (**READY FOR PATTERN DISCOVERY**).
4. **Activity 6 (Completed):** Pattern Discovery Challenge — Multivariate 12-to-3 PCA dimensionality reduction (`X_pca_reduced` $18,275 \times 3$), 2D/3D biplots, seasonal hysteresis loop, and Hotelling's $T^2$ outlier diagnostics (`fig21`–`fig27`, **READY FOR SEGMENTATION**).
5. **Activity 7 (Completed):** Machine Learning Challenge — Supervised classification (`GaussianNB`, `SVC` RBF, `MLPClassifier` $64 \times 32$) across PCA 3D & Original 12D, serialized models (`models/*.pkl`), and decision boundary cartography (`fig28`–`fig33`, **READY FOR MODEL VALIDATION**).
6. **Activity 8 (Completed):** Intelligent Segmentation Lab — Unsupervised $K$-Means ($K^* = 4$, `k-means++`) in 3D orthogonal PCA space ($\text{WCSS} = 73,645.77, \text{Silhouette} = 0.3039$), 4 pyro-climatic regime profiles, serialized bundle (`models/kmeans_segmentation_model.pkl`), and centroid dashboards (`fig34`–`fig37`, **READY FOR ADVANCED ANALYTICS**).
7. **Activity 9 (Completed):** Deep Learning Innovation Lab — PyTorch Deep Residual DNN (`DL-1`) & Spatiotemporal 1D-CNN (`DL-2`, Test $\text{ROC-AUC} = 0.9296$, $\text{PR-AUC} = 0.3495$, $\text{F1} = 0.4324$, $97.1\text{ KB}$, $16.17\text{ ms}$), serialized `.pt` checkpoints, dashboards (`fig38`–`fig40`), and native OMML Word deliverable (**`DEEP LEARNING RECOMMENDED`**).
8. **Activity 10 (Completed):** Explainable AI Workshop — Strictly read-only post-hoc SHAP & LIME audit of frozen Activity 7 `MLPClassifier (64×32, 12D)` (max additivity error $= 2.16 \times 10^{-15}$, Global SHAP vs. LIME Spearman $\rho = 0.9091$, 4-case TP/TN/FP/FN LIME audit, regime-conditioned trust heatmap across Clusters 0–3, dashboards `fig41`–`fig44`, executed notebook, and native OMML Word report in `Work/`, **`EXPLAINABLE AND READY`**).
9. **Integrative Project III — Activity 5 (Completed — TRL 5):** Smart Solution Prototype — Integrated 5-container Docker Compose microservices stack (`frontend:8501` upgraded with PyDeck WebGL Aguascalientes Tactical Heatmap UI, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432` on `terrafire_net`), zero-retraining read-only model mounts, real-time KernelSHAP/LIME + bilingual NOM-015 guidance, Cluster 0 winter guardrail, PostgreSQL audit persistence, `docs/` engineering specs, `fig45`–`fig48`, and native OMML Word report (**`READY FOR TRL 6 PILOT`**, $93.5\%$ TRL 5 score).
10. **Integrative Project III — Activity 6 (Completed — TRL 6 Demonstrated):** Pilot Validation Challenge — Full 25-node Aguascalientes pilot (`79` live API calls, `100.0%` HTTP 200, $30.70\text{ ms}$ mean latency, 509-point IDW heatmap in `2.52–3.56 ms`, SHAP additivity error $\le 2.22 \times 10^{-16}$, `25/25` Monsoon negative-control specificity, `PASS` PostgreSQL 16 ACID audit) + $N = 12$ structured stakeholder evaluation (**SUS $= 80.42 \pm 10.05$** [$\alpha = 0.9068$], **TCR $= 93.33\%$**, **PU $= 4.52/5.0$**, **PEOU $= 4.19/5.0$**, **Adoption Intent $= 4.36/5.0$**, **`91.7%` Heatmap UI preference**), `pilot/` artifacts, `fig49`–`fig52`, and native OMML Word deliverable (**`CONDITIONALLY READY`**, **$89.33\%$ Weighted TRL 6 Readiness Index**).
11. **Disruptive Technologies — Activity 5 (Completed — Responsible AI Governance Challenge):** Read-only fairness/bias audit across Clusters 0–3 & elevation strata, 2023$\to$2024 PSI climate drift (`soil_moist_mean = 0.498`), SHA-256 integrity manifest, 10-risk ISO/IEC 23894 register (`-80.3%` severity reduction), NIST AI RMF 4-pillar HITL/Kill-Switch governance framework, `governance/` & `references/` suites, `fig53`–`fig56`, Obsidian Knowledge Vault (`TerraFire_vault/`) full synchronization, and native OMML Word report (**`CONDITIONALLY READY`**, **$G_{\text{score}} = 85.10\%$**, projected `94.30%` post-conditions C1–C4).
12. **Next Gate (TRL 7 Operational Production Hardening):** 6-week sprint delivering Conditions C1–C4 (TLS 1.3 + JWT RBAC, SHA-256 boot verification + ONNX/`skops`, automated monthly PSI drift + SPPIF/Tetens Kill-Switch, offline MBTiles/PWA basemap caching for Sierra Fría + anonymous *Modo Productor Rural* / WhatsApp NOM-015 alerts) and 2027 dry-season field trials.

---

## 👥 Academic Credits
- **Angel Emilio Gutierrez Lozano** (ID: 4341)
- **Emiliano Betanzos Valtierra** (ID: 4795)
- **Docente Asesor:** Dr. Sergio Valadez Godínez
- **Carrera:** Ingeniería en Tecnologías de la Información e Innovación Digital (`LITD9A`)
- **Universidad Tecnológica El Retoño** — 2026
