---
title: "TERRA-FIRE: Algorithmic Risk & Bias Register"
project: "TERRA-FIRE"
activity: "Activity 5. Responsible AI Governance Challenge"
course: "Disruptive Technologies (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
authors:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
advisor: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
---

# 🛡️ TERRA-FIRE: Algorithmic Risk & Bias Register (`governance/risk_register.md`)

> **Quantitative Evidence Base:** All fairness, disparity, spatial sampling, and inter-annual drift figures below were computed read-only from the frozen TERRA-FIRE models (`models/mlp_ann_model.pkl`, `models/svm_rbf_model.pkl`, `models/kmeans_segmentation_model.pkl`) and untouched Activity 7 holdout test split ($N_{\text{test}} = 3,655$, $175$ ignitions) via `src/governance_audit_runner.py` (`random_state = 42`, output persisted in `models/activity5_governance_summary.json`).

---

## 1. Quantitative Algorithmic Bias & Disparity Audit

### 1.1 Subgroup Fairness Across Ecological Regimes (K-Means Clusters 0–3)
We evaluate Equal Opportunity Difference ($\text{EOD} = \max_{a,b} |\text{TPR}_a - \text{TPR}_b|$), False Positive Rate Disparity ($\Delta\text{FPR} = \max_{a,b} |\text{FPR}_a - \text{FPR}_b|$), and Brier calibration stability across the 4 ecological regimes on the holdout test set ($N_{\text{test}} = 3,655$):

| Ecological Regime (Activity 8 K-Means) | Holdout $N$ | Fires ($n$, Base Rate) | MLP Stage 2 Recall (TPR) | MLP Stage 2 FPR | Two-Tier Recall (TPR) | Two-Tier FPR | MLP Brier | SVC Brier | Governance Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **C0: Dormant Cured-Biomass Valley** | 1,123 | 66 (5.88%) | 45.45% | 6.05% | **80.30%** | 23.75% | 0.0746 | 0.0504 | Activity 10 C0 winter guardrail rescues **13 missed ignitions**, lifting recall by +34.85 pp. |
| **C1: Sierra Fría Forest Sanctuary** | 635 | 6 (0.94%) | **66.67%** | **0.95%** | **66.67%** | **0.95%** | **0.0105** | **0.0092** | Ultra-low false alarms; SVC at global $\tau_{\text{sens}}$ fires 0 times here (0/6), proving MLP + epistemic divergence flag is vital. |
| **C2: Extreme Heatwave Apex** | 934 | 78 (8.35%) | 64.10% | 11.21% | **83.33%** | 34.81% | 0.1126 | 0.0707 | Peak flammability regime; highest FPR reflects unsparked extreme fire weather (verified in Act. 10 Case 3). |
| **C3: Monsoon Hydrated Valley** | 963 | 25 (2.60%) | 28.00% | 2.77% | 52.00% | 12.05% | 0.0397 | 0.0241 | Monsoon moisture suppresses ignitions; rare residual valley fires are sudden dry-spell agricultural escapes. |
| **Overall Holdout Test Set** | **3,655** | **175 (4.79%)** | **52.00%** | **5.52%** | **77.14%** | **19.20%** | **0.0640** | **0.0415** | Two-tier architecture cuts missed ignitions (FN) from $84 \to 40$ (**$-52.4\%$ FN reduction**). |

**Key Fairness Disparity Indices:**
- **Valley Equal Opportunity Difference ($\text{EOD}_{\text{C0,C2,C3}}$):** $36.10\text{ pp}$ for standalone MLP Stage 2 ($64.10\% - 28.00\%$), narrowed to **$31.33\text{ pp}$** under the Two-Tier System ($83.33\% - 52.00\%$).
- **False Positive Rate Disparity ($\Delta\text{FPR}_{\text{all}}$):** $10.26\text{ pp}$ for MLP Stage 2 ($11.21\% - 0.95\%$) and **$33.86\text{ pp}$** for Two-Tier alerts ($34.81\% - 0.95\%$). Because higher FPR concentrates in agricultural valleys (Clusters 2 and 0), Stage 1 alerts MUST remain **non-punitive PTZ/advisory watches** rather than punitive triggers.
- **Calibration Contrast:** Platt-calibrated `SVC` maintains superior probabilistic calibration across every cluster (Brier $0.0092\text{–}0.0707$) compared to raw-softmax `MLP` (Brier $0.0105\text{–}0.1126$), validating the dual-model architecture.

### 1.2 Elevation Stratum & Spatial Sampling Bias Audit
- **Discrete Node Resolution:** Aguascalientes ($5,616\text{ km}^2$) is currently represented by **25 discrete monitoring nodes (`AGS_VOX_01`–`25`)**, averaging **$224.6\text{ km}^2$ per node**. While the UI interpolates a 509-point IDW surface and applies adiabatic lapse-rate downscaling ($\Gamma = -6.5^\circ\text{C/km}$), micro-canyon wind anomalies between nodes remain under-sampled.
- **Extreme Spatial Concentration (Spatial Gini $= 0.7005$):** Just **3 agricultural-interface nodes**—`AGS_V19` ($285$ fires, $32.53\%$), `AGS_V09` ($129$ fires, $14.73\%$), and `AGS_V14` ($98$ fires, $11.19\%$)—account for **$58.45\%$ of all 876 historical ignitions** (top 5 = $73.74\%$), while **5/25 nodes** (`AGS_V12`, `AGS_V16`, `AGS_V21`, `AGS_V22`, `AGS_V23`) record **zero historical fires**.
- **Elevation Band Performance:** Valley Interface ($<2,000\text{ m}$, $124$ holdout fires) achieves **$91.94\%$ Two-Tier Recall** (MLP FPR $18.53\%$); Foothill/Scrub ($2,000\text{–}2,400\text{ m}$, $36$ fires) drops to **$36.11\%$ Two-Tier Recall** (MLP FPR $1.18\%$); Sierra Fría Highland ($\ge 2,400\text{ m}$, $15$ fires) achieves **$53.33\%$ Two-Tier Recall** (MLP ROC-AUC $0.9575$, FPR $1.35\%$). Foothill transition zones require targeted spatial recalibration when expanding to multi-year (2015–2025) training data.

### 1.3 Class Imbalance, Satellite Reporting Bias & Inter-Annual Drift (PSI)
- **Class Imbalance & VIIRS Limits:** Only **$4.79\%$** of windows are positive ignitions ($1:19.86$). Furthermore, NASA FIRMS VIIRS (375 m) thermal detections suffer from **cloud obscuration, dense conifer canopy masking in Sierra Fría, and missed short-duration sub-pixel agricultural burns**, creating historical under-reporting bias in closed-canopy forests.
- **Inter-Annual Climate Drift (2023 $\to$ 2024 PSI):** Computing the Population Stability Index $\text{PSI} = \sum (P_i - Q_i)\ln(P_i / Q_i)$ between 2023 ($n=9,125$, fire rate $5.863\%$) and 2024 ($n=9,150$, fire rate $3.727\%$) reveals **significant meteorological drift ($\text{PSI} \ge 0.25$)** on 3 dynamic predictors—`soil_moist_mean` (**$0.4983$**), `vpd_72h_max_kpa` (**$0.3768$**), and `days_since_rain` (**$0.2935$**, mean surging from $11.38\text{ d}$ to $21.66\text{ d}$)—plus moderate shift on `rh_2m_min_pct` ($0.1012$). Although MLP output probability PSI remains stable ($0.0252 < 0.10$), this proves ENSO/drought regime shifts require **automated monthly PSI monitoring and multi-year (2015–2025) retraining**.

---

## 2. Formal Algorithmic & Operational Risk Register (ISO/IEC 23894 & NIST AI RMF)

Risk Severity Score is defined as $R = L \times I$ where Likelihood $L \in \{1..5\}$ and Impact $I \in \{1..5\}$ (Max $= 25$; High Risk $\ge 15$; Acceptable Residual Ceiling $\le 6$).

| Risk ID | Category | Identified Risk & Root Mechanism | Pre-Mitigation ($L \times I = R$) | Potential Operational / Ethical Impact | Mitigation Strategy & Control Owner | Post-Mitigation ($L' \times I' = R'$) | Risk Reduction |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **R01** | Algorithmic | **Class Imbalance (4.79%) & VIIRS Cloud/Canopy Detection Bias** | $4 \times 5 = \mathbf{20}$ | Missed early ignitions (False Negatives) under dense Sierra Fría canopy or winter cured grass leading to delayed brigade response. | Two-tier threshold gate ($\tau_{\text{sens}}=0.0977$, $\tau^*=0.615$), Cluster 0 winter guardrail (rescued 13 holdout fires), and Sentinel-1 C-SAR fusion in TRL 7. *(Owner: ML Lead)* | $2 \times 3 = \mathbf{6}$ | **-70.0%** |
| **R02** | Algorithmic | **Spatial Sampling Discretization (25 Nodes; $224.6\text{ km}^2$/node; Gini $0.701$)** | $4 \times 4 = \mathbf{16}$ | Localized micro-canyon wind or boundary-parcel ignitions under-resolved between discrete monitoring centroids. | 509-point IDW continuous interpolation + adiabatic downscaling ($-6.5^\circ\text{C/km}$); TRL 7 migration to H3 Res-8 grid + brigade ground-truthing. *(Owner: Geospatial Lead)* | $2 \times 2 = \mathbf{4}$ | **-75.0%** |
| **R03** | Algorithmic | **Ecological Regime & Elevation Disparity (Valley FPR $34.8\%$ vs. Foothill Recall $36.1\%$)** | $4 \times 4 = \mathbf{16}$ | Alert fatigue in agricultural corridors during peak spring heatwaves or under-alerting in transitional foothill scrub ($2,000\text{–}2,400\text{ m}$). | Separate Stage 1 (PTZ/NOM-015 watch) vs. Stage 2 (brigade pre-positioning), quarterly subgroup EOD/$\Delta\text{FPR}$ audits, and Cluster 1 MLP–SVC divergence flag. *(Owner: Governance Lead)* | $2 \times 2 = \mathbf{4}$ | **-75.0%** |
| **R04** | Ethical | **Automation Bias & Dispatcher Over-Reliance** | $4 \times 5 = \mathbf{20}$ | Dispatchers blindly mobilize scarce brigades or issue restrictive decrees solely from a red probability score without physical verification. | Strict Human-in-the-Loop (HITL) policy: zero autonomous dispatch; mandatory top-3 SHAP driver review, PTZ confirmation, and logged human override reasons. *(Owner: CONAFOR Ops)* | $1 \times 3 = \mathbf{3}$ | **-85.0%** |
| **R05** | Ethical | **Rural Stigmatization & Punitive Surveillance Fear (Pilot `P12`)** | $4 \times 4 = \mathbf{16}$ | *Ejidatarios* boycott platform or conduct clandestine unannounced burns out of fear that digital logs will trigger SEMARNAT/PROFEPA fines. | Non-Punitive Ejidal Data Charter, anonymous zero-PII rural query mode, voxel-aggregated logs, and co-governance with *Comisariados Ejidales*. *(Owner: Governance Committee)* | $1 \times 2 = \mathbf{2}$ | **-87.5%** |
| **R06** | Cybersecurity | **Unauthenticated API Endpoints, Plaintext HTTP & Default Dev Credentials** | $5 \times 5 = \mathbf{25}$ | Unauthorized spoofed alerts, injection of false telemetry into `POST /api/v1/assess-risk`, or tampering with PostgreSQL audit history. | **Mandatory Pre-Deploy Gate:** TLS 1.3 reverse proxy, OAuth2/JWT RBAC (`Dispatcher`, `Brigade`, `Auditor`, `Anonymous_Rural`), and secret-vault env injection. *(Owner: SecOps Lead)* | $1 \times 3 = \mathbf{3}$ | **-88.0%** |
| **R07** | Cybersecurity | **Model Artifact Tampering & Pickle Deserialization (`.pkl`)** | $3 \times 5 = \mathbf{15}$ | Supply-chain compromise or arbitrary code execution during `joblib.load()` of modified `.pkl` binaries; sklearn version drift (`1.8.0` vs `1.9.1`). | Read-only (`:ro`) container mounts, mandatory SHA-256 startup verification against manifest (`activity5_governance_summary.json`), and ONNX/`skops` migration. *(Owner: MLOps Lead)* | $1 \times 2 = \mathbf{2}$ | **-86.7%** |
| **R08** | Algorithmic | **Inter-Annual Climate & ENSO Distribution Drift (Max PSI $= 0.498$)** | $4 \times 4 = \mathbf{16}$ | Progressive calibration decay during anomalous El Niño / La Niña droughts, increasing false negatives or miscalibrated probabilities. | Automated monthly PSI & Brier drift daemon (`Warn ≥ 0.10`, `Halt ≥ 0.25`), multi-year 2015–2025 retraining, and kill-switch fallback to SPPIF + Tetens VPD rules. *(Owner: MLOps Lead)* | $2 \times 2 = \mathbf{4}$ | **-75.0%** |
| **R09** | Inclusion | **Rural Digital Divide & Zero-Signal Mountain Drops (SUS Gap $20.62\text{ pts}$)** | $5 \times 4 = \mathbf{20}$ | CartoDB basemaps fail in zero-signal Sierra Fría canyons (`P05`), and heavy WebGL UI excludes 3G rural smartphones (`P09`–`P11`). | Offline MBTiles/PWA caching for brigade tablets, lightweight *Modo Productor Rural* + WhatsApp/SMS NOM-015 traffic-light alerts, and Spanish audio readouts. *(Owner: Product Lead)* | $2 \times 2 = \mathbf{4}$ | **-80.0%** |
| **R10** | Sustainability | **Long-Term Maintenance & Compute Cost Creep** | $3 \times 3 = \mathbf{9}$ | Platform abandonment after academic grant ends if cloud GPU costs or manual data wrangling exceed municipal budgets. | Zero-GPU CPU inference (`MLP 147 KB`, `1D-CNN 97 KB`, `<37 ms` E2E, `<$15 USD/mo` cloud footprint), automated open Copernicus ETL, and UTR–CONAFOR annual MOU. *(Owner: Program Lead)* | $1 \times 2 = \mathbf{2}$ | **-77.8%** |

**Aggregate Risk Reduction Summary:** Mean inherent risk across all 10 registers decreases from **$17.30$ (High)** to **$3.40$ (Low / Acceptable)**—an **$80.3\%$ overall risk severity reduction**, with every residual risk at or below the acceptable ceiling ($R' \le 6$). See visual mapping in `Work/figures/fig55_risk_register_heatmap_and_mitigation.png`.
