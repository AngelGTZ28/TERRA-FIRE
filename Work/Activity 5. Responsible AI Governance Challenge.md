---
title: "Activity 5 - Responsible AI Governance Challenge (Official Report)"
project: "TERRA-FIRE"
academic_degree: "Information Technologies and Digital Innovation Engineering"
subject: "Disruptive Technologies"
code: "LITD9A"
term: "Sep-Dec 2026"
institution: "Universidad Tecnológica El Retoño"
student_names:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
readiness_classification: "CONDITIONALLY READY"
weighted_governance_score: "85.10%"
repository: "https://github.com/AngelGTZ28/TERRA-FIRE"
tags:
  - disruptive-technologies
  - responsible-ai
  - ai-governance
  - ethics-assessment
  - algorithmic-fairness
  - nist-ai-rmf
  - iso-23894
  - iso-27001
  - nom-015
  - terra-fire
  - litd9a
---

# 🌲 UNIVERSIDAD TECNOLÓGICA EL RETOÑO
### **Information Technologies and Digital Innovation Engineering**
**Subject:** Disruptive Technologies (`LITD9A`)  
**Teacher:** Dr. Sergio Valadez Godínez  
**Term:** September – December 2026  
**Activity:** Activity 5. Responsible AI Governance Challenge (Functional Intelligent Prototype $\to$ Responsible Deployment Assessment)  
**Students:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
**Date of Submission:** December 2, 2026  
**Official Repository:** [https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)

---

> [!abstract] Executive Abstract & Responsible Deployment Mandate
> Having demonstrated technical feasibility and field-relevant usability across **Activities 3–10** and **Integrative Project III Activities 5–6 (TRL 6 Demonstrated: Weighted Index $= 89.33\%$, SUS $= 80.42 \pm 10.05$, TCR $= 93.33\%$, $79/79$ HTTP 200 API transactions in $30.70\text{ ms}$ mean latency)**, project **TERRA-FIRE** now advances from **Functional Intelligent Prototype $\to$ Responsible Deployment Assessment**. Strictly honoring engineering continuity, **zero predictive models were retrained, zero microservices were redesigned, zero XAI workflows were rebuilt, and zero pilot surveys were re-run**.
>
> Instead, this Responsible AI Governance audit (`src/governance_audit_runner.py`, `random_state = 42`) inspected TERRA-FIRE's frozen 5-container Docker architecture (`frontend:8501` PyDeck Aguascalientes Tactical Heatmap UI, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432`), frozen predictive/clustering artifacts (`mlp_ann_model.pkl`, `svm_rbf_model.pkl`, `kmeans_segmentation_model.pkl`), XAI telemetry (`KernelSHAP` + `LIME`), and $N = 12$ pilot stakeholder logs (`pilot/user_feedback.csv`) against **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **ISO/IEC 27001:2022**, **Mexican LFPDPPP/LGPDPPSO**, **LGDFS**, and **NOM-015-SEMARNAT/AGRICULTURA-2023**.
>
> Quantitative auditing on the untouched Activity 7 holdout test set ($N_{\text{test}} = 3,655, 175$ fires; verified MLP $\text{ROC-AUC} = 0.9049$, SVC $\text{ROC-AUC} = 0.8432$) shows that TERRA-FIRE's Two-Tier Alert Gate with the Activity 10 Cluster 0 winter guardrail cuts missed ignitions by **$-52.4\%$** ($84 \to 40$ FN, achieving $83.33\%$ Recall in Cluster 2 and $80.30\%$ in Cluster 0 with $13$ winter rescues), while exposing actionable risks: higher valley false-positive rates ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier), 25-node spatial concentration ($\text{Gini} = 0.7005$, top-3 nodes $= 58.45\%$ of fires), inter-annual 2023$\to$2024 ENSO feature drift (`soil_moist_mean` $\text{PSI} = 0.4983$), a $20.62$-point rural vs. dispatcher usability equity gap, and unauthenticated prototype HTTP/API interfaces (`Security Readiness = 72.0% < 80.0%`). Applying the 10-control governance mitigation plan reduces mean ISO/IEC 23894 risk severity by **$80.3\%$** ($17.30 \to 3.40$). With a **Weighted Governance Readiness Score of $G_{\text{score}} = 85.10\%$** (Ethics $88.0\%$, Governance $87.5\%$, Compliance $86.0\%$, Security $72.0\%$, Transparency $93.5\%$), **TERRA-FIRE is formally classified as `CONDITIONALLY READY`** for responsible state-wide deployment subject to four explicit pre-deployment conditions.

---

## 1. GitHub Repository and Governance Environment

### 1.1 Repository Architecture & Dedicated Governance Structure
The official **TERRA-FIRE** GitHub repository ([https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)) extends its verified TRL 5–6 microservices and pilot codebase with dedicated **`governance/`** and **`references/`** directories—fully synchronized with **`Work/`**, **`reports/`**, **`models/`**, **`src/`**, and the project's Obsidian Knowledge Vault (`TerraFire_vault/`):

```text
TERRA-FIRE/
├── governance/                                   # Activity 5 Responsible AI Governance Suite
│   ├── ethics_assessment.md                      # Phase 1 ethical, privacy, IP & NOM-015 review
│   ├── compliance_assessment.md                  # OECD, UNESCO, NIST AI RMF, ISO 23894/27001, MX Law map
│   ├── risk_register.md                          # Quantitative fairness, PSI drift & R01-R10 risk register
│   ├── governance_framework.md                   # HITL/HOTL roles, PostgreSQL audit, PSI & Kill-Switch SOP
│   └── responsible_ai_report.md                  # Consolidated executive governance summary
├── references/
│   └── governance_standards_bibliography.md      # Annotated APA 7th ethics, security & regulatory library
├── containers/ & frontend/ backend/ engine/ explainability/ database/
│   └── docker-compose.yml                        # Unchanged 5-container TRL 5-6 stack (:ro model mounts)
├── pilot/                                        # Frozen Activity 6 TRL 6 evidence (read-only input)
│   └── pilot_plan.md, user_feedback.csv, pilot_results.md, adoption_analysis.md
├── models/                                       # Frozen validated models (:ro) + governance summary
│   ├── mlp_ann_model.pkl, svm_rbf_model.pkl, kmeans_segmentation_model.pkl, *.pt
│   └── activity5_governance_summary.json         # Deterministic fairness, PSI, SHA-256 & scorecard JSON
├── src/
│   ├── governance_audit_runner.py                # Deterministic read-only fairness/drift/risk audit engine
│   └── build_activity5_governance_docx.py        # Native OMML Word (.docx) builder & XML verifier
├── reports/                                      # Synchronized Markdown reports & 300 DPI figures
│   └── figures/ (fig01 - fig56)
└── Work/                                         # Official Academic Deliverables Directory
    ├── Activity 5. Responsible AI Governance Challenge.md
    ├── Activity 5. Responsible AI Governance Challenge.docx
    ├── Activity 5. Code and Governance Explanation.md
    ├── governance_audit_runner.py
    ├── activity5_governance_summary.json
    └── figures/ (fig53 - fig56: 300 DPI Governance Visualizations)
```

### 1.2 Frozen Artifact Continuity & Cryptographic Baseline Manifest
To guarantee zero retraining and supply-chain traceability under **ISO/IEC 27001:2022**, `src/governance_audit_runner.py` verified exact holdout parity ($\text{MLP ROC-AUC} = 0.9049$, $\text{SVC ROC-AUC} = 0.8432$) and generated a cryptographic **SHA-256 integrity manifest** across every frozen model and the Parquet feature store:

| Frozen Production Artifact | Size (KB) | Docker Mount Mode | Verified SHA-256 Digest (First 24 Hex Chars) |
| :--- | :---: | :---: | :--- |
| `models/mlp_ann_model.pkl` (Primary 12D MLP, $\tau^*=0.615$) | 147.22 | Read-Only (`:ro`) | `1a0ddc27ffc57c65edbb6c3c...` |
| `models/svm_rbf_model.pkl` (Screening SVC, $\tau_{\text{sens}}=0.0977$) | 1,200.30 | Read-Only (`:ro`) | `c52fc2dda269f04ccd81f336...` |
| `models/naive_bayes_model.pkl` (Activity 7 Generative Baseline) | 5.03 | Read-Only (`:ro`) | `05543c190a3ac301b2314424...` |
| `models/kmeans_segmentation_model.pkl` (3D PCA $K^*=4$) | 146.87 | Read-Only (`:ro`) | `68ca0871ce542421619668b4...` |
| `models/deep_dnn_model.pt` (Activity 9 DL-1 PyTorch) | 200.89 | Read-Only (`:ro`) | `ab3873d762a582dbcf21b933...` |
| `models/temporal_1d_cnn_model.pt` (Activity 9 DL-2 7-Day CNN) | 97.06 | Read-Only (`:ro`) | `2eb350b696f27cd142f92712...` |
| `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` | 306.15 | Read-Only (`:ro`) | `b97b94d42164225b15f200b8...` |

### 1.3 Semantic Git Commit Traceability
Governance engineering adheres to atomic, descriptive version-control commits aligned with the rubric:
- `Perform ethics assessment across fairness, transparency, privacy, IP, and NOM-015`
- `Analyze algorithmic risks, subgroup EOD/FPR parity, and 2023-2024 PSI climate drift`
- `Create responsible AI governance framework with HITL roles, PostgreSQL audit, and kill-switch`
- `Document compliance requirements for OECD, UNESCO, NIST AI RMF, ISO 23894/27001, and Mexican law`
- `Complete responsible deployment assessment, Obsidian vault sync, and native OMML deliverables`

---

## 2. Ethics and Compliance Assessment (Phase 1 — Step 1)

### 2.1 Ethical Evaluation (Fairness, Transparency, Accountability, Explainability)
Grounded in the AI4People bioethical principles (Floridi et al., 2018), global AI ethics convergence (Jobin et al., 2019), **OECD AI Principles (2019/2024)**, and the **UNESCO Recommendation on the Ethics of AI (2021)**, TERRA-FIRE's ethical profile (`governance/ethics_assessment.md`) evaluates four core pillars:

1. **Fairness & Non-Discrimination:** Although TERRA-FIRE processes zero demographic or personal identifiers, its two strongest predictive drivers—`dist_agri_m` ($22.15\%$ global SHAP share, $\rho = -0.960$) and `dist_roads_m` ($19.02\%$)—act as spatial proxies for rural *ejido* agricultural corridors in Aguascalientes. Because valley regimes (Clusters 2 and 0) exhibit higher false-positive alert pressure ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier) than the Sierra Fría highland sanctuary ($0.95\%$), unguarded enforcement could unfairly stigmatize small-scale farmers practicing legal *roza y quema* under **NOM-015-SEMARNAT/AGRICULTURA-2023**—a fear explicitly voiced by rural pilot participant `P12` (`pilot/user_feedback.csv`). TERRA-FIRE mitigates this via a binding **Non-Punitive Ejidal Data Charter** restricting alerts to preventive guidance and brigade pre-positioning.
2. **Transparency:** Every risk score on the single-screen **Aguascalientes Tactical Geospatial Heatmap UI** (`frontend/app.py`) discloses both the MLP dispatch probability ($\tau^* = 0.615$), SVC screening probability ($\tau_{\text{sens}} = 0.0977$), K-Means regime badge (Clusters 0–3), and plain-Spanish operational drivers, backed by a collapsible technical audit expander (`91.7%` user preference and `4.43 / 5.0` Explainability Clarity in Activity 6).
3. **Accountability:** TERRA-FIRE is strictly a **Decision-Support System (DSS)** with zero autonomous dispatch or sanction capability. CONAFOR / Civil Protection dispatchers retain formal Human-in-the-Loop (HITL) sign-off, and every inference plus XAI narrative is committed atomically to PostgreSQL 16 (`risk_assessments` and `xai_audit_logs`, verified `79/79` ACID commits in Activity 6).
4. **Explainability:** Real-time **KernelSHAP** ($\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$, $\phi_0 = 0.153412$) and **LIME** (global Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$) execute inside container `terrafire_explainability:8002` in $11.1\text{–}17.7\text{ ms}$, applying Activity 10 Guardrail #1 (grouping $\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) to eliminate collinear sign-inversion confusion in field briefings.

### 2.2 Regulatory, Privacy, Data Protection & Intellectual Property Review
Detailed normative mapping (`governance/compliance_assessment.md`) anchors TERRA-FIRE in real, verifiable frameworks:
- **Privacy & Mexican Data Protection (LFPDPPP / LGPDPPSO):** Core Earth Observation and climate telemetry (`terra_fire_spatiotemporal_matrix_v1.parquet`, Copernicus Sentinel-2/GLO-30, ECMWF ERA5-Land, NASA FIRMS VIIRS, CONAFOR historical incident totals) contains **0% Personally Identifiable Information (PII)**. Personal data obligations under Mexico's public-sector **LGPDPPSO (2017)** (for CONAFOR/municipal dispatcher accounts) and private-sector **LFPDPPP (2010)** (if optional third-party WhatsApp/SMS gateways deliver rural alerts) are mitigated through **anonymous voxel-level lookup** for *ejidatarios*, formal *Aviso de Privacidad*, and strict non-punitive purpose limitation.
- **Intellectual Property & Open Licensing:** All software libraries use permissive open-source licenses (FastAPI MIT, Streamlit/PyDeck Apache 2.0, Scikit-Learn/PyTorch BSD-3, SHAP MIT, LIME BSD-2, PostgreSQL License). Satellite datasets comply with **Copernicus CC-BY-4.0** attribution, **NASA public-domain** terms, and **CONAFOR Libre Uso MX**, while original TERRA-FIRE code and academic documentation remain under **Universidad Tecnológica El Retoño (UTR)** academic authorship (*LFDA*) for public-interest collaboration.
- **Sector-Specific Forestry Regulations:** Operational narratives directly support **NOM-015-SEMARNAT/AGRICULTURA-2023** (fire-use technical specifications, safe meteorological burn windows, and municipal coordination) and **LGDFS** (*Ley General de Desarrollo Forestal Sustentable* Integrated Fire Management mandate) without displacing statutory CONAFOR permitting authority.
- **International AI & Security Standards:** Substantially aligned with **OECD AI Principles (2019/2024)** ($88\%$), **UNESCO (2021)** ($87\%$), **NIST AI RMF 1.0 (2023)** ($87\%$), and **ISO/IEC 23894:2023** ($86\%$). Conversely, **ISO/IEC 27001:2022** operational security controls are only **partially met ($72\%$)** in the current TRL 6 prototype due to unauthenticated internal HTTP endpoints, default development credentials in Compose fallback, and `.pkl` serialization.

### 2.3 Deliverable 1: Ethics and Compliance Matrix

| Area | Assessment | Risk Level |
| :--- | :--- | :---: |
| **Ethics** | High ethical alignment centered on wildfire life/ecosystem protection, transparent real-time KernelSHAP/LIME explanations ($\rho = 0.9091$, $\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$, XAI clarity $4.43/5.0$), strict HITL dispatch governance, and a Non-Punitive Ejidal Data Charter. Residual tension arises from higher agricultural valley false-positive alert rates ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier), rural surveillance fear (`P12`), and a $20.62$-point rural vs. dispatcher usability gap. | **Medium (Mitigated to Low via HITL & Rural Mode)** |
| **Privacy** | Core predictive matrix (`18,275` rows) and 25-node monitoring catalog contain **zero PII**, relying strictly on aggregated Copernicus, ECMWF, NASA VIIRS, and CONAFOR environmental telemetry. Privacy risk is confined to future authenticated CONAFOR accounts or optional rural burn-advisory notifications, fully manageable under **LGPDPPSO / LFPDPPP** via anonymous voxel lookup and privacy notices. | **Low** |
| **Intellectual Property** | 100% open-source, vendor-neutral stack (MIT, Apache 2.0, BSD-3, PostgreSQL License) paired with open **Copernicus CC-BY-4.0**, **NASA public-domain**, and **CONAFOR Libre Uso MX** data with full attribution. Original code and documentation follow UTR academic open-innovation ownership under Mexican *LFDA* with zero IP infringement. | **Low** |
| **Compliance** | Strong alignment with **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **NOM-015-SEMARNAT/AGRICULTURA-2023**, and **LGDFS**. Full **ISO/IEC 27001:2022** production compliance is **conditional** upon pre-deployment TLS 1.3 encryption, OAuth2/JWT RBAC, secret-vault management, and SHA-256 / ONNX model integrity gating. | **Medium (Conditional on ISO 27001 Hardening)** |

---

## 3. Algorithmic Risk Assessment (Phase 1 — Step 2)

### 3.1 Quantitative Fairness, Disparity & Climate Drift Mathematical Formulation
To evaluate algorithmic bias rigorously without retraining frozen models, `src/governance_audit_runner.py` evaluates subgroup performance across the four Activity 8 K-Means ecological regimes ($g \in \{C_0, C_1, C_2, C_3\}$) and three elevation bands on the untouched Activity 7 holdout test set ($N_{\text{test}} = 3,655$, $175$ fires) using four standard governance metrics (Hardt et al., 2016; Barocas et al., 2023; Yurdakul & Naranjo, 2020; ISO/IEC 23894:2023):

$$\text{EOD} = \max_{a, b \in \mathcal{G}} \left| \text{TPR}_a - \text{TPR}_b \right|$$

$$\Delta\text{FPR} = \max_{a, b \in \mathcal{G}} \left| \text{FPR}_a - \text{FPR}_b \right|$$

$$\text{PSI} = \sum_{i=1}^{B} (P_i - Q_i) \ln\left(\frac{P_i}{Q_i}\right)$$

$$R = L \times I \quad \text{where } L, I \in \{1, 2, 3, 4, 5\}, \; R \in [1, 25]$$

Here $\text{TPR}_g = \text{TP}_g / (\text{TP}_g + \text{FN}_g)$ is subgroup Recall (Sensitivity), $\text{FPR}_g = \text{FP}_g / (\text{FP}_g + \text{TN}_g)$ is the False Positive Rate, $P_i$ and $Q_i$ are decile bin proportions for baseline year 2023 versus comparison year 2024, and $R$ is the ISO/IEC 23894 composite risk severity score combining Likelihood ($L$) and Impact ($I$).

### 3.2 Empirical Bias, Spatial Sampling & Inter-Annual Drift Findings

| Ecological Regime (Holdout $N_{\text{test}} = 3,655$) | $N$ (Fires, Rate) | MLP Stage 2 TPR | MLP Stage 2 FPR | Two-Tier TPR | Two-Tier FPR | MLP Brier | SVC Brier | Audit Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **C0: Dormant Cured Valley** | 1,123 (66, 5.88%) | 45.45% | 6.05% | **80.30%** | 23.75% | 0.0746 | 0.0504 | C0 winter guardrail rescues **13 holdout fires** (+34.85 pp TPR). |
| **C1: Sierra Fría Sanctuary** | 635 (6, 0.94%) | **66.67%** | **0.95%** | **66.67%** | **0.95%** | **0.0105** | **0.0092** | Near-zero false alarms; SVC fires 0 times at global $\tau_{\text{sens}}$, confirming MLP + divergence flag necessity. |
| **C2: Extreme Heatwave Apex** | 934 (78, 8.35%) | 64.10% | 11.21% | **83.33%** | 34.81% | 0.1126 | 0.0707 | Peak flammability regime; FPs reflect unsparked extreme heatwaves (Act. 10 Case 3). |
| **C3: Monsoon Hydrated Valley** | 963 (25, 2.60%) | 28.00% | 2.77% | 52.00% | 12.05% | 0.0397 | 0.0241 | Monsoon suppression leaves rare dry-spell escapes; lowest valley recall. |
| **Overall Holdout Total** | **3,655 (175, 4.79%)** | **52.00%** | **5.52%** | **77.14%** | **19.20%** | **0.0640** | **0.0415** | Two-tier gate reduces missed fires (FN) by **$-52.4\%$** ($84 \to 40$). |

Key audited bias and drift mechanisms (illustrated in **Figure 54**):
1. **Ecological Regime Disparity:** Valley Equal Opportunity Difference across active agricultural regimes (Clusters 0, 2, 3) narrows from $\text{EOD} = 36.10\text{ pp}$ (MLP alone) to **$31.33\text{ pp}$** under the Two-Tier System. Conversely, False Positive Rate disparity reaches $\Delta\text{FPR} = 10.26\text{ pp}$ (MLP Stage 2) and **$33.86\text{ pp}$** (Two-Tier), concentrating false alerts in dry agricultural valleys—proving that Stage 1 Yellow alerts must trigger **non-punitive PTZ scans and voluntary advisories**, never sanctions.
2. **Spatial Sampling & Concentration Bias:** Covering Aguascalientes ($5,616\text{ km}^2$) with **25 discrete nodes** yields $224.6\text{ km}^2$ per centroid. Historical ignitions exhibit extreme spatial concentration (**$\text{Spatial Gini} = 0.7005$**): just three valley nodes—`AGS_V19` ($285$ fires, $32.53\%$), `AGS_V09` ($129$, $14.73\%$), and `AGS_V14` ($98$, $11.19\%$)—account for **$58.45\%$** of all $876$ fires, while **5/25 highland/foothill nodes** (`AGS_V12`, `AGS_V16`, `AGS_V21`, `AGS_V22`, `AGS_V23`) record zero historical fires. Across elevation bands, Valley Interface ($<2,000\text{ m}$) reaches $91.94\%$ Two-Tier Recall, Sierra Fría ($\ge 2,400\text{ m}$) reaches $53.33\%$ ($\text{MLP ROC-AUC} = 0.9575$), and Foothill/Scrub ($2,000\text{–}2,400\text{ m}$) drops to **$36.11\%$**, marking foothills as a priority recalibration stratum.
3. **Class Imbalance ($4.79\%$) & VIIRS Satellite Masking:** Dense conifer canopy and cloud cover attenuate NASA FIRMS VIIRS 375 m thermal detections in Sierra Fría, introducing historical under-reporting bias in closed forests.
4. **Inter-Annual Climate Drift (2023 $\to$ 2024 PSI):** Three dynamic predictors exhibit **significant drift ($\text{PSI} \ge 0.25$)** between 2023 ($5.863\%$ fire rate) and 2024 ($3.727\%$): `soil_moist_mean` (**$0.4983$**), `vpd_72h_max_kpa` (**$0.3768$**), and `days_since_rain` (**$0.2935$**, mean rising from $11.38\text{ d}$ to $21.66\text{ d}$), plus moderate shift on `rh_2m_min_pct` ($0.1012$). Although predicted MLP probability PSI remains low ($0.0252 < 0.10$), severe hydro-climatic ENSO shifts confirm that static 2-year training requires automated monthly PSI drift tracking and multi-year (2015–2025) retraining.

![Algorithmic Fairness, Regime Disparity, Elevation & Inter-Annual PSI Drift Audit](figures/fig54_algorithmic_fairness_and_bias_audit.png)

### 3.3 Deliverable 2: Algorithmic Risk Matrix

| Risk | Potential Impact | Mitigation |
| :--- | :--- | :--- |
| **R01 — Data & Reporting Bias (Class Imbalance $4.79\%$ + VIIRS Cloud/Canopy Masking)** *(Pre: $20 \to$ Post: $6$, $-70\%$)* | **False Negative Impact:** Missed early ignitions under dense Sierra Fría pine canopy or cool-dry winter cured grasses delay brigade arrival, risking catastrophic crown fires. | Maintain dual-model screening gate ($\tau_{\text{sens}}=0.0977$ + $\tau^*=0.615$), enforce Activity 10 Cluster 0 winter guardrail (rescued $13$ holdout fires), and fuse all-weather Sentinel-1 C-SAR moisture in TRL 7. |
| **R02 — Spatial Sampling Bias (25 Discrete Nodes; $224.6\text{ km}^2$/node; Gini $0.701$)** *(Pre: $16 \to$ Post: $4$, $-75\%$)* | Micro-canyon wind eddies or boundary-parcel ignitions situated between discrete monitoring nodes may be smoothed out or spatially misattributed. | Preserve 509-point IDW heatmap interpolation + adiabatic downscaling ($\Gamma = -6.5^\circ\text{C/km}$); migrate to Uber H3 Resolution-8 hexagons in TRL 7 and mandate brigade ground-truthing near municipal boundaries. |
| **R03 — Ecological Regime & Elevation Model Bias (Valley FPR $34.8\%$ vs. Foothill Recall $36.1\%$)** *(Pre: $16 \to$ Post: $4$, $-75\%$)* | **False Positive Impact:** Alert fatigue for CONAFOR dispatchers and excessive burn-deferral friction for valley farmers during spring heatwaves, alongside under-sensitivity in transitional foothills ($2,000\text{–}2,400\text{ m}$). | Decouple Stage 1 (PTZ scan & voluntary NOM-015 watch) from Stage 2 (brigade pre-positioning), run quarterly subgroup $\text{EOD}$/$\Delta\text{FPR}$ audits, and surface an explicit **Cluster 1 MLP–SVC Divergence Flag** when $|\hat{p}_{\text{MLP}}-\hat{p}_{\text{SVC}}| > 0.50$. |
| **R04 — Automation Bias & Dispatcher Over-Reliance** *(Pre: $20 \to$ Post: $3$, $-85\%$)* | Uncritical acceptance of red probability alerts could misallocate limited brigades away from emerging real fires or prompt unjustified emergency restrictions without field verification. | Enforce strict **Human-in-the-Loop (HITL)** dispatch policy: zero autonomous mobilization; require inspection of top-3 plain-Spanish SHAP drivers, PTZ/weather confirmation, and logged human override justification in PostgreSQL. |
| **R05 — Rural Stigmatization & Punitive Misuse Risk (Pilot `P12`)** *(Pre: $16 \to$ Post: $2$, $-87.5\%$)* | *Ejidatarios* may abandon the tool or perform unannounced clandestine burns if they suspect digital logs could trigger SEMARNAT/PROFEPA fines. | Codify the **Non-Punitive Ejidal Data Charter** with *Comisariados Ejidales*, guarantee zero-PII anonymous rural lookup, and store only voxel-level environmental telemetry. |
| **R06 — Unauthenticated API Endpoints, Plaintext HTTP & Default Dev Credentials** *(Pre: $25 \to$ Post: $3$, $-88\%$)* | Unauthorized actors could spoof Stage 2 red alerts, poison telemetry logs via `POST /api/v1/assess-risk`, or tamper with PostgreSQL audit history. | **Mandatory Pre-Deploy Gate:** Terminate traffic with TLS 1.3 reverse proxy, enforce OAuth2/JWT RBAC (`Dispatcher`, `Brigade`, `Auditor`, `Anonymous_Rural`), and replace Compose dev defaults with Secret Vault injection. |
| **R07 — Model Artifact Tampering & Pickle Deserialization (`.pkl`)** *(Pre: $15 \to$ Post: $2$, $-86.7\%$)* | Compromised `.pkl` binaries could execute arbitrary code during `joblib.load()` or silently alter alert thresholds; scikit-learn version mismatch (`1.8.0` vs `1.9.1`) risks serialization instability. | Maintain `:ro` container mounts, enforce automated startup **SHA-256 verification** against `models/activity5_governance_summary.json`, and migrate `.pkl` models to **ONNX / `skops`** before TRL 7. |
| **R08 — Inter-Annual Climate & ENSO Drift (Max $\text{PSI} = 0.498$)** *(Pre: $16 \to$ Post: $4$, $-75\%$)* | Severe El Niño / La Niña precipitation anomalies degrade calibration over time, elevating Brier error and shifting optimal dispatch thresholds. | Run automated monthly $\text{PSI}$ and rolling Brier checks (`Warn ≥ 0.10`, `Halt ≥ 0.25`), retrain on multi-year 2015–2025 data each February, and activate the SPPIF + Tetens $VPD$ Kill-Switch on critical drift. |
| **R09 — Rural Digital Divide & Zero-Signal Mountain Connectivity Drop (SUS Gap $20.62\text{ pts}$)** *(Pre: $20 \to$ Post: $4$, $-80\%$)* | CartoDB tiles fail inside zero-signal Sierra Fría canyons (`P05`), and WebGL overhead excludes 3G rural smartphones (`P09`–`P11`), creating unequal protection across communities. | Bundle offline **MBTiles/PWA** basemap packs for brigade tablets, deploy lightweight **Modo Productor Rural** + WhatsApp/SMS NOM-015 traffic-light alerts, and add Spanish audio readouts. |
| **R10 — Long-Term Operational & Maintenance Sustainability** *(Pre: $9 \to$ Post: $2$, $-77.8\%$)* | System abandonment post-pilot if cloud compute costs or manual dataset maintenance exceed local municipal forestry budgets. | Sustain ultra-lightweight zero-GPU CPU inference (`MLP 147 KB`, `1D-CNN 97 KB`, `<37 ms` E2E, `< USD 15/month`), automate daily open Copernicus ingestion, and formalize an annual UTR–CONAFOR stewardship agreement. |

Across all 10 risks (`governance/risk_register.md`), implementing the governance controls reduces mean composite severity from **$17.30$ (High)** to **$3.40$ (Low / Acceptable)**—an **$80.3\%$ risk reduction** with every residual score at or below the acceptable ceiling ($R' \le 6$), as shown in **Figure 55**.

![ISO/IEC 23894 & NIST AI RMF Pre- vs. Post-Mitigation Risk Severity Heatmap](figures/fig55_risk_register_heatmap_and_mitigation.png)

---

## 4. Responsible AI Governance Framework (Phase 2 — Step 3)

### 4.1 Deliverable 3: Responsible AI Governance Framework Architecture
TERRA-FIRE's operational governance architecture (`governance/governance_framework.md`) maps the four **NIST AI RMF 1.0** functions (**Govern, Map, Measure, Manage**) directly onto its 5-container microservices pipeline, integrating Human-in-the-Loop (HITL) authority, immutable PostgreSQL auditability, XAI transparency, and automated Kill-Switch safeguards:

```mermaid
flowchart LR
    subgraph NIST["NIST AI RMF 1.0 Governance Pillars"]
        G["1. GOVERN\nUTR-CONAFOR Committee\nNon-Punitive Charter"]
        M["2. MAP\n25 Voxels · 4 Regimes\nZero-PII Scope"]
        ME["3. MEASURE\nEOD · ΔFPR · Brier\nSHAP/LIME · PSI Drift"]
        MA["4. MANAGE\nTwo-Tier Gate · TLS/JWT\nKill-Switch Fallback"]
    end

    subgraph PIPE["Containerized Inference & XAI Pipeline (:ro Artifacts)"]
        A["Data & SHA-256 Gate\nERA5 + S2 + GLO-30\nMLP / SVC / K-Means"] --> B["Two-Tier Decision Gate\nStage 0 | Stage 1 (τ_sens/C0)\nStage 2 (τ*=0.615)"]
        B --> C["XAI Service (:8002)\nKernelSHAP + LIME\nGrouped Spatial Effect\nPlain-Spanish Cards"]
    end

    subgraph HITL["Human-in-the-Loop (HITL) Decision Authority"]
        D["CONAFOR Dispatcher (HITL)\nReviews Heatmap + SHAP\nAuthorizes/Overrides Dispatch"]
        E["Brigade Leader (HOTL)\nField Ground-Truthing\nSierra Fría Patrols"]
        F["Rural Ejidatario (Advisory)\nAnonymous NOM-015\nTraffic-Light Guidance"]
    end

    subgraph AUDIT["Auditability & Lifecycle Monitoring"]
        DB[("PostgreSQL 16 (:5432)\nrisk_assessments\nxai_audit_logs")]
        MON["Monthly PSI & Quarterly\nFairness Audit Daemon"]
        KS["Kill-Switch Protocol\nFallback: CONAFOR SPPIF\n+ Tetens VPD > 2.0 kPa"]
    end

    G -.-> A
    M -.-> B
    ME -.-> C
    MA -.-> KS

    C --> D
    C --> E
    C --> F
    D --> DB
    E --> DB
    DB --> MON
    MON -->|"PSI >= 0.25 or Brier > 0.10"| KS
    KS -.->|"Halts AI Stage 2"| B
```

![End-to-End Responsible AI Governance & Human-in-the-Loop Oversight Architecture](figures/fig53_governance_framework_architecture.png)

### 4.2 Four Operational Governance Policies

1. **Human Oversight Policy (Who Supervises Decisions?):**
   - **CONAFOR / State Civil Protection Tactical Dispatchers (HITL):** Hold exclusive legal and operational authority to confirm, escalate, or override Stage 2 Red Dispatch alerts after inspecting plain-Spanish KernelSHAP drivers and cross-checking PTZ thermal cameras and CONAGUA weather stations. Every human confirmation or override (`OVERRIDE_WEATHER`, `OVERRIDE_PTZ_CLEAR`, `OVERRIDE_PRESCRIBED_BURN`) is logged.
   - **Community Fire Brigade Leaders (HOTL):** Perform field ground-truthing in Sierra Fría and foothill corridors, validating fuel moisture and access routes while retaining authority to request local risk upgrades or downgrades.
   - **Municipal Authorities & *Comisariados Ejidales* (Co-Governance & Contestation):** Oversee the Non-Punitive Ejidal Data Charter and exercise a formal non-punitive contestation channel if recurring valley alerts disrupt scheduled NOM-015 burns.
   - **Rural Producers / *Ejidatarios* (Advisory Users):** Receive voluntary, anonymous Green/Yellow/Red NOM-015 guidance with zero individual tracking.
2. **Auditability Policy (How Can Predictions Be Reviewed?):**
   - Every transaction through `terrafire_backend:8000` is recorded atomically in PostgreSQL 16 (`database/init.sql`) across **`monitoring_nodes`** (`25` seeded voxels), **`risk_assessments`** (`assessment_id` UUID, timestamp, `telemetry_json` JSONB, `ignition_prob_mlp`, `screening_prob_svc`, `alert_tier`, `cluster_id`, PCA coordinates, `latency_ms`), and **`xai_audit_logs`** (`xai_method`, $\phi_0 = 0.153412$, `additivity_error`, full SHAP/LIME JSONB attributions, and exact bilingual Spanish/English NOM-015 narratives).
   - Pre-production hardening adds append-only SQL triggers (prohibiting `UPDATE`/`DELETE` from application roles), logs human dispatcher confirmations/overrides, and enforces a 5-year anonymized environmental audit retention policy.
3. **Transparency Policy (How Are Decisions Explained?):**
   - **Two-Tier Escalation Gate:** `STAGE 0 (Green)` ($\hat{p}_{\text{MLP}} < 0.615 \land \hat{p}_{\text{SVC}} < 0.0977$); `STAGE 1 (Yellow Watch)` ($\hat{p}_{\text{SVC}} \ge 0.0977$ **or** Cluster 0 Winter Guardrail `Cluster == 0`, `NDMI < 0`, $\hat{p}_{\text{MLP}} \ge 0.35$); `STAGE 2 (Red Dispatch)` ($\hat{p}_{\text{MLP}} \ge 0.615$).
   - **Field Communication Guardrails:** Plain-Spanish tooltips on the Aguascalientes heatmap aggregate collinear spatial drivers ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) into *"Interfaz Agrícola y Caminos"* (Activity 10 Guardrail #1), flag epistemic MLP–SVC divergence ($|\hat{p}_{\text{MLP}} - \hat{p}_{\text{SVC}}| > 0.50$ in Cluster 1), and keep raw JSON, Tetens $VPD$, and waterfall plots one click away in the technical expander.
4. **Continuous Monitoring, Recalibration & Kill-Switch Policy (How Will the System Be Monitored?):**
   - **Monthly PSI Drift Daemon:** Computes feature and output $\text{PSI}$ (`Warn ≥ 0.10`, `Critical ≥ 0.25`) plus rolling Brier error (`Warn > 0.08`, `Critical > 0.10`).
   - **Quarterly Fairness Audit:** Re-executes `src/governance_audit_runner.py` across Clusters 0–3 to track $\text{EOD}$ and $\Delta\text{FPR}$ stability.
   - **Annual Pre-Dry-Season Recalibration (February):** Retrains and re-calibrates on the expanded multi-year (2015–2025) window under UTR–CONAFOR Governance Committee sign-off.
   - **Emergency Kill-Switch & Safe Fallback:** Triggered automatically on any SHA-256 mismatch, container fault, or severe unmitigated drift (or manually by the Shift Commander). Immediately halts AI Stage 2 alerts, logs `KILL_SWITCH_ACTIVATED` in PostgreSQL, and reverts the UI to **Deterministic Fallback Mode** (CONAFOR SPPIF + Tetens $VPD > 2.0\text{ kPa}$ and $\text{RH} < 20\%$ statutory rules).

---

## 5. Security, Sustainability, and Inclusion Assessment (Phase 2 — Step 4)

### 5.1 Cybersecurity, Green AI Sustainability & Rural Digital Inclusion Evaluation
1. **Cybersecurity (ISO/IEC 27001:2022 & OWASP API/ML Top 10):**
   - *Current Strengths:* Container network isolation (`terrafire_net`), read-only (`:ro`) model and Parquet mounts, Pydantic schema validation, SQL `CHECK` constraints, and verified SHA-256 baseline digests for all 7 frozen artifacts.
   - *Verified Production Gaps:* `backend:8000`, `prediction:8001`, and `explainability:8002` currently expose unauthenticated HTTP endpoints inside the local Docker stack; `containers/docker-compose.yml` contains a development fallback password (`terrafire_pass`); PostgreSQL connections lack enforced TLS; and scikit-learn `.pkl` files carry inherent pickle deserialization risk (evidenced by the `1.8.0` $\to$ `1.9.1` unpickling warning during read-only loading).
2. **Operational & Environmental Sustainability (Green AI — Schwartz et al., 2020):**
   - Unlike energy-intensive Large Language Models or multi-GPU vision pipelines, TERRA-FIRE's predictive core is ultra-compact: `MLPClassifier` ($2,945$ parameters, **`147.2 KB`**, `3.0 ms` CPU batch inference) and Activity 9's `TemporalWildfire1DCNN` ($21,793$ parameters, **`97.1 KB`**, `16.2 ms` CPU inference). Full 5-container interactive latency averages **`30.70 ms`** on commodity CPU hardware with **zero GPU dependency** and an estimated state-wide cloud operating cost under **USD 15/month** (Zero-CapEx planetary sensing via free Copernicus/ECMWF/NASA feeds). For optional future edge weather relays in Sierra Fría, compact inference fits comfortably within low-wattage solar + LoRaWAN node budgets.
3. **Accessibility, Fair Access & Rural Inclusion:**
   - Activity 6's $N = 12$ pilot proved high overall acceptance (**SUS $= 80.42 \pm 10.05$**, **TCR $= 93.33\%$**, **91.7% Tactical Heatmap preference**), but revealed a critical **$20.62$-point usability equity gap** between command-center CONAFOR dispatchers (`SUS = 90.62`, `TCR = 100.0%`, `37.8 s/task`) and rural *ejidatarios* (`SUS = 70.00`, `TCR = 85.0%`, `71.3 s/task`), compounded by CartoDB basemap loss in zero-signal Sierra Fría canyons (`P05`), heavy WebGL rendering on 3G rural smartphones (`P09`, `P11`), unfamiliar acronyms (`VPD`, `NDMI` — `P10`), and fear of punitive surveillance (`P12`).

### 5.2 Deliverable 4: Sustainability and Inclusion Matrix

| Area | Assessment | Recommendation |
| :--- | :--- | :--- |
| **Security** | **Moderate-to-Conditional (`72.0%`):** Strong container isolation (`terrafire_net`), `:ro` mounts, PostgreSQL schema integrity, and SHA-256 manifest exist, but the prototype lacks external TLS 1.3 encryption, OAuth2/JWT API authentication/RBAC, secret-vault credential management, PostgreSQL encryption-at-rest, and non-pickle model serialization (`R06`, `R07`). | Enforce four mandatory pre-deployment controls before state-wide exposure: (1) TLS 1.3 reverse proxy (Nginx/Traefik) + PostgreSQL SSL/encryption; (2) OAuth2/JWT RBAC (`Dispatcher`, `Brigade_Leader`, `Governance_Auditor`, `Anonymous_Rural`); (3) Docker Secrets / Vault injection removing all dev defaults; and (4) automated SHA-256 boot verification + `.pkl` $\to$ **ONNX / `skops`** migration. |
| **Sustainability** | **Strong (`Green AI` Ready):** Ultra-lightweight CPU-only architecture (`MLP 147.2 KB`, `1D-CNN 97.1 KB`, `<37 ms` E2E latency, zero GPUs) powered by royalty-free open Copernicus/ECMWF/NASA telemetry delivers state-wide coverage at **< USD 15/month** cloud cost, compatible with low-power solar/LoRa edge extensions and minimal carbon footprint. | Formalize an annual **UTR–CONAFOR Technical Stewardship MOU** covering automated daily 06:00 CST ERA5-Land/CONAGUA ingestion, scheduled February pre-dry-season recalibration, container security patching, and open-source student/engineer knowledge transfer to guarantee multi-year institutional continuity. |
| **Inclusion** | **Good with Targeted Equity Gap:** Single-screen plain-Spanish Aguascalientes Tactical Heatmap achieved `91.7%` user preference (`100%` among brigades and farmers) and `4.43/5.0` XAI clarity, yet rural *ejidatarios* scored $20.62$ SUS points lower than dispatchers due to 3G WebGL lag, technical acronyms, zero-signal mountain tile drops (`P05`), and punitive surveillance concerns (`P12`). | Deploy four inclusion upgrades prior to public rural release: (1) offline **MBTiles + PWA Service Worker** basemaps & water-point/firebreak layers for Sierra Fría brigades; (2) ultra-lightweight **Modo Productor Rural** + opt-in **WhatsApp/SMS NOM-015** daily traffic-light alerts; (3) plain-Spanish glossary popovers & audio readouts; and (4) institutional ratification of the anonymous **Non-Punitive Ejidal Data Charter** via *Promotores Digitales Forestales*. |

---

## 6. Responsible AI Readiness Assessment (Phase 3 — Step 5)

### 6.1 Weighted Governance Readiness Formula
Overall Responsible AI deployment readiness is quantified via the **Weighted Governance Readiness Score ($G_{\text{score}}$)** across the five mandatory rubric dimensions, requiring **both** a composite score $\ge 80.0\%$ **and** every individual pillar $\ge 80.0\%$ for unconditional state-wide rollout:

$$G_{\text{score}} = \sum_{k=1}^{5} w_k \cdot S_k = 0.20(88.0) + 0.25(87.5) + 0.20(86.0) + 0.20(72.0) + 0.15(93.5) = 85.10\%$$

While four pillars exceed the $80.0\%$ autonomous rollout gate—led by **Transparency Readiness ($93.5\%$)** and **Ethics Readiness ($88.0\%$)**—**Security Readiness ($72.0\%$)** sits $8.0$ percentage points below the mandatory $80.0\%$ production floor. Fulfilling the four bounded pre-deployment conditions elevates Security Readiness to $93.0\%$ and lifts projected composite maturity to **$G_{\text{post}} = 94.30\%$** (**Figure 56**).

### 6.2 Deliverable 5: Responsible AI Readiness Matrix

| Criterion | Assessment | Evidence |
| :--- | :--- | :--- |
| **Ethics** | **PASS — `88.0%`** *(Weight: 20%; Post-Condition: `94.0%`)* | Zero-PII environmental telemetry (`18,275` rows); quantitative subgroup fairness audit across Clusters 0–3 (Two-Tier Recall $83.33\%$ in C2, $80.30\%$ in C0 with $13$ winter rescues, C1 FPR $0.95\%$); strict HITL non-punitive NOM-015 policy; and Non-Punitive Ejidal Data Charter directly addressing pilot participant `P12` (`governance/ethics_assessment.md`, `fig54`). |
| **Governance** | **PASS — `87.5%`** *(Weight: 25%; Post-Condition: `95.0%`)* | End-to-end 4-pillar **NIST AI RMF 1.0** architecture (`governance/governance_framework.md`, `fig53`); explicit HITL/HOTL role matrix (CONAFOR Dispatchers, Brigade Leaders, *Comisariados Ejidales*, Governance Committee); immutable PostgreSQL 16 relational logging (`risk_assessments`, `xai_audit_logs`, `79/79` ACID commits); monthly PSI drift thresholds; and deterministic SPPIF + Tetens $VPD$ Kill-Switch SOP. |
| **Compliance** | **PASS — `86.0%`** *(Weight: 20%; Post-Condition: `94.0%`)* | Comprehensive normative mapping (`governance/compliance_assessment.md`) confirming alignment with **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023** ($-80.3\%$ mean risk reduction across `R01`–`R10`, `fig55`), **NOM-015-SEMARNAT/AGRICULTURA-2023**, **LGDFS**, **LGPDPPSO/LFPDPPP**, and permissive open-source / Copernicus CC-BY-4.0 / NASA open licensing. |
| **Security** | **CONDITIONAL (PRE-DEPLOY GATE) — `72.0%`** *(Weight: 20%; Post-Condition: `93.0%`)* | Isolated Docker bridge `terrafire_net`, read-only (`:ro`) volume mounts, SQL schema constraints, and complete SHA-256 cryptographic manifest (`models/activity5_governance_summary.json`) are verified; however, external TLS 1.3, OAuth2/JWT RBAC, secret-vault credential injection, and `.pkl` $\to$ ONNX/`skops` migration remain mandatory pre-production security gates (`R06`, `R07`). |
| **Transparency** | **STRONG PASS — `93.5%`** *(Weight: 15%; Post-Condition: `96.0%`)* | Operational `terrafire_explainability:8002` microservice delivering real-time KernelSHAP ($\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$) and LIME (global Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$), Activity 10 grouped spatial SHAP guardrail, Cluster 1 epistemic divergence flag, and plain-Spanish Aguascalientes Tactical Heatmap tooltips (`Explainability Clarity = 4.43/5.0`, `91.7%` UI preference). |

![TERRA-FIRE Responsible AI Readiness Scorecard](figures/fig56_responsible_ai_readiness_scorecard.png)

---

## 7. Responsible Deployment Recommendation (Phase 3 — Step 6)

### 7.1 Deliverable 6: Responsible AI Governance Assessment and Recommendation

> [!important] OFFICIAL RESPONSIBLE DEPLOYMENT CLASSIFICATION: **`CONDITIONALLY READY`**
> Based on verified empirical telemetry (`models/activity5_governance_summary.json`), quantitative subgroup fairness auditing (`fig54`), ISO/IEC 23894 risk mitigation (`fig55`), and the multi-pillar Responsible AI Readiness Scorecard (**$G_{\text{score}} = 85.10\%$**, `fig56`), project **TERRA-FIRE** is formally classified as **`CONDITIONALLY READY`** (neither prematurely *Ready for Unconditional Rollout* nor stalled at *Additional Governance Required*).

#### Operational Authorization Scope
- **Authorized Immediately (Controlled Institutional Sandbox):** Internal deployment inside a firewalled CONAFOR Aguascalientes / State Civil Protection network for supervised 2027 dry-season shadow operations under strict Human-in-the-Loop (HITL) oversight.
- **Gated Pending Pre-Deployment Conditions (Full State-Wide Public & Field Rollout):** Public exposure across all 11 Aguascalientes municipalities, rural *ejidos*, and mobile brigade devices is authorized **strictly upon verifiable closure of four bounded conditions**:

| Condition ID | Mandatory Pre-Deployment Gate | Verification Artifact / Acceptance Test | Target Owner |
| :---: | :--- | :--- | :--- |
| **C1 (Security)** | Deploy **TLS 1.3** reverse proxy, **OAuth2/JWT RBAC** (`Dispatcher`, `Brigade_Leader`, `Governance_Auditor`, `Anonymous_Rural`), PostgreSQL SSL, and secret-vault credentials (eliminating all Compose dev defaults). | OWASP API penetration check PASS; zero unauthenticated writes to `POST /api/v1/assess-risk`; `Security Readiness >= 85%`. | SecOps & Backend Lead |
| **C2 (Integrity)** | Activate automated **SHA-256 startup verification** against `models/activity5_governance_summary.json` and migrate frozen `.pkl` classifiers to **ONNX / `skops`** (plus append-only SQL audit triggers). | Container refuses boot on 1-bit model tamper test; zero `pickle` deserialization calls in production containers. | MLOps Lead |
| **C3 (Drift & Safety)** | Deploy automated monthly **PSI / Brier drift monitoring daemon**, activate multi-year (2015–2025) February recalibration schedule, and perform live fire-drill verification of the **SPPIF + Tetens $VPD$ Kill-Switch** & Cluster 1 divergence flag. | Simulated $\text{PSI} = 0.30$ automatically switches UI to `SAFE_FALLBACK` banner and logs `KILL_SWITCH_ACTIVATED` in PostgreSQL. | Governance & MLOps Lead |
| **C4 (Inclusion)** | Bundle **offline MBTiles/PWA** basemap packs for Sierra Fría brigades (`P05`), launch lightweight anonymous **Modo Productor Rural + WhatsApp/SMS NOM-015** alerts (`P09`–`P11`), and ratify the **Non-Punitive Ejidal Data Charter** (`P12`). | Zero-signal airplane-mode map rendering PASS in Sierra Fría; rural cohort SUS improves from $70.0 \to \ge 80.0$. | Product & CONAFOR Liaison |

---

## 8. Conclusion (Executive Summary)

1. **Ethical Findings:** TERRA-FIRE demonstrates strong ethical alignment by shifting Mexican wildfire protection from reactive suppression to 48–72h anticipatory prevention using **zero-PII environmental telemetry**, real-time KernelSHAP/LIME transparency ($\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$, $\rho = 0.9091$, stakeholder XAI clarity $4.43/5.0$), strict Human-in-the-Loop dispatch authority, and a **Non-Punitive Ejidal Data Charter** protecting rural *ejidatarios* from surveillance or unfair sanctions (`P12`).
2. **Compliance Findings:** The platform is substantially aligned with **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **NOM-015-SEMARNAT/AGRICULTURA-2023**, **LGDFS**, **LFPDPPP/LGPDPPSO**, and permissive open-source / Copernicus CC-BY-4.0 / NASA open data licenses. The primary compliance gap resides in **ISO/IEC 27001:2022** operational security (`72.0%`), specifically external TLS 1.3, JWT RBAC, secret management, and non-pickle model serialization.
3. **Governance Findings:** A complete four-pillar **NIST AI RMF** operational governance architecture (`governance/governance_framework.md`, `fig53`) institutionalizes unambiguous HITL/HOTL accountability across CONAFOR Dispatchers, Community Brigade Leaders, and *Comisariados Ejidales*, backed by atomic PostgreSQL 16 forensic logging (`risk_assessments`, `xai_audit_logs`), grouped spatial SHAP tooltips, Cluster 1 epistemic divergence flags, monthly PSI drift tracking, and an emergency Kill-Switch reverting safely to statutory SPPIF + Tetens $VPD$ rules.
4. **Major Risks:** Quantitative auditing (`src/governance_audit_runner.py`, `governance/risk_register.md`) exposed ten concrete risks led by unauthenticated prototype APIs & dev credentials (`R06`: $25/25$), class imbalance ($4.79\%$) & VIIRS canopy masking (`R01`: $20/25$), dispatcher automation bias (`R04`: $20/25$), the $20.62$-point rural usability gap & zero-signal mountain basemap drops (`R09`: $20/25$), 25-node spatial concentration ($\text{Gini} = 0.7005$, `R02`: $16/25$), valley vs. foothill regime disparity ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier, Foothill Recall $36.11\%$, `R03`: $16/25$), and significant 2023$\to$2024 ENSO hydro-climatic drift (`soil_moist_mean` $\text{PSI} = 0.498$, `vpd_72h_max_kpa` $0.377$, `days_since_rain` $0.294$, `R08`: $16/25$).
5. **Mitigation Strategies:** The ten-control technical, cryptographic, and socio-technical mitigation suite reduces mean ISO/IEC 23894 composite risk severity by **$80.3\%$** ($17.30 \to 3.40$, all residual scores $\le 6/25$; `fig55`), while ultra-lightweight CPU inference (`MLP 147.2 KB`, `1D-CNN 97.1 KB`, `<37 ms`, `< USD 15/month`, zero GPU) secures long-term Green AI sustainability.
6. **Responsible Deployment Recommendation:** Achieving **$G_{\text{score}} = 85.10\%$** (projected **$94.30\%$** post-hardening), **TERRA-FIRE is formally classified as `CONDITIONALLY READY`**—cleared immediately for firewalled CONAFOR shadow operations and cleared for full state-wide Aguascalientes deployment upon verifying Conditions **C1 (TLS 1.3 + JWT RBAC)**, **C2 (SHA-256 + ONNX/`skops`)**, **C3 (Automated PSI Daemon + Kill-Switch)**, and **C4 (Offline MBTiles/PWA + Anonymous Rural NOM-015 Mode)**.

---

## 9. References

- Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and machine learning: Limitations and opportunities*. MIT Press. https://fairmlbook.org/
- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, I. L. McClelland, & B. Weerdmeester (Eds.), *Usability evaluation in industry* (pp. 189–194). Taylor & Francis.
- Congreso de la Unión [México]. (2010). *Ley Federal de Protección de Datos Personales en Posesión de los Particulares (LFPDPPP)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LFPDPPP.pdf
- Congreso de la Unión [México]. (2017). *Ley General de Protección de Datos Personales en Posesión de Sujetos Obligados (LGPDPPSO)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LGPDPPSO.pdf
- Congreso de la Unión [México]. (2018, última reforma 2024). *Ley General de Desarrollo Forestal Sustentable (LGDFS)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LGDFS.pdf
- Davis, F. D. (1989). Perceived usefulness, perceived ease of use, and user acceptance of information technology. *MIS Quarterly*, 13(3), 319–340. https://doi.org/10.2307/249008
- European Union [Copernicus]. (2024). *Copernicus Sentinel Data Terms and Conditions & ECMWF ERA5-Land Open Data License (CC-BY-4.0)*. European Commission / ESA / ECMWF. https://dataspace.copernicus.eu/
- Floridi, L., Cowls, J., Beltrametti, M., Chatila, R., Chazerand, P., Dignum, V., Luetge, C., Madelin, R., Pagallo, U., Rossi, F., Schafer, B., Valcke, P., & Vayena, E. (2018). AI4People—An ethical framework for a good AI society: Opportunities, risks, principles, and recommendations. *Minds and Machines*, 28(4), 689–707. https://doi.org/10.1007/s11023-018-9482-5
- Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)*, 29, 3315–3323.
- International Organization for Standardization & International Electrotechnical Commission [ISO/IEC]. (2022). *Information security, cybersecurity and privacy protection — Information security management systems — Requirements* (ISO/IEC Standard No. 27001:2022). ISO. https://www.iso.org/standard/27001
- International Organization for Standardization & International Electrotechnical Commission [ISO/IEC]. (2023). *Information technology — Artificial intelligence — Guidance on risk management* (ISO/IEC Standard No. 23894:2023). ISO. https://www.iso.org/standard/77304.html
- Jobin, A., Ienca, M., & Vayena, E. (2019). The global landscape of AI ethics guidelines. *Nature Machine Intelligence*, 1(9), 389–399. https://doi.org/10.1038/s42256-019-0088-2
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 4765–4774.
- Microsoft. (2022). *Microsoft Responsible AI Standard, v2: General requirements*. Microsoft Corporation. https://www.microsoft.com/en-us/ai/responsible-ai
- National Institute of Standards and Technology [NIST]. (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)* (NIST AI 100-1). U.S. Department of Commerce. https://doi.org/10.6028/NIST.AI.100-1
- Open Worldwide Application Security Project [OWASP]. (2023). *OWASP API Security Top 10 (2023)* & *OWASP Machine Learning Security Top 10*. OWASP Foundation. https://owasp.org/API-Security/
- Organisation for Economic Co-operation and Development [OECD]. (2024). *Recommendation of the Council on Artificial Intelligence* (OECD/LEGAL/0449, revised May 2024; original adopted 2019). OECD Legal Instruments. https://legalinstruments.oecd.org/en/instruments/oecd-legal-0449
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778
- Schwartz, R., Dodge, J., Smith, N. A., & Etzioni, O. (2020). Green AI. *Communications of the ACM*, 63(12), 54–63. https://doi.org/10.1145/3381831
- Secretaría de Medio Ambiente y Recursos Naturales [SEMARNAT] & Secretaría de Agricultura y Desarrollo Rural [AGRICULTURA]. (2023). *Norma Oficial Mexicana NOM-015-SEMARNAT/AGRICULTURA-2023, Que establece las especificaciones técnicas de los métodos de uso del fuego en los terrenos forestales y en los terrenos de uso agropecuario*. Diario Oficial de la Federación (DOF), México.
- United Nations Educational, Scientific and Cultural Organization [UNESCO]. (2021). *Recommendation on the Ethics of Artificial Intelligence* (SHS/BIO/PI/2021/1). UNESCO. https://unesdoc.unesco.org/ark:/48223/pf0000381137
- Yurdakul, B., & Naranjo, J. (2020). Statistical properties of the Population Stability Index. *Journal of Risk Model Validation*, 14(4), 89–100. https://doi.org/10.21314/JRMV.2020.227
