---
title: "TERRA-FIRE: Phase 1 Ethical Assessment"
project: "TERRA-FIRE"
activity: "Activity 5. Responsible AI Governance Challenge"
course: "Disruptive Technologies (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
authors:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
advisor: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
status: "Phase 1 Complete — Grounded in TRL 6 Pilot & XAI Evidence"
---

# ⚖️ TERRA-FIRE: Ethical Assessment (`governance/ethics_assessment.md`)

> **Scope & Continuity Rule:** This ethical review evaluates the frozen, validated **TERRA-FIRE TRL 6 Smart Solution Prototype** (5-container Docker Compose stack with the Aguascalientes Tactical Geospatial Heatmap UI, `models/mlp_ann_model.pkl`, `models/svm_rbf_model.pkl`, `models/kmeans_segmentation_model.pkl`, KernelSHAP/LIME explainability microservice, and PostgreSQL 16 audit database). Zero models were retrained and zero architectures were redesigned.

---

## 1. Ethical Considerations Evaluation

### 1.1 Fairness & Territorial Non-Discrimination
Wildfire risk modeling does not classify protected demographic attributes directly; however, **spatial proxies**—notably distance to agricultural parcels (`dist_agri_m`, #1 SHAP driver at $22.15\%$ global share) and road corridors (`dist_roads_m`, #2 at $19.02\%$)—strongly correlate with rural *ejido* land tenure in Aguascalientes.
- **Empirical Subgroup Findings (`models/activity5_governance_summary.json`):** Across the untouched Activity 7 holdout test set ($N_{\text{test}} = 3,655, 175$ fires), the two-tier system achieves strong detection in high-hazard agricultural valleys (**Cluster 2 Extreme Heatwave Apex:** Recall $83.33\%$, FPR $34.81\%$; **Cluster 0 Dormant Cured Valley:** Recall $80.30\%$ with **13 winter cured-biomass guardrail rescues**, FPR $23.75\%$), while **Cluster 1 (Sierra Fría Forest Sanctuary)** maintains an ultra-low FPR of $0.95\%$ (MLP Recall $66.67\%$ on $n=6$ fires).
- **Equity Risk Identified:** Higher valley false-positive rates ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier / $10.26\text{ pp}$ MLP Stage 2) occur precisely where *ejidatarios* conduct legal *roza y quema* operations under **NOM-015-SEMARNAT/AGRICULTURA-2023**. If misappropriated as an automated enforcement or fining mechanism, high valley alert rates would disproportionately burden small-scale rural farmers (explicitly voiced by pilot participant `P12` in `pilot/user_feedback.csv`).
- **Ethical Safeguard:** TERRA-FIRE enforces a **Non-Punitive Ejidal Data Charter**: Stage 1/Stage 2 outputs serve strictly as preventive advisories and brigade pre-positioning signals, never as automated sanction triggers.

### 1.2 Transparency & Stakeholder Comprehension
Algorithmic opacity erodes institutional trust among forestry engineers and rural land stewards alike.
- **Technical Transparency:** Every 48–72h risk score rendered on the Aguascalientes Tactical Heatmap UI (`frontend/app.py`) is paired with real-time **KernelSHAP** ($\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$) and **LIME** attributions (global Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$), exposing the population baseline ($\phi_0 = 0.1534$), two-tier thresholds ($\tau_{\text{sens}} = 0.0977$, $\tau^* = 0.615$, Cluster 0 guardrail $\hat{p} \ge 0.35$), and grouped spatial effect ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) to prevent collinear sign-inversion confusion.
- **Stakeholder Validation:** In the Activity 6 TRL 6 pilot ($N = 12$), stakeholders rated **Explainability Clarity at $4.43 / 5.0$** and preferred the plain-Spanish Tactical Heatmap UI over the technical slider form by **$91.7\%$ (`11/12`)**.
- **Remaining Gap:** Rural producers (`P09`–`P12`) recorded a mean SUS of **$70.00$** versus **$90.62$** for CONAFOR dispatchers (**$20.62$-point usability equity gap**), citing unfamiliar acronyms (`VPD`, `NDMI`) inside the technical panel. Plain-Spanish glossary popovers and a simplified *Modo Productor Rural* are mandated pre-deployment improvements.

### 1.3 Accountability & Human Agency
TERRA-FIRE operates strictly as a **Decision-Support System (DSS)**—never an autonomous dispatch or regulatory enforcement engine.
- **Clear Accountability Chain:** CONAFOR / State Civil Protection Tactical Dispatchers hold sole Human-in-the-Loop (HITL) authority to confirm, escalate, or override Stage 2 Red Dispatch alerts after inspecting SHAP drivers and verifying via PTZ thermal cameras or field reports. Community Fire Brigade Leaders serve as Human-on-the-Loop (HOTL) ground-truth validators.
- **Immutable Auditability:** Every prediction and XAI narrative is persisted via ACID transactions in PostgreSQL 16 (`risk_assessments` + `xai_audit_logs` tables, `v_audit_history_summary` view, verified `79/79` commits in Activity 6), providing forensic post-incident traceability for municipal and federal oversight.

### 1.4 Explainability (SHAP / LIME Operational Integration)
Post-hoc explainability is embedded as an isolated microservice (`terrafire_explainability:8002`) rather than an offline research notebook:
- **Physical Consistency:** Activity 10 confirmed monotonic physical validity (`dist_agri_m` $\rho = -0.960$, `soil_moist_mean` $\rho = -0.753$, `rh_2m_min_pct` $\rho = -0.567$, `vpd_max_kpa` $\rho = +0.529$) and verified that Case 3's false positive ($\hat{p} = 0.9846$) reflected genuine unsparked extreme fire weather ($34.3^\circ\text{C}$, $9\%$ RH, $3.87\text{ kPa}$ VPD), not model malfunction.
- **Epistemic Guardrail:** Where the Activity 6 pilot surfaced a synthetic winter divergence between MLP ($95.4\%$) and SVC ($1.8\%$) in high-altitude `AGS_VOX_06`, governance mandates displaying an explicit **Model Uncertainty / Divergence Flag** whenever $|\hat{p}_{\text{MLP}} - \hat{p}_{\text{SVC}}| > 0.50$ in Cluster 1.

---

## 2. Regulatory, Privacy & Intellectual Property Considerations

### 2.1 Privacy & Data Minimization
- **Zero PII in Core Telemetry:** All 12 predictive inputs originate from aggregated environmental Earth Observation and reanalysis sources (Copernicus Sentinel-2 MSI, Copernicus GLO-30 DEM, ECMWF ERA5-Land, NASA FIRMS VIIRS 375 m, CONAFOR historical incident summaries). No citizen names, CURP identifiers, phone numbers, or personal GPS trajectories exist in `terra_fire_spatiotemporal_matrix_v1.parquet` or `monitoring_nodes`.
- **Protection of Rural Burn-Permit & Audit Logs:** If future TRL 7 workflows log voluntary NOM-015 burn advisories or dispatcher credentials in PostgreSQL (`risk_assessments` / future `burn_advisory_logs`), strict data minimization applies: rural producers must retain an **anonymous lookup mode** (querying by *ejido* voxel ID without login or personal metadata), while authenticated CONAFOR dispatcher IDs fall under Mexico's **LGPDPPSO** (*Ley General de Protección de Datos Personales en Posesión de Sujetos Obligados*) and private-partner deployments under **LFPDPPP** (*Ley Federal de Protección de Datos Personales en Posesión de los Particulares*).

### 2.2 Data Protection & Lifecycle Integrity
- **Current Controls:** Docker Compose mounts `models/` and `data/` strictly read-only (`:ro`), isolates inter-service traffic on `terrafire_net`, and enforces SQL schema constraints (`CHECK` bounds on probabilities and cluster IDs, foreign keys on `voxel_id` and `assessment_id`).
- **Pre-Deployment Security Requirements:** Prototype defaults (`POSTGRES_PASSWORD` fallback in `docker-compose.yml`, internal HTTP without TLS termination, unauthenticated FastAPI endpoints) must be hardened with TLS 1.3, secret-vault injection, PostgreSQL TLS + encryption-at-rest, and JWT RBAC prior to production rollout.

### 2.3 Intellectual Property & Open Licensing
- **Open-Source Software Stack:** Built on permissive open-source licenses—Python PSF, FastAPI (MIT), Streamlit (Apache 2.0), PyDeck (Apache 2.0), Scikit-Learn (BSD-3), PyTorch (BSD-3), SHAP (MIT), LIME (BSD-2), PostgreSQL (PostgreSQL License)—ensuring zero vendor lock-in for public forestry agencies.
- **Earth Observation & Government Open Data:** Copernicus Sentinel-2, GLO-30 DEM, and ECMWF ERA5-Land are governed by the free, full, and open **Copernicus Data Policy / CC-BY-4.0** (requiring attribution and modification notices); NASA FIRMS VIIRS is U.S. Government public-domain open data; CONAFOR IDEFOR fire registries follow Mexican Federal Open Data terms (*Libre Uso MX*).
- **Institutional Ownership:** Original TERRA-FIRE orchestration code, governance scripts, and academic deliverables belong to the student authors and **Universidad Tecnológica El Retoño (UTR)** under Mexican *Ley Federal del Derecho de Autor (LFDA)* academic open-innovation licensing for non-commercial public-interest collaboration with CONAFOR.

### 2.4 Sector-Specific Regulatory Compliance
- **NOM-015-SEMARNAT/AGRICULTURA-2023:** Establishes technical specifications for prescribed and agricultural fire use in forestry and agricultural lands in Mexico (mandatory *Aviso de Uso del Fuego*, burn windows, firebreaks, wind/moisture limits, and municipal/CONAFOR notification). TERRA-FIRE operationalizes NOM-015 advisories directly in plain-Spanish XAI tooltips without usurping statutory permitting authority.
- **Ley General de Desarrollo Forestal Sustentable (LGDFS):** Aligns with CONAFOR's national mandate for integrated fire management (*Manejo Integral del Fuego*), preventative risk reduction, and community brigade capacity building.

---

## 3. Summary Ethics and Compliance Matrix (Deliverable 1)

| Area | Assessment | Risk Level |
| :--- | :--- | :---: |
| **Ethics** | Strong human-centric ethical design anchored in life/ecosystem protection, KernelSHAP/LIME transparency ($\rho = 0.9091$, $\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$, XAI clarity $4.43/5.0$), strict HITL authority, and Non-Punitive Ejidal Charter. Residual ethical risks stem from higher agricultural valley false-positive pressure ($\Delta\text{FPR} = 33.86\text{ pp}$ two-tier) and a $20.62$-point rural vs. dispatcher SUS gap. | **Medium (Mitigated to Low with HITL & Rural Mode)** |
| **Privacy** | Core predictive matrix (`18,275` rows) and 25-node monitoring catalog contain **zero PII** (exclusively satellite/reanalysis environmental telemetry). Privacy exposure arises only if future NOM-015 burn-permit logs or dispatcher logins store farmer identities; mitigated via anonymous rural lookup and LGPDPPSO/LFPDPPP minimization controls. | **Low** |
| **Intellectual Property** | 100% open-source permissible stack (MIT / Apache 2.0 / BSD-3 / PostgreSQL License) combined with open Copernicus/ECMWF (CC-BY-4.0 attribution), NASA public-domain VIIRS, and CONAFOR Libre Uso MX datasets. Clear UTR academic authorship under LFDA with zero proprietary license violations. | **Low** |
| **Compliance** | High normative alignment with OECD AI Principles, UNESCO AI Ethics, NIST AI RMF 1.0, ISO/IEC 23894:2023, NOM-015-SEMARNAT/AGRICULTURA-2023, and LGDFS. However, full ISO/IEC 27001:2022 operational security compliance is **pending** pre-deployment TLS 1.3, OAuth2/JWT RBAC, secret management, and SHA-256 artifact gating. | **Medium (Conditional on Security Hardening)** |
