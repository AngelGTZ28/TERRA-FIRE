# TERRA-FIRE — Pilot Execution Plan (`pilot/pilot_plan.md`)

> **Project:** TERRA-FIRE (Predictive Wildfire Intelligence Engine)  
> **Activity:** Activity 6. Pilot Validation Challenge (TRL 5 Prototype Readiness $\to$ TRL 6 Pilot Evaluation)  
> **Course:** Integrative Project III (`LITD9A`, Sep–Dec 2026) — Universidad Tecnológica El Retoño (UTR)  
> **Advisor:** Dr. Sergio Valadez Godínez  
> **Authors:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
> **Date:** December 2, 2026  

---

## 1. Pilot Validation Objective & TRL 6 Mandate

The purpose of this Pilot Execution Plan is to evaluate whether the integrated **5-container Docker Smart Solution Prototype** of **TERRA-FIRE**—featuring the updated single-screen **Aguascalientes Tactical Geospatial Wildfire Heatmap UI** (`frontend/app.py`, Streamlit + PyDeck on `:8501`)—can operate reliably, transparently, and usefully under realistic operational workflows with representative stakeholders.

In strict adherence to the Activity 6 validation mandate:
- **Zero model retraining:** Frozen validated artifacts (`models/mlp_ann_model.pkl`, `models/svm_rbf_model.pkl`, `models/kmeans_segmentation_model.pkl`, `models/activity10_xai_summary.json`, and `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet`) are mounted strictly read-only (`:ro`).
- **Zero architecture redesign:** Evaluation operates directly on the 5-container Docker Compose topology (`frontend:8501`, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432` on `terrafire_net`).
- **Methodological transparency:** All operational workflow executions run deterministically against the live prototype engines (`src/pilot_validation_runner.py`, `random_state = 42`), while stakeholder usability, TAM, and SUS instruments are collected via a controlled, structured representative pilot protocol ($N = 12$ domain-profiled participants, zero fabricated external agency endorsements).

---

## 2. Target User Cohorts ($N = 12$)

| Cohort ID | Stakeholder Profile | Sample ($n$) | Representative Municipalities / Zones | Operational Device Context | Primary Decision Need |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **C1** | **CONAFOR / Civil Protection Tactical Dispatchers** | 4 (`P01`–`P04`) | Aguascalientes (Interfaz Este), Jesús María (Corredor Agrícola), San José de Gracia (Piedemonte), Pabellón de Arteaga (Valle) | Command Desktops & Operations Laptop (LAN/Fiber) | Rapid statewide 25-node spatial triage, SHAP/LIME justification, and PostgreSQL audit traceability |
| **C2** | **Community Fire Brigade Leaders** | 4 (`P05`–`P08`) | Sierra Fría (Ladera Norte), Calvillo (Sierra del Laurel), San Francisco de los Romo, Rincón de Romos (Oeste) | Rugged Field Tablets & Mobile-Hotspot Laptop (3G/4G) | Pre-positioning patrol units, interpreting local risk hotspots, and verifying thermal PTZ scan zones |
| **C3** | **Rural Agricultural Producers / Ejidatarios** | 4 (`P09`–`P12`) | Aguascalientes (Corredor NOM-015), Aguascalientes (Valle Agrícola Sur), El Llano (Planicie Xerófila), Asientos (Semidesierto Norte) | Android Smartphones (3G/4G), Shared Ejido Tablet, Community PC | Clear Spanish **NOM-015-SEMARNAT/AGRICULTURA-2023** burn advisories (safe vs. restricted agricultural burn windows) |

---

## 3. Relevant Operational Environment

- **Geographic Domain:** State of Aguascalientes and the **Sierra Fría Natural Protected Area (ANP)** (`21.62°N–22.45°N`, `-102.87°W` to `-101.84°W`), covered by all **25 verified monitoring nodes** (`AGS_VOX_01` through `AGS_VOX_25`) mapped to the 11 Aguascalientes municipalities and Sierra Fría mountain peaks (`elevation_m` from $1,860\text{ m}$ to $2,920\text{ m}$).
- **Containerized Runtime:** 5-container Docker Compose stack (`containers/docker-compose.yml`) verified via `docker compose config --services`:
  1. `terrafire_frontend` (`:8501`): PyDeck WebGL Tactical Wildfire Heatmap (IDW continuous 48–72h interpolation across 509 interior state grid points, CartoDB Dark Matter / Positron basemaps, plain-Spanish XAI tooltip cards, and collapsible `"Modo Simulación / Auditoría Técnica"` expander).
  2. `terrafire_backend` (`:8000`): FastAPI Gateway orchestrating concurrent calls to Prediction and Explainability + PostgreSQL audit logging.
  3. `terrafire_prediction` (`:8001`): Frozen `MLPClassifier (64×32, 12D, tau*=0.615)`, `SVC (RBF, tau_sens=0.0977)`, `PCA(3)`, and `KMeans(K*=4)` with Activity 10 Cluster 0 winter cured-biomass guardrail.
  4. `terrafire_explainability` (`:8002`): Real-time local KernelSHAP ($K=50$, $\phi_0 = 0.153412$) + local LIME + Activity 10 Guardrail #1 grouped spatial attribution ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) + bilingual ES/EN NOM-015 narratives.
  5. `terrafire_database` (`:5432`): PostgreSQL 16 Alpine relational audit store (`monitoring_nodes`, `risk_assessments`, `xai_audit_logs`, view `v_audit_history_summary`).

---

## 4. Five Representative End-to-End Pilot Tasks (T1–T5)

| Task ID | Task Title | Operational Workflow Steps Executed by Participant | Target Microservices & UI Controls | Pass Condition |
| :---: | :--- | :--- | :--- | :--- |
| **T1** | **Heatmap Overview & Spatial Triage** | Open Tactical Heatmap (`:8501`), load `"Condiciones Reales Históricas"` (`2024-05-15`), scan the 25-node IDW continuous risk heatmap, and identify the highest-risk agricultural corridor (`AGS_VOX_09`) vs. safe Sierra Fría nodes (`AGS_VOX_16`, `AGS_VOX_21`). | `frontend` IDW + PyDeck $\to$ `backend` `/assess-risk` $\times 25$ $\to$ `prediction` + `explainability` | Participant correctly identifies Red/Yellow corridors and safe high-altitude sanctuaries unassisted in $< 90\text{ s}$. |
| **T2** | **High-Risk Thermal Hotspot Inspection & XAI Tooltip Reading** | Hover/click on top hotspots (`AGS_VOX_19`, `AGS_VOX_14`, `AGS_VOX_09`), read plain-Spanish XAI tooltip bullets, verify K-Means regime badge (Cluster 2), and state the primary risk driver (`dist_agri_m` / grouped spatial interface + VPD/RH) and NOM-015 action. | `frontend` hover/click operational card $\to$ `explainability` KernelSHAP + LIME (`include_lime=True`) | Participant accurately summarizes top 2 risk drivers and recommended NOM-015 / brigade action without reading raw JSON. |
| **T3** | **Simulated Spring Heatwave "What-If" Drill** | Switch scenario selector to `"Ola de Calor Primavera — Alerta Roja"` ($T_{\text{ref}} = 30.1^\circ\text{C}$, $\text{RH} = 9\%$, $\text{VPD} = 3.89\text{ kPa}$), observe statewide escalation across 25 nodes, and test a 12-variable slider perturbation inside `"Modo Simulación / Auditoría Técnica"`. | `frontend` lapse-rate synthesizer + collapsible simulator $\to$ `backend` $\to$ `prediction` + `explainability` | Participant triggers the simulated drill, verifies valley Red Dispatch vs. Sierra Fría Cluster 1 stability, and observes live probability update. |
| **T4** | **Winter NOM-015 Agricultural Burn Verification** | Select `"Quemas Agrícolas Invierno NOM-015"` ($46$ rainless days, $\text{NDMI} < 0$) and verify historical cured-biomass guardrail behavior (`AGS_VOX_14 @ 2023-01-01`, $\hat{p}_{\text{MLP}} = 0.4153$, Cluster 0 $\to$ `STAGE 1: YELLOW WATCH`) and corresponding burn restriction advice. | `frontend` scenario selector $\to$ `prediction` Cluster 0 winter guardrail $\to$ `explainability` NOM-015 text | Participant correctly determines whether controlled agricultural burning is restricted under NOM-015 and cites cured vegetation ($\text{NDMI} < 0$). |
| **T5** | **PostgreSQL Audit History Verification** | Expand `"Modo Simulación / Auditoría Técnica"`, inspect the live audit log table (`GET /api/v1/history`), and verify that executed assessments are persisted with UUID `assessment_id`, `voxel_id`, `alert_tier`, `cluster_id`, and `top_positive_driver`. | `frontend` audit tab $\to$ `backend` `/api/v1/history` $\to$ `database` (`v_audit_history_summary`) | Participant locates the recent assessment record in the audit table and confirms traceability metrics unassisted. |

---

## 5. Evaluation Instruments & Quantitative TRL 6 Success Thresholds

| Evaluation Instrument / Metric | Formal Formula / Measurement Scale | TRL 6 Success Threshold |
| :--- | :--- | :---: |
| **Task Completion Rate (TCR)** | $\text{TCR} = \frac{1}{N \cdot M}\sum_{u=1}^{N}\sum_{t=1}^{M} c_{u,t} \times 100\%$ ($N=12, M=5$) | $\ge 85.0\%$ |
| **System Usability Scale (SUS)** (Brooke, 1996) | $\text{SUS} = 2.5 \times \left[\sum_{i \in \{1,3,5,7,9\}}(x_i - 1) + \sum_{i \in \{2,4,6,8,10\}}(5 - x_i)\right]$ ($0\text{–}100$) | $\ge 75.0$ (Above $68.0$ industry avg) |
| **TAM Perceived Usefulness (PU)** (Davis, 1989) | Structured 1–5 Likert scale + 95% Student-$t$ CI | $\ge 4.0 / 5.0$ |
| **TAM Perceived Ease of Use (PEOU)** (Davis, 1989) | Structured 1–5 Likert scale + 95% Student-$t$ CI | $\ge 3.8 / 5.0$ |
| **XAI Trust & Explainability Clarity** | Prediction Confidence (1–5) & Explainability Clarity (1–5) + SHAP additivity error $\varepsilon_{\text{add}}$ | $\ge 4.0 / 5.0$ and $\varepsilon_{\text{add}} < 10^{-12}$ |
| **End-to-End Microservice Response Latency ($L_{\text{pilot}}$)** | $L_{\text{pilot}} = L_{\text{frontend}} + L_{\text{gateway}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$ | $< 50.0\text{ ms}$ per interactive node/query |
| **Service & Container Stability** | HTTP 200 success rate across 25-node sweeps + `docker compose config` + PostgreSQL ACID audit integrity | $100.0\%$ HTTP 200 & `PASS` audit |
| **Weighted TRL 6 Readiness Index** | $R_{\text{TRL6}} = \sum_{d=1}^{6} w_d \cdot S_d$ across all 6 TRL 6 criteria | $\ge 85.0\%$ overall (all criteria passing) |
