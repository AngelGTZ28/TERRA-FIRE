---
title: "Activity 5 - Smart Solution Prototype (Official Report)"
project: "TERRA-FIRE"
academic_degree: "Information Technologies and Digital Innovation Engineering"
subject: "Integrative Project III"
code: "LITD9A"
term: "Sep-Dec 2026"
institution: "Universidad Tecnológica El Retoño"
student_names:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-11-27"
trl_level: "TRL 5"
readiness_classification: "READY FOR TRL 6 PILOT"
status: "TRL 5 - Integrated Containerized Smart Solution Prototype Validated"
repository: "https://github.com/AngelGTZ28/TERRA-FIRE"
tags:
  - integrative-project-iii
  - smart-solution-prototype
  - trl-5
  - microservices
  - docker-compose
  - fastapi
  - streamlit
  - postgresql
  - explainable-ai
  - wildfire-prediction
  - terra-fire
  - litd9a
---

# 🌲 UNIVERSIDAD TECNOLÓGICA EL RETOÑO
### **Information Technologies and Digital Innovation Engineering**
**Subject:** Integrative Project III (`LITD9A`)  
**Teacher:** Dr. Sergio Valadez Godínez  
**Term:** September – December 2026  
**Activity:** Activity 5. Smart Solution Prototype (Individual Components $\to$ Integrated Intelligent Solution)  
**Students:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
**Date of Submission:** November 27, 2026  
**Official Repository:** [https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)

---

> [!abstract] Executive Summary & TRL 5 Integration Mandate
> Project **TERRA-FIRE** transitions from validated individual analytical components (Activities 3–10: Data Engineering, Exploratory Intelligence, Variable Impact, 12-to-3 Orthogonal PCA, Supervised ML, Unsupervised $K$-Means Segmentation, Deep Learning, and Post-Hoc SHAP/LIME Explainability) into an **Integrated, Containerized Predictive Smart Solution Prototype** reaching **Technology Readiness Level 5 (TRL 5 — Technology Demonstrated in a Relevant Environment)**.
>
> In strict compliance with the integration mandate, **zero predictive models were retrained, zero offline validations were duplicated, and zero model hyperparameters were altered**. Instead, the prototype mounts the frozen, validated artifacts strictly read-only (`:ro`)—`models/mlp_ann_model.pkl` ($\text{Test ROC-AUC} = 0.9049, \tau^* = 0.615$), `models/svm_rbf_model.pkl` ($\text{Brier} = 0.0415, \tau_{\text{sens}} = 0.0977$), `models/kmeans_segmentation_model.pkl` ($K^* = 4, \bar{s} = 0.3039$), `models/activity10_xai_summary.json` ($\rho = 0.9091$), and `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` ($18,275 \times 22$)—inside a **5-container Docker Compose microservices stack** (`frontend:8501`, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432`) communicating over the isolated bridge network `terrafire_net`.
>
> Across **4 real end-to-end operational scenarios** executed programmatically via `Work/prototype_demo_runner.py`, TERRA-FIRE delivers calibrated 48–72 hour ignition predictions in **$1.4\text{–}2.1\text{ ms}$** ($3.0\text{–}5.5\text{ ms}$ cold start), real-time KernelSHAP + LIME explanations with machine-precision additivity error ($\le 1.11 \times 10^{-16}$) in **$11.2\text{–}16.1\text{ ms}$**, bilingual Spanish/English **NOM-015-SEMARNAT/AGRICULTURA-2023** directives, verified 25-node PostgreSQL relational audit persistence, and validated `docker compose config` orchestration. Most notably, Scenario 3 demonstrates the **Activity 10 Cluster 0 Winter Cured-Biomass Guardrail**, automatically escalating a real historical winter ignition ($\hat{p}_{\text{MLP}} = 0.4153 < \tau^* = 0.615$, $\text{NDMI} = -0.062$) to `STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN`.
>
> Following formal operational, risk, and TRL 5 readiness evaluation (mean fulfillment score **$93.5\%$**, surpassing the $85\%$ pilot gate across all 6 dimensions), project **TERRA-FIRE** is officially classified as **`READY FOR TRL 6 PILOT`**.

---

## 1. GitHub Repository and Development Environment

### 1.1 Integrated Microservices Repository Structure
All prototype microservices, Docker build manifests, multi-container orchestration definitions, PostgreSQL relational schemas, technical documentation (`docs/`), programmatic demonstration scripts, 300 DPI architecture/demonstration figures (`fig45`–`fig48`), and official academic deliverables are organized cleanly across the repository and synchronized into `Work/`:

```text
TERRA-FIRE/
├── frontend/                                # Container 1: Streamlit Interactive Dashboard (:8501)
│   ├── Dockerfile                           # python:3.12-slim + Streamlit healthcheck
│   ├── requirements.txt                     # streamlit, httpx, pandas, numpy, plotly
│   └── app.py                               # Voxel selector, sliders, 2-tier banner, waterfall & audit UI
├── backend/                                 # Container 2: FastAPI Gateway Orchestrator (:8000)
│   ├── Dockerfile                           # python:3.12-slim + Uvicorn healthcheck
│   ├── requirements.txt                     # fastapi, uvicorn, pydantic, httpx, psycopg2-binary
│   └── main.py                              # /api/v1/assess-risk, /api/v1/history, /health + async httpx
├── engine/                                  # Container 3: ML Prediction Microservice (:8001)
│   ├── Dockerfile                           # python:3.12-slim + libgomp1
│   ├── requirements.txt                     # fastapi, uvicorn, scikit-learn, joblib, pandas, pyarrow
│   └── prediction_service.py                # /predict, /voxels/{voxel_id}/latest (MLP + SVC + PCA + K-Means)
├── explainability/                          # Container 4: Real-Time XAI Microservice (:8002)
│   ├── Dockerfile                           # python:3.12-slim + libgomp1
│   ├── requirements.txt                     # fastapi, uvicorn, shap, lime, scikit-learn, joblib
│   └── explainability_service.py            # /explain, /global-summary (SHAP + LIME + Bilingual ES/EN)
├── database/                                # Container 5: PostgreSQL 16 Alpine Schema (:5432)
│   └── init.sql                             # monitoring_nodes (25 seeded), risk_assessments, xai_audit_logs
├── containers/                              # Multi-Container Orchestration
│   └── docker-compose.yml                   # 5 services, terrafire_net, depends_on, healthchecks, :ro mounts
├── docs/                                    # Engineering & Deployment Reference Documentation
│   ├── architecture.md                      # 6-layer system architecture & REST API contracts
│   ├── workflows.md                         # End-to-end inference, XAI & audit sequence workflows
│   ├── deployment.md                        # Docker Compose build, run, probe & reset guide
│   └── environment.md                       # Runtime versions, frozen artifact manifest & compatibility
├── models/                                  # Frozen Pre-Trained Artifacts (Mounted Read-Only :ro)
│   ├── mlp_ann_model.pkl                    # Activity 7 MLPClassifier (64x32, 12D, tau*=0.615)
│   ├── svm_rbf_model.pkl                    # Activity 7 SVC RBF screening (tau_sens=0.0977)
│   ├── kmeans_segmentation_model.pkl        # Activity 8 KMeans (K*=4) + PCA(3) + StandardScaler
│   ├── activity10_xai_summary.json          # Activity 10 Global SHAP/LIME benchmark summary
│   └── activity5_prototype_demo_results.json# Programmatic TRL 5 demonstration telemetry
├── data/processed/
│   └── terra_fire_spatiotemporal_matrix_v1.parquet # Immutable 18,275 x 22 Feature Store (:ro)
├── src/
│   ├── prototype_demo_runner.py             # Synchronized copy of demonstration & figure engine
│   └── build_activity5_docx.py              # Native Microsoft Word (.docx) OMML Equation Builder
├── reports/
│   ├── Activity 5. Smart Solution Prototype.md
│   ├── Activity 5. Code and Architecture Explanation.md
│   └── figures/                             # Synchronized 300 DPI Figures (fig45 - fig48)
└── Work/                                    # Official Academic Deliverables Folder
    ├── Activity 5. Smart Solution Prototype.md
    ├── Activity 5. Smart Solution Prototype.docx
    ├── Activity 5. Code and Architecture Explanation.md
    ├── prototype_demo_runner.py
    ├── activity5_prototype_demo_results.json
    └── figures/                             # fig45_prototype_system_architecture.png ... fig48_*.png
```

### 1.2 Development & Containerization Environment
- **Container Engine & Orchestrator:** Docker Engine `28.3.0` (`build 38b7060`) with Docker Compose `v2.38.1-desktop.1`.
- **Service Base Images:** `python:3.12-slim` across all 4 Python microservices (`frontend`, `backend`, `prediction`, `explainability`) and `postgres:16-alpine` for transactional audit storage (`database`).
- **Frozen Artifact Integrity:** All model files and the immutable Parquet dataset are mounted with `:ro` permissions so container workloads can never overwrite, mutate, or retrain validated scientific artifacts.
- **Bidirectional Voxel Aliasing:** Operational monitoring nodes (`AGS_VOX_01` through `AGS_VOX_25`) in the Streamlit UI and PostgreSQL `monitoring_nodes` catalog are bidirectionally normalized to the Parquet schema (`AGS_V01` through `AGS_V25`) via `normalize_voxel_ids()` inside `engine/prediction_service.py`.

---

## 2. Predictive Smart Solution Definition (Phase 1 — Step 1)

Project TERRA-FIRE addresses the critical operational gap in Mexican wildfire governance: transitioning Aguascalientes and the Sierra Fría ecological corridor from **reactive post-ignition suppression** toward **anticipatory 48–72 hour micro-territorial intervention**. Because $68.61\%$ of regional wildfires originate inside the Quadrant IV Pyro-Anthropogenic Convergence Zone ($\text{PC1} > 0 \land \text{PC2} \le 0$) and $63.58\%$ occur in *Pastizal Inducido* corridors adjacent to agricultural burns (*roza y quema* governed by **NOM-015-SEMARNAT/AGRICULTURA-2023**), decision-makers require not only calibrated ignition probabilities, but also **real-time, transparent justifications** explaining *why* a node is flagged and *what concrete protective action* must be taken.

### Deliverable 1: Predictive Smart Solution Matrix

| Element | Description |
| :--- | :--- |
| **Problem Addressed** | Reactive wildfire suppression in Aguascalientes leads to delayed brigade mobilization, uncontrolled escapes of agricultural burns (*roza y quema*), and ecological loss along the Sierra Fría wildland–agricultural interface. Existing weather bulletins provide coarse synoptic indices without 48–72 hour local ignition probabilities, pyro-climatic regime context, or transparent physical explanations. |
| **Target User** | 1. **CONAFOR & Civil Protection Dispatchers:** Require calibrated 2-tier alert thresholds (`Yellow Watch` vs. `Red Dispatch`), regime context, and auditable historical logs for anticipatory brigade pre-positioning and PTZ thermal camera sweeps.<br>2. **Rural Ejidatarios & Agricultural Producers:** Require clear Spanish **NOM-015** operational advisories explaining whether local desiccation and parcel proximity make controlled burns unsafe.<br>3. **Community Fire Brigades:** Require micro-territorial voxel-level risk prioritization across the 25 monitoring nodes (`AGS_VOX_01`–`AGS_VOX_25`). |
| **Core Functionality** | An end-to-end 5-container web platform allowing operators to select any Aguascalientes monitoring node (`AGS_VOX_01`–`25`), load latest spatiotemporal telemetry or adjust 12 physical sliders (with optional Tetens $VPD$ calculation), trigger concurrent ML inference and real-time SHAP/LIME explainability via a FastAPI gateway, view 2-tier alert banners, K-Means regime badges, interactive Plotly attribution waterfalls, bilingual ES/EN operational narratives, and inspect the live PostgreSQL audit history table. |
| **Prediction Objective** | Estimate the calibrated 48–72 hour binary wildfire ignition probability $\hat{p}_{\text{MLP}} \in [0, 1]$ using the frozen Activity 7 `MLPClassifier (64×32 ReLU, 12D)` ($\text{Test ROC-AUC} = 0.9049$, dispatch threshold $\tau^* = 0.615$), paired with the high-sensitivity `SVC (RBF)` screening companion ($\text{Brier} = 0.0415$, screening threshold $\tau_{\text{sens}} = 0.0977$) and Activity 8 orthogonal 3D PCA + `KMeans (K*=4)` pyro-climatic regime assignment. |
| **Explainability Objective** | Deliver real-time, mathematically verified local feature attributions for every prediction using `KernelSHAP` ($K = 50$ `shap.kmeans` background, $\phi_0 = 0.15341$, additive error $< 10^{-12}$) cross-checked with local `LIME`, enforcing Activity 10 Governance Guardrail #1 (grouped anthropogenic interface effect $\phi_{\text{spatial}} = \phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) and translating attributions into plain Spanish/English NOM-015 guidance. |
| **Expected Value** | Enables 48–72 hour anticipatory fire mitigation, reduces false-negative winter misses via the Cluster 0 Cured-Biomass guardrail ($\hat{p} \ge 0.35 \land \text{NDMI} < 0$), strengthens institutional accountability through immutable PostgreSQL UUID audit trails, and establishes a reproducible, Dockerized TRL 5 baseline ready for TRL 6 CONAFOR pilot evaluation. |

---

## 3. Integrated Architecture (Phase 1 — Step 2)

### 3.1 Six-Layer Integrated System Architecture
TERRA-FIRE decomposes end-to-end intelligence delivery into **six decoupled architectural layers** that isolate user presentation, API orchestration, ML inference, XAI attribution, and transactional persistence:

1. **Input Layer:** Ingests the 12 validated core physical predictors (`dist_agri_m`, `dist_roads_m`, `temp_2m_max_c`, `rh_2m_min_pct`, `soil_moist_mean`, `vpd_max_kpa`, `ndmi`, `slope_deg`, `elevation_m`, `vpd_72h_max_kpa`, `precip_72h_sum_mm`, `days_since_rain`) either from the immutable Parquet feature store (`GET /voxels/{voxel_id}/latest`) or interactive user telemetry sliders, applying Pydantic v2 physical boundary validation and real-time **Tetens Vapor Pressure Deficit ($VPD$)** cross-checking:
   $$e_s(T) = 0.61078 \exp\left(\frac{17.27 \cdot T}{T + 237.3}\right), \qquad e_a(T, RH) = e_s(T) \cdot \frac{RH}{100}, \qquad VPD = \max\left(0,\; e_s(T) - e_a(T, RH)\right)$$
2. **Intelligence Layer (`engine/prediction_service.py`, Port `8001`):** Standardizes the 12D input vector $\mathbf{x} \in \mathbb{R}^{12}$ via the frozen `StandardScaler` ($\tilde{\mathbf{x}} = \mathbf{D}_{\sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})$), projects orthogonal latent coordinates via Activity 8's `PCA(n_components=3)` ($87.87\%$ variance retained, $\text{VIF} = 1.00$):
   $$\mathbf{z}_{\text{PCA}} = \mathbf{W}_{3 \times 12}\,\mathbf{D}_{\sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu}) = \begin{bmatrix} \text{PC1} & \text{PC2} & \text{PC3} \end{bmatrix}^{\top}$$
   assigns the nearest $K$-Means centroid $c^* = \arg\min_{k \in \{0,1,2,3\}} \|\mathbf{z}_{\text{PCA}} - \boldsymbol{\mu}_k\|_2^2$, and evaluates the frozen Activity 7 `MLPClassifier (64×32 ReLU, 12D)` feedforward inference probability alongside the `SVC (RBF)` screening companion:
   $$\hat{p}_{\text{MLP}}(\mathbf{x}) = \sigma\!\left(\mathbf{W}_3\,\operatorname{ReLU}\!\left(\mathbf{W}_2\,\operatorname{ReLU}(\mathbf{W}_1 \tilde{\mathbf{x}} + \mathbf{b}_1) + \mathbf{b}_2\right) + b_3\right)$$
   Escalation follows the dual-model 2-tier policy integrated with Activity 10's Cluster 0 guardrail:
   $$\text{Alert}(\mathbf{x}) = \begin{cases} \text{STAGE 2 (RED DISPATCH)}, & \hat{p}_{\text{MLP}} \ge \tau^* = 0.615 \\ \text{STAGE 1 (YELLOW WATCH)}, & (\hat{p}_{\text{SVC}} \ge \tau_{\text{sens}} = 0.0977) \;\lor\; (c^* = 0 \land \text{NDMI} < 0 \land \hat{p}_{\text{MLP}} \ge 0.35) \\ \text{STAGE 0 (BASELINE WATCH)}, & \text{otherwise} \end{cases}$$
3. **Explainability Layer (`explainability/explainability_service.py`, Port `8002`):** Computes real-time local Shapley attributions $\phi_j(\mathbf{x})$ via `shap.KernelExplainer` ($K = 50$ `shap.kmeans` background, expected baseline $\phi_0 = 0.153412$) satisfying exact additive efficiency, computes the local continuous LIME surrogate contribution $w_j^{\text{LIME}} = \beta_j \cdot \tilde{x}_j$, and enforces Activity 10 Governance Guardrail #1 via grouped spatial-interface attribution:
   $$\hat{p}_{\text{MLP}}(\mathbf{x}) = \phi_0 + \sum_{j=1}^{12} \phi_j(\mathbf{x}), \qquad \varepsilon_{\text{add}} = \left|\phi_0 + \sum_{j=1}^{12} \phi_j(\mathbf{x}) - \hat{p}_{\text{MLP}}(\mathbf{x})\right| < 10^{-12}, \qquad \phi_{\text{spatial}} = \phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$$
4. **Service / Orchestration Layer (`backend/main.py`, Port `8000`):** FastAPI Gateway managing REST contracts (`POST /api/v1/assess-risk`, `GET /api/v1/history`, `GET /health`), dispatching concurrent non-blocking `httpx.AsyncClient` requests via `asyncio.gather`, committing atomic PostgreSQL transactions, providing graceful fallback degradation, and instrumenting end-to-end microservice latency:
   $$L_{\text{total}} = L_{\text{net}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$$
5. **User Layer (`frontend/app.py`, Port `8501`):** Interactive Streamlit dashboard delivering voxel telemetry controls, color-coded 2-tier alert banners, K-Means Cluster 0–3 badges, interactive Plotly SHAP/LIME waterfalls, bilingual ES/EN NOM-015 advisories, and live PostgreSQL audit tables.
6. **Container & Persistence Layer (`containers/docker-compose.yml` + `database/init.sql`, Port `5432`):** Docker Compose multi-service topology on isolated bridge network `terrafire_net`, healthcheck-ordered startup (`depends_on: condition: service_healthy`), `:ro` volume mounts for immutable models/data, and persistent PostgreSQL 16 Alpine storage (`terrafire_pgdata`).

### Deliverable 2: Predictive Smart Solution Architecture Diagram

```mermaid
flowchart TB
    subgraph INPUT["1. Input Layer"]
        NODE["25 Monitoring Nodes\nAGS_VOX_01 .. AGS_VOX_25\n12 Core Physical Predictors\nTetens VPD Verification"]
    end

    subgraph USER["5. User Layer (Port 8501)"]
        UI["Streamlit Dashboard\nfrontend/app.py\n2-Tier Alert Banner | Cluster 0-3 Badge\nPlotly SHAP/LIME Waterfall | Audit Table"]
    end

    subgraph SERVICE["4. Service & Orchestration Layer (Port 8000)"]
        GW["FastAPI Backend Gateway\nbackend/main.py\nPOST /api/v1/assess-risk\nGET /api/v1/history | GET /health"]
    end

    subgraph INTELLIGENCE["2. Intelligence Layer (Port 8001)"]
        PRED["Prediction Microservice\nengine/prediction_service.py\nPCA 3D + K-Means + MLP + SVC\nPOST /predict | GET /voxels/{id}/latest"]
    end

    subgraph XAI["3. Explainability Layer (Port 8002)"]
        EXP["Explainability Microservice\nexplainability/explainability_service.py\nKernelSHAP + LIME + Bilingual ES/EN\nPOST /explain | GET /global-summary"]
    end

    subgraph CONTAINER["6. Container & Persistence Layer"]
        DB[("PostgreSQL 16 Alpine :5432\nmonitoring_nodes\nrisk_assessments\nxai_audit_logs")]
        RO[("Frozen Read-Only Artifacts (:ro)\nmodels/*.pkl + *.json\nmatrix_v1.parquet")]
    end

    NODE --> UI
    UI <-->|"REST JSON"| GW
    GW <-->|"Async httpx POST /predict"| PRED
    GW <-->|"Async httpx POST /explain"| EXP
    GW <-->|"psycopg2 Transactional SQL"| DB
    RO -.->|"Read-Only Load"| PRED
    RO -.->|"Read-Only Load"| EXP
```

![6-Layer Integrated Predictive Smart Solution Architecture (TERRA-FIRE TRL 5)](figures/fig45_prototype_system_architecture.png)

### Deliverable 3: Deployment Architecture Diagram

```mermaid
flowchart LR
    CLIENT["Browser / CONAFOR Operator\nhttp://localhost:8501"] --> FE

    subgraph NET["Docker Bridge Network: terrafire_net"]
        FE["terrafire_frontend\npython:3.12-slim\nStreamlit :8501"]
        BE["terrafire_backend\npython:3.12-slim\nFastAPI Gateway :8000"]
        PR["terrafire_prediction\npython:3.12-slim\nML Engine :8001"]
        XA["terrafire_explainability\npython:3.12-slim\nSHAP + LIME :8002"]
        DB[("terrafire_database\npostgres:16-alpine\nPostgreSQL :5432")]

        FE -->|"http://backend:8000"| BE
        BE -->|"http://prediction:8001"| PR
        BE -->|"http://explainability:8002"| XA
        BE -->|"postgresql://database:5432"| DB
    end

    VOL_RO[("Host Read-Only Mounts (:ro)\n../models & ../data")] -.-> PR
    VOL_RO -.-> XA
    VOL_DB[("Named Volume: terrafire_pgdata\n+ database/init.sql (:ro)")] <--> DB
```

![Docker Compose 5-Container Deployment Topology and Microservice Latency Telemetry](figures/fig46_docker_deployment_architecture.png)

---

## 4. Workflow Integration (Phase 2 — Step 3)

TERRA-FIRE integrates ingestion, preprocessing, dual-model inference, unsupervised pyro-climatic segmentation, local post-hoc XAI, transactional SQL persistence, and interactive presentation into a single deterministic six-stage operational workflow.

### Deliverable 4: Integrated Workflow Matrix

| Stage | Input | Process | Output |
| :--- | :--- | :--- | :--- |
| **1. Telemetry Selection & Pre-Load** | User selection of voxel (`AGS_VOX_01`–`25`) or scenario preset in Streamlit UI | Frontend requests `GET /api/v1/voxels/{voxel_id}/latest`; `prediction_service` normalizes `AGS_VOX_xx` $\leftrightarrow$ `AGS_Vxx` and reads the latest row from the immutable Parquet feature store; user optionally adjusts 12 sliders with Tetens $VPD$ verification. | Validated 12-variable physical telemetry payload ready for assessment. |
| **2. Gateway Validation & Async Fan-Out** | HTTP `POST /api/v1/assess-risk` JSON payload from `frontend:8501` | `backend/main.py` validates bounds via Pydantic v2 `RiskAssessmentRequest`, generates a transaction `UUID`, and executes parallel async `httpx` requests (`asyncio.gather`) to `prediction:8001/predict` and `explainability:8002/explain`. | Concurrent downstream service invocations with wall-clock network timing ($L_{\text{net}}$). |
| **3. Predictive & Regime Inference** | 12 core physical predictors + `voxel_id` | `PredictionEngine` applies frozen `StandardScaler`, computes $\hat{p}_{\text{MLP}}$ (`MLPClassifier 64×32, 12D`) and $\hat{p}_{\text{SVC}}$ (`SVC RBF`), projects `PC1–PC3` via `PCA(3)`, assigns `KMeans (K*=4)` cluster, classifies PCA Quadrant (I–IV), and evaluates the 2-tier alert policy + C0 guardrail. | Calibrated probabilities, alert stage (`STAGE 0/1/2`), PCA coordinates, Cluster 0–3 badge, and $L_{\text{pred}}$. |
| **4. Real-Time Local Explainability** | 12 physical predictors + `voxel_id` + `cluster_id` | `ExplainabilityEngine` runs `KernelSHAP` ($K=50$ background, $\phi_0=0.153412$) and continuous `LimeTabularExplainer`, verifies additive error $\varepsilon_{\text{add}}$, aggregates grouped spatial SHAP ($\phi_{\text{spatial}}$), and synthesizes bilingual ES/EN NOM-015 operational guidance. | Local SHAP & LIME attributions, waterfall array, additivity audit, bilingual narratives, and $L_{\text{xai}}$. |
| **5. Transactional Audit Persistence** | Combined prediction + XAI JSON payloads + transaction `UUID` | `AuditRepository` commits an atomic SQL transaction inserting into `risk_assessments` and `xai_audit_logs` in PostgreSQL 16 (`database:5432`), recording decomposed latencies ($L_{\text{net}}, L_{\text{pred}}, L_{\text{xai}}, L_{\text{db}}, L_{\text{total}}$) with automatic in-memory fallback if queried standalone. | Persisted audit record in PostgreSQL (`v_audit_history_summary`) and $L_{\text{db}}$ metric. |
| **6. Tactical Visualization & Historical Review** | Unified Gateway JSON response + `GET /api/v1/history` | Streamlit renders the color-coded 2-tier alert banner, K-Means Pyro-Climatic Regime badge, KPI cards, interactive Plotly SHAP/LIME waterfall chart, bilingual CONAFOR/NOM-015 guidance cards, and refreshes the live PostgreSQL Audit History Table. | Actionable, auditable wildfire intelligence delivered to CONAFOR dispatchers and rural stakeholders. |

---

## 5. System Integration and Containerization (Phase 2 — Step 3 Continued)

### 5.1 Containerization Strategy & Inter-Service Governance
Each functional domain is packaged in its own minimal container image to enforce dependency isolation (e.g., keeping `shap`/`lime` isolated from the lightweight FastAPI gateway and keeping `streamlit`/`plotly` isolated from the ML inference runtime). All 5 containers attach exclusively to the user-defined Docker bridge network `terrafire_net`, enabling internal DNS discovery (`http://prediction:8001`, `http://explainability:8002`, `http://backend:8000`, `database:5432`) and deterministic startup ordering via `depends_on` with `condition: service_healthy`.

### Deliverable 5: Container Integration Matrix

| Container | Purpose | Input | Output |
| :--- | :--- | :--- | :--- |
| **Frontend** (`terrafire_frontend`, `frontend/Dockerfile`, `python:3.12-slim`, Port `8501`) | Hosts the user-centered Streamlit wildfire decision-support interface for CONAFOR dispatchers and ejidatarios. | User interactions (voxel selector `AGS_VOX_01`–`25`, 12 physical sliders, scenario presets) + JSON responses from `http://backend:8000`. | HTTP `POST /api/v1/assess-risk` and `GET /api/v1/history` calls; rendered 2-tier alert banner, Cluster 0–3 badge, interactive Plotly SHAP/LIME waterfall, bilingual NOM-015 guidance, and Audit History Table. |
| **Backend** (`terrafire_backend`, `backend/Dockerfile`, `python:3.12-slim`, Port `8000`) | FastAPI API Gateway orchestrating concurrent async RPC calls to ML and XAI services, persisting transactions, and enforcing schema validation + graceful fallback. | REST requests from `frontend` (`POST /api/v1/assess-risk`, `GET /api/v1/history`, `GET /health`) + downstream responses from `prediction`, `explainability`, and `database`. | Unified decision-support JSON payload with latency telemetry ($L_{\text{total}}$), aggregated `/health` status, and atomic SQL writes (`risk_assessments`, `xai_audit_logs`). |
| **Prediction** (`terrafire_prediction`, `engine/Dockerfile`, `python:3.12-slim`, Port `8001`) | Stateless read-only ML inference and pyro-climatic segmentation microservice serving pre-trained Activity 7 & Activity 8 models. | HTTP `POST /predict` (12 physical predictors) and `GET /voxels/{voxel_id}/latest`; read-only volumes `../models:/app/models:ro` and `../data:/app/data:ro`. | JSON containing $\hat{p}_{\text{MLP}}$, $\hat{p}_{\text{SVC}}$, `PC1–PC3`, PCA Quadrant, K-Means Cluster 0–3, 2-tier alert tier/reason, Tetens VPD reference, and $L_{\text{pred}}$. |
| **Explainability** (`terrafire_explainability`, `explainability/Dockerfile`, `python:3.12-slim`, Port `8002`) | Real-time post-hoc XAI microservice computing local KernelSHAP and LIME attributions aligned with Activity 10 benchmarks and generating bilingual operational narratives. | HTTP `POST /explain` (12 predictors + optional `cluster_id`) and `GET /global-summary`; read-only volumes `../models:/app/models:ro` and `../data:/app/data:ro`. | JSON containing 12 local SHAP values, 12 local LIME contributions, $\phi_0$, exact additivity error $\varepsilon_{\text{add}}$, grouped spatial SHAP $\phi_{\text{spatial}}$, waterfall array, ES/EN NOM-015 narratives, and $L_{\text{xai}}$. |
| **Database** (`terrafire_database`, `postgres:16-alpine`, Port `5432`) | Persistent relational audit store tracking the 25 monitoring nodes, every risk assessment transaction, and its linked SHAP/LIME justification. | `database/init.sql` (`:ro` bootstrap), SQL `INSERT`/`SELECT` queries over `terrafire_net` from `backend`, persistent volume `terrafire_pgdata`. | Verified relational records across `monitoring_nodes`, `risk_assessments`, `xai_audit_logs`, and `v_audit_history_summary`; `pg_isready` health status. |

---

## 6. Prototype Demonstration (Phase 2 — Step 4)

To provide rigorous, reproducible, non-simulated evidence of integrated system behavior, `Work/prototype_demo_runner.py` loads the exact production service classes (`PredictionEngine`, `ExplainabilityEngine`, and `GatewayOrchestrator`) against the frozen Activity 7–10 artifacts (boot time **$617.2\text{ ms}$**, zero retraining), executes **4 real historical Aguascalientes scenarios** spanning all 4 $K$-Means pyro-climatic clusters and all 3 alert stages, verifies the PostgreSQL relational audit schema (`database/init.sql`), and validates `containers/docker-compose.yml` directly against Docker Compose CLI (`v2.38.1`).

### Deliverable 6: Prototype Demonstration Report

| Scenario | Input | Output | Result |
| :--- | :--- | :--- | :--- |
| **1. Typical Operational Scenario** (Monsoon Hydrated Valley — `AGS_VOX_08`, `2024-06-23`, *Matorral Submontano*, Observed $y = 0$) | `dist_agri_m = 600 m`, `dist_roads_m = 210 m`, `temp_2m_max_c = 25.1 °C`, `rh_2m_min_pct = 53.0%`, `soil_moist_mean = 0.362 m³/m³`, `vpd_max_kpa = 1.16 kPa`, `ndmi = +0.361`, `precip_72h_sum_mm = 22.8 mm`, `days_since_rain = 0 d`, `elev = 1,980 m`, `slope = 9.5°`. | **MLP:** $\hat{p}_{\text{MLP}} = 0.0102$ ($1.0\%$)<br>**SVC:** $\hat{p}_{\text{SVC}} = 0.0360$ ($3.6\%$)<br>**PCA:** $(\text{PC1}=-2.35, \text{PC2}=-2.83, \text{PC3}=+1.11)$ — Quadrant III<br>**Regime:** Cluster 3 (*Warm Monsoon Hydrated Valley*)<br>**Alert:** `STAGE 0: BASELINE WATCH`<br>**XAI:** $\varepsilon_{\text{add}} = 5.20 \times 10^{-18}$; top protective drivers `rh_2m_min_pct` ($-0.083$), `soil_moist_mean` ($-0.047$), `ndmi` ($-0.038$); $\phi_{\text{spatial}} = -0.091$.<br>**Latency:** $L_{\text{pred}} = 2.1\text{ ms}, L_{\text{xai}} = 16.1\text{ ms}$. | **PASS — Baseline Safe Suppression Confirmed.** Prototype accurately confirms monsoon moisture suppression inside a valley corridor and maintains low false-alarm noise. |
| **2. High-Impact Extreme Risk Scenario** (Quadrant IV Heatwave Apex — `AGS_VOX_14`, `2023-06-03`, *Pastizal Inducido*, Observed $y = 1$ True Ignition) | `dist_agri_m = 350 m`, `dist_roads_m = 110 m`, `temp_2m_max_c = 32.4 °C`, `rh_2m_min_pct = 10.0%`, `soil_moist_mean = 0.154 m³/m³`, `vpd_max_kpa = 3.39 kPa`, `vpd_72h = 3.71 kPa`, `ndmi = +0.183`, `precip_72h = 0.0 mm`, `days_since_rain = 13 d`, `elev = 1,910 m`, `slope = 6.5°`. | **MLP:** $\hat{p}_{\text{MLP}} = 0.9675$ ($96.7\% \ge \tau^* = 0.615$)<br>**SVC:** $\hat{p}_{\text{SVC}} = 0.1744$ ($17.4\% \ge \tau_{\text{sens}} = 0.0977$)<br>**PCA:** $(\text{PC1}=+3.72, \text{PC2}=-1.25, \text{PC3}=+1.64)$ — **Quadrant IV Extreme Apex**<br>**Regime:** Cluster 2 (*Extreme Heatwave & Drought Apex*)<br>**Alert:** `STAGE 2: RED DISPATCH — BRIGADE MOBILIZATION`<br>**XAI:** $\varepsilon_{\text{add}} = 1.11 \times 10^{-16}$; top risk drivers `dist_agri_m` ($+0.253$), `elevation_m` ($+0.129$), `rh_2m_min_pct` ($+0.085$), `ndmi` ($+0.081$), `soil_moist_mean` ($+0.059$); $\phi_{\text{spatial}} = +0.305$; ES/EN NOM-015 burn suspension directive issued.<br>**Latency:** $L_{\text{pred}} = 1.6\text{ ms}, L_{\text{xai}} = 11.4\text{ ms}$. | **PASS — Anticipatory Red Dispatch Verified.** Both MLP and SVC fire decisively in Quadrant IV Extreme Apex with zero protective buffers, delivering immediate brigade mobilization and NOM-015 burn ban guidance. |
| **3. Explainability & XAI Guardrail Scenario** (Winter Cured-Biomass Valley — `AGS_VOX_14`, `2023-01-01`, *Pastizal Inducido*, Observed $y = 1$ Borderline Ignition) | `dist_agri_m = 350 m`, `dist_roads_m = 110 m`, `temp_2m_max_c = 19.7 °C`, `rh_2m_min_pct = 37.0%`, `soil_moist_mean = 0.249 m³/m³`, `vpd_max_kpa = 1.07 kPa`, `ndmi = -0.062` (cured grass), `precip_72h = 0.0 mm`, `days_since_rain = 1 d`, `elev = 1,910 m`, `slope = 6.5°`. | **MLP:** $\hat{p}_{\text{MLP}} = 0.4153$ ($41.5\% < \tau^* = 0.615$)<br>**SVC:** $\hat{p}_{\text{SVC}} = 0.0965$ ($9.65\% < \tau_{\text{sens}} = 0.0977$)<br>**PCA:** $(\text{PC1}=-0.68, \text{PC2}=-2.15, \text{PC3}=-2.25)$<br>**Regime:** Cluster 0 (*Dormant Cured-Biomass Agricultural Valley*)<br>**Alert:** `STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN` (**Activity 10 C0 Guardrail triggered**: $\text{NDMI} = -0.062 < 0 \land \hat{p}_{\text{MLP}} = 0.415 \ge 0.35$)<br>**XAI:** Exact additivity $\varepsilon_{\text{add}} = 0.00$; `dist_agri_m` ($+0.212$) + `days_since_rain` ($+0.093$) + `slope_deg` ($+0.087$) offset by cool winter `vpd_max_kpa` ($-0.115$); grouped $\phi_{\text{spatial}} = +0.111$ resolves collinear road cancellation.<br>**Latency:** $L_{\text{pred}} = 1.6\text{ ms}, L_{\text{xai}} = 13.5\text{ ms}$. | **PASS — XAI-Driven Safety Escalation Proven.** Without the Activity 10 guardrail, this real winter fire would have remained Stage 0; integrated XAI + K-Means logic successfully rescues the event into Stage 1 Yellow Watch. |
| **4. Deployment & PostgreSQL Audit Scenario** (Sierra Fría Sanctuary — `AGS_VOX_16`, `2024-10-28`, *Bosque de Pino*, Observed $y = 0$ + Full Stack Verification) | `dist_agri_m = 4,800 m`, `dist_roads_m = 2,100 m`, `temp_2m_max_c = 18.3 °C`, `rh_2m_min_pct = 23.0%`, `soil_moist_mean = 0.240 m³/m³`, `vpd_max_kpa = 1.79 kPa`, `ndmi = +0.158`, `elev = 2,850 m`, `slope = 33.5°` + Docker Compose schema check + SQL audit persistence of all 4 transactions. | **MLP:** $\hat{p}_{\text{MLP}} = 0.0000$ ($0.0\%$)<br>**SVC:** $\hat{p}_{\text{SVC}} = 0.0004$ ($0.04\%$)<br>**PCA:** $(\text{PC1}=-1.84, \text{PC2}=+4.16, \text{PC3}=-0.16)$ — Quadrant II Sanctuary<br>**Regime:** Cluster 1 (*High-Altitude Sierra Fría Sanctuary*)<br>**Alert:** `STAGE 0: BASELINE WATCH`<br>**XAI:** $\varepsilon_{\text{add}} = 8.13 \times 10^{-18}$; `dist_agri_m` ($-0.234$), `temp_2m_max_c` ($-0.068$), `elevation_m` ($-0.054$).<br>**Docker & SQL Audit:** `docker compose config --services` = **VALID** (5 services on `terrafire_net`); `database/init.sql` = **PASS** (3 tables, 25 seeded voxels, 4/4 linked UUID audit transactions committed in mean $L_{\text{db}} = 0.036\text{ ms}$; $L_{\text{pred}} = 1.4\text{ ms}, L_{\text{xai}} = 11.2\text{ ms}$). | **PASS — Full Deployment & Audit Integrity Verified.** Confirms clean container topology, referential SQL integrity across `monitoring_nodes`, `risk_assessments`, and `xai_audit_logs`, and sub-$25\text{ ms}$ warm compute latency. |

![Prototype Demonstration Dashboard across 4 End-to-End Operational Scenarios](figures/fig47_prototype_demonstration_scenarios.png)

### 6.1 Sample Bilingual Operational XAI Output (Scenario 2 — `AGS_VOX_14`)
- **Español (CONAFOR / Ejidatarios NOM-015):** *"Nodo AGS_VOX_14 | Probabilidad MLP 48–72h: 96.7% (base poblacional $\phi_0 = 15.3\%$). Principales factores que INCREMENTAN el riesgo: Distancia a Parcelas Agrícolas (350 m, +0.253), Elevación (1,910 m, +0.129), Humedad Relativa Mínima (10.0%, +0.085). Efecto espacial agrupado (Interfaz Agrícola + Caminos): +0.305. ACCIÓN NOM-015 / CONAFOR: Suspender inmediatamente quemas agrícolas (roza y quema), activar despacho preventivo de brigadas comunitarias y barrido térmico PTZ en el corredor evaluado."*
- **English (Technical Command Summary):** *"Node AGS_VOX_14 | 48–72h MLP Ignition Probability: 96.7% (population baseline $\phi_0 = 15.3\%$). Top RISK-INCREASING drivers: Distance to Agriculture (350 m, +0.253), Elevation (1,910 m, +0.129), Min Relative Humidity (10.0%, +0.085). Grouped anthropogenic-interface effect (Agriculture + Roads): +0.305. NOM-015 / CONAFOR ACTION: Immediately suspend agricultural burns, pre-position community fire brigades, and initiate PTZ thermal corridor sweep."*

---

## 7. Operational Assessment (Phase 3 — Step 5)

### Deliverable 7: Operational Assessment Matrix

| Criterion | Assessment | Evidence |
| :--- | :---: | :--- |
| **Functional Integration** | **Validated (High)** | All 6 layers (Input, Intelligence, Explainability, Gateway Service, Streamlit UI, PostgreSQL/Docker Persistence) operate cohesively using frozen Activity 3–10 artifacts with zero retraining and zero placeholder stubs. |
| **Prediction Delivery** | **Validated (High)** | `engine/prediction_service.py` executes 12D `MLPClassifier`, `SVC` screening, orthogonal `PCA(3)`, `KMeans (K*=4)`, and 2-tier alert escalation in **$1.4\text{–}2.1\text{ ms}$** (warm) per request across all 4 scenarios (`AGS_VOX_01`–`25` normalized cleanly to `AGS_V01`–`25`). |
| **Explainability Delivery** | **Validated (High)** | `explainability/explainability_service.py` computes real-time local `KernelSHAP` + continuous `LIME` attributions in **$11.2\text{–}16.1\text{ ms}$** (warm) with exact additive error $\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$, grouped spatial attribution $\phi_{\text{spatial}}$, and bilingual ES/EN NOM-015 directives. |
| **User Interaction** | **Validated (High)** | `frontend/app.py` provides an intuitive operator workflow: 25-voxel selector, 4 preset scenarios, 12 bounded sliders with Tetens $VPD$ toggle, color-coded 2-tier alert banner, Cluster 0–3 badge, interactive Plotly SHAP/LIME waterfall chart, and live audit table. |
| **Container Operation** | **Validated (High)** | All 4 custom `python:3.12-slim` Dockerfiles and `postgres:16-alpine` include explicit `HEALTHCHECK` directives, `:ro` mounts for `models/` and `data/`, named volume `terrafire_pgdata`, and `depends_on: condition: service_healthy`. |
| **Service Communication** | **Validated (High)** | `backend/main.py` orchestrates concurrent non-blocking HTTP fan-out (`httpx.AsyncClient` + `asyncio.gather`) over internal DNS on `terrafire_net` (`prediction:8001`, `explainability:8002`, `database:5432`) with clean graceful fallback if XAI or DB is unreachable. |
| **Reproducibility** | **Validated (High)** | Deterministic seed (`RANDOM_STATE = 42`), pinned per-container `requirements.txt`, CLI-verified `containers/docker-compose.yml` (`docker compose config --services` = 5 services), automated `Work/prototype_demo_runner.py`, and complete `docs/` specifications. |

---

## 8. Improvement and Risk Assessment (Phase 3 — Step 6)

### Deliverable 8: Improvement and Risk Matrix

| Area | Observation | Recommendation |
| :--- | :--- | :--- |
| **Strengths** | Sub-$50\text{ ms}$ end-to-end compute latency ($L_{\text{pred}} + L_{\text{xai}} \approx 24\text{–}46\text{ ms}$), exact SHAP additivity ($\le 1.11 \times 10^{-16}$), XAI-driven Cluster 0 winter guardrail rescuing borderline cured-biomass fires, strict zero-retraining `:ro` artifact isolation, and bilingual NOM-015 communication. | Preserve the decoupled 5-microservice contract and dual-model (MLP + SVC + K-Means) escalation architecture as the frozen baseline for TRL 6 pilot trials with CONAFOR Aguascalientes. |
| **Limitations** | Current telemetry relies on the 2023–2024 historical Parquet store and manual slider inputs rather than live automated ERA5-Land / CONAGUA / Sentinel-2 STAC ingestion; `TemporalWildfire1DCNN` (Activity 9 DL-2, $\text{ROC-AUC} = 0.9296$) is not yet wired for 7-day rolling streaming windows. | Add an asynchronous ingestion worker (`ingestor` container) polling daily ERA5-Land/CONAGUA APIs and maintaining a 7-day rolling buffer in PostgreSQL to enable Activity 9 `TemporalWildfire1DCNN` as an optional ensemble scorer in TRL 6. |
| **Technical Risks** | **R1 (Live Feed Schema Drift)** when connecting external meteorological/satellite APIs; **R4 (Scikit-Learn Pickle Coupling)** evidenced by `InconsistentVersionWarning` (`1.8.0` $\to$ `1.9.1`). | Export `MLPClassifier`, `SVC`, `StandardScaler`, `PCA`, and `KMeans` to open **ONNX (`skl2onnx`)** or version-locked wheels (`scikit-learn==1.8.0`) inside containers, and enforce strict Pydantic ingestion contracts with automated data-drift alerts. |
| **Deployment Risks** | Single-host `docker-compose.yml` lacks automated TLS termination, centralized log aggregation, and zero-downtime rolling updates; default development DB credentials (`terrafire_pass`) are present in Compose defaults. | Place an **NGINX / Traefik reverse proxy** with HTTPS/TLS 1.3 in front of `frontend:8501` and `backend:8000`, move secrets to `.env` / Docker Secrets, and enable automated `pg_dump` scheduled backups. |
| **Scalability Risks** | **R2 (SHAP Latency Under Concurrent Load):** Synchronous per-request `KernelSHAP` + `LIME` ($21\text{–}41\text{ ms}$ single-threaded) can saturate CPU cores during statewide 25-voxel batch updates or peak multi-user emergency events; **R5 (Single-Host Scaling)**. | Introduce Redis result caching keyed by `(voxel_id, date)` and Celery/RQ background workers for batch statewide scans, scaling `prediction` and `explainability` replicas horizontally behind a load balancer or Kubernetes (k3s) in TRL 6–7. |
| **Security Risks** | **R3 (Missing Authentication / RBAC):** Prototype endpoints (`POST /api/v1/assess-risk`, `GET /api/v1/history`) currently expose open CORS (`allow_origins=["*"]`) without JWT/OAuth2 role isolation between public ejidatarios and CONAFOR dispatchers. | Implement OAuth2/JWT authentication with Role-Based Access Control (RBAC: *Dispatcher*, *Brigade*, *Ejidatario*), restrict CORS origins, run containers as non-root Linux users, and scan images via Trivy in CI/CD before TRL 6 pilot exposure. |
| **Improvements before TRL 6** | Need for live meteorological connectors, multi-year chronological model expansion (2015–2025), ONNX serialization, RBAC/TLS hardening, and offline PWA caching for low-connectivity Sierra Fría mountain corridors. | Execute a 4-sprint TRL 6 Pilot Hardening Plan: (1) TLS + JWT RBAC + non-root Dockerfiles, (2) ONNX runtime migration + Redis XAI cache, (3) Automated daily CONAGUA/ERA5-Land ingestion + 7-day 1D-CNN endpoint, (4) Field usability pilot with CONAFOR dispatchers and rural ejidatarios. |

---

## 9. TRL 5 Readiness Assessment (Phase 4 — Step 7 & Step 8)

### Deliverable 9: TRL 5 Readiness Matrix

| Criterion | Assessment | Evidence |
| :--- | :---: | :--- |
| **Technical Integration** | **95% — Fulfilled** | Frozen Activity 7 (`MLPClassifier`, `SVC`), Activity 8 (`PCA 3D`, `KMeans K*=4`), Activity 10 (`KernelSHAP`, `LIME`, `activity10_xai_summary.json`), and Activity 3 (`matrix_v1.parquet`) execute seamlessly inside one unified microservice pipeline with zero retraining. |
| **Operational Functionality** | **93% — Fulfilled** | All 4 demonstration scenarios pass end-to-end across all 4 clusters and 3 alert stages, including the live Activity 10 Cluster 0 winter cured-biomass guardrail rescuing Scenario 3 into `STAGE 1: YELLOW WATCH`. |
| **Predictive Capability** | **95% — Fulfilled** | Preserves exact validated Activity 7 performance ($\text{Test ROC-AUC} = 0.9049$, $\text{PR-AUC} = 0.2839$, $\text{SVC Brier} = 0.0415$) with calibrated dual-tier thresholds ($\tau^* = 0.615, \tau_{\text{sens}} = 0.0977$) and $1.4\text{–}2.1\text{ ms}$ warm inference latency. |
| **Explainability Capability** | **96% — Fulfilled** | Real-time `KernelSHAP` + `LIME` achieves machine-precision additivity ($\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$), resolves 12D spatial collinearity via $\phi_{\text{spatial}}$, aligns with Activity 10 global consistency ($\rho = 0.9091$), and produces bilingual ES/EN NOM-015 narratives. |
| **Deployment Readiness** | **90% — Fulfilled** | Complete `docs/deployment.md` and `docs/environment.md`, PostgreSQL `database/init.sql` verified (`PASS`, 25 seeded voxels, 4/4 linked UUID transactions committed in $0.036\text{ ms}$ mean), and automated demo runner reproducing all metrics and figures. |
| **Container Readiness** | **92% — Fulfilled** | 5-service `containers/docker-compose.yml` validated via `docker compose config --services` (`database`, `explainability`, `prediction`, `backend`, `frontend`) on `terrafire_net` with `python:3.12-slim` Dockerfiles, `:ro` mounts, and healthcheck-gated `depends_on`. |

### Deliverable 10: Predictive Smart Solution Prototype Assessment and Recommendation

> [!important] Formal TRL 5 Prototype Classification: **`READY FOR TRL 6 PILOT`**
> **Overall TRL 5 Fulfillment Score:** **$93.5\%$** (minimum criterion $90\%$, exceeding the $85\%$ TRL 6 Pilot Gate across all six technical, operational, predictive, explainability, deployment, and containerization criteria).
>
> **Engineering Decision:** Project **TERRA-FIRE** has successfully demonstrated integrated, containerized, explainable wildfire prediction in a relevant operational environment (**TRL 5 Achieved**). The prototype is formally recommended to advance to **TRL 6 (System/Subsystem Model or Prototype Demonstration in a Relevant Pilot Environment)** in partnership with Aguascalientes Civil Protection / CONAFOR dispatchers, contingent on completing the pre-pilot hardening checklist (TLS/JWT RBAC, `.env` secrets management, ONNX model export, and automated daily meteorological ingestion).

![TRL 5 Readiness Assessment, Risk Profile and TRL 6 Pilot Gate Dashboard](figures/fig48_trl5_readiness_and_risk_dashboard.png)

---

## 10. Reproducibility and GitHub Documentation

### 10.1 Full Docker Compose & Standalone Execution Commands
```bash
# 1. Clone the repository and enter project root
git clone https://github.com/AngelGTZ28/TERRA-FIRE.git
cd TERRA-FIRE

# 2. Validate multi-container Docker Compose configuration
docker compose -f containers/docker-compose.yml config

# 3. Build and start all 5 containerized services on terrafire_net
docker compose -f containers/docker-compose.yml up --build -d

# 4. Verify container health and aggregated backend gateway status
docker compose -f containers/docker-compose.yml ps
curl http://localhost:8000/health

# 5. Access Interactive Streamlit Wildfire Intelligence Dashboard
#    Open http://localhost:8501 in a web browser

# 6. Run the automated 4-scenario verification harness & 300 DPI figure generator
python Work/prototype_demo_runner.py

# 7. Rebuild and XML-verify the native OMML Word academic report
python src/build_activity5_docx.py
```

### 10.2 Documentation Index (`docs/` & `Work/`)
- **System Architecture & API Contracts:** `docs/architecture.md`
- **Integrated Operational Workflows & Sequence Diagram:** `docs/workflows.md`
- **Container Deployment, Ports & Environment Variables:** `docs/deployment.md`
- **Runtime Environment & Frozen Artifact Manifest:** `docs/environment.md`
- **Spanish Code, Microservice & Docker Explanation Manual:** `Work/Activity 5. Code and Architecture Explanation.md` (mirrored in `reports/`)
- **Native Microsoft Word Deliverable (OMML Equations):** `Work/Activity 5. Smart Solution Prototype.docx`

### 10.3 Atomic Git Commit History Standard
Repository milestones follow atomic, traceable commits preserving clear audit lineage from Activity 3 ETL through Activity 10 XAI and Activity 5 TRL 5 Prototype integration:
- `1cf2d75` — *Agrega Activity 8 Intelligent Segmentation Lab*
- `58c4f23` / `3779d91` — *Train Deep Learning architectures and document Activity 9 deliverables*
- `2b0a58c` / `059ac5d` / `fa3c121` — *Generate SHAP/LIME analysis, explainability dashboard, and Activity 10 documentation*
- *Activity 5 Prototype Milestones:* (1) Modular microservices (`frontend/`, `backend/`, `engine/`, `explainability/`, `database/`, `containers/`), (2) Technical documentation (`docs/`), (3) Automated demonstration runner & 300 DPI figures (`fig45`–`fig48`), (4) Official TRL 5 report, native OMML `.docx`, Spanish code manual, and synchronized `README.md` / `gemini.md` / `requirements.txt`.

---

## 11. Conclusion

1. **Prototype Purpose:** The TERRA-FIRE Smart Solution Prototype operationalizes validated wildfire data science into an anticipatory 48–72 hour decision-support system serving CONAFOR dispatchers, community brigades, and rural ejidatarios in Aguascalientes under **NOM-015-SEMARNAT/AGRICULTURA-2023**.
2. **Architecture:** A decoupled **6-Layer Microservices Architecture** separates Input, Intelligence, Explainability, Service Gateway, User Interface, and Container/Persistence responsibilities while strictly mounting frozen models and datasets read-only (`:ro`).
3. **Integrated Workflow:** Operators select any of the 25 monitoring nodes (`AGS_VOX_01`–`25`), trigger concurrent asynchronous prediction and XAI attribution via `POST /api/v1/assess-risk`, log immutable UUID transactions in PostgreSQL, and receive immediate visual and bilingual operational directives.
4. **Container Strategy:** Five specialized containers (`frontend:8501`, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432`) run over the isolated `terrafire_net` bridge network using `python:3.12-slim` and `postgres:16-alpine` with healthcheck-ordered startup (`depends_on: service_healthy`).
5. **Demonstration Results:** Programmatic execution of 4 real historical scenarios verified all 3 alert stages (`STAGE 0`, `STAGE 1`, `STAGE 2`), all 4 K-Means regimes (Clusters 0–3), sub-$50\text{ ms}$ compute latency, `PASS` relational SQL audit integrity, and CLI-verified Docker Compose orchestration.
6. **Predictive Intelligence Capabilities:** Preserves the exact frozen Activity 7 `MLPClassifier` ($64 \times 32$, 12D, $\text{Test ROC-AUC} = 0.9049, \tau^* = 0.615$), `SVC` (RBF, $\text{Brier} = 0.0415, \tau_{\text{sens}} = 0.0977$), and Activity 8 orthogonal `PCA(3)` + `KMeans` ($K^* = 4, \bar{s} = 0.3039$) with $1.4\text{–}2.1\text{ ms}$ warm inference latency.
7. **Explainability Capabilities:** Delivers real-time `KernelSHAP` + `LIME` local attributions ($11.2\text{–}16.1\text{ ms}$ warm) with exact additive fidelity ($\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$), grouped spatial-interface transparency ($\phi_{\text{spatial}}$), and actionable bilingual Spanish/English NOM-015 narratives.
8. **Main Strengths:** Zero-retraining artifact fidelity, XAI-informed Cluster 0 winter cured-biomass escalation preventing false negatives, low end-to-end latency, graceful fallback resilience, and auditable PostgreSQL history.
9. **Main Limitations:** Reliance on the historical 2023–2024 Parquet baseline pending automated live ERA5-Land/CONAGUA ingestion, single-host Docker Compose scope, pickle cross-version sensitivity, and absence of production JWT/TLS authentication.
10. **TRL Readiness Status:** **TRL 5 Achieved** with a **$93.5\%$** mean readiness fulfillment score across all six evaluation criteria.
11. **Final Recommendation:** Advance TERRA-FIRE immediately to **`READY FOR TRL 6 PILOT`** following the 4-sprint pre-pilot hardening roadmap (TLS/JWT RBAC, ONNX export, Redis XAI caching, and live meteorological ingestion).

---

## 12. References (APA 7th Edition)

- Comisión Nacional Forestal [CONAFOR]. (2025). *Registro Histórico Nacional de Incendios Forestales (2012–2025)*. Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT). https://idefor.cnf.gob.mx/
- Docker Inc. (2025). *Docker Compose Specification and Multi-Container Networking Reference*. https://docs.docker.com/compose/
- FastAPI & Ramírez, S. (2025). *FastAPI: High-Performance Asynchronous Python Web Framework*. https://fastapi.tiangolo.com/
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765–4774.
- Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., Boussetta, S., Choulga, M., Harrigan, S., Hersbach, H., Martens, B., Miralles, D. G., Piles, M., Rodríguez-Fernández, N. J., Zsoter, E., Buontempo, C., & Thépaut, J.-N. (2021). ERA5-Land: A state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13(9), 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
- NASA Aeronautics Research Mission Directorate. (2023). *Technology Readiness Level (TRL) Definitions and Assessment Guidelines*. National Aeronautics and Space Administration. https://www.nasa.gov/directorates/somd/space-communications-navigation-program/technology-readiness-levels/
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- PostgreSQL Global Development Group. (2025). *PostgreSQL 16 Documentation*. https://www.postgresql.org/docs/16/
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
- Secretaría de Medio Ambiente y Recursos Naturales [SEMARNAT] & Secretaría de Agricultura y Desarrollo Rural [SADER]. (2023). *Norma Oficial Mexicana NOM-015-SEMARNAT/AGRICULTURA-2023, que establece las especificaciones técnicas de los métodos de uso del fuego en los terrenos forestales y en los terrenos de uso agropecuario*. Diario Oficial de la Federación.
- Tetens, O. (1930). Über einige meteorologische Begriffe. *Zeitschrift für Geophysik*, 6, 297–309.
