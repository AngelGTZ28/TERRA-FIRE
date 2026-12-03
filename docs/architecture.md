# TERRA-FIRE Smart Solution Prototype — System Architecture (`docs/architecture.md`)

> **Project:** TERRA-FIRE (Predictive Wildfire Intelligence Engine)  
> **Activity:** Activity 5. Smart Solution Prototype (TRL 5 — Technology Demonstrated in Relevant Environment)  
> **Course:** Integrative Project III (`LITD9A`, Sep–Dec 2026) — Universidad Tecnológica El Retoño  
> **Authors:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)

---

## 1. Architectural Vision (Individual Components $\to$ Integrated Intelligent Solution)

TERRA-FIRE integrates validated data engineering (`Activity 3`), statistical feature impact (`Activity 5`), 12-to-3 orthogonal PCA (`Activity 6`), supervised classification (`Activity 7`), unsupervised $K$-Means segmentation (`Activity 8`), and post-hoc SHAP/LIME explainability (`Activity 10`) into a decoupled, containerized **6-Layer Microservices Architecture**.

### Zero-Retraining Design Mandate
All runtime services load frozen, validated model artifacts mounted read-only (`:ro`):
- `models/mlp_ann_model.pkl` — Primary 12D `MLPClassifier (64×32 ReLU)` ($\text{Test ROC-AUC} = 0.9049, \tau^* = 0.615$) + `StandardScaler` + `PCA(n_components=3)`.
- `models/svm_rbf_model.pkl` — High-sensitivity screening companion `SVC (RBF, class_weight='balanced')` ($\text{Brier} = 0.0415, \tau_{\text{sens}} = 0.0977$).
- `models/kmeans_segmentation_model.pkl` — Unsupervised `KMeans (K*=4)` in 3D orthogonal PCA space ($\text{Silhouette} = 0.3039$).
- `models/activity10_xai_summary.json` — Frozen Activity 10 global SHAP/LIME attribution benchmarks ($\rho = 0.9091$).
- `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` — Immutable 18,275-row feature store (25 Aguascalientes voxels × 731 days).

---

## 2. The 6 Functional Layers

| Layer | Component / Module | Core Responsibility |
| :--- | :--- | :--- |
| **1. Input Layer** | Geospatial Scenario / Date Selector, 25-Node Catalog (`AGS_VOX_01`–`25`), Parquet Store, Collapsible Telemetry Simulator | Ingests the 12 core physical predictors (`dist_agri_m`, `dist_roads_m`, `temp_2m_max_c`, `rh_2m_min_pct`, `soil_moist_mean`, `vpd_max_kpa`, `ndmi`, `slope_deg`, `elevation_m`, `vpd_72h_max_kpa`, `precip_72h_sum_mm`, `days_since_rain`) across all 25 Aguascalientes & Sierra Fría nodes (historical Parquet / Backend `/latest` or physically downscaled scenarios) with Pydantic bounds validation and Tetens VPD verification. |
| **2. Intelligence Layer** | `engine/prediction_service.py` (Port `8001`) | Standardizes 12D telemetry, projects `PC1–PC3`, assigns K-Means Pyro-Climatic Regime (Clusters 0–3), scores `MLPClassifier` ($\tau^*=0.615$) and `SVC` ($\tau_{\text{sens}}=0.0977$), and resolves the 2-tier alert stage (Stage 0 / Stage 1 / Stage 2). |
| **3. Explainability Layer** | `explainability/explainability_service.py` (Port `8002`) | Executes real-time local KernelSHAP ($K=50$ `shap.kmeans` background, $\phi_0 = 0.15341$) and local LIME surrogate attributions, enforces exact additivity verification, computes grouped spatial attribution ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$), and synthesizes bilingual ES/EN NOM-015 explanations. |
| **4. Service / Orchestration Layer** | `backend/main.py` (Port `8000`) | FastAPI API Gateway orchestrating concurrent async HTTP calls (`httpx.AsyncClient`) to `prediction:8001` and `explainability:8002`, logging audit transactions to PostgreSQL (`database:5432`), tracking decomposed latency ($L_{\text{total}} = L_{\text{net}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$), and providing degraded fallback resilience. |
| **5. User Layer** | `frontend/app.py` (Port `8501`) | Single-screen **PyDeck WebGL Tactical Wildfire Heatmap** of Aguascalientes & Sierra Fría (zero-token CartoDB Dark Matter / Positron basemap): IDW continuous 48–72h ignition risk heatmap, interactive thermal hotspot markers (`AGS_VOX_01`–`25`), plain-Spanish hover/click operational cards (alert tier, K-Means Cluster 0–3, plain-Spanish SHAP/LIME bullets, NOM-015 action), and a collapsible `"Modo Simulación / Auditoría Técnica"` expander housing 12-variable sliders, Plotly SHAP/LIME waterfall, raw JSON inspector, and live PostgreSQL audit history. |
| **6. Container & Persistence Layer** | `containers/docker-compose.yml` + `database/init.sql` (Port `5432`) | Docker Compose orchestration on isolated bridge network `terrafire_net`, PostgreSQL 16 Alpine relational audit store (`monitoring_nodes`, `risk_assessments`, `xai_audit_logs`), healthchecks, and read-only artifact mounts. |

---

## 3. System Architecture Diagram (Mermaid)

```mermaid
flowchart TB
    subgraph L5["5. User Layer (Port 8501)"]
        UI["Streamlit + PyDeck Tactical Heatmap\nfrontend/app.py\nAguascalientes & Sierra Fria 25-Node Map\nIDW Risk Heatmap | Thermal Markers | XAI Cards\nCollapsible Simulator, Waterfall & Audit DB"]
    end

    subgraph L4["4. Service & Orchestration Layer (Port 8000)"]
        GW["FastAPI Backend Gateway\nbackend/main.py\nPOST /api/v1/assess-risk\nGET /api/v1/history | GET /health"]
    end

    subgraph L2["2. Intelligence Layer (Port 8001)"]
        PRED["Prediction Microservice\nengine/prediction_service.py\nPOST /predict | GET /voxels/{id}/latest\nPCA 3D + K-Means + MLP + SVC"]
    end

    subgraph L3["3. Explainability Layer (Port 8002)"]
        XAI["Explainability Microservice\nexplainability/explainability_service.py\nPOST /explain | GET /global-summary\nKernelSHAP + LIME + Bilingual ES/EN"]
    end

    subgraph L6["6. Container Persistence & Read-Only Artifacts"]
        DB[("PostgreSQL 16 Alpine\ndatabase:5432\nmonitoring_nodes\nrisk_assessments\nxai_audit_logs")]
        VOL[("Read-Only Volumes (:ro)\nmodels/*.pkl + *.json\ndata/processed/*.parquet")]
    end

    UI -->|"HTTP JSON\nPOST /api/v1/assess-risk"| GW
    UI -->|"GET /api/v1/history"| GW
    GW -->|"Async httpx\nPOST /predict"| PRED
    GW -->|"Async httpx\nPOST /explain"| XAI
    GW -->|"psycopg2 SQL\nTransactional INSERT/SELECT"| DB
    PRED -.->|"Read-Only Load"| VOL
    XAI -.->|"Read-Only Load"| VOL
```

---

## 4. API Contracts

| Service | Endpoint | Method | Purpose |
| :--- | :--- | :---: | :--- |
| `backend` (`8000`) | `/api/v1/assess-risk` | `POST` | Unified prediction + XAI + PostgreSQL audit orchestration |
| `backend` (`8000`) | `/api/v1/history` | `GET` | Retrieves latest persisted risk & XAI audit logs |
| `backend` (`8000`) | `/api/v1/voxels/{voxel_id}/latest` | `GET` | Proxies latest recorded telemetry for `AGS_VOX_01`–`25` |
| `backend` (`8000`) | `/health` | `GET` | Aggregated gateway, PostgreSQL, and downstream health |
| `prediction` (`8001`) | `/predict` | `POST` | 12D MLP, SVC screening, PCA projection, K-Means regime |
| `prediction` (`8001`) | `/voxels/{voxel_id}/latest` | `GET` | Read-only Parquet telemetry lookup |
| `explainability` (`8002`) | `/explain` | `POST` | Local KernelSHAP + LIME attributions & ES/EN narrative |
| `explainability` (`8002`) | `/global-summary` | `GET` | Returns Activity 10 frozen global SHAP/LIME benchmarks |
