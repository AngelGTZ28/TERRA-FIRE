# TERRA-FIRE Smart Solution Prototype — Deployment Guide (`docs/deployment.md`)

> **Target Platform:** Docker Engine 24+ & Docker Compose v2.20+ (Windows Docker Desktop / Linux / macOS)  
> **Compose File:** `containers/docker-compose.yml`  
> **Bridge Network:** `terrafire_net`

---

## 1. Prerequisites

1. **Docker & Docker Compose v2:**
   ```bash
   docker --version
   docker compose version
   ```
2. **Pre-trained Model & Data Artifacts (Read-Only Mounts):**
   Verify the following files exist before launching the stack (do **not** retrain):
   - `models/mlp_ann_model.pkl`
   - `models/svm_rbf_model.pkl`
   - `models/kmeans_segmentation_model.pkl`
   - `models/activity7_metrics_summary.json`
   - `models/activity10_xai_summary.json`
   - `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet`

---

## 2. Service Port Map & Dependencies

| Container Name | Service | Exposed Port | Internal URL | Depends On (`service_healthy`) | Volumes |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `terrafire_database` | `database` (`postgres:16-alpine`) | `5432` | `database:5432` | None | `../database/init.sql:ro`, `terrafire_pgdata` |
| `terrafire_prediction` | `prediction` (FastAPI) | `8001` | `http://prediction:8001` | None | `../models:/app/models:ro`, `../data:/app/data:ro` |
| `terrafire_explainability` | `explainability` (FastAPI) | `8002` | `http://explainability:8002` | None | `../models:/app/models:ro`, `../data:/app/data:ro` |
| `terrafire_backend` | `backend` (FastAPI Gateway) | `8000` | `http://backend:8000` | `database`, `prediction`, `explainability` | None (stateless) |
| `terrafire_frontend` | `frontend` (Streamlit UI) | `8501` | `http://frontend:8501` | `backend` | None (stateless) |

---

## 3. Environment Variables

| Variable | Default Value | Used By | Purpose |
| :--- | :--- | :--- | :--- |
| `POSTGRES_USER` | `terrafire` | `database`, `backend` | PostgreSQL superuser for prototype schema |
| `POSTGRES_PASSWORD` | `terrafire_pass` | `database`, `backend` | PostgreSQL password (override via `.env` for TRL 6) |
| `POSTGRES_DB` | `terrafire_db` | `database`, `backend` | Target relational database |
| `DATABASE_URL` | `postgresql://terrafire:terrafire_pass@database:5432/terrafire_db` | `backend` | Connection string for `AuditRepository` |
| `PREDICTION_SERVICE_URL` | `http://prediction:8001` | `backend` | Internal DNS route to ML Prediction container |
| `EXPLAINABILITY_SERVICE_URL` | `http://explainability:8002` | `backend` | Internal DNS route to XAI container |
| `BACKEND_API_URL` | `http://backend:8000` | `frontend` | Internal DNS route to Backend Gateway |
| `MODELS_DIR` | `/app/models` | `prediction`, `explainability` | Read-only mount path for `.pkl` and `.json` artifacts |
| `DATA_PATH` | `/app/data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` | `prediction`, `explainability` | Read-only Parquet Feature Store path |

---

## 4. Build, Validate, Run & Tear Down Commands

```bash
# 1. Validate Docker Compose YAML schema without starting containers
docker compose -f containers/docker-compose.yml config

# 2. Build all 4 custom Python 3.12-slim images and launch the 5-container stack
docker compose -f containers/docker-compose.yml up --build -d

# 3. Verify all 5 containers pass their healthchecks
docker compose -f containers/docker-compose.yml ps

# 4. Inspect aggregated Gateway health (DB + Prediction + Explainability)
curl http://localhost:8000/health

# 5. Execute a sample end-to-end risk + XAI assessment via REST API
curl -X POST http://localhost:8000/api/v1/assess-risk \
  -H "Content-Type: application/json" \
  -d '{
    "voxel_id": "AGS_VOX_14",
    "dist_agri_m": 350.0,
    "dist_roads_m": 110.0,
    "temp_2m_max_c": 32.35,
    "rh_2m_min_pct": 10.0,
    "soil_moist_mean": 0.154,
    "vpd_max_kpa": 3.39,
    "ndmi": 0.183,
    "slope_deg": 6.5,
    "elevation_m": 1910.0,
    "vpd_72h_max_kpa": 3.71,
    "precip_72h_sum_mm": 0.0,
    "days_since_rain": 13.0,
    "include_lime": true
  }'

# 6. Open Interactive Streamlit Dashboard in Browser
#    http://localhost:8501

# 7. View PostgreSQL audit rows directly inside the database container
docker exec -it terrafire_database psql -U terrafire -d terrafire_db \
  -c "SELECT voxel_id, alert_tier, ignition_prob_mlp, cluster_id, latency_ms FROM risk_assessments ORDER BY created_at DESC LIMIT 5;"

# 8. Stop and remove containers (preserve PostgreSQL volume)
docker compose -f containers/docker-compose.yml down

# 9. Full clean reset (also removes PostgreSQL volume)
docker compose -f containers/docker-compose.yml down -v
```

---

## 5. Standalone Programmatic Demonstration Runner (No Live Daemon Required)

To reproduce all 4 demonstration scenarios, latency telemetry, SQL schema validation, and 300 DPI figures (`fig45`–`fig48`) directly against the real service classes and pre-trained models:

```bash
python Work/prototype_demo_runner.py
```
