# TERRA-FIRE Smart Solution Prototype — Integrated Workflows (`docs/workflows.md`)

> **Scope:** End-to-end operational data flow from monitoring-node selection through prediction, post-hoc XAI attribution, relational audit persistence, and tactical decision delivery.

---

## 1. End-to-End Inference & Audit Workflow

1. **Stage 1 — Telemetry Acquisition & Selection (Frontend $\to$ Backend $\to$ Prediction):**
   - Dispatcher selects a monitoring node (`AGS_VOX_01` to `AGS_VOX_25`) in Streamlit.
   - Frontend calls `GET /api/v1/voxels/{voxel_id}/latest` to pre-populate the 12 core physical predictors from the immutable Parquet feature store (`AGS_VOX_xx` normalized to `AGS_Vxx`).
   - Operator optionally adjusts meteorological/fuel sliders (with optional real-time Tetens $VPD$ calculation).

2. **Stage 2 — Request Validation & Concurrent Orchestration (Backend Gateway):**
   - Frontend submits `POST /api/v1/assess-risk` to `backend:8000`.
   - FastAPI validates all 12 physical ranges via Pydantic `RiskAssessmentRequest`.
   - `GatewayOrchestrator` dispatches **parallel asynchronous HTTP calls** (`asyncio.gather` + `httpx.AsyncClient`) to `http://prediction:8001/predict` and `http://explainability:8002/explain`.

3. **Stage 3 — Predictive & Pyro-Climatic Intelligence (Prediction Microservice):**
   - Transforms the 12D raw vector using the persisted Activity 7 `StandardScaler`.
   - Computes calibrated ignition probability $\hat{p}_{\text{MLP}}$ (`MLPClassifier 64×32`, $\tau^* = 0.615$) and high-sensitivity screening probability $\hat{p}_{\text{SVC}}$ (`SVC RBF`, $\tau_{\text{sens}} = 0.0977$).
   - Projects standardized telemetry onto orthogonal `PC1–PC3` via Activity 8 `PCA(n_components=3)` and assigns the K-Means Pyro-Climatic Regime (Cluster 0–3) and PCA Quadrant (I–IV).
   - Evaluates the 2-Tier Escalation Policy + Activity 10 Cluster 0 Winter Cured-Biomass Guardrail:
     - **STAGE 2: RED DISPATCH — BRIGADE MOBILIZATION:** $\hat{p}_{\text{MLP}} \ge 0.615$
     - **STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN:** $\hat{p}_{\text{SVC}} \ge 0.0977$ OR ($\text{Cluster} = 0 \land \text{NDMI} < 0 \land \hat{p}_{\text{MLP}} \ge 0.35$)
     - **STAGE 0: BASELINE WATCH:** Otherwise.

4. **Stage 4 — Real-Time Local Explainability (Explainability Microservice):**
   - Executes `shap.KernelExplainer` ($K=50$ `shap.kmeans` background, $\phi_0 = 0.15341$) to derive exact additive attributions $\phi_1, \dots, \phi_{12}$ and verifies $|\phi_0 + \sum \phi_j - \hat{p}_{\text{MLP}}| < 10^{-12}$.
   - Computes Activity 10 Governance Guardrail #1: grouped anthropogenic interface attribution $\phi_{\text{spatial}} = \phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$.
   - Executes `LimeTabularExplainer` (continuous instance-centered perturbations) for cross-method local verification.
   - Translates top positive and negative drivers into bilingual **Spanish (CONAFOR / Ejidatarios NOM-015)** and **English (Technical Command)** action advisories.

5. **Stage 5 — Transactional Persistence & Audit Trail (Backend $\to$ PostgreSQL 16):**
   - Backend commits an atomic transaction inserting into `risk_assessments` and `xai_audit_logs` linked by `assessment_id` (`UUID`), recording decomposed latency $L_{\text{total}} = L_{\text{net}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$.
   - If PostgreSQL is temporarily unreachable in standalone tests, `AuditRepository` gracefully falls back to an in-memory ring buffer without dropping the user response.

6. **Stage 6 — Decision Delivery & Historical Review (Frontend):**
   - Streamlit renders the color-coded 2-tier alert banner, K-Means Cluster badge, interactive Plotly SHAP/LIME waterfall chart, bilingual NOM-015 directives, and refreshes the live PostgreSQL Audit History Table (`GET /api/v1/history`).

---

## 2. Operational Sequence Diagram (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor User as CONAFOR Dispatcher / Ejidatario
    participant FE as Frontend (Streamlit :8501)
    participant BE as Backend Gateway (FastAPI :8000)
    participant PR as Prediction Service (:8001)
    participant XA as Explainability Service (:8002)
    participant DB as PostgreSQL 16 (:5432)

    User->>FE: Select Voxel (AGS_VOX_14) & Submit Telemetry
    FE->>BE: POST /api/v1/assess-risk (12 physical predictors)
    par Concurrent Microservice Fan-Out
        BE->>PR: POST /predict
        PR-->>BE: MLP prob, SVC prob, PC1-PC3, Cluster 0-3, Alert Tier
    and
        BE->>XA: POST /explain
        XA-->>BE: Local SHAP + LIME, Additivity Error, Bilingual ES/EN
    end
    BE->>DB: INSERT risk_assessments & xai_audit_logs (UUID)
    DB-->>BE: Commit OK (L_db)
    BE-->>FE: Unified JSON Payload + Latency Breakdown
    FE-->>User: Render Alert Banner, Cluster Badge, Waterfall & Audit Table
```

---

## 3. Activity 6 Pilot Validation Workflows (T1–T5, TRL 6)

With the single-screen **Aguascalientes Tactical Geospatial Heatmap UI** (`frontend/app.py`, PyDeck WebGL), statewide operations extend the single-node workflow into five validated end-to-end pilot tasks (`pilot/pilot_plan.md`, `pilot/pilot_results.md`, `src/pilot_validation_runner.py`):

1. **T1 — Heatmap Overview & Spatial Triage (25 Nodes):** Batch-evaluates `AGS_VOX_01`–`AGS_VOX_25` via `POST /api/v1/assess-risk`, runs 509-point clipped IDW interpolation (`2.52 ms`), and renders continuous thermal risk contours across Aguascalientes & Sierra Fría (`34.52 ms` mean/node).
2. **T2 — High-Risk Thermal Hotspot Inspection & XAI Tooltip Reading:** Hover/click over critical hotspots (`AGS_VOX_19`, `14`, `09`) invokes full KernelSHAP + LIME (`17.73 ms` XAI, $\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$) and displays plain-Spanish grouped spatial bullets (Activity 10 Guardrail #1) and NOM-015 actions.
3. **T3 — Simulated Spring Heatwave "What-If" Drill:** Applies lapse-rate downscaling ($\Gamma = -0.0065\,^\circ\text{C/m}$, $Z_{\text{ref}} = 2,595\text{ m}$) across all 25 nodes plus interactive 12-variable slider perturbations inside the collapsible `"Modo Simulación / Auditoría Técnica"` expander.
4. **T4 — Winter NOM-015 Agricultural Burn Verification:** Validates dry winter scenarios and confirms Activity 10 Cluster 0 Winter Cured-Biomass Guardrail escalation (`AGS_VOX_14 @ 2023-01-01`, $\text{NDMI} = -0.062 \to$ `STAGE 1: YELLOW WATCH`).
5. **T5 — PostgreSQL Audit History Verification:** Verifies ACID commits (`79/79` transactions, `0.032 ms` mean) and live `GET /api/v1/history` retrieval from `v_audit_history_summary` (`PASS`).
