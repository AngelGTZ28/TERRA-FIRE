---
title: "TERRA-FIRE: Operational Responsible AI Governance Framework"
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

# 🏛️ TERRA-FIRE: Responsible AI Governance Framework (`governance/governance_framework.md`)

> **Architectural Alignment:** This operational governance framework integrates the **NIST AI RMF 1.0** four-pillar lifecycle (**Govern, Map, Measure, Manage**) and **ISO/IEC 23894:2023** directly into TERRA-FIRE's verified 5-container Docker microservices architecture (`frontend:8501`, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432`). Visual reference: `Work/figures/fig53_governance_framework_architecture.png`.

---

## 1. End-to-End Governance Architecture Diagram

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

---

## 2. Human Oversight Policy (HITL / HOTL Governance Roles)

TERRA-FIRE enforces a strict **Zero Autonomous Enforcement / Zero Autonomous Dispatch** mandate. Every operational tier maps to explicit human authority:

| Stakeholder Role | Oversight Mode | Operational Authority & Responsibilities | Mandatory Safeguards & Override Rights |
| :--- | :---: | :--- | :--- |
| **CONAFOR / State Civil Protection Tactical Dispatcher** | **Human-in-the-Loop (HITL)** | Reviews daily 06:00 CST Aguascalientes Tactical Heatmap, inspects top-3 KernelSHAP/LIME drivers, cross-verifies PTZ thermal cameras & CONAGUA weather feeds, and **exclusively authorizes or cancels** Stage 2 brigade pre-positioning. | Mandatory human confirmation click before any dispatch ticket; right to override any AI alert with logged justification code (`OVERRIDE_WEATHER`, `OVERRIDE_PTZ_CLEAR`, `OVERRIDE_PRESCRIBED_BURN`). |
| **Community Fire Brigade Leader** | **Human-on-the-Loop (HOTL)** | Executes targeted Stage 1/Stage 2 field reconnaissance in Sierra Fría and valley corridors; reports ground-truth fuel dryness, wind shifts, and access hazards back to dispatch. | Authorized to downgrade or escalate local tactical risk based on physical inspection; operates offline MBTiles/PWA in zero-signal canyons without cloud lockouts. |
| **Municipal Authorities & *Comisariados Ejidales*** | **Governance & Contestation Partner** | Co-govern the Non-Punitive Ejidal Data Charter; coordinate community NOM-015 burn calendars and validate fair territorial alert distribution. | Formal right to request review of recurring Stage 1/Stage 2 valley alerts affecting *ejido* burn schedules with zero administrative penalty. |
| **Rural Agricultural Producer (*Ejidatario*)** | **Informed Advisory User** | Consults simplified Green/Yellow/Red NOM-015 burn windows and plain-Spanish weather explanations to schedule safe *roza y quema* days voluntarily. | Guaranteed **anonymous zero-PII access**; never tracked individually or penalized through TERRA-FIRE logs. |
| **UTR–CONAFOR AI Governance Committee** | **Strategic Oversight** | Conducts quarterly fairness/drift audits (`EOD`, $\Delta\text{FPR}$, `PSI`), approves seasonal recalibrations (every February), and holds authority to activate/clear the production Kill-Switch. | Independent technical and ethical sign-off required before any model weight update or threshold change enters production. |

---

## 3. Auditability & Forensic Traceability Policy

Every risk assessment transaction flowing through `terrafire_backend:8000` is persisted in PostgreSQL 16 (`database/init.sql`) across three normalized relational tables and one executive audit view:
1. **`monitoring_nodes`:** Immutable catalog of the 25 georeferenced Aguascalientes nodes (`AGS_VOX_01`–`25`) with static topographic/anthropogenic metadata.
2. **`risk_assessments`:** Append-only transaction ledger recording `assessment_id` (UUID v4), UTC timestamp, `voxel_id`, full 12-variable `telemetry_json` (JSONB), dual probabilities (`ignition_prob_mlp`, `screening_prob_svc`), triggered `alert_tier`, K-Means `cluster_id` & `cluster_name`, PCA coordinates (`PC1`–`PC3`), and end-to-end `latency_ms`.
3. **`xai_audit_logs`:** Foreign-key linked (`assessment_id`) record capturing `xai_method`, baseline $\phi_0 = 0.153412$, verified `additivity_error` ($\le 2.22 \times 10^{-16}$), complete 12-feature `shap_attributions_json` and `lime_attributions_json`, top positive/negative drivers, and exact Spanish/English NOM-015 operational narratives delivered to the user.
4. **TRL 7 Immutability Extension:** Before production deployment, `risk_assessments` and `xai_audit_logs` will enforce PostgreSQL row-level append-only triggers (blocking `UPDATE`/`DELETE` by application roles), add `dispatcher_role_id` + `human_decision_action` columns (recording confirmations/overrides), and retain anonymized environmental logs for 5 years for CONAFOR post-season audits.

---

## 4. Transparency & Decision Communication Policy

- **Two-Tier Alert Gate Semantics:**
  - **STAGE 0 (Green — Baseline Watch):** $\hat{p}_{\text{MLP}} < 0.615$ and $\hat{p}_{\text{SVC}} < 0.0977$ (and C0 guardrail inactive) $\rightarrow$ Routine satellite watch and standard NOM-015 burn window.
  - **STAGE 1 (Yellow — Advisory Watch):** $\hat{p}_{\text{SVC}} \ge 0.0977$ **OR** Activity 10 Cluster 0 Winter Cured-Biomass Guardrail (`Cluster == 0`, `NDMI < 0`, $\hat{p}_{\text{MLP}} \ge 0.35$) $\rightarrow$ PTZ thermal corridor sweep + non-punitive NOM-015 caution notice.
  - **STAGE 2 (Red — Pre-Positioning Alert):** $\hat{p}_{\text{MLP}} \ge 0.615$ $\rightarrow$ Triggers HITL CONAFOR review for preventive brigade mobilization and temporary burn deferral advisory.
- **Anti-Confusion Explainability Guardrails:**
  1. **Grouped Spatial Attribution (Activity 10 Guardrail #1):** Public and brigade heatmap tooltips aggregate `dist_agri_m` + `dist_roads_m` into a single *"Interfaz Agrícola y Caminos"* net SHAP contribution so collinear sign cancellation never confuses field operators.
  2. **Cluster 1 Epistemic Divergence Flag (Activity 6 Finding):** Whenever $|\hat{p}_{\text{MLP}} - \hat{p}_{\text{SVC}}| > 0.50$ inside high-altitude Sierra Fría nodes (Cluster 1), the UI appends a mandatory amber banner (*"Divergencia entre modelos — requiere verificación meteorológica humana"*).
  3. **Layered Disclosure:** Single-screen plain-Spanish tactical heatmap by default, with full technical JSON, Tetens $VPD$ verification, and SHAP/LIME waterfall charts preserved inside the collapsible *"Modo Simulación / Auditoría Técnica"* expander.

---

## 5. Continuous Lifecycle Monitoring, Recalibration & Kill-Switch Protocol

| Monitoring Dimension | Quantitative Metric & Cadence | Warning Threshold (Amber) | Critical / Kill-Switch Threshold (Red) | Mandatory Corrective Action |
| :--- | :--- | :---: | :---: | :--- |
| **Input & Climate Drift** | Population Stability Index ($\text{PSI}$) across 12 features (Monthly) | $0.10 \le \text{PSI} < 0.25$ | $\text{PSI} \ge 0.25$ on $\ge 3$ dynamic features (observed 2023$\to$2024: `soil_moist_mean` $0.498$, `vpd_72h` $0.377$, `days_since_rain` $0.294$) | Trigger pre-season recalibration on expanded multi-year (2015–2025) rolling window; warn dispatchers of ENSO regime shift. |
| **Prediction & Calibration Stability** | Output $\text{PSI}_{\hat{p}}$ & Rolling Brier Score (Monthly / Seasonal) | $\text{PSI}_{\hat{p}} \ge 0.10$ or Brier $> 0.08$ | $\text{PSI}_{\hat{p}} \ge 0.25$ or Brier $> 0.10$ | Re-fit Platt / isotonic calibration layer and re-validate $\tau^*, \tau_{\text{sens}}$ via spatial-block cross-validation. |
| **Subgroup Fairness Parity** | Valley EOD & $\Delta\text{FPR}$ across Clusters 0–3 (Quarterly) | $\text{EOD} > 0.35$ or $\Delta\text{FPR}_{\text{MLP}} > 0.15$ | $\text{EOD} > 0.45$ or C0/C2 Recall $< 0.65$ | Audit regime-specific thresholds and inspect foothill/valley feature drift with CONAFOR Forestry Engineers. |
| **Artifact & Runtime Integrity** | Startup SHA-256 Digest & XAI Additivity Error (Every Boot / Request) | Latency $> 100\text{ ms}$ or $\varepsilon_{\text{add}} > 10^{-10}$ | **Any SHA-256 mismatch** or container healthcheck failure | **Immediate Automated Kill-Switch:** Halt AI Stage 2 alerts, isolate compromised container, alert SecOps, and revert UI to **Deterministic Fallback Mode** (CONAFOR SPPIF + Tetens $VPD > 2.0\text{ kPa}$ & $\text{RH} < 20\%$ rule-based alerts). |

### Emergency Kill-Switch & Graceful Degradation Procedure
If the Kill-Switch is triggered (manually by the CONAFOR Shift Commander or automatically by SHA-256 mismatch / severe drift / service outage):
1. `backend:8000` sets `GOVERNANCE_MODE=SAFE_FALLBACK` and logs an immutable `KILL_SWITCH_ACTIVATED` event in PostgreSQL.
2. `frontend:8501` displays a clear banner: *"Modo Preventivo Determinístico Activo (Reglas NOM-015 / VPD Tetens + SPPIF CONAFOR)"*.
3. Predictive AI badges are suspended until the UTR–CONAFOR Governance Committee verifies artifact integrity, completes root-cause remediation, and signs a formal restoration ticket.
