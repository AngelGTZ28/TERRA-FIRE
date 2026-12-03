---
title: "TERRA-FIRE: Responsible AI Executive Governance Report"
project: "TERRA-FIRE"
activity: "Activity 5. Responsible AI Governance Challenge"
course: "Disruptive Technologies (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
authors:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
advisor: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
readiness_classification: "CONDITIONALLY READY"
weighted_governance_score: "85.10%"
---

# 📋 TERRA-FIRE: Responsible AI Governance Executive Report (`governance/responsible_ai_report.md`)

> **Official Classification:** **`CONDITIONALLY READY`** (Weighted Governance Readiness Score $G_{\text{score}} = 85.10\%$; Projected Post-Condition Readiness $= 94.30\%$). Synchronized with the full academic report in `Work/Activity 5. Responsible AI Governance Challenge.md` and `Work/Activity 5. Responsible AI Governance Challenge.docx`.

---

## 1. Executive Summary of Governance Audit

Transitioning **TERRA-FIRE** from a validated **TRL 6 Functional Intelligent Prototype** (`SUS = 80.42`, `TCR = 93.33%`, `79/79` HTTP 200 API transactions, `30.70 ms` mean latency, Weighted TRL 6 Readiness `89.33%`) to a **Responsible Deployment Assessment**, this governance audit rigorously evaluated ethical, regulatory, algorithmic fairness, cybersecurity, sustainability, and rural inclusion implications without retraining any models or redesigning the validated 5-container microservices stack.

1. **Ethical Findings:** TERRA-FIRE embodies strong human-centric AI ethics by converting reactive wildfire suppression into 48–72h pre-ignition community protection using **zero-PII environmental telemetry**. Explainable AI is operationalized in real time (KernelSHAP $\varepsilon_{\text{add}} \le 2.22 \times 10^{-16}$, SHAP–LIME $\rho = 0.9091$, stakeholder XAI clarity $4.43/5.0$). Primary ethical risks—higher valley alert pressure on rural *ejidatarios* and fear of punitive surveillance (`pilot/user_feedback.csv`, `P12`)—are structurally addressed through the **Non-Punitive Ejidal Data Charter** and strict **Human-in-the-Loop (HITL)** dispatch authority.
2. **Compliance Findings:** The platform aligns substantially with **OECD AI Principles (2019/2024)**, **UNESCO AI Ethics (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **NOM-015-SEMARNAT/AGRICULTURA-2023**, **LGDFS**, **LFPDPPP/LGPDPPSO**, and permissive open-source / Copernicus CC-BY-4.0 / NASA open data licensing. However, **ISO/IEC 27001:2022** operational security controls (TLS 1.3, OAuth2/JWT RBAC, secret management, and non-pickle model serialization) remain an explicit pre-deployment gap (`Security Readiness = 72.0% < 80.0%`).
3. **Governance Findings:** A complete 4-pillar NIST AI RMF architecture (`governance/governance_framework.md`, `fig53`) establishes unambiguous HITL/HOTL accountability (CONAFOR Dispatchers, Community Brigade Leaders, Municipal Authorities, and Rural Producers), immutable PostgreSQL 16 forensic logging (`risk_assessments` + `xai_audit_logs`), grouped spatial SHAP communication guardrails, Cluster 1 epistemic divergence flags, automated monthly PSI drift monitoring, and an emergency Kill-Switch reverting safely to CONAFOR SPPIF + Tetens VPD rules.
4. **Major Risks Identified (`governance/risk_register.md`):**
   - **Cybersecurity (`R06`, Score $25/25$):** Unauthenticated FastAPI endpoints, plaintext HTTP bridge, and default dev password fallback in Compose.
   - **Class Imbalance & VIIRS Masking (`R01`, $20/25$):** $4.79\%$ ignition prevalence and cloud/canopy masking in Sierra Fría.
   - **Automation Bias (`R04`, $20/25$):** Potential dispatcher over-reliance on red probability alerts without physical/PTZ verification.
   - **Rural Digital Divide (`R09`, $20/25$):** $20.62$-point SUS gap between CONAFOR dispatchers ($90.62$) and rural *ejidatarios* ($70.00$), plus CartoDB basemap drop in zero-signal Sierra Fría canyons (`P05`).
   - **Spatial Sampling, Regime Disparity & Climate Drift (`R02, R03, R08`, $16/25$):** 25 discrete nodes ($224.6\text{ km}^2$/node, Spatial Gini $0.701$, top-3 nodes = $58.45\%$ of fires), Two-Tier Valley EOD $31.33\text{ pp}$ / $\Delta\text{FPR} = 33.86\text{ pp}$, and 2023$\to$2024 ENSO drift (`soil_moist_mean` PSI $= 0.498$, `vpd_72h_max_kpa` PSI $= 0.377$, `days_since_rain` PSI $= 0.294$).
5. **Mitigation Strategies:** Implementing the 10-control mitigation plan cuts aggregate mean risk severity by **$80.3\%$** ($17.30 \to 3.40$, all residual scores $\le 6/25$; `fig55`). Ultra-lightweight CPU inference (`MLP 147 KB`, `1D-CNN 97 KB`, `<37 ms` E2E, zero GPUs) guarantees long-term financial and environmental sustainability (`<$15 USD/month`).
6. **Responsible Deployment Recommendation:** **TERRA-FIRE is formally classified as `CONDITIONALLY READY`** ($G_{\text{score}} = 85.10\%$, `fig56`). Controlled institutional pilot operation may proceed immediately inside CONAFOR's internal network, while full state-wide public deployment across Aguascalientes is authorized **strictly upon completing 4 bounded pre-deployment conditions**:
   - **Condition C1 (Cybersecurity & RBAC):** Deploy TLS 1.3 reverse proxy, OAuth2/JWT RBAC (`Dispatcher`, `Brigade`, `Auditor`, `Anonymous_Rural`), and secret-vault credential injection.
   - **Condition C2 (Model Supply-Chain Integrity):** Enforce automated SHA-256 startup verification against the manifest in `models/activity5_governance_summary.json` and migrate `.pkl` artifacts to ONNX/`skops`.
   - **Condition C3 (Automated Lifecycle Drift & Kill-Switch):** Activate the monthly PSI/Brier drift monitoring daemon, multi-year (2015–2025) pre-season recalibration schedule, and verified `SAFE_FALLBACK` kill-switch.
   - **Condition C4 (Rural Inclusion & Zero-Signal Continuity):** Bundle offline MBTiles/PWA basemaps for Sierra Fría brigades and launch the zero-PII *Modo Productor Rural* + WhatsApp/SMS NOM-015 traffic-light alerts.

---

## 2. Synchronized Responsible AI Readiness Scorecard

| Criterion | Weight ($w_k$) | Current Readiness ($S_k$) | Gate Target | Projected Post-Condition | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ethics Readiness** | 20% | **88.0%** | 80.0% | 94.0% | PASS |
| **Governance Readiness** | 25% | **87.5%** | 80.0% | 95.0% | PASS |
| **Compliance Readiness** | 20% | **86.0%** | 80.0% | 94.0% | PASS |
| **Security Readiness** | 20% | **72.0%** | 80.0% | 93.0% | **CONDITIONAL (GATE)** |
| **Transparency Readiness** | 15% | **93.5%** | 80.0% | 96.0% | STRONG PASS |
| **Weighted Total ($G_{\text{score}}$)** | **100%** | **85.10%** | **80.0%** | **94.30%** | **`CONDITIONALLY READY`** |
