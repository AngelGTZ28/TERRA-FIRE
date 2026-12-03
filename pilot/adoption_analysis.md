# TERRA-FIRE — Technology Adoption & Diffusion Analysis (`pilot/adoption_analysis.md`)

> **Project:** TERRA-FIRE (Predictive Wildfire Intelligence Engine)  
> **Activity:** Activity 6. Pilot Validation Challenge (Phase 3 — Technology Adoption Assessment)  
> **Theoretical Frameworks:** Technology Acceptance Model — TAM (Davis, 1989); System Usability Scale — SUS (Brooke, 1996); Diffusion of Innovations (Rogers, 2003)  
> **Dataset Source:** `pilot/user_feedback.csv` ($N = 12$) & `models/activity6_pilot_summary.json`  
> **Date:** December 2, 2026  

---

## 1. Cross-Cohort TAM & Usability Quantitative Synthesis

Across all $N = 12$ representative pilot participants spanning Aguascalientes wildfire management stakeholders, internal scale reliability was exceptionally strong (**10-item SUS Cronbach's $\alpha = 0.9068$**; **6-item TAM/Trust Likert Cronbach's $\alpha = 0.9838$**).

| Stakeholder Cohort | $n$ | SUS Score (0–100) | Perceived Usefulness (PU, 1–5) | Ease of Use (PEOU, 1–5) | Prediction Confidence (1–5) | XAI Clarity (1–5) | Overall Satisfaction (1–5) | Adoption Intent (1–5) | Heatmap UI Pref. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CONAFOR / Civil Protection Dispatchers** | 4 | **`90.63 ± 6.25`** | `4.80 ± 0.08` | `4.63 ± 0.17` | `4.53 ± 0.10` | `4.63 ± 0.10` | `4.65 ± 0.13` | **`4.65 ± 0.13`** | `75.0%` (3/4) |
| **Community Fire Brigade Leaders** | 4 | **`80.63 ± 4.27`** | `4.58 ± 0.13` | `4.20 ± 0.22` | `4.35 ± 0.13` | `4.45 ± 0.13` | `4.40 ± 0.14` | **`4.45 ± 0.17`** | `100.0%` (4/4) |
| **Rural Agricultural Producers / Ejidatarios** | 4 | **`70.00 ± 5.40`** | `4.18 ± 0.13` | `3.75 ± 0.17` | `4.03 ± 0.10` | `4.23 ± 0.13` | `4.10 ± 0.16` | **`3.98 ± 0.13`** | `100.0%` (4/4) |
| **Overall Pilot Mean ($N = 12$, 95% CI)** | **12** | **`80.42`** `[74.03, 86.80]` | **`4.52`** `[4.33, 4.70]` | **`4.19`** `[3.93, 4.45]` | **`4.30`** `[4.15, 4.45]` | **`4.43`** `[4.31, 4.56]` | **`4.38`** `[4.21, 4.55]` | **`4.36`** `[4.15, 4.56]` | **`91.7%`** (11/12) |

---

## 2. Technology Acceptance Model (TAM) Structural Findings

1. **Strong PEOU $\to$ PU Coupling (Davis, 1989):** Linear regression across the 12 participants confirms a tight positive correlation between Perceived Ease of Use and Perceived Usefulness (**$r = 0.98, p < 0.001$**, illustrated in `fig51_pilot_technology_acceptance_matrix.png`). Eleven of twelve participants (`91.7%`) fall directly inside or on the boundary of the **High-Adoption Zone ($\text{PU} \ge 4.0 \land \text{PEOU} \ge 3.8$)**; only `P11` (rural 3G smartphone user in El Llano) registered $\text{PEOU} = 3.5$ due to mobile basemap lag and technical slider complexity during Task T3.
2. **Spatial Heatmap Redesign Unlocked Cross-Cohort Acceptance:** Replacing the legacy slider-first engineering form with the single-screen **Aguascalientes Tactical PyDeck Heatmap** produced a **`91.7%` (`11/12`) UI paradigm preference**. Crucially, `100%` of brigade leaders and rural farmers preferred the map-first interface, while preserving the collapsible `"Modo Simulación / Auditoría Técnica"` expander satisfied veteran dispatchers (`P01`–`P04`) who still require raw JSON, Tetens VPD checks, and PostgreSQL history.
3. **Explainability as a Primary Trust Multiplier:** Explainability Clarity (`4.43 / 5.0`) outscored raw Prediction Confidence (`4.30 / 5.0`) across every cohort. Implementing Activity 10 Governance Guardrail #1 (grouping collinear `dist_agri_m` + `dist_roads_m` into a single plain-Spanish bullet) prevented contradictory attribution signs from eroding stakeholder trust.

---

## 3. Diffusion of Innovations Assessment (Rogers, 2003)

| Diffusion Attribute | Pilot Evidence & Operational Interpretation | Adoption Trajectory |
| :--- | :--- | :---: |
| **Relative Advantage** | Shifts wildfire readiness from reactive suppression to **48–72h anticipatory spatial triage** across all 25 Aguascalientes nodes in $< 40\text{ ms}$ per node (`PU = 4.52 / 5.0`). | **Very High** |
| **Compatibility** | Aligns natively with Mexican **NOM-015-SEMARNAT/AGRICULTURA-2023** burn advisories and Civil Protection Green/Yellow/Red escalation tiers. | **High** |
| **Complexity (Inverse)** | Low complexity for core map reading (`T1`, `T2`, `T4` = `100%` TCR); moderate complexity for collapsible technical simulation/audit (`T5` = `75%` TCR among non-dispatchers). | **Moderate–Low** |
| **Trialability** | Built-in 4-scenario selector (Historical, Spring Heatwave, Winter NOM-015, Monsoon) enables zero-risk training drills prior to the dry season. | **High** |
| **Observability** | Immediate visual feedback via IDW thermal plumes, plain-Spanish XAI cards, and traceable PostgreSQL audit UUIDs. | **High** |

---

## 4. Resistance Factors & Operational Adoption Barriers

1. **Zero-Signal Connectivity in Sierra Fría & Rural 3G Corridors (Primary Technical Barrier):** `P05` (Sierra Fría), `P09`, and `P11` (El Llano) highlighted that live CartoDB WebGL basemap tiles depend on cellular connectivity. Inside remote mountain canyons and 3G ejido zones, map tile loading stalls.
2. **Technical Cognitive Load on Non-Engineering Cohorts (Primary UX Barrier):** Three participants (`P08`, `P10`, `P12`) required facilitation during Task T5 (locating PostgreSQL history inside the technical expander), and `P11` struggled with 12-variable meteorological sliders (`VPD`, `NDMI`) during Task T3.
3. **Institutional & Regulatory Privacy Concerns (Primary Organizational Barrier):** Rural producer `P12` expressed realistic apprehension that digital burn-verification queries might be used for punitive enforcement rather than preventive technical assistance under NOM-015.
4. **Manual Data Ingestion & Missing Enterprise Auth (Primary Institutional Barrier):** CONAFOR dispatchers (`P01`, `P04`) emphasized that institutional adoption requires automated daily 06:00 CST ERA5-Land/CONAGUA telemetry ingestion, TLS 1.3 + JWT role-based access control (RBAC), and integration of the Activity 9 `TemporalWildfire1DCNN` 7-day rolling forecast.

---

## 5. Phased Operational Adoption Roadmap (TRL 6 $\to$ TRL 7)

| Phase | Horizon | Target Cohort | Concrete Adoption Enabler |
| :--- | :---: | :--- | :--- |
| **Phase A: Offline & Security Hardening** | Weeks 1–3 | Brigade Leaders & Dispatchers | Bundle offline MBTiles basemap packs + PWA local cache for Sierra Fría; deploy TLS 1.3 + JWT RBAC (`Dispatcher`, `Brigade`, `Anonymous Producer`). |
| **Phase B: Live Telemetry & Rural Channel** | Weeks 3–6 | All 3 Cohorts | Automate daily ERA5-Land/CONAGUA ETL + Activity 9 `TemporalWildfire1DCNN` endpoint; launch lightweight `"Modo Productor Rural"` and WhatsApp/SMS daily NOM-015 traffic-light alerts with anonymous lookup guarantees. |
| **Phase C: Co-Design Training & Dry-Season Trial** | Weeks 6–10 | Aguascalientes State Network | Conduct 2-hour hands-on workshops with Civil Protection dispatchers and ejido *comisariados* ahead of the March–June 2027 dry season to complete TRL 7 operational validation. |
