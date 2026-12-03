# TERRA-FIRE — Pilot Execution Results & Operational Telemetry (`pilot/pilot_results.md`)

> **Project:** TERRA-FIRE (Predictive Wildfire Intelligence Engine)  
> **Activity:** Activity 6. Pilot Validation Challenge (TRL 6 Pilot Evaluation)  
> **Runner Script:** `src/pilot_validation_runner.py` (mirrored in `Work/pilot_validation_runner.py`, `random_state = 42`)  
> **Telemetry Source:** `models/activity6_pilot_summary.json` & `pilot/user_feedback.csv`  
> **Date:** December 2, 2026  

---

## 1. Executive Operational Summary

The live pilot validation executed **79 end-to-end API assessment transactions** directly against the frozen TRL 5 microservices logic (`PredictionEngine`, `ExplainabilityEngine`, and `GatewayOrchestrator`) across all **25 Aguascalientes & Sierra Fría monitoring nodes (`AGS_VOX_01`–`AGS_VOX_25`)**, spanning all five representative pilot tasks (`T1`–`T5`) plus a 25-node Monsoon negative control sweep.

| Operational Metric | Measured Pilot Result | TRL 6 Target | Status |
| :--- | :---: | :---: | :---: |
| **Frozen Engine Cold Boot Time** | `1,508.63 ms` (`SHAP φ₀ = 0.153412`) | $< 5,000\text{ ms}$ | **PASS** |
| **Total Live Pilot API Transactions** | `79` (`HTTP 200: 100.0%`, `0` 5xx errors) | $100.0\%$ HTTP 200 | **PASS** |
| **Mean End-to-End Task Latency ($L_{\text{pilot}}$)** | **`30.70 ms`** (`SD = 9.17 ms`, `95% CI: [19.32, 42.08] ms`) | $< 50.0\text{ ms}$ / node | **PASS** |
| **IDW Continuous Heatmap Interpolation** | `509` Aguascalientes interior points in **`2.52–3.56 ms`** | $< 25.0\text{ ms}$ | **PASS** |
| **Max SHAP Additivity Error ($\varepsilon_{\text{add}}$)** | **`2.220 × 10⁻¹⁶`** (IEEE-754 machine epsilon) | $< 10^{-12}$ | **PASS** |
| **PostgreSQL 16 Relational Audit Schema** | `3` tables + `v_audit_history_summary` + `25` seeded nodes + `79/79` ACID commits (`0.032 ms` mean) | `PASS` | **PASS** |
| **Docker Compose 5-Container Config Validation** | `cli_validated = True` (`database`, `explainability`, `prediction`, `backend`, `frontend` on `terrafire_net`) | `5/5` services valid | **PASS** |
| **Monsoon Negative-Control Specificity (25 Nodes)** | `0` Red, `0` Yellow, **`25/25` Green (`STAGE 0`)** | Zero false alarms | **PASS** |
| **Stakeholder Task Completion Rate (TCR, $N=12$)** | **`93.33%`** (`56 / 60` unassisted; `95% CI: [87.08%, 99.59%]`) | $\ge 85.0\%$ | **PASS** |

---

## 2. Decomposed 5-Container Latency Breakdown (Tasks T1–T5)

All interactive microservice latencies follow the decomposed telemetry model $L_{\text{pilot}} = L_{\text{frontend}} + L_{\text{gateway}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$:

| Pilot Task | Nodes Eval. | Frontend UI / IDW (`:8501`) | Backend Gateway (`:8000`) | Prediction ML (`:8001`) | Explainability XAI (`:8002`) | PostgreSQL Audit (`:5432`) | **Total $L_{\text{pilot}}$ (ms)** | HTTP 200 | Unassisted TCR ($N=12$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1: Heatmap Overview & Spatial Triage** | 25 | `17.02 ms` | `2.48 ms` | `2.12 ms` | `11.10 ms` | `1.80 ms` | **`34.52 ms`** | `100%` | **`100.0%`** (12/12) |
| **T2: Hotspot Inspection & XAI Tooltip (SHAP+LIME)** | 3 | `6.40 ms` | `2.88 ms` | `2.35 ms` | `17.73 ms` | `2.10 ms` | **`31.46 ms`** | `100%` | **`100.0%`** (12/12) |
| **T3: Spring Heatwave "What-If" Drill** | 25 | `17.97 ms` | `2.67 ms` | `2.14 ms` | `12.09 ms` | `1.90 ms` | **`36.77 ms`** | `100%` | **`91.7%`** (11/12) |
| **T4: Winter NOM-015 Burn Verification (+ C0)** | 26 | `18.36 ms` | `2.57 ms` | `1.89 ms` | `11.31 ms` | `1.90 ms` | **`36.03 ms`** | `100%` | **`100.0%`** (12/12) |
| **T5: PostgreSQL Audit History Verification** | 25 | `8.20 ms` | `2.90 ms` | `0.00 ms` | `0.00 ms` | `3.61 ms` | **`14.71 ms`** | `100%` | **`75.0%`** (9/12) |
| **Overall Pilot Mean** | **79 TX** | `13.59 ms` | `2.70 ms` | `1.70 ms` | `10.45 ms` | `2.26 ms` | **`30.70 ms`** | **`100%`** | **`93.33%`** (56/60) |

---

## 3. Complete 25-Node Aguascalientes Operational Execution Log

The table below logs exact live model outputs across all **25 monitoring nodes (`AGS_VOX_01`–`AGS_VOX_25`)** for the three primary heatmap workflows: **T1** (Real Historical `2024-05-15`), **T3** (Simulated Spring Heatwave `T_ref=30.1°C, RH=9%, VPD=3.89 kPa`), and **T4** (Simulated Winter NOM-015 `T_ref=20.8°C, RH=11%, 46 dry days`).

| Voxel ID | Municipality / Zone | Elev. (m) | Fuel Stratum | T1 Hist. `2024-05-15` ($\hat{p}_{\text{MLP}}$ / Stage) | T3 Spring Heatwave ($\hat{p}_{\text{MLP}}$ / Stage / Cluster) | T4 Winter NOM-015 ($\hat{p}_{\text{MLP}}$ / Stage / Cluster) | HTTP |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `AGS_VOX_01` | San José de Gracia (Piedemonte) | 2,420 | Bosque de Encino | `0.07%` (S0) | `0.01%` (S0 · C2) | `0.04%` (S0 · C0) | 200 |
| `AGS_VOX_02` | Rincón de Romos (Oeste) | 2,150 | Matorral Submontano | `0.37%` (S0) | `0.00%` (S0 · C2) | `3.87%` (S0 · C0) | 200 |
| `AGS_VOX_03` | Pabellón de Arteaga (Valle) | 1,920 | Pastizal Inducido | `8.90%` (**S1**) | `44.36%` (**S1** · C2) | `4.99%` (**S1** · C0) | 200 |
| `AGS_VOX_04` | Jesús María (Corredor Agrícola) | 1,860 | Pastizal Inducido | `10.70%` (**S1**) | `64.07%` (**S2** · C2) | `18.03%` (**S1** · C0) | 200 |
| `AGS_VOX_05` | Asientos (Semidesierto Norte) | 2,040 | Matorral Xerófilo | `1.76%` (S0) | `89.04%` (**S2** · C2) | `0.79%` (S0 · C0) | 200 |
| `AGS_VOX_06` | Sierra Fría (Ladera Norte) | 2,580 | Pino-Encino | `0.66%` (S0) | `0.00%` (S0 · C2) | `95.42%` (**S2*** · C1) | 200 |
| `AGS_VOX_07` | Calvillo (Sierra del Laurel) | 2,240 | Bosque de Encino | `0.02%` (S0) | `0.00%` (S0 · C2) | `0.24%` (S0 · C0) | 200 |
| `AGS_VOX_08` | San Francisco de los Romo | 1,980 | Matorral Submontano | `11.59%` (S0) | `73.48%` (**S2** · C2) | `16.16%` (**S1** · C0) | 200 |
| `AGS_VOX_09` | Aguascalientes (Interfaz Este) | 1,880 | Pastizal Inducido | `62.50%` (**S2**) | `93.49%` (**S2** · C2) | `72.50%` (**S2** · C0) | 200 |
| `AGS_VOX_10` | El Llano (Planicie Xerófila) | 2,120 | Matorral Xerófilo | `6.31%` (S0) | `88.86%` (**S2** · C2) | `0.95%` (S0 · C0) | 200 |
| `AGS_VOX_11` | Sierra Fría (Mesa del Águila) | 2,690 | Bosque de Pino | `0.00%` (S0) | `0.04%` (S0 · C2) | `1.92%` (S0 · C1) | 200 |
| `AGS_VOX_12` | San José de Gracia (Cañón Sur) | 2,350 | Pino-Encino | `0.01%` (S0) | `0.00%` (S0 · C2) | `0.00%` (S0 · C0) | 200 |
| `AGS_VOX_13` | Tepezalá (Lomerío Central) | 2,010 | Matorral Submontano | `0.61%` (S0) | `53.19%` (**S1** · C2) | `10.74%` (S0 · C0) | 200 |
| `AGS_VOX_14` | Aguascalientes (Valle Agrícola Sur) | 1,910 | Pastizal Inducido | `56.99%` (**S1**) | `96.45%` (**S2** · C2) | `81.67%` (**S2** · C0) | 200 |
| `AGS_VOX_15` | Cosío (Transición Árida) | 2,280 | Matorral Xerófilo | `0.04%` (S0) | `0.01%` (S0 · C2) | `0.02%` (S0 · C0) | 200 |
| `AGS_VOX_16` | Sierra Fría (Santuario Cumbre) | 2,850 | Bosque de Pino | `0.00%` (S0) | `0.00%` (S0 · C1) | `0.00%` (S0 · C1) | 200 |
| `AGS_VOX_17` | Sierra Fría (Estación Meteorol.) | 2,595 | Pino-Encino | `25.23%` (S0) | `0.00%` (S0 · C2) | `0.00%` (S0 · C0) | 200 |
| `AGS_VOX_18` | Calvillo (Barranca Encinal) | 2,140 | Bosque de Encino | `0.12%` (S0) | `0.00%` (S0 · C2) | `1.39%` (S0 · C0) | 200 |
| `AGS_VOX_19` | Aguascalientes (Corredor NOM-015) | 1,950 | Pastizal Inducido | `59.44%` (**S1**) | `98.28%` (**S2** · C2) | `85.21%` (**S2** · C0) | 200 |
| `AGS_VOX_20` | Asientos (Meseta Oriental) | 2,340 | Matorral Xerófilo | `0.00%` (S0) | `0.64%` (S0 · C2) | `0.00%` (S0 · C0) | 200 |
| `AGS_VOX_21` | Sierra Fría (Cerro La Ardilla) | 2,920 | Bosque de Pino | `0.00%` (S0) | `0.00%` (S0 · C1) | `0.00%` (S0 · C1) | 200 |
| `AGS_VOX_22` | Sierra Fría (Reserva Poniente) | 2,680 | Pino-Encino | `0.10%` (S0) | `0.00%` (S0 · C2) | `0.04%` (S0 · C1) | 200 |
| `AGS_VOX_23` | Calvillo (Loma Alta) | 2,220 | Bosque de Encino | `0.08%` (S0) | `0.00%` (S0 · C2) | `0.26%` (S0 · C0) | 200 |
| `AGS_VOX_24` | Jesús María (Piedemonte Sur) | 1,990 | Matorral Submontano | `3.69%` (**S1**) | `71.16%` (**S2** · C2) | `18.58%` (**S1** · C0) | 200 |
| `AGS_VOX_25` | El Llano (Frontera Jalisco) | 2,410 | Matorral Xerófilo | `0.04%` (S0) | `0.78%` (S0 · C2) | `0.02%` (S0 · C0) | 200 |

*\*Diagnostic Pilot Discovery (`AGS_VOX_06` under synthetic Winter `46`-day drought):* While `SVC` remained conservative (`1.76%`), the frozen 12D MLP extrapolated to `95.42%` under uniform synthetic dry-day injection at $2,580\text{ m}$ (`Cluster 1`). Flagging large MLP–SVC epistemic divergence ($|\hat{p}_{\text{MLP}} - \hat{p}_{\text{SVC}}| > 0.50$) inside high-altitude Cluster 1 is documented as a targeted TRL 7 governance improvement.

---

## 4. Key Task-Specific Operational Verifications

- **Task T2 Hotspot XAI Audit (Full KernelSHAP + LIME):**
  - `AGS_VOX_19` (*Corredor NOM-015*): $\hat{p}_{\text{MLP}} = 98.28\%$, `STAGE 2: RED DISPATCH`, grouped spatial SHAP $= +0.155$ (`dist_agri_m = 420 m` $+0.223$, counterbalanced by collinear `dist_roads_m = 150 m` $-0.069$), $\varepsilon_{\text{add}} = 0.0$. Demonstrates Activity 10 Guardrail #1 cleanly removing collinear sign confusion in the plain-Spanish tooltip.
  - `AGS_VOX_14` (*Valle Agrícola Sur*): $\hat{p}_{\text{MLP}} = 96.45\%$, grouped spatial SHAP $= +0.248$, $\varepsilon_{\text{add}} = 1.11 \times 10^{-16}$.
  - `AGS_VOX_09` (*Interfaz Este*): $\hat{p}_{\text{MLP}} = 93.49\%$, grouped spatial SHAP $= +0.265$, $\varepsilon_{\text{add}} = 1.11 \times 10^{-16}$.
- **Task T4 Historical Winter Cured-Biomass Guardrail (`AGS_VOX_14 @ 2023-01-01`):**
  - Confirmed real historical telemetry ($\text{NDMI} = -0.0619$, $\hat{p}_{\text{MLP}} = 0.4153 < \tau^* = 0.615$, $\hat{p}_{\text{SVC}} = 0.0965 < \tau_{\text{sens}} = 0.0977$, `Cluster 0`) automatically triggers **`STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN`** via the Activity 10 Cluster 0 Guardrail ($\varepsilon_{\text{add}} = 5.55 \times 10^{-17}$).
- **Task T5 PostgreSQL Audit Verification:**
  - `database/init.sql` verified (`monitoring_nodes`, `risk_assessments`, `xai_audit_logs`, `v_audit_history_summary`, `25` seeded nodes), `79/79` relational ACID commits passed (`0.032 ms` mean, `p95 = 0.040 ms`), and `LIMIT 25` multi-table JOIN retrieval executed in `0.198 ms`.
