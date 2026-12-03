---
title: "TERRA-FIRE: Regulatory & Normative Compliance Assessment"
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

# 📜 TERRA-FIRE: Compliance Assessment (`governance/compliance_assessment.md`)

> **Methodology:** Every compliance determination below maps verifiable **TERRA-FIRE** technical artifacts (codebase, Docker Compose configuration, PostgreSQL schema, frozen models, XAI telemetry, and TRL 6 pilot logs) against real, published international AI governance standards and Mexican statutory regulations—with zero fabricated certifications or unverified claims.

---

## 1. International AI Ethics & Risk Management Standards Mapping

| Framework / Standard | Core Requirements / Pillars | TERRA-FIRE Evidence & Implemented Controls | Compliance Status & Actionable Gap |
| :--- | :--- | :--- | :--- |
| **OECD AI Principles (2019 / Revised 2024)** | 1. Inclusive growth & sustainability<br>2. Human rights & fairness<br>3. Transparency & explainability<br>4. Robustness, security & safety<br>5. Accountability | • Protects forest ecosystems & rural livelihoods (`48–72h` prevention).<br>• Real-time KernelSHAP/LIME (`explainability_service.py`, $\rho=0.9091$) with plain-Spanish heatmap cards.<br>• PostgreSQL audit tables (`risk_assessments`, `xai_audit_logs`) & HITL dispatch authority.<br>• Ultra-lightweight CPU inference (`2,945` params / `147 KB`). | **Substantially Aligned (88%)** — Gap: Close the $20.62$-pt rural usability gap via *Modo Productor Rural* and enforce TLS 1.3 + JWT RBAC for Pillar 4 security. |
| **UNESCO Recommendation on the Ethics of AI (2021)** | Proportionality & do no harm; Safety & security; Fairness & non-discrimination; Sustainability; Privacy & data protection; Human oversight; Transparency & explainability; Awareness & literacy | • Non-Punitive Ejidal Data Charter prevents surveillance harm (`pilot/user_feedback.csv` P12).<br>• Ecological sustainability via zero-GPU low-energy inference.<br>• Bilingual Spanish/English narratives + *Promotores Digitales Forestales* literacy strategy. | **Substantially Aligned (87%)** — Gap: Add audio Spanish readouts and WhatsApp/SMS delivery for low-literacy / 3G rural communities (`P09`–`P11`). |
| **NIST AI Risk Management Framework (AI RMF 1.0, 2023)** | **GOVERN** (policies, roles)<br>**MAP** (context, limits)<br>**MEASURE** (fairness, XAI, drift)<br>**MANAGE** (mitigation, kill-switch) | • **Govern:** UTR–CONAFOR Governance Committee & HITL/HOTL role matrix.<br>• **Map:** 25-node Aguascalientes scope, 4 K-Means regimes, known VIIRS/cloud limits.<br>• **Measure:** Subgroup EOD/$\Delta\text{FPR}$, Brier, KernelSHAP/LIME, 2023–2024 PSI (`governance_audit_runner.py`).<br>• **Manage:** Two-tier gate ($\tau_{\text{sens}}, \tau^*$), C0 guardrail, SPPIF kill-switch. | **Aligned — Operationalizing Manage (87%)** — Gap: Automate the monthly PSI drift & Brier daemon in production CI/CD rather than manual periodic execution. |
| **ISO/IEC 23894:2023 (AI Risk Management)** | Integration of AI-specific risk identification, analysis ($L \times I$), evaluation, treatment, and continuous lifecycle review into organizational governance | • Quantitative 10-risk register (`governance/risk_register.md`, `R01`–`R10`) reducing mean composite severity from **$17.30 \to 3.40$ ($-80.3\%$)**.<br>• Explicit treatment of AI-specific risks: class imbalance, spatial sampling bias, regime disparity, automation bias, ENSO drift, and pickle deserialization. | **Aligned (86%)** — Gap: Formalize quarterly CONAFOR Incident Review Board sign-off charter before TRL 7 field launch. |
| **ISO/IEC 27001:2022 (Information Security Management)** | Annex A controls: Access Control (A.5.15/A.8.5), Cryptography (A.8.24), Secure Configuration (A.8.9), Logging & Monitoring (A.8.15), Supply-Chain Integrity | • **Implemented:** Isolated Docker bridge `terrafire_net`, read-only (`:ro`) model/data mounts, ACID PostgreSQL logging (`79/79`), SHA-256 cryptographic manifest (`models/activity5_governance_summary.json`).<br>• **Gaps Identified:** Unauthenticated FastAPI endpoints (`:8000`–`:8002`), plaintext HTTP on internal bridge, default dev password fallback in `docker-compose.yml`, pickle `.pkl` serialization. | **Partially Compliant — Conditional Gate (72%)** — Mandatory pre-deployment remediation required (TLS 1.3, OAuth2/JWT RBAC, secret vault, ONNX/safetensors). |

---

## 2. Mexican National Legal & Sector-Specific Regulatory Compliance

| Mexican Statute / Norm | Legal Mandate & Applicability to TERRA-FIRE | Current Alignment & Specific Compliance Safeguards | Status |
| :--- | :--- | :--- | :---: |
| **NOM-015-SEMARNAT/AGRICULTURA-2023** | Technical specifications for controlled and agricultural fire use in forestry and agricultural lands (*Aviso de Uso del Fuego*, safety schedules, meteorological cutoffs, municipal/CONAFOR coordination). | TERRA-FIRE directly encodes NOM-015 guidance in Stage 0/1/2 plain-Spanish advisories (`explainability_service.py`) and rescues cool-dry winter cured-grass scenarios via the Cluster 0 guardrail (`NDMI < 0`, $\hat{p} \ge 0.35$). Explicitly operates as **advisory support**—does not replace official municipal/CONAFOR burn permits. | **Compliant (Advisory Scope)** |
| **Ley General de Desarrollo Forestal Sustentable (LGDFS)** | Establishes federal/state/municipal competencies for forest conservation, Integrated Fire Management (*Manejo Integral del Fuego*), and community fire brigade coordination under CONAFOR. | Aligns with Articles governing preventive forest protection and local capacity building; ensures CONAFOR and State Civil Protection retain statutory command authority over all Stage 2 brigade dispatches. | **Compliant** |
| **LGPDPPSO (Public Sector Personal Data Protection Law)** | Governs personal data held by public agencies (*Sujetos Obligados* such as CONAFOR, Municipal Governments, and public universities like UTR), requiring ARCO rights, Privacy Notices (*Aviso de Privacidad*), proportionality, and security measures. | Core predictive data contains **0% PII**. For future CONAFOR dispatcher accounts and optional burn-advisory logs, TERRA-FIRE mandates: (1) formal *Aviso de Privacidad Integral y Simplificado*, (2) anonymous voxel-level queries for rural farmers, (3) role-segregated PostgreSQL audit logs with retention ceilings, and (4) encryption at rest/transit. | **Compliant for Core / Conditional for Auth Logs** |
| **LFPDPPP (Private Sector Personal Data Protection Law)** | Applies if any private cloud operator, telecom SMS/WhatsApp gateway, or private forestry cooperative processes user contact numbers for NOM-015 alert subscriptions. | Opt-in explicit consent required for voluntary WhatsApp/SMS rural alerts; strict prohibition on secondary commercial or punitive use; immediate opt-out (*Cancelación / Oposición*) workflow. | **Conditional (If SMS/WhatsApp Enabled)** |
| **LFDA & Open Data Licenses (Copernicus CC-BY-4.0 / Libre Uso MX)** | Copyright attribution for software, scientific models, and open satellite/government datasets. | Complete attribution maintained in `README.md`, `docs/`, and UI footer for ESA Copernicus (Sentinel-2, GLO-30), ECMWF ERA5-Land, NASA FIRMS, and CONAFOR IDEFOR; all Python/Docker packages verified under permissive open-source licenses. | **Compliant** |

---

## 3. Pre-Deployment Compliance Checklist (Mandatory Before Full State-Wide Rollout)

1. **[SECURITY-01 — ISO/IEC 27001 A.8.5 & A.8.24]:** Terminate external traffic behind a TLS 1.3 reverse proxy (Nginx/Traefik), enable mutual TLS or internal network encryption, and enforce OAuth2/JWT Role-Based Access Control across `backend:8000` (`Dispatcher`, `Brigade_Leader`, `Governance_Auditor`, and `Anonymous_Rural_ReadOnly`).
2. **[SECURITY-02 — Supply-Chain Integrity]:** Remove fallback dev passwords from `containers/docker-compose.yml` (use Docker Secrets / Vault), verify SHA-256 hashes of all artifacts on container boot against the manifest in `models/activity5_governance_summary.json`, and convert scikit-learn `.pkl` artifacts to ONNX / `skops` format to eliminate pickle deserialization risk.
3. **[PRIVACY-01 — LGPDPPSO / Non-Punitive Charter]:** Publish the Spanish *Aviso de Privacidad Simplificado* in the UI footer and enforce zero personal-identifier logging on the rural *Modo Productor Rural* endpoint.
4. **[GOVERNANCE-01 — NIST AI RMF Manage]:** Deploy automated monthly PSI drift checks and quarterly subgroup fairness reports (`src/governance_audit_runner.py`) with documented CONAFOR sign-off prior to each dry season (February–June).
