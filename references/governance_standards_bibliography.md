---
title: "TERRA-FIRE: Annotated Governance, Ethics, Security & Regulatory Bibliography (APA 7th)"
project: "TERRA-FIRE"
activity: "Activity 5. Responsible AI Governance Challenge"
course: "Disruptive Technologies (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
date: "2026-12-02"
---

# 📚 Annotated Responsible AI Governance Standards & Regulatory Bibliography (APA 7th Edition)

> **Purpose:** Consolidated APA 7th Edition reference library supporting `governance/ethics_assessment.md`, `governance/compliance_assessment.md`, `governance/risk_register.md`, `governance/governance_framework.md`, and `Work/Activity 5. Responsible AI Governance Challenge.md`.

---

## 1. AI Ethics & Responsible AI Principles

- **Floridi, L., Cowls, J., Beltrametti, M., Chatila, R., Chazerand, P., Dignum, V., Luetge, C., Madelin, R., Pagallo, U., Rossi, F., Schafer, B., Valcke, P., & Vayena, E. (2018).** AI4People—An ethical framework for a good AI society: Opportunities, risks, principles, and recommendations. *Minds and Machines*, 28(4), 689–707. https://doi.org/10.1007/s11023-018-9482-5
  - *Annotation:* Establishes the five core AI ethics pillars (beneficence, non-maleficence, autonomy, justice, and explicability) operationalized in TERRA-FIRE's Non-Punitive Ejidal Data Charter and SHAP/LIME transparency architecture.
- **Jobin, A., Ienca, M., & Vayena, E. (2019).** The global landscape of AI ethics guidelines. *Nature Machine Intelligence*, 1(9), 389–399. https://doi.org/10.1038/s42256-019-0088-2
  - *Annotation:* Synthesizes global convergence across 84 AI ethics guidelines on transparency, justice/fairness, non-maleficence, responsibility, and privacy, grounding TERRA-FIRE's Phase 1 ethical matrix.
- **Organisation for Economic Co-operation and Development [OECD]. (2024).** *Recommendation of the Council on Artificial Intelligence* (OECD/LEGAL/0449, revised May 2024; original adopted 2019). OECD Legal Instruments. https://legalinstruments.oecd.org/en/instruments/oecd-legal-0449
  - *Annotation:* International intergovernmental benchmark establishing five value-based principles for trustworthy AI mapped in `governance/compliance_assessment.md`.
- **United Nations Educational, Scientific and Cultural Organization [UNESCO]. (2021).** *Recommendation on the Ethics of Artificial Intelligence* (SHS/BIO/PI/2021/1). UNESCO. https://unesdoc.unesco.org/ark:/48223/pf0000381137
  - *Annotation:* First global standard-setting instrument on AI ethics emphasizing environmental sustainability, proportionality, human oversight, rural inclusion, and digital literacy.
- **Microsoft. (2022).** *Microsoft Responsible AI Standard, v2: General requirements*. Microsoft Corporation. https://www.microsoft.com/en-us/ai/responsible-ai
  - *Annotation:* Operational engineering standard detailing Impact Assessments, Accountability, Transparency, Fairness, Reliability & Safety, Privacy & Security, and Inclusiveness gates.

---

## 2. AI Governance & Risk Management Technical Standards

- **International Organization for Standardization & International Electrotechnical Commission [ISO/IEC]. (2023).** *Information technology — Artificial intelligence — Guidance on risk management* (ISO/IEC Standard No. 23894:2023). ISO. https://www.iso.org/standard/77304.html
  - *Annotation:* Defines structured AI risk identification, severity scoring ($R = L \times I$), risk treatment, and continuous lifecycle review implemented in `governance/risk_register.md`.
- **National Institute of Standards and Technology [NIST]. (2023).** *Artificial Intelligence Risk Management Framework (AI RMF 1.0)* (NIST AI 100-1). U.S. Department of Commerce. https://doi.org/10.6028/NIST.AI.100-1
  - *Annotation:* Core four-function governance architecture (**Govern, Map, Measure, Manage**) anchoring `governance/governance_framework.md` and `fig53_governance_framework_architecture.png`.

---

## 3. Algorithmic Fairness, Explainability & Distribution Drift

- **Barocas, S., Hardt, M., & Narayanan, A. (2023).** *Fairness and machine learning: Limitations and opportunities*. MIT Press. https://fairmlbook.org/
  - *Annotation:* Foundational mathematical formulation of Equal Opportunity Difference ($\text{EOD}$) and False Positive Rate Disparity ($\Delta\text{FPR}$) adapted to TERRA-FIRE's ecological regime audit.
- **Hardt, M., Price, E., & Srebro, N. (2016).** Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)*, 29, 3315–3323.
  - *Annotation:* Formalizes Equal Opportunity (TPR parity across subgroups) evaluated across K-Means Clusters 0–3 and elevation strata in `src/governance_audit_runner.py`.
- **Lundberg, S. M., & Lee, S. I. (2017).** A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 4765–4774.
  - *Annotation:* Theoretical basis for TERRA-FIRE's real-time KernelSHAP microservice (`terrafire_explainability:8002`, verified additivity error $\le 2.22 \times 10^{-16}$).
- **Ribeiro, M. T., Singh, S., & Guestrin, C. (2016).** "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778
  - *Annotation:* Local interpretable surrogate methodology corroborating SHAP rankings in Activity 10 (Spearman $\rho = 0.9091$) and live heatmap tooltips.
- **Yurdakul, B., & Naranjo, J. (2020).** Statistical properties of the Population Stability Index. *Journal of Risk Model Validation*, 14(4), 89–100. https://doi.org/10.21314/JRMV.2020.227
  - *Annotation:* Statistical foundation for TERRA-FIRE's monthly PSI data drift monitoring thresholds ($0.10$ moderate shift, $0.25$ significant drift / recalibration trigger).

---

## 4. Cybersecurity & Information Security Standards

- **International Organization for Standardization & International Electrotechnical Commission [ISO/IEC]. (2022).** *Information security, cybersecurity and privacy protection — Information security management systems — Requirements* (ISO/IEC Standard No. 27001:2022). ISO. https://www.iso.org/standard/27001
  - *Annotation:* Defines access control (RBAC), cryptographic transport/storage (TLS 1.3), secure container configuration, and immutable audit logging controls used to evaluate TERRA-FIRE's `Security Readiness = 72.0%`.
- **Open Worldwide Application Security Project [OWASP]. (2023).** *OWASP API Security Top 10 (2023)* & *OWASP Machine Learning Security Top 10*. OWASP Foundation. https://owasp.org/API-Security/
  - *Annotation:* Grounds TERRA-FIRE's identification of Risk `R06` (Broken Authentication on FastAPI endpoints) and Risk `R07` (Model Supply-Chain & Pickle Deserialization integrity).

---

## 5. Mexican Legal, Data Protection & Forestry Regulations

- **Congreso de la Unión [México]. (2010).** *Ley Federal de Protección de Datos Personales en Posesión de los Particulares (LFPDPPP)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LFPDPPP.pdf
  - *Annotation:* Governs private-sector handling of personal data, applicable if private telecom/SMS gateways deliver voluntary NOM-015 alerts to rural producers.
- **Congreso de la Unión [México]. (2017).** *Ley General de Protección de Datos Personales en Posesión de Sujetos Obligados (LGPDPPSO)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LGPDPPSO.pdf
  - *Annotation:* Establishes public-sector privacy obligations, ARCO rights, and proportionality requirements for CONAFOR, Municipal Civil Protection, and UTR.
- **Congreso de la Unión [México]. (2018, última reforma 2024).** *Ley General de Desarrollo Forestal Sustentable (LGDFS)*. Diario Oficial de la Federación (DOF). https://www.diputados.gob.mx/LeyesBiblio/pdf/LGDFS.pdf
  - *Annotation:* Statutory foundation for Integrated Fire Management (*Manejo Integral del Fuego*), CONAFOR authority, and community fire brigade support.
- **Secretaría de Medio Ambiente y Recursos Naturales [SEMARNAT] & Secretaría de Agricultura y Desarrollo Rural [AGRICULTURA]. (2023).** *Norma Oficial Mexicana NOM-015-SEMARNAT/AGRICULTURA-2023, Que establece las especificaciones técnicas de los métodos de uso del fuego en los terrenos forestales y en los terrenos de uso agropecuario*. Diario Oficial de la Federación (DOF), México.
  - *Annotation:* Binding national technical norm governing agricultural burn schedules, firebreaks, and meteorological safety windows operationalized in TERRA-FIRE's bilingual XAI advisories.

---

## 6. Sustainable AI, Digital Inclusion & Pilot Evidence References

- **Brooke, J. (1996).** SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, I. L. McClelland, & B. Weerdmeester (Eds.), *Usability evaluation in industry* (pp. 189–194). Taylor & Francis.
  - *Annotation:* Psychometric scale documenting the $20.62$-point usability equity gap between CONAFOR dispatchers ($90.62$) and rural *ejidatarios* ($70.00$) in `pilot/user_feedback.csv`.
- **Davis, F. D. (1989).** Perceived usefulness, perceived ease of use, and user acceptance of information technology. *MIS Quarterly*, 13(3), 319–340. https://doi.org/10.2307/249008
  - *Annotation:* Technology Acceptance Model grounding TERRA-FIRE's TRL 6 pilot adoption analysis (`PU = 4.52`, `PEOU = 4.19`, `Adoption Intent = 4.36`).
- **Schwartz, R., Dodge, J., Smith, N. A., & Etzioni, O. (2020).** Green AI. *Communications of the ACM*, 63(12), 54–63. https://doi.org/10.1145/3381831
  - *Annotation:* Justifies TERRA-FIRE's Green AI design choice—compact CPU inference (`MLP 2,945 params / 147 KB`, `1D-CNN 97 KB`, `<37 ms` latency, zero GPUs) over carbon-intensive foundation models.
- **European Union [Copernicus]. (2024).** *Copernicus Sentinel Data Terms and Conditions & ECMWF ERA5-Land Open Data License (CC-BY-4.0)*. European Commission / ESA / ECMWF. https://dataspace.copernicus.eu/
  - *Annotation:* Confirms open, royalty-free satellite and climate data reuse rights with attribution for TERRA-FIRE's Zero-CapEx public-interest mission.
