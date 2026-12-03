---
title: "Activity 5 - Explicación Técnica de Código, Gobernanza de IA Responsable, Bóveda Obsidian y Generador OMML"
project: "TERRA-FIRE"
subject: "Disruptive Technologies (LITD9A)"
term: "Sep–Dec 2026"
institution: "Universidad Tecnológica El Retoño"
students:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
readiness_classification: "CONDITIONALLY READY (G_score = 85.10%)"
---

# 📘 Manual Técnico en Español: Código, Gobernanza de IA Responsable, Sincronización Obsidian y Generador OMML — Actividad 5

> **Propósito de este manual:** Documentar con claridad técnica cómo opera el motor de auditoría cuantitativa de gobernanza `src/governance_audit_runner.py` (sincronizado en `Work/governance_audit_runner.py`), la arquitectura de los directorios oficiales `governance/` y `references/`, la sincronización completa de la bóveda de conocimiento en Obsidian (`TerraFire_vault/`), las fórmulas matemáticas de equidad algorítmica y deriva climática, y el generador nativo de Microsoft Word con ecuaciones OMML (`src/build_activity5_governance_docx.py`).

---

## 1. Regla de Continuidad: Auditoría en Solo Lectura (Cero Reentrenamiento)

En cumplimiento estricto del mandato de la **Actividad 5 (Desafío de Gobernanza de IA Responsable: Prototipo Funcional Inteligente $\to$ Evaluación de Despliegue Responsable)**, **no se reentrenó ningún modelo de ML/DL, no se rediseñó la arquitectura de 5 contenedores Docker, no se reconstruyeron los flujos SHAP/LIME y no se volvieron a ejecutar las encuestas piloto**. Toda la evaluación opera estrictamente en modo solo lectura sobre los artefactos validados de las Actividades 3–10 y los pilotos TRL 5–6:

- `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` ($18,275 \times 22$, `0%` nulos).
- `models/mlp_ann_model.pkl` ($\text{ROC-AUC} = 0.9049, \tau^* = 0.615$), `models/svm_rbf_model.pkl` ($\text{Brier} = 0.0415, \tau_{\text{sens}} = 0.0977$) y `models/kmeans_segmentation_model.pkl` ($K^* = 4$ en PCA 3D).
- Resúmenes congelados `activity7_metrics_summary.json`, `activity8_segmentation_summary.json`, `activity10_xai_summary.json`, `activity5_prototype_demo_results.json`, `activity6_pilot_summary.json` y `pilot/user_feedback.csv` ($N = 12$).

---

## 2. Arquitectura del Script de Auditoría (`src/governance_audit_runner.py`)

El script determinístico (`RANDOM_STATE = 42`, replicado en `Work/governance_audit_runner.py`) ejecuta seis módulos analíticos reproducibles y exporta `models/activity5_governance_summary.json` (y su espejo en `Work/`) junto con 4 figuras de **300 DPI** (`fig53`–`fig56`):

### 2.1 Auditoría de Equidad y Disparidad por Régimen Ecológico y Altitud
Reconstruye exactamente la partición holdout estratificada 80/20 de la Actividad 7 ($N_{\text{test}} = 3,655$, $175$ igniciones) y verifica bit a bit que $\text{ROC-AUC}_{\text{MLP}} = 0.9049$ y $\text{ROC-AUC}_{\text{SVC}} = 0.8432$. Posteriormente evalúa cada subgrupo $g \in \{C_0, C_1, C_2, C_3\}$ y tres bandas altitudinales (`<2,000 m`, `2,000–2,400 m`, `>=2,400 m`) mediante:

1. **Diferencia de Igualdad de Oportunidad (EOD):**
   $$\text{EOD} = \max_{a, b \in \mathcal{G}} \left| \text{TPR}_a - \text{TPR}_b \right|$$
   En los regímenes de valle agrícola (C0, C2, C3), la arquitectura de dos niveles (incluyendo los **13 rescates de la Salvaguarda Invernal del Clúster 0**) reduce la EOD de `36.10 pp` (MLP solo) a **`31.33 pp`**, elevando el Recall de C2 a **`83.33%`** y el de C0 a **`80.30%`**.
2. **Disparidad en Tasa de Falsos Positivos ($\Delta\text{FPR}$):**
   $$\Delta\text{FPR} = \max_{a, b \in \mathcal{G}} \left| \text{FPR}_a - \text{FPR}_b \right|$$
   Alcanza `10.26 pp` en MLP Etapa 2 y **`33.86 pp`** en el sistema de dos niveles (`34.81%` en C2 vs. `0.95%` en C1 Sierra Fría). Este resultado prueba cuantitativamente que las alertas amarillas (`STAGE 1`) deben mantenerse como avisos preventivos no punitivos y escaneos PTZ.

### 2.2 Auditoría de Muestreo Espacial (25 Nodos) y Deriva Climática (PSI)
- **Concentración Espacial (`Spatial Gini = 0.7005`):** Los 25 nodos cubren `5,616 km²` (`224.6 km²/nodo`). Solo 3 nodos agrícolas de valle (`AGS_V19`, `AGS_V09`, `AGS_V14`) concentran el **`58.45%`** de los `876` incendios, mientras `5/25` nodos serranos tienen `0` incendios históricos.
- **Índice de Estabilidad Poblacional (PSI 2023 $\to$ 2024):**
  $$\text{PSI} = \sum_{i=1}^{B} (P_i - Q_i) \ln\left(\frac{P_i}{Q_i}\right)$$
  Calculado sobre 10 deciles entre 2023 ($n=9,125$) y 2024 ($n=9,150$), detecta deriva significativa ($\text{PSI} \ge 0.25$) en **`soil_moist_mean` (`0.4983`)**, **`vpd_72h_max_kpa` (`0.3768`)** y **`days_since_rain` (`0.2935`)**, más cambio moderado en `rh_2m_min_pct` (`0.1012`). Aunque la probabilidad de salida del MLP sigue estable ($\text{PSI} = 0.0252$), esta evidencia justifica un demonio mensual de monitoreo PSI y el protocolo de **Kill-Switch**.

### 2.3 Manifiesto Criptográfico SHA-256, Registro de Riesgos y Scorecard
- **Integridad de Artefactos (`sha256_file`):** Genera los digests criptográficos SHA-256 de los 6 modelos serializados (`.pkl` y `.pt`) y del Feature Store `.parquet`, detectando además la advertencia de versión de `pickle`/`scikit-learn` (`1.8.0` vs. `1.9.1`), lo que fundamenta el riesgo `R07` y la migración a **ONNX / `skops`**.
- **Severidad de Riesgos ISO/IEC 23894 ($R = L \times I$):** Evalúa 10 riesgos (`R01`–`R10`) antes y después de mitigaciones, reduciendo el riesgo medio de **`17.30` $\to$ `3.40` (`-80.3%`)**.
- **Puntaje Ponderado de Madurez de IA Responsable ($G_{\text{score}}$):**
  $$G_{\text{score}} = \sum_{k=1}^{5} w_k \cdot S_k = 85.10\%$$
  Con Ética (`88.0%`), Gobernanza (`87.5%`), Cumplimiento (`86.0%`) y Transparencia (`93.5%`) aprobando la compuerta del `80%`, pero **Seguridad (`72.0%`)** condicionada a TLS 1.3 + JWT RBAC + SHA-256/ONNX, se emite el dictamen formal **`CONDITIONALLY READY`** (proyectado a **`94.30%`** tras cerrar las 4 condiciones).

---

## 3. Estructura de Documentación Oficial (`governance/` y `references/`)

| Archivo | Contenido y Función de Auditoría |
| :--- | :--- |
| **`governance/ethics_assessment.md`** | Evaluación Fase 1 de equidad, transparencia, rendición de cuentas, explicabilidad SHAP/LIME, privacidad (0% PII en telemetría satelital), propiedad intelectual open-source/Copernicus y cumplimiento NOM-015 + Matriz Entregable 1. |
| **`governance/compliance_assessment.md`** | Mapeo normativo verificable frente a **OECD AI (2019/2024)**, **UNESCO (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **ISO/IEC 27001:2022**, **LGPDPPSO/LFPDPPP**, **LGDFS** y **NOM-015-SEMARNAT/AGRICULTURA-2023**. |
| **`governance/risk_register.md`** | Auditoría cuantitativa de sesgos por régimen y altitud, deriva PSI 2023$\to$2024 y registro completo de 10 riesgos (`R01`–`R10`) con severidades $R = L \times I$ pre y post-mitigación (`-80.3%`). |
| **`governance/governance_framework.md`** | Arquitectura operativa NIST AI RMF de 4 pilares (diagrama Mermaid + `fig53`), matriz de roles **HITL / HOTL** (CONAFOR, Brigadas, Comisariados Ejidales, Productores), auditoría inmutable PostgreSQL 16, umbrales de dos niveles y **Kill-Switch** con retorno a SPPIF + VPD Tetens. |
| **`governance/responsible_ai_report.md`** | Resumen ejecutivo de gobernanza sincronizado con el reporte académico oficial y el scorecard de madurez (`85.10%` $\to$ `CONDITIONALLY READY`). |
| **`references/governance_standards_bibliography.md`** | Bibliografía anotada en formato **APA 7ma Edición** cubriendo ética, IA responsable, regulación mexicana, ciberseguridad, sostenibilidad Green AI e inclusión. |

---

## 4. Sincronización Integral de la Bóveda Obsidian ("El Cerebro" — `TerraFire_vault/`)

La bóveda de conocimiento `TerraFire_vault/` se actualizó desde su último corte (Actividad 4: *Digital Transformation Blueprint* en la carpeta `13 - Digital Transformation Blueprint/`) hasta el estado actual **TRL 6 + IA Responsable**:
1. **Panel Central y Resumen Ejecutivo (`00 - Dashboard & Overview/`):** Se actualizaron `00 - TERRA-FIRE Central Dashboard.md` y `TERRA-FIRE Executive Summary.md` con métricas verificadas de Deep Learning, XAI, Prototipo TRL 5, Piloto TRL 6 (`SUS = 80.42`, `TCR = 93.33%`, `89.33%`) y Gobernanza de IA Responsable (`G_score = 85.10%`), renovando el diagrama Mermaid y todos los `[[wikilinks]]`.
2. **Síntesis de Tecnologías Disruptivas (`02 - Disruptive Technologies (Future Exploration)/`):** Se creó `08 - Responsible AI Governance & NOM-015 Compliance.md` conectando XAI contenerizado, equidad rural y cumplimiento regulatorio.
3. **Carpetas Secuenciales de Actividades (`14` a `18`):** Se crearon cinco carpetas y notas de síntesis con frontmatter YAML y enlaces cruzados hacia el Panel Central y los entregables de `Work/`:
   - `14 - Deep Learning Innovation Lab/Activity 9. Deep Learning Innovation Lab.md`
   - `15 - Explainable AI Workshop/Activity 10. Explainable AI Workshop.md`
   - `16 - Smart Solution Prototype (TRL 5)/Activity 5. Smart Solution Prototype.md`
   - `17 - Pilot Validation Challenge (TRL 6)/Activity 6. Pilot Validation Challenge.md`
   - `18 - Responsible AI Governance Challenge/Activity 5. Responsible AI Governance Challenge.md`
4. **Glosario y Bibliografía (`05 - References & Glossary/`):** Se incorporaron 17 nuevos términos técnicos (`1D-CNN`, `EOD`, `ΔFPR`, `HITL/HOTL`, `IDW`, `ISO/IEC 23894`, `ISO/IEC 27001`, `Kill-Switch`, `LFPDPPP/LGPDPPSO`, `LGDFS`, `LIME`, `NIST AI RMF 1.0`, `PSI`, `PyDeck`, `SUS`, `TRL 5/6`) y 19 citas académicas/normativas adicionales en formato APA 7ma edición.

---

## 5. Generador Nativo Word con Ecuaciones OMML (`src/build_activity5_governance_docx.py`)

El script convierte `Work/Activity 5. Responsible AI Governance Challenge.md` en `Work/Activity 5. Responsible AI Governance Challenge.docx` mediante el pipeline `python-docx` + `latex2mathml` + `mathml2omml` + `lxml`:
- **Maquetación Institucional UTR:** Portada institucional azul marino/carmesí para *Disruptive Technologies (`LITD9A`)*, tablas estilizadas con encabezado repetible (`w:tblHeader`) para las 6 matrices entregables, bloques de diagrama y las 4 figuras de 300 DPI (`fig53`–`fig56`) incrustadas a `6.45 in`.
- **Verificación XML Automática (`verify_docx_omml_integrity`):** Inspecciona `word/document.xml` dentro del contenedor `.docx` confirmando:
  - Elementos nativos editables `<m:oMath>`: **`232`** (incluyendo **`5`** bloques `<m:oMathPara>` para $\text{EOD}$, $\Delta\text{FPR}$, $\text{PSI}$, $R = L \times I$ y $G_{\text{score}}$).
  - Figuras incrustadas en `word/media/`: **`4`** (`fig53`–`fig56`).
  - Fugas de delimitadores `$` crudos: **`0`** (`PASS`).

---

## 6. Comandos de Reproducción

```bash
# 1. Ejecutar auditoría cuantitativa de gobernanza (genera JSON + fig53-fig56)
python src/governance_audit_runner.py

# 2. Reconstruir y auditar el documento Word nativo con ecuaciones OMML
python src/build_activity5_governance_docx.py
```
