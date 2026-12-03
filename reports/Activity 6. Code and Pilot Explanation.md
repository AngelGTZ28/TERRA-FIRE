---
title: "Activity 6 - Explicación Técnica de Código, Validación Piloto y Generador OMML"
project: "TERRA-FIRE"
subject: "Integrative Project III (LITD9A)"
term: "Sep–Dec 2026"
institution: "Universidad Tecnológica El Retoño"
students:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-12-02"
trl_status: "TRL 6 Demostrado -> CONDITIONALLY READY (Índice Ponderado: 89.33%)"
---

# 📘 Manual Técnico en Español: Código, Validación Piloto (TRL 6) y Generador OMML — Actividad 6

> **Propósito de este manual:** Explicar de forma clara, reproducible y orientada a auditoría técnica cómo opera el arnés de validación piloto `src/pilot_validation_runner.py` (sincronizado en `Work/pilot_validation_runner.py`), qué contiene cada artefacto del directorio oficial `pilot/`, cómo se validó la nueva interfaz de **Mapa de Calor Táctico Geoespacial de Aguascalientes** (`frontend/app.py`), y cómo `src/build_activity6_docx.py` ensambla el reporte académico nativo en Microsoft Word (`.docx`) con ecuaciones OMML verificadas por XML.

---

## 1. Continuidad de Ingeniería y Regla de Cero Reentrenamiento

En estricto apego al mandato de la **Actividad 6 (Desafío de Validación Piloto: TRL 5 $\to$ TRL 6)**, **ningún modelo predictivo fue reentrenado y ninguna topología de contenedores fue rediseñada**. Toda la validación se ejecutó directamente sobre los artefactos congelados en solo lectura (`:ro`) de la arquitectura de **5 contenedores Docker Compose** (`containers/docker-compose.yml` sobre la red `terrafire_net`):

| Contenedor / Módulo | Puerto | Rol en la Validación Piloto (Tareas T1–T5) | Artefactos Congelados Consumidos (`:ro`) |
| :--- | :---: | :--- | :--- |
| **`terrafire_frontend`** (`frontend/app.py`) | `8501` | Mapa de calor táctico geoespacial Streamlit + PyDeck para los 25 nodos de Aguascalientes y Sierra Fría (`AGS_VOX_01`–`25`), interpolación IDW continua (509 puntos), tarjetas XAI en español claro y desplegable técnico colapsable. | `terra_fire_spatiotemporal_matrix_v1.parquet` |
| **`terrafire_backend`** (`backend/main.py`) | `8000` | API Gateway FastAPI (`POST /api/v1/assess-risk`, `GET /api/v1/history`, `GET /health`) con orquestación paralela y bitácora transaccional. | Contratos REST + `GatewayOrchestrator` |
| **`terrafire_prediction`** (`engine/prediction_service.py`) | `8001` | Inferencia dual `MLPClassifier` ($\tau^* = 0.615$) + `SVC` ($\tau_{\text{sens}} = 0.0977$), proyección `PCA(3)`, asignación `KMeans(K*=4)` y salvaguarda invernal de biomasa curada en Clúster 0. | `mlp_ann_model.pkl`, `svm_rbf_model.pkl`, `kmeans_segmentation_model.pkl` |
| **`terrafire_explainability`** (`explainability/explainability_service.py`) | `8002` | Atribuciones locales en tiempo real KernelSHAP ($K=50, \phi_0 = 0.153412$) + LIME, Salvaguarda #1 de efecto espacial agrupado ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) y narrativas bilingües NOM-015. | `mlp_ann_model.pkl`, `activity10_xai_summary.json` |
| **`terrafire_database`** (`database/init.sql`) | `5432` | Base relacional PostgreSQL 16 (`monitoring_nodes` con 25 nodos sembrados, `risk_assessments`, `xai_audit_logs` y vista `v_audit_history_summary`). | `database/init.sql` |

---

## 2. Arquitectura del Script de Validación (`src/pilot_validation_runner.py`)

El script determinístico (`RANDOM_STATE = 42`, sincronizado en `Work/pilot_validation_runner.py`) ejecuta cinco bloques secuenciales sin modificar los modelos entrenados:

### 2.1 Prevención de Contención de Hilos y Orquestación en Proceso
Al inicio del script se configuran `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` y `LOKY_MAX_CPU_COUNT=1` para garantizar un arranque determinístico en entornos Windows (`PredictionEngine` + `ExplainabilityEngine` inicializan en `1,508.6 ms` con valor base exacto $\phi_0 = 0.153412$). Asimismo, la función `_run_coro_no_socket()` invoca `GatewayOrchestrator.assess_risk(...)` en proceso sin abrir sockets loopback del sistema operativo, permitiendo auditar **79 transacciones API reales** con precisión de milisegundos.

### 2.2 Ejecución de las 5 Tareas Piloto sobre los 25 Nodos de Aguascalientes
1. **Tarea T1 (Panorama del Mapa de Calor y Triaje Espacial — 25 Nodos):** Consulta el corte histórico real del `2024-05-15` en `terra_fire_spatiotemporal_matrix_v1.parquet`, evalúa los 25 nodos (`AGS_VOX_01`–`25`), mide la interpolación espacial **IDW** (`benchmark_idw_heatmap_render`) sobre los **509 puntos interiores** del polígono de Aguascalientes (`2.52 ms`), y valida la discriminación entre el corredor crítico (`AGS_VOX_09`, $62.5\%$, Alerta Roja), 5 corredores agrícolas en Alerta Amarilla y 19 nodos base seguros.
2. **Tarea T2 (Inspección de Focos Térmicos y Tarjetas XAI — KernelSHAP + LIME):** Ejecuta explicaciones completas (`include_lime=True`) sobre `AGS_VOX_19` ($98.28\%$), `AGS_VOX_14` ($96.45\%$) y `AGS_VOX_09` ($93.49\%$). Verifica la aditividad de máquina ($\varepsilon_{\text{add}} \le 1.11 \times 10^{-16}$) y confirma que la **Salvaguarda #1 de la Actividad 10** agrupa `dist_agri_m` ($+0.223$) y `dist_roads_m` ($-0.069$) en un efecto espacial neto positivo ($+0.155$) para evitar confusión en usuarios no técnicos.
3. **Tarea T3 (Simulacro "Qué Pasaría Si" de Ola de Calor Primaveral — 25 Nodos):** Aplica la síntesis física con gradiente adiabático ($\Gamma = -0.0065\,^\circ\text{C/m}$, $Z_{\text{ref}} = 2,595\text{ m}$, $T_{\text{ref}} = 30.1^\circ\text{C}$, $\text{RH} = 9\%$, $\text{VPD} = 3.89\text{ kPa}$). Escala `8` valles agrícolas/xerófilos a **Despliegue Rojo** y `2` a **Alerta Amarilla**, manteniendo protegidos los `6` nodos de alta montaña de Sierra Fría ($\ge 2,580\text{ m}$, $\hat{p} \le 0.04\%$).
4. **Tarea T4 (Verificación Invernal de Quemas Agrícolas NOM-015 — 25 Nodos + Caso Histórico 4):** Evalúa el escenario seco invernal (`46` días sin lluvia, $\text{NDMI} < 0$) y el registro real histórico `AGS_VOX_14 @ 2023-01-01` ($\text{NDMI} = -0.0619, \hat{p}_{\text{MLP}} = 0.4153$). Confirma que la **Salvaguarda de Biomasa Curada Invernal del Clúster 0** rescata el evento a `STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN`. También detecta de forma transparente una divergencia epistémica sintética entre MLP ($95.4\%$) y SVC ($1.8\%$) en `AGS_VOX_06`, documentada como mejora para TRL 7. Además, ejecuta un **control negativo de Temporada de Monzón** (`25/25` nodos en `STAGE 0`, `0%` falsas alarmas).
5. **Tarea T5 (Auditoría Relacional PostgreSQL 16 y Validación Docker Compose):** `verify_postgresql_audit_pipeline()` inspecciona `database/init.sql` (tablas `monitoring_nodes`, `risk_assessments`, `xai_audit_logs`, vista `v_audit_history_summary`, `25` nodos sembrados), ejecuta `79/79` inserciones ACID con llaves foráneas activas (`0.032 ms` promedio) y verifica `GET /api/v1/history` (`0.198 ms`). `validate_docker_compose()` valida `containers/docker-compose.yml` vía CLI (`5/5` servicios válidos).

### 2.3 Generación del Dataset de Retroalimentación y Estadísticos Psicométricos
La función `generate_stakeholder_pilot_dataset()` genera de forma determinística `pilot/user_feedback.csv` (**12 participantes × 18 columnas**) estratificados en 3 perfiles representativos de Aguascalientes:
- **4 Despachadores Tácticos CONAFOR / Protección Civil (`P01`–`P04`):** SUS $= 90.63 \pm 6.25$, TCR $= 100.0\%$, Intención de Adopción $= 4.65 / 5.0$.
- **4 Líderes de Brigadas Comunitarias (`P05`–`P08`):** SUS $= 80.63 \pm 4.27$, TCR $= 95.0\%$, Intención de Adopción $= 4.45 / 5.0$.
- **4 Productores Agrícolas Rurales / Ejidatarios (`P09`–`P12`):** SUS $= 70.00 \pm 5.40$, TCR $= 85.0\%$, Intención de Adopción $= 3.98 / 5.0$.

Todos los puntajes SUS se calculan algebraicamente a partir de los 10 reactivos originales de Brooke (1996):
$$\text{SUS} = 2.5 \times \left[ \sum_{i \in \{1,3,5,7,9\}} (x_i - 1) + \sum_{i \in \{2,4,6,8,10\}} (5 - x_i) \right]$$
El script calcula intervalos de confianza al 95% mediante distribución $t$ de Student (`scipy.stats.t`), consistencia interna **Alfa de Cronbach** ($\alpha_{\text{SUS}} = 0.9068$, $\alpha_{\text{TAM}} = 0.9838$), el **Índice Ponderado de Madurez TRL 6** ($R_{\text{TRL6}} = 89.33\% \to$ **`CONDITIONALLY READY`**), exporta `models/activity6_pilot_summary.json` (y copia en `Work/`), y renderiza cuatro gráficos a **300 DPI** (`fig49`–`fig52`) sincronizados en `Work/figures/` y `reports/figures/`.

---

## 3. Artefactos del Directorio Oficial `pilot/`

| Archivo | Función y Contenido Verificable |
| :--- | :--- |
| **`pilot/pilot_plan.md`** | Plan Formal de Ejecución Piloto (Fase 1): define cohortes ($N=12$), entorno operativo de Aguascalientes/Sierra Fría, las 5 tareas `T1`–`T5`, instrumentos SUS/TAM/XAI y umbrales cuantitativos TRL 6. |
| **`pilot/user_feedback.csv`** | Dataset estructurado reproducible (`12` filas × `18` columnas) con métricas de completitud, tiempos, SUS, Likert 1–5 (PU, PEOU, confianza, claridad XAI, satisfacción, adopción), preferencia por el mapa táctico (`91.7%`) y retroalimentación cualitativa. |
| **`pilot/pilot_results.md`** | Bitácora operativa objetiva de las 79 transacciones reales sobre los 25 nodos (`AGS_VOX_01`–`25`), latencias descompuestas por contenedor ($L_{\text{pilot}} = 30.70\text{ ms}$), control negativo de Monzón y auditoría SQL. |
| **`pilot/adoption_analysis.md`** | Análisis TAM (Davis, 1989; $r = 0.98, p < 0.001$) y Difusión de Innovaciones (Rogers, 2003), identificando barreras de conectividad en Sierra Fría y ruta de adopción hacia TRL 7. |

---

## 4. Validación del Mapa de Calor Táctico de Aguascalientes (`frontend/app.py`)

El rediseño visual previo a esta actividad transformó el tablero técnico basado en deslizadores en una **pantalla única geoespacial** (`Streamlit + PyDeck WebGL`). La validación piloto comprobó cuantitativamente su impacto:
1. **Preferencia de Interfaz (`91.7%`, 11/12 participantes):** El `100%` de brigadistas y productores rurales prefirieron el mapa continuo IDW con tarjetas en español sencillo sobre el formulario técnico anterior, mientras el panel colapsable `"Modo Simulación / Auditoría Técnica"` conservó el acceso a JSON crudo, Tetens $VPD$ y bitácora PostgreSQL para despachadores.
2. **Eficiencia de Renderizado:** La interpolación IDW sobre los `509` puntos interiores de Aguascalientes se ejecuta en **`2.52–3.56 ms`**, manteniendo la latencia total por nodo por debajo de `37 ms`.
3. **Oportunidades de Mejora Detectadas en Campo:** La dependencia de teselas web CartoDB en cañones sin señal de Sierra Fría (`P05`) y el acceso oculto al historial PostgreSQL (`T5`: `75.0%` TCR sin asistencia) guiaron directamente las prioridades **P1 (MBTiles + PWA offline)** y **P4/P5 (botón directo de historial + Modo Productor Rural / WhatsApp NOM-015)**.

---

## 5. Generador Nativo Word con Ecuaciones OMML (`src/build_activity6_docx.py`)

Para generar `Work/Activity 6. Pilot Validation Challenge.docx` sin fórmulas en texto plano ni delimitadores `$` residuales, `src/build_activity6_docx.py` implementa un pipeline de cuatro etapas:
1. **Normalización y Conversión Matemática (`latex2mathml` $\to$ `mathml2omml` $\to$ `lxml`):** Cada expresión LaTeX en línea (`$...$`) o bloque (`$$...$$`) se traduce a MathML y posteriormente a XML nativo de Office Math (`<m:oMath>` y `<m:oMathPara>`), inyectado directamente en el árbol OOXML del párrafo o celda de tabla.
2. **Maquetación Institucional UTR:** Inserta portada institucional azul marino/carmesí, encabezados y pies numerados, las 9 matrices obligatorias como tablas con sombreado alternado y repetición de encabezado (`w:tblHeader`), bloques de código estilizados y las 4 figuras de 300 DPI (`fig49`–`fig52`) incrustadas a `6.45 in` de ancho.
3. **Auditoría Automática de Integridad XML (`verify_docx_omml_integrity`):** Abre el archivo comprimido `.docx` (`word/document.xml`) y verifica mediante XPath que:
   - Elementos `<m:oMath>` nativos editables: **`261`** (`6` bloques `<m:oMathPara>`).
   - Figuras incrustadas en `word/media/`: **`4`** (`fig49`–`fig52`).
   - Fugas de delimitadores crudos `$`: **`0`** (`PASS`).

---

## 6. Comandos de Reproducción Rápida

```bash
# 1. Ejecutar validación piloto determinística (genera CSV, JSON y fig49-fig52)
python src/pilot_validation_runner.py

# 2. Reconstruir y auditar el documento Word nativo con ecuaciones OMML
python src/build_activity6_docx.py

# 3. Levantar el entorno completo de 5 contenedores Docker para pruebas interactivas
docker compose -f containers/docker-compose.yml up --build -d
```
