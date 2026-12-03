---
title: "Activity 5 - Explicación de Código, Microservicios y Arquitectura Contenerizada"
project: "TERRA-FIRE"
subject: "Integrative Project III (LITD9A)"
term: "Sep–Dec 2026"
institution: "Universidad Tecnológica El Retoño"
students:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-11-27"
trl_status: "TRL 5 Validado -> READY FOR TRL 6 PILOT"
---

# 📘 Manual Técnico en Español: Código, Microservicios, Docker y Generador OMML — Actividad 5 (Prototipo de Solución Inteligente)

> **Propósito de este manual:** Explicar de forma clara, verificable y línea por línea cómo los componentes individuales validados en las Actividades 3–10 de **TERRA-FIRE** fueron integrados en un **Prototipo de Solución Inteligente contenerizado en 5 microservicios (TRL 5)**, respetando el mandato de **cero reentrenamiento de modelos**.

---

## 1. Visión General de la Arquitectura de 5 Contenedores

Para transicionar de scripts analíticos locales (TRL 3–4) hacia una solución inteligente operativa en entorno relevante (TRL 5), el sistema fue desacoplado en **cinco servicios independientes** comunicados mediante la red puente aislada `terrafire_net` definida en `containers/docker-compose.yml`:

| Contenedor | Imagen Base | Puerto | Archivo Principal | Responsabilidad Técnica |
| :--- | :--- | :---: | :--- | :--- |
| **`terrafire_frontend`** | `python:3.12-slim` | `8501` | `frontend/app.py` | Mapa táctico geoespacial Streamlit + PyDeck de pantalla única para Aguascalientes y Sierra Fría (`AGS_VOX_01`–`25`, mapa de calor continuo IDW 48–72 h, marcadores térmicos interactivos, tarjetas XAI en español sencillo y desplegable colapsable de simulación, waterfall Plotly y auditoría PostgreSQL). |
| **`terrafire_backend`** | `python:3.12-slim` | `8000` | `backend/main.py` | API Gateway FastAPI que orquesta llamadas asíncronas (`httpx`) a `prediction` y `explainability`, registra auditoría transaccional en PostgreSQL y calcula la latencia descompuesta $L_{\text{total}}$. |
| **`terrafire_prediction`** | `python:3.12-slim` | `8001` | `engine/prediction_service.py` | Microservicio FastAPI de inferencia ML (solo lectura). Carga `mlp_ann_model.pkl`, `svm_rbf_model.pkl`, `kmeans_segmentation_model.pkl` y el almacén Parquet. |
| **`terrafire_explainability`** | `python:3.12-slim` | `8002` | `explainability/explainability_service.py` | Microservicio FastAPI XAI (solo lectura). Ejecuta KernelSHAP + LIME en tiempo real, valida aditividad exacta y redacta explicaciones bilingües ES/EN alineadas a NOM-015. |
| **`terrafire_database`** | `postgres:16-alpine` | `5432` | `database/init.sql` | Base de datos relacional PostgreSQL 16 con catálogo de 25 nodos (`monitoring_nodes`), historial de evaluaciones (`risk_assessments`) y bitácora explicable (`xai_audit_logs`). |

---

## 2. Explicación Detallada por Microservicio y Módulo

### 2.1 Microservicio de Predicción (`engine/prediction_service.py` — Puerto `8001`)
Este contenedor concentra la **Capa de Inteligencia** sin realizar ningún tipo de entrenamiento en producción:

1. **Normalización bidireccional de nodos (`normalize_voxel_ids`):** Convierte de manera transparente entre la nomenclatura operativa del tablero/base de datos (`AGS_VOX_01` a `AGS_VOX_25`) y la nomenclatura interna del archivo Parquet (`AGS_V01` a `AGS_V25`).
2. **Carga inmutable en solo lectura (`PredictionEngine.__init__`):** Monta `../models` y `../data` como `:ro` y carga con `joblib.load`:
   - `mlp_ann_model.pkl`: Red Neuronal `MLPClassifier (64×32 ReLU, 12D)` con $\tau^* = 0.615$ y `StandardScaler`.
   - `svm_rbf_model.pkl`: Compañero de tamizaje `SVC (RBF, class_weight='balanced')` con $\tau_{\text{sens}} = 0.0977$.
   - `kmeans_segmentation_model.pkl`: `StandardScaler`, `PCA(n_components=3)` y `KMeans(K*=4)` entrenados en la Actividad 8.
3. **Inferencia dual y política de escalamiento (`PredictionEngine.predict` y `_determine_alert_tier`):**
   - Evalúa la probabilidad calibrada $\hat{p}_{\text{MLP}}$ y la probabilidad de alta sensibilidad $\hat{p}_{\text{SVC}}$.
   - Proyecta el vector de 12 variables al subespacio ortogonal $(\text{PC1}, \text{PC2}, \text{PC3})$, clasifica el cuadrante PCA (resaltando el **Cuadrante IV: $\text{PC1} > 0 \land \text{PC2} \le 0$**) y asigna el régimen piro-climático (Clúster 0 a 3).
   - Determina el nivel de alerta operativa integrando la **regla de gobernanza XAI de la Actividad 10** para biomasa curada invernal en el Clúster 0:
     - **`STAGE 2: RED DISPATCH — BRIGADE MOBILIZATION`** si $\hat{p}_{\text{MLP}} \ge 0.615$.
     - **`STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN`** si $\hat{p}_{\text{SVC}} \ge 0.0977$ o si el nodo pertenece al Clúster 0 con $\text{NDMI} < 0$ y $\hat{p}_{\text{MLP}} \ge 0.35$.
     - **`STAGE 0: BASELINE WATCH`** en condiciones normales seguras.
4. **Endpoints REST expuestos:**
   - `POST /predict`: Recibe el payload Pydantic `TelemetryPayload` con los 12 predictores físicos y devuelve probabilidades, proyección PCA, régimen K-Means, nivel de alerta, referencia de VPD por ecuación de Tetens y latencia `prediction_latency_ms`.
   - `GET /voxels/{voxel_id}/latest`: Consulta el último registro histórico del nodo en el archivo Parquet.
   - `GET /voxels` y `GET /health`: Listado de los 25 nodos y sonda de salud para Docker.

---

### 2.2 Microservicio de Explicabilidad (`explainability/explainability_service.py` — Puerto `8002`)
Implementa la **Capa de Explicabilidad (XAI)** en tiempo real alineada con `models/activity10_xai_summary.json`:

1. **Reconstrucción determinística del fondo SHAP (`ExplainabilityEngine.__init__`):**
   - Reconstruye la partición exacta 80/20 estratificada (`random_state=42`) sobre `terra_fire_spatiotemporal_matrix_v1.parquet` para inicializar `shap.KernelExplainer` con $K = 50$ centroides `shap.kmeans`, manteniendo el valor base exacto $\phi_0 = 0.153412$.
   - Inicializa `LimeTabularExplainer` en modo continuo centrado en la instancia (`kernel_width = 1.5`).
2. **Atribución local y auditoría de aditividad (`ExplainabilityEngine.explain`):**
   - Calcula las contribuciones exactas $\phi_1, \dots, \phi_{12}$ y verifica el error de aditividad $|\phi_0 + \sum_{j=1}^{12} \phi_j - \hat{p}_{\text{MLP}}|$.
   - Aplica la **Salvaguarda de Gobernanza #1 de la Actividad 10**: calcula el efecto espacial agrupado $\phi_{\text{spatial}} = \phi_{\text{dist\_agri\_m}} + \phi_{\text{dist\_roads\_m}}$ para evitar que la cancelación colineal de pesos ($\text{VIF} > 40$) confunda a brigadistas o ejidatarios.
3. **Traducción operativa bilingüe (`_build_bilingual_narrative`):**
   - Selecciona los 3 principales factores que incrementan el riesgo y los 3 factores protectores, generando una narrativa en **español** con acciones concretas bajo la **NOM-015-SEMARNAT/AGRICULTURA-2023** (suspensión de quemas agrícolas, revisión de brechas cortafuego, barrido PTZ) y una narrativa técnica en **inglés** para despacho CONAFOR.
4. **Endpoints REST:** `POST /explain`, `GET /global-summary`, `GET /health`.

---

### 2.3 API Gateway Orquestador (`backend/main.py` — Puerto `8000`)
Actúa como punto de entrada único (**Capa de Servicio**) desacoplando la interfaz gráfica de los motores de IA y la base de datos:

1. **Orquestación asíncrona paralela (`GatewayOrchestrator.assess_risk`):**
   - Al recibir `POST /api/v1/assess-risk`, ejecuta concurrentemente mediante `asyncio.gather` y `httpx.AsyncClient` las peticiones a `http://prediction:8001/predict` y `http://explainability:8002/explain`.
   - Implementa **degradación elegante (*graceful fallback*)**: si el servicio XAI experimenta timeout, la alerta probabilística MLP/SVC se entrega intacta al despachador sin interrumpir la operación crítica.
2. **Persistencia transaccional con respaldo en memoria (`AuditRepository`):**
   - Inserta atómicamente cada evaluación en `risk_assessments` y su desglose explicable en `xai_audit_logs` vinculados mediante `assessment_id` (`UUID`), midiendo la latencia descompuesta:
     $$L_{\text{total}} = L_{\text{net}} + L_{\text{pred}} + L_{\text{xai}} + L_{\text{db}}$$
   - Cuando el backend se consulta en modo autónomo sin socket PostgreSQL activo, cambia automáticamente a un búfer circular en memoria (`in_memory_fallback`) para mantener `GET /api/v1/history` funcional.
3. **Endpoints REST:** `POST /api/v1/assess-risk`, `GET /api/v1/history`, `GET /api/v1/voxels`, `GET /api/v1/voxels/{voxel_id}/latest`, `GET /health`.

---

### 2.4 Mapa Táctico Geoespacial Streamlit + PyDeck (`frontend/app.py` — Puerto `8501`)
Representa la **Capa de Usuario** rediseñada en una interfaz limpia de pantalla única centrada en el Estado de Aguascalientes y el Área Natural Protegida Sierra Fría (`lat=21.95, lon=-102.35, zoom=8.8`) con mapas base sin token (`CartoDB Dark Matter` / `CartoDB Positron`, agregando `pydeck>=0.9.1` y `pyarrow>=17.0.0` en `frontend/requirements.txt`):

- **Georreferenciación de los 25 nodos (`VOXEL_CATALOG`):** Mapea `AGS_VOX_01` a `AGS_VOX_25` dentro del polígono estatal de Aguascalientes (`21.62°N–22.45°N`, `-102.87°W a -101.84°W`), ubicando con precisión los 6 nodos de alta elevación (`elevation_m > 2500 m`: `AGS_VOX_06`, `11`, `16`, `17`, `21`, `22`) en la cadena montañosa de Sierra Fría (`22.05°N–22.35°N`, `-102.60°W a -102.80°W`) y los 19 nodos de valle/interfaz agrícola a través de los 11 municipios del estado.
- **Evaluación integral de la red vía Backend (`evaluate_all_25_nodes`):** Carga los 25 nodos desde `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` (o mediante `GET /api/v1/voxels/{voxel_id}/latest` dentro de Docker) y permite alternar entre 4 escenarios operativos (*Condiciones Reales Históricas*, *Ola de Calor Primavera — Alerta Roja*, *Quemas Agrícolas Invierno NOM-015* y *Temporada de Monzón*). Todas las evaluaciones se enrutan por `POST /api/v1/assess-risk` para mantener sincronizadas la inferencia ML, las explicaciones SHAP/LIME y la bitácora transaccional en PostgreSQL.
- **Mapa de calor continuo y marcadores térmicos (`build_tactical_pydeck_map`):** Genera un campo continuo de riesgo 48–72 h mediante interpolación espacial IDW (`build_idw_heatmap_df`) recortada al polígono estatal (`HeatmapLayer`: azul/verde translúcido $\to$ ámbar/naranja Alerta Amarilla NOM-015 $\to$ rojo intenso Despliegue Rojo), superpuesto con contornos estatales/Sierra Fría (`PolygonLayer`), estaciones base y halos/marcadores térmicos interactivos (`ScatterplotLayer` + `TextLayer`).
- **Tarjetas operativas en español sencillo (hover y clic):** Al pasar el cursor o hacer clic en cualquier nodo del mapa, se presenta su ficha operativa con nombre de nodo/zona, probabilidad 48–72 h, nivel de alerta (*Vigilancia Base* / *Alerta Amarilla NOM-015* / *Despliegue Rojo de Brigadas*), régimen ambiental K-Means (Clúster 0–3), 1–2 viñetas XAI en lenguaje claro destiladas de SHAP/LIME (`build_plain_spanish_xai_bullets`) y la acción recomendada para brigadas o agricultores.
- **Controles técnicos no intrusivos (`Modo Simulación / Auditoría Técnica`):** Los 12 deslizadores físicos con cálculo Tetens de $VPD$, la gráfica interactiva Plotly SHAP/LIME (`build_waterfall_chart`), el inspector de payload JSON crudo, la tabla en vivo de auditoría PostgreSQL (`GET /api/v1/history`) y el estado de salud (`GET /health`) se resguardan dentro de un panel colapsable cerrado por defecto.

---

### 2.5 Esquema Relacional PostgreSQL (`database/init.sql` — Puerto `5432`)
Al iniciar el contenedor `postgres:16-alpine`, se ejecuta automáticamente `init.sql` (montado en `/docker-entrypoint-initdb.d/init.sql:ro`):
- **`monitoring_nodes`:** Catálogo precargado con los 25 voxeles de Aguascalientes (`AGS_VOX_01`–`25`), combustible ecológico, altitud, pendiente, distancias antropogénicas y conteo histórico de incendios 2023–2024.
- **`risk_assessments`:** Tabla transaccional con clave primaria `UUID`, `telemetry_json` (`JSONB`), probabilidades `ignition_prob_mlp` y `screening_prob_svc`, `alert_tier`, `cluster_id`, `cluster_name`, coordenadas PCA y `latency_ms`.
- **`xai_audit_logs`:** Tabla de explicabilidad con clave foránea a `risk_assessments`, `shap_attributions_json`, `lime_attributions_json`, `top_positive_driver`, `top_negative_driver`, `additivity_error` y narrativas bilingües.
- **`v_audit_history_summary`:** Vista SQL preunida utilizada por el endpoint `GET /api/v1/history`.

---

## 3. Estrategia de Contenerización (Dockerfiles y `containers/docker-compose.yml`)

### 3.1 Diseño de los 4 Dockerfiles (`python:3.12-slim`)
Cada microservicio Python sigue prácticas reproducibles de ingeniería DevOps:
- Variables `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1` y `PIP_NO_CACHE_DIR=1` para imágenes ligeras y trazabilidad inmediata en logs.
- Instalación de `libgomp1` exclusivamente en `engine` y `explainability` para soporte OpenMP de `scikit-learn` y `shap`.
- Directiva nativa `HEALTHCHECK` utilizando `urllib.request.urlopen` sin dependencias innecesarias de sistema.

### 3.2 Orquestación en `containers/docker-compose.yml`
- **Red aislada:** Todos los servicios se conectan exclusivamente a `terrafire_net` (`driver: bridge`), habilitando resolución DNS interna por nombre de servicio (`prediction`, `explainability`, `backend`, `database`).
- **Arranque ordenado por salud (`depends_on` + `condition: service_healthy`):** `backend` espera a que `database`, `prediction` y `explainability` reporten estado saludable antes de recibir tráfico; `frontend` espera a `backend`.
- **Volúmenes de solo lectura y persistencia:** Los artefactos entrenados (`../models` y `../data`) se montan con `:ro` garantizando inmutabilidad total; los registros transaccionales persisten en el volumen nombrado `terrafire_pgdata`.

---

## 4. Corredor de Demostración (`Work/prototype_demo_runner.py`) y Constructor OMML (`src/build_activity5_docx.py`)

### 4.1 Ejecución Verificable (`Work/prototype_demo_runner.py`)
Para auditar el prototipo de extremo a extremo de forma determinística e independiente de la interfaz gráfica:
1. Importa directamente las clases reales `PredictionEngine`, `ExplainabilityEngine` y `GatewayOrchestrator` (sin código ficticio ni reentrenamiento).
2. Ejecuta los **4 escenarios oficiales** (Típico Monzónico `AGS_VOX_08`, Alto Impacto Cuadrante IV `AGS_VOX_14`, Explicabilidad + Salvaguarda Clúster 0 `AGS_VOX_14`, y Despliegue/Auditoría Sierra Fría `AGS_VOX_16`).
3. Valida el esquema SQL de `database/init.sql`, simula las transacciones de auditoría con integridad referencial y ejecuta `docker compose -f containers/docker-compose.yml config --services`.
4. Genera las 4 figuras de publicación a 300 DPI (`fig45`–`fig48`) en `Work/figures/` y `reports/figures/`, y exporta las métricas reales en `Work/activity5_prototype_demo_results.json`.

### 4.2 Constructor Nativo de Word con Ecuaciones OMML (`src/build_activity5_docx.py`)
Convierte el reporte oficial `Work/Activity 5. Smart Solution Prototype.md` en `Work/Activity 5. Smart Solution Prototype.docx` mediante la tubería **`LaTeX` $\to$ `latex2mathml` $\to$ `mathml2omml` $\to$ `lxml` OOXML (`<m:oMath>` / `<m:oMathPara>`)**:
- Construye portada institucional UTR, encabezados/pies paginados, las 10 matrices estilizadas con ecuaciones nativas dentro de celdas y las 4 figuras incrustadas a ancho completo (`6.45 in`).
- Ejecuta automáticamente `verify_docx_omml_integrity()`, descomprimiendo `word/document.xml` para certificar mediante XPath que existen ecuaciones nativas `<m:oMath>`, que las 4 figuras están embebidas y que quedan **0 delimitadores `$` sin convertir**.

---

## 5. Comandos Rápidos de Reproducción

```bash
# Validar sintaxis de Docker Compose
docker compose -f containers/docker-compose.yml config

# Levantar los 5 contenedores en segundo plano
docker compose -f containers/docker-compose.yml up --build -d

# Ejecutar los 4 escenarios de demostración y generar fig45-fig48
python Work/prototype_demo_runner.py

# Generar y auditar el documento Word nativo con ecuaciones OMML
python src/build_activity5_docx.py
```
