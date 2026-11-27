---
title: "Guía de Arquitectura, Código XAI (SHAP y LIME) y Generación DOCX Nativo — Actividad 10"
project: "TERRA-FIRE"
subject: "Data Science (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
authors:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-11-24"
---

# 🛠️ Guía de Arquitectura, Código XAI (SHAP y LIME) y Generación DOCX Nativo — Actividad 10
## **Proyecto TERRA-FIRE (`Work/explainable_ai_workshop.py` & `src/build_activity10_docx.py`)**
**Materia:** Ciencia de Datos (`LITD9A`) — Universidad Tecnológica El Retoño (UTR)  
**Profesor:** Dr. Sergio Valadez Godínez  
**Autores:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
**Fecha:** 24 de noviembre de 2026

---

> [!note] Propósito de este Manual Técnico
> Esta guía técnica en español documenta con rigor de ingeniería cada componente de la **Actividad 10 (Explainable AI Workshop)**: (1) la **arquitectura de explicabilidad post-hoc estrictamente sin re-entrenamiento** cargando los artefactos congelados de `models/` sin fuga de datos, (2) el **desglose función por función** de [`Work/explainable_ai_workshop.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py) (espejado en [`src/explainable_ai_workshop.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/explainable_ai_workshop.py)) explicando los fundamentos internos de `shap.KernelExplainer` y `LimeTabularExplainer` junto con los generadores de las figuras `fig41`–`fig44`, (3) la **tubería de conversión `.docx` con fórmulas nativas OMML (`<m:oMath>`) y tablas adaptadas** en [`src/build_activity10_docx.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/build_activity10_docx.py), y (4) una **Guía de Defensa Técnica** orientada a responder preguntas críticas de evaluación.

---

## 1. Arquitectura del Pipeline de Explicabilidad (Sin Re-entrenamiento ni Fuga de Datos)

La regla cardinal de la Actividad 10 prohíbe entrenar modelos nuevos, ajustar hiperparámetros o intentar mejorar la exactitud predictiva. Por ello, el pipeline XAI opera como una **capa de auditoría de solo lectura (*read-only post-hoc wrapper*)** sobre los artefactos ya validados en las Actividades 7, 8 y 9:

```mermaid
flowchart TD
    A["1. Lectura Inmutable (Solo Lectura)\nterra_fire_spatiotemporal_matrix_v1.parquet\n18,275 filas × 22 columnas | 876 igniciones (4.79%)"] --> B["2. Reconstrucción Exacta Partición 80/20 (seed=42)\n• X_train_raw: 14,620 filas (701 fuegos)\n• X_test_raw: 3,655 filas (175 fuegos)"]
    B --> C["3. Carga Congelada de Artefactos (Cero Re-entrenamiento)\n• models/mlp_ann_model.pkl (MLP 64×32, StandardScaler, PCA 3D)\n• models/kmeans_segmentation_model.pkl (Regímenes C0–C3)\n• models/deep_dnn_model.pt (Auditoría cruzada DL-1)"]
    C --> D["4. Transformación sin Fuga (.transform() únicamente)\nX_train_scaled = scaler.transform(X_train_raw)\nX_test_scaled  = scaler.transform(X_test_raw)\nVerificación 100% paridad: ROC-AUC = 0.9049, F1 = 0.3974"]
    D --> E["5. Motor SHAP (shap.KernelExplainer)\n• Fondo determinista: shap.kmeans(X_train_scaled, 50)\n• Global N_SHAP=300 estratificado + 4 Casos Locales\n• Exacto PCA 3D (2^3=8) + Cruzado DeepWildfireDNN"]
    D --> F["6. Motor LIME (LimeTabularExplainer)\n• Muestreo continuo centrado en instancia (kernel_width=1.5)\n• 4 Casos (TP, TN, FP, FN; 5,000 perturbaciones)\n• Auditoría agregada N=60 -> Spearman rho = 0.9091"]
    E & F --> G["7. Exportación Sincronizada (Work/ + Repositorio)\n• activity10_xai_summary.json (models/ y Work/)\n• Figuras 300 DPI fig41–fig44 (Work/figures/ y reports/figures/)"]
```

### ¿Cómo se garantiza cero fuga de datos (*Zero Data Leakage*) y fidelidad exacta?
1. **Nunca se vuelve a llamar `.fit()` sobre el escalador ni sobre el clasificador:** Tanto `scaler = mlp_bundle["scaler"]` como `model_12d = mlp_bundle["benchmark_model_orig12"]` se cargan directamente de `models/mlp_ann_model.pkl` y únicamente ejecutan `.transform()` y `.predict_proba()`.
2. **Resumen de fondo estrictamente sobre entrenamiento:** Tanto `shap.kmeans(X_train_scaled, 50)` como el objeto `LimeTabularExplainer(training_data=X_train_scaled, ...)` se calibran exclusivamente sobre la distribución de entrenamiento ($14,620$ registros), mientras que todas las explicaciones SHAP y LIME se evalúan sobre el conjunto de prueba fuera de muestra (`X_test_scaled`, $3,655$ registros).
3. **Verificación de paridad automática:** Antes de correr XAI, el script recalcula `roc_auc_score`, `average_precision_score`, `f1_score` y `accuracy_score` sobre `X_test_scaled`, comprobando exactitud idéntica a la Actividad 7 ($\text{ROC-AUC} = 0.9049$, $\text{PR-AUC} = 0.2839$, $\text{Accuracy} = 92.45\%$ con $\tau^* = 0.615$).
4. **Nota metodológica sobre Grad-CAM / Visión por Computadora:** Al operar sobre un *feature store* tabular espaciotemporal con índices satelitales pre-extraídos (`ndmi`, `elevation_m`, `slope_deg`), no existen mapas de activación espaciales 2D; SHAP y LIME atribuyen directamente sobre las 12 variables físicas estandarizadas.

---

## 2. Desglose Función por Función de `Work/explainable_ai_workshop.py`

A continuación se detalla cada clase y función del motor XAI [`Work/explainable_ai_workshop.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py) (idéntico a [`src/explainable_ai_workshop.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/explainable_ai_workshop.py)):

### 2.1 `DeepWildfireDNN(nn.Module)` y `save_figure(fig, filename)`
- **Ubicación:** [Líneas 164–205](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L164-L205)
- **Propósito:** `DeepWildfireDNN` replica exactamente la topología de la red DL-1 de la Actividad 9 únicamente para cargar sus pesos serializados (`models/deep_dnn_model.pt`) en modo `.eval()` sin re-entrenar y auditar si una arquitectura profunda aprende la misma jerarquía SHAP que la MLP de Actividad 7. `save_figure` guarda cada gráfica a **300 DPI** simultáneamente en `reports/figures/` y `Work/figures/`.
- **Args:** `input_dim (int = 12)` para la clase; `fig (matplotlib.figure.Figure)`, `filename (str)` para `save_figure`.
- **Returns:** *Logits* crudos (`torch.Tensor`) en `forward`; escribe archivos PNG a disco y libera memoria con `plt.close(fig)`.

### 2.2 `load_immutable_dataset_and_models()`
- **Ubicación:** [Líneas 210–372](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L210-L372)
- **Propósito:** Cargar `terra_fire_spatiotemporal_matrix_v1.parquet` en modo solo lectura, reconstruir la partición estratificada 80/20 (`random_state=42`), cargar los bundles congelados de Actividad 7 (`mlp_ann_model.pkl`), Actividad 8 (`kmeans_segmentation_model.pkl`) y Actividad 9 (`deep_dnn_model.pt`), aplicar los transformadores persistidos (`.transform()`), verificar paridad de métricas y construir `test_meta` (DataFrame enriquecido con probabilidades, coordenadas PCA y etiqueta de clúster $C_0$–$C_3$).
- **Args:** Ninguno (resuelve rutas dinámicamente desde `PROJECT_ROOT`).
- **Returns:** Diccionario `bundle` con los modelos congelados, `scaler`, `pca_3d`, matrices crudas/estandarizadas/PCA (`X_train_scaled`, `X_test_scaled`, `X_test_pca`), `y_train`, `y_test`, `test_meta`, umbrales (`tau_opt_12d = 0.615`, `tau_sens_12d = 0.601`), importancia por permutación de Actividad 7 y métricas verificadas (`verified_metrics`).

### 2.3 `select_four_audit_cases(bundle)`
- **Ubicación:** [Líneas 377–501](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L377-L501)
- **Propósito:** Seleccionar de manera determinista **4 observaciones reales fuera de muestra** del conjunto de prueba (`N_test = 3,655`) cubriendo casos típicos y casos críticos de error/incertidumbre:
  - **Case 1 (Rep. True Positive):** `AGS_V14 @ 2023-06-03` (Cuadrante IV, Cluster 2, $y=1, \hat{p}=0.9675$).
  - **Case 2 (Rep. True Negative):** `AGS_V16 @ 2024-10-28` (*Bosque de Pino*, Cluster 1 Sierra Fría, $y=0, \hat{p} \approx 0.0000$).
  - **Case 3 (Critical False Positive):** `AGS_V19 @ 2023-06-20` (Cluster 2 calor extremo sin chispa humana, $y=0, \hat{p}=0.9846$).
  - **Case 4 (Critical False Negative / Borderline):** `AGS_V14 @ 2023-01-01` (Cluster 0 pasto curado de invierno, $y=1, \hat{p}=0.4152 < \tau^*=0.615$).
- **Args:** `bundle (dict)`.
- **Returns:** Lista de 4 diccionarios estructurados con metadatos espaciotemporales, valores físicos crudos (`raw_features`) y puntajes Z (`scaled_features`).

### 2.4 `run_shap_analysis(bundle, cases, n_shap=300, nsamples_global=250, nsamples_local=600)`
- **Ubicación:** [Líneas 506–741](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L506-L741)
- **Propósito:** Ejecutar explicabilidad global y local basada en valores de Shapley mediante `shap.KernelExplainer`, además de dos auditorías auxiliares (SHAP exacto en MLP PCA 3D y concordancia cruzada contra `DeepWildfireDNN`).
- **Funcionamiento interno:**
  1. **Compresión de fondo (`shap.kmeans`):** Resume los $14,620$ vectores de entrenamiento en $K = 50$ centroides ponderados (`background_50`), acelerando drásticamente la estimación de expectativas marginales $f_S(\mathbf{x}_S)$ y obteniendo el valor base $\phi_0 = 0.15341$.
  2. **Muestreo estratificado del conjunto de evaluación:** Selecciona $N_{\text{SHAP}} = 300$ registros de prueba estratificados conjuntamente por `(cluster_id, fire_ignition_48h)` para representar fielmente los 4 regímenes ecológicos y ambas clases.
  3. **Regresión lineal ponderada por núcleo de Shapley:** Para cada instancia evalúa `nsamples_global = 250` coaliciones (`600` en los 4 casos locales) ponderadas por el kernel combinatorio de Lundberg & Lee (2017), resolviendo exactamente $\phi_0 + \sum_{j=1}^{12} \phi_j = \hat{f}(\mathbf{x})$ con un error máximo verificado de **$2.16 \times 10^{-15}$**.
  4. **Estadísticas globales y por régimen:** Calcula $\mathbb{E}[|\phi_j|]$, participación porcentual, polaridad direccional $\rho(x_j, \phi_j)$, medias en fuegos reales vs. días base, medias firmadas por clúster (`regime_shap`), SHAP exacto ($2^3=8$ coaliciones) para la MLP en PCA 3D (`PC1` $+0.958$, `PC2` $-0.919$, `PC3` $-0.818$) y concordancia MLP vs. `DeepWildfireDNN` ($\rho = 0.7552, p = 0.0045$).
- **Args:** `bundle (dict)`, `cases (list)`, `n_shap (int = 300)`, `nsamples_global (int = 250)`, `nsamples_local (int = 600)`.
- **Returns:** Diccionario `shap_res` con `expected_value`, matrices `shap_values_300` $(300 \times 12)$ y `shap_values_cases` $(4 \times 12)$, `global_ranking`, `regime_shap`, `pca3_shap`, `dl_crossref_shap` y métricas de error de aditividad.

### 2.5 `run_lime_analysis(bundle, cases, shap_res, n_lime_audit=60, num_samples=5000)`
- **Ubicación:** [Líneas 746–958](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L746-L958)
- **Propósito:** Generar explicaciones sustitutas lineales locales con `LimeTabularExplainer` para los 4 casos de auditoría y ejecutar una validación estadística agregada sobre $N = 60$ observaciones estratificadas para cuantificar la consistencia SHAP vs. LIME.
- **Funcionamiento interno:**
  1. **Perturbación continua centrada en la instancia:** Configura `discretize_continuous=False`, `sample_around_instance=True` y `kernel_width=1.5` sobre `X_train_scaled`, evitando cortes artificiales por cuartiles que generan puntos físicamente imposibles cuando existen variables colineales ($\text{Max VIF} = 80.05$).
  2. **Ponderación exponencial y ajuste Ridge local:** Genera `5,000` vecinos perturbados alrededor de $\mathbf{x}_i$, consulta `model_12d.predict_proba`, pondera cada vecino mediante el núcleo exponencial $\pi_{\mathbf{x}}(\mathbf{z}) = \exp(-D(\mathbf{x}, \mathbf{z})^2 / \sigma^2)$ y ajusta un modelo lineal local reportando tanto la pendiente $w_j$ como la contribución aditiva local $c_j = w_j \cdot z_{ij}$ y la fidelidad local $R^2$ (`exp.score`).
  3. **Auditoría cruzada ($N = 60$):** Agrega $|w_j \cdot z_{ij}|$ sobre 60 instancias (25% igniciones / 75% base) y calcula Spearman $\rho$ y Kendall $\tau$ frente a SHAP Global ($\rho = 0.9091, p = 4.19 \times 10^{-5}$; $\tau = 0.7576$), frente a SHAP emparejado ($\rho = 0.8671$), y frente a Permutation Importance de Actividad 7 ($\rho = 0.9091$), además de la distribución de fidelidad local ($\text{Media } R^2 = 0.2858$, $\text{Mediana } \rho_{\text{local}} = +0.7303$).
- **Args:** `bundle (dict)`, `cases (list)`, `shap_res (dict)`, `n_lime_audit (int = 60)`, `num_samples (int = 5000)`.
- **Returns:** Diccionario `lime_res` con los 4 casos enriquecidos (`cases`), pesos globales agregados (`lime_mean_abs`, `lime_ranks`) y `consistency_metrics`.

### 2.6 Generadores Visuales del Tablero XAI (`plot_fig41`–`plot_fig44`) y `run_all_xai_workshop()`
- **Ubicación:** [Líneas 963–1585](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/explainable_ai_workshop.py#L963-L1585)
- **Funciones:**
  - `plot_fig41_shap_global(bundle, shap_res)` $\to$ `fig41_xai_shap_global_summary_and_bar.png`: Panel doble con barras de importancia $\mathbb{E}[|\phi_j|]$ codificadas por polaridad y diagrama *Beeswarm* con dispersión consciente de densidad.
  - `_draw_waterfall_panel(...)` y `plot_fig42_shap_waterfall_and_dependence(bundle, shap_res, lime_res)` $\to$ `fig42_xai_shap_local_waterfall_and_dependence.png`: Cuadrícula $2 \times 2$ comparando cascadas (*Waterfalls*) SHAP de Caso 1 (TP) vs. Caso 4 (FN) y gráficas de dependencia no lineal (`dist_agri_m × vpd_max_kpa` y `temp_2m_max_c × ndmi`) con curvas de media condicional.
  - `plot_fig43_lime_4cases(bundle, lime_res)` $\to$ `fig43_xai_lime_local_explanations_4cases.png`: Cuadrícula $2 \times 2$ de barras LIME ($w_j \cdot z_{ij}$) para TP, TN, FP y FN con etiquetas físicas legibles, $\hat{p}$, $\hat{g}$, $R^2$ y $\rho_{\text{SHAP}}$.
  - `plot_fig44_consistency_and_regime_audit(bundle, shap_res, lime_res)` $\to$ `fig44_xai_shap_vs_lime_consistency_and_trust.png`: Comparativa de barras normalizadas (SHAP vs. LIME vs. Permutation Importance) + mapa de calor de SHAP firmado promedio $\mathbb{E}[\phi_j \mid \text{Cluster}]$ sobre los 4 regímenes de Actividad 8.
  - `run_all_xai_workshop()`: Orquestador maestro que ejecuta todo el flujo y exporta `models/activity10_xai_summary.json` y `Work/activity10_xai_summary.json`.

---

## 3. Conversión `.docx` con Fórmulas Nativas (OMML) y Tablas Adaptadas (`src/build_activity10_docx.py`)

El script [`src/build_activity10_docx.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/build_activity10_docx.py) transforma automáticamente [`reports/Activity 10. Explainable AI Workshop.md`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/reports/Activity%2010.%20Explainable%20AI%20Workshop.md) en el entregable oficial [`Work/Activity 10. Explainable AI Workshop.docx`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/Activity%2010.%20Explainable%20AI%20Workshop.docx), convirtiendo **cada fórmula matemática** en una ecuación nativa editable de Microsoft Word (**OMML — Office Math Markup Language**) y adaptando **las 8 matrices de entregables** a tablas estilizadas corporativas:

```mermaid
flowchart LR
    A["LaTeX en Markdown\nInline: $ ... $\nBloque: $$ ... $$"] --> B["1. sanitize_latex_for_omml()\nNormaliza \\mathbb, \\boldsymbol,\n\\arg\\min, \\setminus, \\mathcal"]
    B --> C["2. latex2mathml.converter.convert()\nTraduce LaTeX a árbol\nestándar W3C MathML"]
    C --> D["3. mathml2omml.convert()\nConvierte MathML a XML\nnativo <m:oMath>...</m:oMath>"]
    D --> E["4. Inyección OOXML + lxml\nNamespaces xmlns:m y xmlns:w;\n<m:oMathPara> para bloques centrados"]
    E --> F["5. Inserción en python-docx\nparagraph._p.append(omath_el)\n(párrafos, listas, callouts y tablas)"]
    F --> G["6. verify_docx_omml_integrity()\nAuditoría XPath en word/document.xml\nAsserts: <m:oMath> > 0 y 0 fugas '$'"]
```

### Componentes Clave de `src/build_activity10_docx.py`
1. **`sanitize_latex_for_omml(latex_str)`:** Normaliza operadores matemáticos específicos de XAI (`\arg\min \to \mathrm{argmin}`, `\setminus \to \backslash`, `\mathbb{E} \to \mathrm{E}`, `\mathcal{L} \to L`) para asegurar conversión limpia sin pérdida de estructura en `latex2mathml` + `mathml2omml`.
2. **`latex_to_omml_element(latex_str, display=False)`:** Genera el nodo binario XML `<m:oMath>` (o `<m:oMathPara>` centrado para ecuaciones de bloque como el valor coalicional de Shapley, la descomposición aditiva SHAP, la optimización sustituta de LIME, el kernel exponencial de proximidad y Spearman $\rho$).
3. **`render_markdown_table(doc, table_lines)` y `add_formatted_text_with_math(...)`:** Adapta todas las tablas GFM (incluidas las **8 Matrices de Entregables** de la rúbrica) con encabezado azul marino UTR (`#1B365D`), repetición automática de encabezados en salto de página (`w:tblHeader`), protección contra cortes de fila (`w:cantSplit`), relleno alternado (`#F4F6F9`), soporte para saltos `<br>` y **ecuaciones OMML nativas dentro de las celdas**.
4. **`verify_docx_omml_integrity(docx_path)`:** Auditoría XML obligatoria post-compilación que abre el archivo `.docx` como archivo ZIP, parsea `word/document.xml` con `lxml` y verifica programáticamente: (a) presencia de cientos de nodos `<m:oMath>` y bloques `<m:oMathPara>`, (b) incrustación física de las 4 imágenes `fig41`–`fig44` en `word/media/`, y (c) **exactamente cero delimitadores `$` residuales** en cualquier nodo de texto `<w:t>`.

---

## 4. Guía de Defensa Técnica (Preguntas Frecuentes ante Evaluación)

### ❓ Pregunta 1: *"¿Por qué `dist_roads_m` muestra polaridad positiva en SHAP ($\rho = +0.573$) si en la Actividad 5 tenía correlación negativa con incendios ($\rho = -0.2063$)?"*
- **Respuesta:** *"Esa es precisamente una de las aportaciones más valiosas de auditar un modelo caja negra con XAI. En el espacio físico de 12 dimensiones, `dist_agri_m` y `dist_roads_m` presentan multicolinealidad severa ($\text{VIF} > 40$, $r \approx 0.97$). La red MLP absorbe el efecto masivo de proximidad humana en `dist_agri_m` ($\rho = -0.960$, llegando hasta $-0.452$ en Sierra Fría) y utiliza `dist_roads_m` como un contrapeso matemático (*suppressor variable*) para evitar sobresaturación en zonas remotas. Confirmamos esta hipótesis al calcular SHAP exacto en la MLP del espacio **PCA 3D ortogonal ($\text{VIF} = 1.00$)**, donde la inversión desaparece al $100\%$ (`PC1` $+0.958$, `PC2` $-0.919$, `PC3` $-0.818$). Por ello recomendamos sumar ambas contribuciones espaciales ($\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$) en la interfaz final de usuario."*

### ❓ Pregunta 2: *"¿Por qué el $R^2$ local de LIME promedia $0.286$ y aun así clasifican el proyecto como `EXPLAINABLE AND READY`?"*
- **Respuesta:** *"Porque LIME ajusta un hiperplano lineal local sobre un vecindario gaussiano amplio (`kernel_width = 1.5`) alrededor de una red neuronal con salida sigmoide altamente no lineal: en observaciones saturadas cerca de $\hat{p} = 0.97$ (Caso 1) o $\hat{p} = 0.00$ (Caso 2), una aproximación lineal plana no puede copiar exactamente la curvatura de la sigmoide ($R^2 \approx 0.16–0.25$), mientras que en la zona de transición lineal (Caso 4, $\hat{p} = 0.415$) sube a $R^2 = 0.345$. Aun así, LIME recupera casi el mismo orden global que SHAP (**Spearman $\rho = 0.9091, p = 4.19 \times 10^{-5}$**) y fuerte concordancia local firmada (**mediana $\rho = +0.7303$**). Reportar esta limitación honestamente demuestra por qué **SHAP (aditividad exacta con error $2.16 \times 10^{-15}$) es el motor principal de explicabilidad** y LIME su verificación direccional complementaria."*

### ❓ Pregunta 3: *"¿Qué aprendimos del Caso 3 (Falso Positivo) y del Caso 4 (Falso Negativo) para la operación real en Aguascalientes?"*
- **Respuesta:** *"El Caso 3 (`AGS_V19 @ 2023-06-20`, $y=0, \hat{p}=0.985$) demuestra que la alerta no fue un error arbitrario: había $34.3^\circ\text{C}$, $9\%$ de humedad relativa, $3.87\text{ kPa}$ de VPD y $420\text{ m}$ a parcelas agrícolas; simplemente no hubo una chispa humana ese día. Eso valida que el modelo mide **susceptibilidad física real**. En cambio, el Caso 4 (`AGS_V14 @ 2023-01-01`, $y=1, \hat{p}=0.415 < \tau^*=0.615$) reveló un punto ciego accionable: en invierno con pasto curado (`NDMI = -0.062`) cerca de parcelas (`350 m`), un VPD bajo (`1.07 kPa`, SHAP `-0.101`) frenó la alerta bajo el umbral global; gracias a XAI propusimos un **nivel de vigilancia preventivo ($\hat{p} \ge 0.35$) en Cluster 0 cuando `NDMI < 0`**."*
