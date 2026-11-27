---
title: "Guía de Arquitectura, Código y Generación DOCX Nativo — Actividad 9 (Deep Learning Innovation Lab)"
project: "TERRA-FIRE"
subject: "Data Science (LITD9A)"
institution: "Universidad Tecnológica El Retoño"
authors:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-11-23"
---

# 🛠️ Guía de Arquitectura, Código y Generación DOCX Nativo — Actividad 9
## **Proyecto TERRA-FIRE (`src/deep_learning_innovation_lab.py` & `src/build_activity9_docx.py`)**
**Materia:** Ciencia de Datos (`LITD9A`) — Universidad Tecnológica El Retoño (UTR)  
**Profesor:** Dr. Sergio Valadez Godínez  
**Autores:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
**Fecha:** 23 de noviembre de 2026

---

> [!note] Propósito de este Documento Técnico
> Este manual técnico en español desglosa con rigor de ingeniería cada etapa de la **Actividad 9 (Deep Learning Innovation Lab)**: (1) el flujo determinista de matrices tabulares ($\mathbb{R}^{12}$) y tensores secuenciales causales ($\mathbb{R}^{7 \times 12}$) sin fuga de datos (*zero data leakage*), (2) la explicación función por función del motor en PyTorch [`src/deep_learning_innovation_lab.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py), (3) el motor de construcción de documentos Microsoft Word con **ecuaciones matemáticas nativas OMML (`<m:oMath>`)** [`src/build_activity9_docx.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/build_activity9_docx.py), y (4) una **Guía de Defensa Técnica** para responder preguntas críticas sobre Deep Learning vs. Machine Learning clásico.

---

## 1. Arquitectura General y Flujo de Tensores Sin Fuga de Datos (*Zero Data Leakage*)

A diferencia de proyectos de visión por computadora que consumen imágenes RGB en 2D, el conjunto de datos inmutable [`data/processed/terra_fire_spatiotemporal_matrix_v1.parquet`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/data/processed/terra_fire_spatiotemporal_matrix_v1.parquet) ($N = 18,275\text{ filas} \times 22\text{ columnas}$) es una **matriz espaciotemporal estructurada** compuesta por $25$ nodos de monitoreo (`AGS_V01` a `AGS_V25`) medidos diariamente durante $731$ días consecutivos (`2023-01-01` a `2024-12-31`). Por ello, una CNN 2D de clasificación de imágenes no aplica; la innovación real de Deep Learning consiste en comparar:
1. **Modelo DL-1 (`DeepWildfireDNN`):** Red Neuronal Profunda tabular de 4 capas ocultas ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$) con conexiones residuales, `BatchNorm1d`, activación `SiLU` y `Dropout(p=0.25)`.
2. **Modelo DL-2 (`TemporalWildfire1DCNN`):** Red Convolucional 1D espaciotemporal que opera sobre **ventanas causales deslizantes de 7 días** ($\mathbf{X}_i \in \mathbb{R}^{7 \times 12}$, transpuestas a formato *channels-first* $(12, 7)$ para `nn.Conv1d`).

```mermaid
flowchart TD
    A["1. Lectura Inmutable (Solo Lectura)\nterra_fire_spatiotemporal_matrix_v1.parquet\n18,275 filas × 22 columnas | 876 incendios (4.79%)"] --> B["2. Partición Estratificada Exacta de Actividad 7 (80/20, seed=42)\n• Train Total: 14,620 filas (701 fuegos)\n• Holdout Test Intacto: 3,655 filas (175 fuegos)"]
    B --> C["3. Ajuste Estricto de Preprocesadores SOLO en X_train (14,620)\n• StandardScaler.fit_transform(X_train_raw)\n• PCA(n_components=3).fit_transform(X_train_12) [87.87% Var]\n(X_test nunca participa en el ajuste)"]
    C --> D["4. Sub-partición Interna Estratificada (85% / 15% sobre Train)\n• Inner Train: 12,427 filas (596 fuegos)\n• Validación (Early Stopping + Umbral τ*): 2,193 filas (105 fuegos)"]
    C --> E["5. Construcción de Tensores Causales de 7 Días (N × 12 × 7)\nAgrupado por voxel_id y ordenado cronológicamente por timestamp\n• Ventana S_{v,t} = [z_{v,t-6}, ..., z_{v,t}] (solo covariables pasadas/presentes)\n• Relleno causal por replicación de borde para t < 6 (cero fuga futura)"]
    D & E --> F["6. Entrenamiento PyTorch (AdamW + CosineAnnealingLR + FocalWeightedBCE)\n• DL-1 DeepWildfireDNN (23,265 params) -> models/deep_dnn_model.pt (200.9 KB)\n• DL-2 TemporalWildfire1DCNN (21,793 params) -> models/temporal_1d_cnn_model.pt (97.1 KB)"]
    F --> G["7. Evaluación Fuera de Muestra (N_test = 3,655) + Auditoría Cronológica\n• models/activity9_dl_metrics_summary.json\n• Figuras 300 DPI: fig38, fig39, fig40 en reports/figures/ y Work/figures/"]
```

### ¿Cómo se garantiza estrictamente el *Zero Data Leakage* en ambos formatos de entrada?
1. **Estandarización ciega:** `StandardScaler` aprende $\boldsymbol{\mu}_{\text{train}}$ y $\boldsymbol{\sigma}_{\text{train}}$ exclusivamente con los $14,620$ registros de entrenamiento; validación y prueba solo ejecutan `.transform()`.
2. **Validación separada del conjunto de prueba:** El *Early Stopping*, el *CosineAnnealingLR* y la búsqueda de umbrales ($\tau^*$ y $\tau_{\text{sens}}$) se realizan exclusivamente sobre el conjunto interno de validación ($N_{\text{val}} = 2,193$). El conjunto de prueba ($N_{\text{test}} = 3,655$) permanece completamente intocado hasta la evaluación final.
3. **Causalidad estricta en ventanas de 7 días:** Cada tensor $\mathbf{X}_{v,t}$ contiene únicamente características meteorológicas y biofísicas estandarizadas de los días $t-6, \dots, t$ del mismo nodo `voxel_id` (jamás días futuros $t+1$ ni etiquetas históricas $y_{v,t-k}$). Además, el script ejecuta una **Auditoría Cronológica por Bloques** (`cutoff_date = 2024-08-07`, cero superposición de días adyacentes) para cuantificar honestamente la sensibilidad ante cambios estacionales futuros.

---

## 2. Desglose Función por Función de `src/deep_learning_innovation_lab.py`

A continuación se documenta cada clase y función del motor de Deep Learning [`src/deep_learning_innovation_lab.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py):

### 2.1 `set_deterministic_seed(seed=42)`, `get_device()` y `load_dataset(parquet_path)`
- **Ubicación:** [Líneas 108–133](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L108-L133)
- **Propósito:** Garantizar reproducibilidad bit-a-bit (`random`, `numpy`, `torch`), detectar hardware (`cuda` o `cpu` — ejecutado en `PyTorch 2.15.0+cpu`) y cargar `terra_fire_spatiotemporal_matrix_v1.parquet` en modo estrictamente de solo lectura.
- **Parámetros (`Args`):** `seed (int = 42)`, `parquet_path (str)`.
- **Retorno (`Returns`):** `torch.device` y `pd.DataFrame` ($18,275 \times 22$) con `timestamp` normalizado a `datetime64[ns]`.

### 2.2 `prepare_spatiotemporal_datasets(df, seq_len=7, test_size=0.20, val_fraction=0.15)`
- **Ubicación:** [Líneas 145–301](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L145-L301)
- **Propósito:** Ejecutar la partición estratificada 80/20 idéntica a la Actividad 7 (`random_state=42`), ajustar `StandardScaler` y `PCA(n_components=3)` estrictamente en entrenamiento, subdividir internamente `Train` ($12,427$) y `Val` ($2,193$), construir los tensores causales de 7 días `(N, 12, 7)` agrupados por `voxel_id` y construir el corte auxiliar cronológico (`2024-08-07`).
- **Parámetros (`Args`):** `df (pd.DataFrame)`, `seq_len (int = 7)`, `test_size (float = 0.20)`, `val_fraction (float = 0.15)`.
- **Retorno (`Returns`):** Diccionario estructurado con matrices tabulares (`X_tr_12`, `X_val_12`, `X_test_12`, `X_tr_pca3`, `X_val_pca3`, `X_test_pca3`), tensores secuenciales (`X_tr_seq`, `X_val_seq`, `X_test_seq`), etiquetas (`y_tr`, `y_val`, `y_test`), transformadores (`scaler`, `pca`), el sub-diccionario `chrono` y estadísticas `summary`.

### 2.3 Clase `DeepWildfireDNN(nn.Module)` — Modelo DL-1 (DNN Residual/Regularizada)
- **Ubicación:** [Líneas 309–361](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L309-L361)
- **Propósito:** Implementar la red neuronal profunda tabular de 4 capas ocultas ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$, **$23,265$ parámetros** en 12D y $22,113$ en PCA 3D).
- **Arquitectura de Capas:**
  - `fc1(D→128) + bn1 + SiLU + Dropout(0.25)`
  - `fc2(128→64) + skip12(128→64) + bn2 + SiLU + Dropout(0.25)` (conexión residual lineal)
  - `fc3(64→32) + skip23(64→32) + bn3 + SiLU + Dropout(0.25)` (conexión residual lineal)
  - `fc4(32→16) + bn4 + SiLU` (cuello de botella latente 16D extraíble vía `extract_embedding(x)`)
  - `Dropout(0.15) + head(16→1)` (devuelve *logits* crudos para estabilidad numérica con `BCEWithLogitsLoss`).
- **¿Por qué `SiLU` + `BatchNorm1d` + `Dropout(0.25)`?** `SiLU` ($x \cdot \sigma(x)$) evita neuronas muertas en variables estandarizadas negativas; `BatchNorm1d` estabiliza las escalas internas por mini-lote; `Dropout(0.25)` impide la co-adaptación de neuronas en datos tabulares de tamaño moderado ($12,427$ filas).

### 2.4 Clase `TemporalWildfire1DCNN(nn.Module)` — Modelo DL-2 (1D-CNN Espaciotemporal)
- **Ubicación:** [Líneas 364–413](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L364-L413)
- **Propósito:** Extraer automáticamente patrones temporales multidiarios (rampas de calor, acumulación de `vpd_max_kpa`, caída de `rh_2m_min_pct` y sequía sostenida en 7 días) con solo **$21,793$ parámetros** ($97.1\text{ KB}$ en disco).
- **Arquitectura de Capas:**
  - `conv1(12→64, kernel_size=3, padding=1) + bn1 + ReLU + Dropout(0.20)`
  - `conv2(64→64, kernel_size=3, padding=1) + bn2 + skip(h1) + ReLU + Dropout(0.20)`
  - `conv3(64→32, kernel_size=3, padding=1) + bn3 + ReLU`
  - `AdaptiveMaxPool1d(1)` (*Global Max Pooling* temporal que selecciona el impulso de riesgo más intenso dentro de la ventana de 7 días $\to \mathbb{R}^{32}$)
  - `fc_latent(32→16) + bn_latent + ReLU` (representación latente 16D extraíble con `extract_embedding(x)`) $\to$ `Dropout(0.25) + head(16→1)`.

### 2.5 Clase `FocalWeightedBCELoss(nn.Module)`
- **Ubicación:** [Líneas 416–439](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L416-L439)
- **Propósito:** Resolver el desbalance severo ($4.79\%$ igniciones, razón $1 : 19.86$) sin duplicar artificialmente filas de entrenamiento.
- **Funcionamiento Matemático:** Calcula la entropía cruzada binaria ponderada (`pos_weight = 5.0`) con estabilidad `log-sum-exp` vía `F.binary_cross_entropy_with_logits` y la multiplica por el factor modulador focal $(1 - p_t)^{\gamma}$ ($\gamma = 1.0$), reduciendo el peso de los miles de días invernales o monzónicos fáciles ($y=0$) y concentrando los gradientes en las transiciones críticas hacia ignición.

### 2.6 `train_deep_model(...)`, `predict_model(...)` y `evaluate_predictions(...)`
- **Ubicación:** [Líneas 442–718](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L442-L718)
- **Propósito:** Orquestar el ciclo completo de entrenamiento por épocas con `AdamW`, decaimiento cosenoidal (`CosineAnnealingLR`), recorte de norma de gradiente (`clip_grad_norm_(max_norm=2.0)`), parada temprana con guarda de calentamiento (*Early Stopping* monitoreando $0.60\cdot\text{PR-AUC}_{\text{val}} + 0.40\cdot\text{ROC-AUC}_{\text{val}}$ tras `min_epochs` para evitar disparos prematuros por ruido de inicialización de `BatchNorm`), restauración automática de los mejores pesos de validación, calibración de umbrales ($\tau^*$ y $\tau_{\text{sens}}$) sobre `X_val` y medición exacta de latencia de inferencia (`inf_time_ms` e `inf_per_sample_us`).
- **Resultados Verificados en Holdout Test ($N = 3,655$):**
  - `DL-1 (Deep DNN, 12D)`: $\text{ROC-AUC} = 0.8871$, $\text{PR-AUC} = 0.2666$, $\text{Acc} = 93.87\%$ ($\tau^*=0.605$) / $\text{F1} = 0.3502$ ($\tau=0.500$), inferencia $8.88\text{ ms}$.
  - `DL-2 (Temporal 1D-CNN, 7d×12D)`: **$\text{ROC-AUC} = 0.9296$**, **$\text{PR-AUC} = 0.3495$ ($+23.1\%$ sobre Act. 7 MLP)**, **$\text{F1} = 0.4324$**, **$\text{Recall} = 77.71\%$** ($\tau=0.500$) y **$82.29\%$** ($\tau_{\text{sens}}=0.454$), inferencia $16.17\text{ ms}$.

### 2.7 `compute_latent_separability(...)`, `run_chronological_audit(...)` y Generadores Visuales (`plot_fig38`–`plot_fig40`)
- **Ubicación:** [Líneas 721–1215](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/deep_learning_innovation_lab.py#L721-L1215)
- **Propósito:**
  - `compute_latent_separability`: Proyecta las representaciones latentes de 16 dimensiones (`extract_embedding`) a 2D con PCA y calcula la separación de clases mediante el tamaño de efecto $d$ de Cohen (`DL-1: d = +1.0841`; **`DL-2: d = +1.3487`**).
  - `run_chronological_audit`: Evalúa ambos modelos bajo un corte temporal estricto (`cutoff_date = 2024-08-07`, cero días adyacentes compartidos) para auditar robustez ante cambios estacionales futuros.
  - `plot_fig38_training_history`, `plot_fig39_confusion_and_roc_pr`, `plot_fig40_representation_and_benchmark`: Exportan las tres figuras a 300 DPI sincronizadas simultáneamente en `reports/figures/` y `Work/figures/`.

---

## 3. Explicación del Motor de Generación `.docx` con Ecuaciones Nativas (OMML)

El script [`src/build_activity9_docx.py`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/src/build_activity9_docx.py) convierte automáticamente el reporte oficial en Markdown ([`reports/Activity 9. Deep Learning Innovation Lab.md`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/reports/Activity%209.%20Deep%20Learning%20Innovation%20Lab.md)) en el documento profesional [`Work/Activity 9. Deep Learning Innovation Lab.docx`](file:///C:/Users/betan/OneDrive/Documents/Workspace/TERRA-FIRE/Work/Activity%209.%20Deep%20Learning%20Innovation%20Lab.docx), garantizando que **ninguna fórmula matemática quede como texto plano `$ ... $`**, sino como un **objeto de ecuación editable nativo de Microsoft Word (OMML — Office Math Markup Language)**.

### 3.1 Tubería de Transformación LaTeX $\to$ MathML $\to$ OMML (`<m:oMath>`)

```mermaid
flowchart LR
    A["Expresión LaTeX en Markdown\nInline: $ ... $\nDisplay: $$ ... $$"] --> B["1. sanitize_latex_for_omml()\nNormaliza \\mathbb{R}, \\boldsymbol, \\mathcal,\n\\quad, \\operatorname"]
    B --> C["2. latex2mathml.converter.convert()\nTraduce sintaxis LaTeX a árbol\nestándar W3C MathML (<math>...</math>)"]
    C --> D["3. mathml2omml.convert()\nTransforma MathML a etiquetas\nOffice Math (<m:oMath><m:f>...</m:oMath>)"]
    D --> E["4. Inyección de Namespaces OOXML + lxml\nAgrega xmlns:m y xmlns:w;\nenvuelve display en <m:oMathPara>"]
    E --> F["5. Inserción Directa en python-docx\nparagraph._p.append(omath_el)\n(en párrafos, listas, callouts y celdas de tablas)"]
    F --> G["6. verify_docx_omml_integrity()\nAbre el ZIP .docx, analiza word/document.xml\nAsserts: count(m:oMath) > 0 y 0 fugas '$' en w:t"]
```

### 3.2 Funciones Clave de `src/build_activity9_docx.py`
1. **`sanitize_latex_for_omml(latex_str)`:** Traduce macros avanzados de LaTeX (`\mathbb{R}`, `\boldsymbol`, `\mathcal`, `\implies`, `\quad`, `\%`) a equivalentes universales soportados por el motor MathML/OMML sin pérdida semántica.
2. **`latex_to_omml_element(latex_str, display=False)`:** Invoca `latex2mathml.converter.convert()` seguido de `mathml2omml.convert()`, inyecta los espacios de nombres OOXML obligatorios (`xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"` y `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"`), construye el nodo binario XML con `lxml.etree.fromstring()`, y envuelve ecuaciones centradas (`$$ ... $$`) en `<m:oMathPara>` para alineación profesional de bloque en Microsoft Word.
3. **`add_formatted_text_with_math(paragraph, text, ...)`:** Tokeniza cualquier cadena de texto (párrafos, encabezados, listas, cuadros de aviso y **celdas de todas las tablas**) separando expresiones `$ ... $` del texto normal, de modo que cada corrida de texto (`<w:r>`) conviva fluidamente con nodos `<m:oMath>` dentro del mismo párrafo `<w:p>` (soportando negritas, cursivas y fuente monoespaciada `Consolas` para nombres de código).
4. **`render_markdown_table(...)` y `add_cover_page(...)`:** Construye portada institucional UTR, encabezados repetibles en salto de página (`w:tblHeader`), prevención de cortes de fila (`w:cantSplit`), sombras alternas corporativas e incrustación centrada de `fig38`, `fig39` y `fig40` a $6.45\text{ pulgadas}$ de ancho.
5. **`verify_docx_omml_integrity(docx_path)`:** Auditoría automática post-generación que abre el archivo `.docx` como paquete ZIP, analiza `word/document.xml` vía XPath y verifica programáticamente que existan decenas de nodos nativos `<m:oMath>` y `<m:oMathPara>`, que estén incrustadas las 3 figuras en `word/media/`, y que existan **exactamente $0$ delimitadores `$` residuales** en todo el texto del documento.

---

## 4. Guía de Defensa Técnica (Preguntas Clave ante el Dr. Sergio Valadez Godínez)

### ❓ Pregunta 1: *"Si su dataset es tabular y no son imágenes, ¿por qué implementaron una Red Convolucional (CNN) y no se limitaron a una MLP?"*
- **Respuesta Fundamentada:**
  > *"Doctor, documentamos explícitamente que una CNN 2D de clasificación de imágenes no aplica porque `terra_fire_spatiotemporal_matrix_v1.parquet` contiene índices biofísicos y topográficos ya extraídos en columnas numéricas. Sin embargo, nuestro dataset sí posee una estructura **temporal continua**: 25 estaciones medidas diariamente durante 731 días consecutivos. La física de incendios forestales es acumulativa (el combustible vegetal se deshidrata durante varios días consecutivos de alto VPD y baja humedad). Por eso diseñamos una **1D-CNN Temporal (`TemporalWildfire1DCNN`)** que aplica filtros convolucionales unidimensionales $(f * g)(t)$ sobre ventanas causales de 7 días ($\mathbb{R}^{7 \times 12}$). El resultado validó la hipótesis: mientras que simplemente profundizar la MLP tabular estática (`DL-1`, 4 capas ocultas) no superó a la MLP superficial de la Actividad 7 ($\text{ROC-AUC } 0.8871$ vs. $0.9049$), la **1D-CNN Temporal (`DL-2`)** sí la superó contundentemente alcanzando **$\text{ROC-AUC} = 0.9296$**, **$\text{PR-AUC} = 0.3495$ ($+23.1\%$ relativo)** y **$\text{F1} = 0.4324$**."*

### ❓ Pregunta 2: *"¿Cuándo conviene realmente usar Deep Learning frente a Machine Learning clásico en datos tabulares y espaciotemporales?"*
- **Respuesta Fundamentada:**
  > *"Nuestros propios experimentos en la Actividad 9 ilustran exactamente la frontera científica descrita en la literatura (Grinsztajn et al., 2022):*
  > *1. **En datos tabulares estáticos de tamaño moderado ($N \approx 14,600$ filas, 12 variables sin estructura secuencial), Machine Learning clásico o una MLP ligera suele ser suficiente** — nuestra `DL-1 (Deep DNN, 23,265 parámetros)` obtuvo $\text{ROC-AUC} = 0.8871$, ligeramente por debajo de la `MLPClassifier (64×32, 2,945 parámetros)` de la Actividad 7 ($0.9049$), costando $6.7\times$ más tiempo de entrenamiento.*
  > *2. **Deep Learning sí genera valor tangible cuando existe estructura secuencial, espacial o multimodal** que los modelos tabulares estáticos ignoran: al estructurar los 7 días causales por estación y aplicar `Conv1d + GlobalMaxPool1d`, la **1D-CNN Temporal (`DL-2`)** redujo en **$-53.6\%$** los incendios no detectados ($84 \to 39$ falsos negativos), elevó la separación latente a **Cohen's $d = +1.35$** y pesó apenas **$97.1\text{ KB}$** con inferencia de **$16.17\text{ ms}$ en CPU**."*

### ❓ Pregunta 3: *"¿Por qué utilizaron Focal-Weighted Binary Cross-Entropy y cómo evitaron el sobreajuste (overfitting)?"*
- **Respuesta Fundamentada:**
  > *"Con solo $4.79\%$ de días con incendio ($1 : 19.86$), la entropía cruzada estándar hace que los gradientes queden dominados por los $95.21\%$ de días sin fuego. Con `FocalWeightedBCELoss(pos_weight=5.0, gamma=1.0)`, ponderamos $5\times$ la clase positiva y atenuamos los ejemplos negativos triviales mediante $(1 - p_t)^{\gamma}$, sin necesidad de duplicar filas artificialmente como hicimos en Scikit-Learn. Para controlar el sobreajuste combinamos cinco defensas visibles en `fig38`: `BatchNorm1d`, `Dropout(0.20–0.25)`, decaimiento de pesos desacoplado en `AdamW` ($\lambda = 10^{-4}$), calendario de tasa de aprendizaje `CosineAnnealingLR` y restauración del mejor *checkpoint* de validación (`Early Stopping` sobre el $15\%$ interno de `X_train`, sin tocar nunca `X_test`)."*

### ❓ Pregunta 4: *"¿Qué limitación detectaron al ejecutar la auditoría cronológica estricta (`2024-08-07`) y por qué fue importante reportarla?"*
- **Respuesta Fundamentada:**
  > *"Por rigor científico, además de la partición estratificada 80/20 de la Actividad 7 (necesaria para una comparación 1:1 justa contra los modelos baseline), ejecutamos un corte cronológico estricto sin superposición de días adyacentes (entrenando hasta el 6 de agosto de 2024 y probando del 7 de agosto al 31 de diciembre de 2024). En ese corte futuro con cambio de temporada (monzón $\to$ invierno), la 1D-CNN bajó de $0.9296$ a $0.8459$ de ROC-AUC mientras `DL-1` mantuvo $0.8600$. Esto demuestra honestamente que dos años de datos (2023–2024) contienen un solo ciclo estacional completo en entrenamiento cronológico; por ello nuestra recomendación **`DEEP LEARNING RECOMMENDED`** incluye explícitamente expandir el histórico a **5–10 años (2015–2025)** antes del despliegue operativo en campo."*
