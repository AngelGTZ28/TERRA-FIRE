---
title: "Activity 9 - Deep Learning Innovation Lab (Official Report)"
project: "TERRA-FIRE"
academic_degree: "Information Technologies and Digital Innovation Engineering"
subject: "Data Science"
code: "LITD9A"
term: "Sep-Dec 2026"
institution: "Universidad Tecnológica El Retoño"
student_names:
  - "Angel Emilio Gutierrez Lozano (ID: 4341)"
  - "Emiliano Betanzos Valtierra (ID: 4795)"
teacher: "Dr. Sergio Valadez Godínez"
date: "2026-11-23"
innovation_classification: "DEEP LEARNING RECOMMENDED"
status: "TRL 3 - Deep Learning Innovation Lab (Deep Residual DNN & Spatiotemporal 1D-CNN) Complete"
repository: "https://github.com/AngelGTZ28/TERRA-FIRE"
tags:
  - data-science
  - deep-learning
  - pytorch
  - deep-neural-network
  - temporal-1d-cnn
  - representation-learning
  - focal-loss
  - wildfire-prediction
  - terra-fire
  - litd9a
---

# 🌲 UNIVERSIDAD TECNOLÓGICA EL RETOÑO
### **Information Technologies and Digital Innovation Engineering**
**Subject:** Data Science (`LITD9A`)  
**Teacher:** Dr. Sergio Valadez Godínez  
**Term:** September – December 2026  
**Activity:** Activity 9. Deep Learning Innovation Lab  
**Students:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)  
**Date of Submission:** November 23, 2026  
**Official Repository:** [https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)

---

> [!abstract] Executive Summary & Deep Learning Innovation Scope
> Building directly upon the validated **Analysis-Ready Dataset** (`Activity 3`), **Statistical Contrasts** (`Activity 4`), **Variable Impact Ranking** (`Activity 5`), **12-to-3 Orthogonal PCA Dimensionality Reduction** (`Activity 6`), **Supervised Machine Learning Benchmark** (`Activity 7`), and **Unsupervised K-Means Pyro-Climatic Segmentation** (`Activity 8`), this study transitions project **TERRA-FIRE** from validated classical machine learning to **Deep Learning Innovation** ($\text{Machine Learning Validation} \to \text{Deep Learning Innovation}$).
>
> Operating strictly in read-only mode on `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` ($N = 18,275$ daily observations $\times 22$ columns across 25 regional monitoring nodes `AGS_V01`–`AGS_V25` in Aguascalientes and Sierra Fría during 2023–2024; $876$ wildfire ignitions [$4.79\%$]), and strictly preserving the **exact leakage-free 80/20 stratified partition** (`random_state=42`: $14,620$ training rows [$701$ ignitions] / $3,655$ untouched holdout test rows [$175$ ignitions]) from Activity 7, we answer the core innovation question: ***Can Deep Learning provide additional predictive capability, representation power, or temporal feature extraction compared with our validated shallow Machine Learning baseline (`MLPClassifier 64×32` and `SVC RBF`)?***
>
> 1. **Methodological Clarity on Tabular vs. Image CNN Paradigms:** Because `terra_fire_spatiotemporal_matrix_v1.parquet` is a structured spatiotemporal tabular feature store rather than raw RGB satellite imagery, 2D spatial image-classification CNNs do not apply. Instead, we implement and benchmark **two PyTorch Deep Learning architectures** tailored to structured environmental physics: **Model DL-1 (`DeepWildfireDNN`)**, a 4-hidden-layer residual-regularized tabular Deep Neural Network ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$ with Batch Normalization, SiLU activations, and Dropout $p=0.25$), and **Model DL-2 (`TemporalWildfire1DCNN`)**, a **Spatiotemporal 1D-Convolutional Neural Network** processing causal 7-day multivariate sequences ($\mathbf{X}_i \in \mathbb{R}^{7 \times 12}$) to extract multi-day drought and VPD desiccation trajectories automatically.
> 2. **Decisive Predictive Superiority of Spatiotemporal 1D-CNN (Model DL-2):** On the untouched holdout test set ($N_{\text{test}} = 3,655$), **Model DL-2 (`TemporalWildfire1DCNN`, $21,793$ parameters, $97.1\text{ KB}$)** outperforms Activity 7's best baseline (`MLPClassifier 64×32`, 12D) across every core ranking and operational metric: lifting **ROC-AUC from $0.9049$ to $0.9296$ ($+2.47\text{ pts}$)**, boosting **PR-AUC from $0.2839$ to $0.3495$ ($+23.1\%$ relative lift; $7.30\times$ over the $4.79\%$ prevalence)**, improving **F1-Score at $\tau=0.50$ from $0.3974$ (best calibrated baseline) to $0.4324$ ($+8.8\%$ relative)** with **$77.71\%$ Recall ($136/175$ ignitions detected)** and **$90.23\%$ Accuracy**, while reaching **$82.29\%$ Screening Recall** at $\tau_{\text{sens}}=0.454$ (surpassing `SVC RBF`'s $79.43\%$) and executing full-batch inference in **$16.17\text{ ms}$ ($4.42\ \mu\text{s/sample}$, $100\times$ faster than `SVC RBF`)**.
> 3. **Tabular Depth Alone vs. Temporal Inductive Bias (Key Scientific Insight):** Conversely, static **Model DL-1 (`DeepWildfireDNN`, 12D, $23,265$ parameters)** achieves **Test $\text{ROC-AUC} = 0.8871$**, **$\text{PR-AUC} = 0.2666$**, and **$\text{Accuracy} = 93.87\%$** ($\tau^*=0.605$)—proving empirically that merely stacking deeper dense layers on static daily tabular covariates ($N \approx 14.6\text{k}$) does not outperform a compact shallow MLP ($2,945$ parameters), whereas injecting **temporal 1D convolutional inductive bias** unlocks substantial predictive and latent-space representation gains (**Latent PC1 Cohen's $d = +1.3487$** vs. $+1.0841$ for DL-1 and $+1.0586$ for Activity 6's `Pyro_PC_Index`). An auxiliary strict chronological holdout audit (cutoff `2024-08-07`, zero adjacent-day overlap) further confirms that expanding historical training coverage beyond 2 years (2015–2025) is essential for inter-annual seasonal generalization.
>
> All checkpoints (`models/deep_dnn_model.pt`, `models/temporal_1d_cnn_model.pt`), programmatic metrics (`models/activity9_dl_metrics_summary.json`), executed notebook (`notebooks/deep_learning_innovation_lab.ipynb`), and 300 DPI dashboards (`fig38`–`fig40`) are tracked in GitHub. Project **TERRA-FIRE** is formally classified as **`DEEP LEARNING RECOMMENDED`** (Spatiotemporal 1D-CNN architecture paired with multi-year chronological expansion and static MLP edge fallback).

---

## 1. GitHub Repository and Analytical Environment

### 1.1 Repository Structure and Artifact Organization
All Deep Learning modules, PyTorch checkpoints, programmatic JSON audits, reproducible Jupyter Notebooks, 300 DPI visualizations (`fig38`–`fig40`), and native Word OMML deliverables for **Activity 9 (Deep Learning Innovation Lab)** extend the existing **TERRA-FIRE** repository cleanly without duplicating previous activities:

```text
TERRA-FIRE/
├── data/
│   └── processed/
│       └── terra_fire_spatiotemporal_matrix_v1.parquet   # Immutable Input (18,275 × 22, Read-Only)
├── models/
│   ├── naive_bayes_model.pkl, svm_rbf_model.pkl, mlp_ann_model.pkl   # Activity 7 ML Baselines
│   ├── kmeans_segmentation_model.pkl                                  # Activity 8 K-Means (K*=4)
│   ├── deep_dnn_model.pt                                  # Activity 9: Model DL-1 Weights (200.9 KB)
│   ├── temporal_1d_cnn_model.pt                           # Activity 9: Model DL-2 Weights (97.1 KB)
│   └── activity9_dl_metrics_summary.json                  # Complete Epoch Histories & Test Benchmarks
├── notebooks/
│   └── deep_learning_innovation_lab.ipynb                 # Activity 9: Executed 4-Phase DL Notebook
├── reports/
│   ├── Activity 9. Deep Learning Innovation Lab.md        # Official Academic Report (Markdown)
│   ├── Activity 9. Code and Architecture Explanation.md   # Technical Companion Guide (Spanish)
│   └── figures/
│       ├── fig38_dl_architecture_and_training_history.png # 300 DPI: Learning Curves & Convergence
│       ├── fig39_dl_confusion_matrices_and_roc_pr.png     # 300 DPI: Confusion Matrices, ROC & PR
│       └── fig40_dl_representation_learning_and_benchmark.png # 300 DPI: 16D Latent Geometry & Cost
├── src/
│   ├── deep_learning_innovation_lab.py                    # Modular PyTorch DL Engine (Seed = 42)
│   └── build_activity9_docx.py                            # Native Word OMML Equation Builder
├── Work/
│   ├── Activity 9. Deep Learning Innovation Lab.docx      # Official Native OMML Word Report
│   ├── Activity 9. Deep Learning Innovation Lab.md        # Synchronized Report Mirror
│   ├── Activity 9. Code and Architecture Explanation.md   # Synchronized Technical Guide Mirror
│   ├── deep_learning_innovation_lab.ipynb                 # Synchronized Executed Notebook Mirror
│   ├── deep_learning_innovation_lab.py                    # Synchronized Python Engine Mirror
│   └── figures/                                           # Local 300 DPI Figure Mirror
├── README.md                                              # Synchronized Project Overview (Act. 3–9)
├── gemini.md                                              # Master Technical Knowledge Base
└── requirements.txt                                       # Pinned Dependencies (+torch, python-docx)
```

### 1.2 Software Stack and Reproducible Execution Environment
All Deep Learning experiments execute deterministically (`RANDOM_STATE = 42` across `random`, `numpy`, and `torch`) in the verified scientific stack:
- **Core Runtime & Deep Learning Framework:** Python `3.14.2` with **PyTorch `2.15.0+cpu`** (`torch.nn`, `torch.optim.AdamW`, `torch.optim.lr_scheduler.CosineAnnealingLR`, `DataLoader`, `TensorDataset`) running on standard multi-core CPU workstation hardware—demonstrating practical computational feasibility without specialized GPU clusters.
- **Data Engineering & Evaluation Parity:** `pandas >= 2.2.0`, `pyarrow >= 15.0.0`, `numpy >= 1.26.0`, `scikit-learn >= 1.4.0` (`train_test_split`, `StandardScaler`, `PCA`, `roc_auc_score`, `average_precision_score`, `confusion_matrix`), `joblib >= 1.3.0`.
- **Visual Analytics & Native Document Engineering:** `matplotlib >= 3.8.0`, `seaborn >= 0.13.0`, `python-docx >= 1.1.2`, `latex2mathml >= 3.77.0`, `mathml2omml >= 0.0.2`, `lxml >= 5.1.0`, `nbformat >= 5.10.0`, `nbconvert >= 7.16.0`.

---

## 2. Deep Learning Strategy (Phase 1 — Step 1)

### 2.1 Methodological Justification: Why Tabular Deep Learning + 1D-CNN Instead of 2D Image CNNs
The immutable analysis-ready dataset `terra_fire_spatiotemporal_matrix_v1.parquet` ($18,275$ daily observations $\times 22$ attributes) is a **structured multivariate spatiotemporal panel** comprising $25$ regional monitoring nodes (`AGS_V01`–`AGS_V25`) observed continuously for $731$ consecutive days (`2023-01-01` to `2024-12-31`). Remote-sensing biophysical states (`ndmi`) and topographic metrics (`elevation_m`, `slope_deg`) are pre-extracted scalar indicators rather than raw 2D pixel grids. Consequently, **2D spatial image-classification CNNs do not apply** to this representation.

However, wildfire ignition physics is inherently **cumulative and non-Markovian**: fuel beds do not ignite solely from instantaneous midday temperature, but from **multi-day sequences of evaporative desiccation** (rising `vpd_max_kpa`, collapsing `rh_2m_min_pct`, drying `soil_moist_mean`, and lengthening `days_since_rain`). While Activity 7's static baseline models (`MLPClassifier 64×32` and `SVC RBF`) treat each daily row $\mathbf{x}_{v,t} \in \mathbb{R}^{12}$ as an isolated snapshot, Deep Learning enables us to test **two distinct innovation hypotheses**:
1. **Hypothesis H1 (Deep Tabular Representation — Model DL-1):** Does increasing network depth from 2 shallow layers ($64 \to 32$) to a 4-hidden-layer residual-regularized Deep Neural Network ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$) with Batch Normalization, SiLU activations, Dropout ($p=0.25$), and Focal-Weighted BCE loss improve static tabular discrimination?
2. **Hypothesis H2 (Spatiotemporal Convolutional Feature Extraction — Model DL-2):** Does applying **1D Temporal Convolutions (`Conv1d`)** across **causal 7-day multivariate sequences** ($\mathbf{X}_{v,t} \in \mathbb{R}^{7 \times 12}$, strictly ordered by `timestamp` within each `voxel_id`) automatically learn multi-day drying dynamics that significantly surpass static daily tabular baselines?

### 2.2 Deliverable 1 — Deep Learning Strategy Matrix

| Element | Description |
| :--- | :--- |
| **Baseline Model** | Activity 7 validated best supervised model: **`MLPClassifier (64×32 ReLU)`** ($2,945$ parameters) evaluated on the exact 80/20 stratified split (`random_state=42`): **$\text{Test ROC-AUC} = 0.9049$**, **$\text{PR-AUC} = 0.2839$ ($5.93\times$ lift)**, **$\text{F1} = 0.3974$**, **$\text{Accuracy} = 92.45\%$** on `Orig 12D` (and $\text{ROC-AUC} = 0.8205$ on `PCA 3D`), alongside cost-sensitive **`SVC (RBF, class_weight='balanced')`** ($\text{Test ROC-AUC} = 0.8432$, $\text{Brier} = 0.0415$, Balanced Screening Recall $= 79.43\%$). |
| **Deep Learning Goal** | Determine whether deeper regularized neural representations (**Model DL-1: 4-layer Residual DNN**) and automated multi-day temporal convolutional feature extraction (**Model DL-2: Causal 7-Day Spatiotemporal 1D-CNN**) deliver superior wildfire ignition ranking ($\text{ROC-AUC}$, $\text{PR-AUC}$), minority-class detection ($\text{Recall}$, $\text{F1}$), and latent representation separability over static classical ML baselines. |
| **Dataset** | Immutable `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` ($N = 18,275 \times 22$; $876$ ignitions [$4.79\%$], $17,399$ baseline days [$95.21\%$], imbalance $1 : 19.86$). Uses the exact Activity 7 core 12 physical variables (`CORE_FEATURES_12`) and leakage-free **80/20 stratified split** ($14,620$ Train $\to 12,427$ Inner Train + $2,193$ Validation; $3,655$ untouched Holdout Test), formatted both as standardized tabular vectors ($\mathbb{R}^{12}$ & $\mathbb{R}^{3}$ PCA) and causal 7-day multivariate tensors ($\mathbb{R}^{7 \times 12}$). |
| **Expected Improvement** | Higher Precision-Recall Area Under the Curve ($\text{PR-AUC} > 0.30$), superior discrimination ($\text{ROC-AUC} > 0.91$), higher balanced detection efficiency ($\text{F1} > 0.40$ and Screening Recall $> 80\%$) under severe $4.79\%$ class imbalance, and stronger latent manifold separability (Cohen's $d > +1.20$) while preserving lightweight offline CPU inference ($< 25\text{ ms}$ batch latency, $< 250\text{ KB}$ weights). |

---

## 3. Architecture Design (Phase 1 — Step 2)

### 3.1 Leakage-Free Tensor Construction & Mathematical Formulations
To ensure strict zero-leakage continuity with Activity 7, `StandardScaler` is fitted **exclusively** on the $14,620$ training observations and applied read-only to validation and test partitions. For **Model DL-2**, each node's $731$-day timeline is sorted chronologically by `timestamp`, and the causal 7-day sequence tensor at day $t$ for monitoring node $v$ is constructed strictly from present and prior standardized covariates (never future days and never target labels $y_{v,t-k}$):

$$\mathbf{X}_{v,t} = \left[\mathbf{z}_{v,t-6},\ \mathbf{z}_{v,t-5},\ \dots,\ \mathbf{z}_{v,t}\right]^{\top} \in \mathbb{R}^{7 \times 12}$$

For boundary dates $t < 6$, causal edge-replication padding repeats $\mathbf{z}_{v,0}$ so all $18,275$ observations remain 1:1 aligned with Activity 7's exact test indices (`idx_test`, $N = 3,655$). In PyTorch's channels-first convention, tensors enter `Conv1d` with shape $(B, C=12, T=7)$.

#### Key Architectural Mathematical Operators
1. **Batch Normalization (Ioffe & Szegedy, 2015):** Stabilizes internal activation distributions across mini-batches $\mathcal{B}$ of size $m = 128$ via learnable affine scaling ($\gamma$) and shift ($\beta$):

$$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta$$

2. **Smooth SiLU (Swish) & ReLU Non-Linear Activations:** Model DL-1 utilizes smooth, non-monotonic **SiLU** activations to preserve negative gradient flow across standardized environmental anomalies, while Model DL-2 applies **ReLU** across temporal feature maps for sparse impulse detection:

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}, \quad \text{ReLU}(x) = \max(0, x)$$

3. **Causal 1D Temporal Convolution Operation (Model DL-2):** Each temporal filter $f$ of kernel width $k = 3$ days slides across the 7-day meteorological trajectory $g$ to detect multi-day ramps in temperature, VPD, and drying duration:

$$(f * g)(t) = \sum_{\tau=0}^{k-1} f(\tau) \cdot g(t - \tau)$$

4. **Residual Skip Connections:** Both DL-1 ($\mathbf{h}_{l} = \text{SiLU}(\text{BN}(\mathbf{W}_l \mathbf{h}_{l-1}) + \mathbf{P}_l \mathbf{h}_{l-1})$) and DL-2 ($\mathbf{H}_2 = \text{ReLU}(\text{BN}(\text{Conv}_2(\mathbf{H}_1)) + \mathbf{H}_1)$) incorporate residual pathways preventing vanishing gradients across deep layers.

### 3.2 Architecture Topology Diagram

```mermaid
flowchart LR
    subgraph DL1["Model DL-1: DeepWildfireDNN (23,265 Params)"]
        I1["Input Vector\nR^12 Standardized"] --> L1["Linear(12→128)\nBN1d + SiLU + Drop(0.25)"]
        L1 --> L2["Linear(128→64) + Skip\nBN1d + SiLU + Drop(0.25)"]
        L2 --> L3["Linear(64→32) + Skip\nBN1d + SiLU + Drop(0.25)"]
        L3 --> L4["Linear(32→16) Latent\nBN1d + SiLU + Drop(0.15)"]
        L4 --> O1["Linear(16→1)\nSigmoid Prob"]
    end

    subgraph DL2["Model DL-2: TemporalWildfire1DCNN (21,793 Params)"]
        I2["Causal 7-Day Tensor\nR^(12×7) Channels×Days"] --> C1["Conv1d(12→64, k=3)\nBN1d + ReLU + Drop(0.20)"]
        C1 --> C2["Conv1d(64→64, k=3) + Skip\nBN1d + ReLU + Drop(0.20)"]
        C2 --> C3["Conv1d(64→32, k=3)\nBN1d + ReLU"]
        C3 --> P1["GlobalMaxPool1d\n(Peak 7-Day Impulse -> R^32)"]
        P1 --> D1["Linear(32→16) Latent\nBN1d + ReLU + Drop(0.25)"]
        D1 --> O2["Linear(16→1)\nSigmoid Prob"]
    end
```

### 3.3 Deliverable 2 — Architecture Design Matrix

| Component | Model DL-1: Deep Residual/Regularized DNN (`DeepWildfireDNN`) | Model DL-2: Spatiotemporal 1D-CNN (`TemporalWildfire1DCNN`) |
| :--- | :--- | :--- |
| **Input Layer** | Standardized tabular feature vector $\mathbf{x} \in \mathbb{R}^{12}$ (primary 12D physical core; also benchmarked on $\mathbb{R}^{3}$ orthogonal PCA subspace as `DL-1b`). | Causal 7-day multivariate spatiotemporal sequence tensor $\mathbf{X}_i \in \mathbb{R}^{7 \times 12}$ (channels-first $(12, 7)$ ordered chronologically per `voxel_id`). |
| **Hidden Layers** | **4 Dense Residual-Regularized Blocks** ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16$):<br>• `FC1(12→128)` + `BatchNorm1d(128)` + `Dropout(0.25)`<br>• `FC2(128→64)` + `LinearSkip(128→64)` + `BatchNorm1d(64)` + `Dropout(0.25)`<br>• `FC3(64→32)` + `LinearSkip(64→32)` + `BatchNorm1d(32)` + `Dropout(0.25)`<br>• `FC4(32→16)` + `BatchNorm1d(16)` + `Dropout(0.15)` (16D Latent Bottleneck)<br>**Total Trainable Parameters:** **$23,265$** ($22,113$ in PCA 3D variant). | **3 Temporal Convolutional Blocks + Global Pooling + Latent Head:**<br>• `Conv1d(12→64, k=3, pad=1)` + `BatchNorm1d(64)` + `Dropout(0.20)`<br>• `Conv1d(64→64, k=3, pad=1)` + `ResidualSkip` + `BatchNorm1d(64)` + `Dropout(0.20)`<br>• `Conv1d(64→32, k=3, pad=1)` + `BatchNorm1d(32)`<br>• `GlobalMaxPool1d` (`AdaptiveMaxPool1d(1)` $\to \mathbb{R}^{32}$)<br>• `Dense(32→16)` + `BatchNorm1d(16)` + `Dropout(0.25)` (16D Latent Bottleneck)<br>**Total Trainable Parameters:** **$21,793$**. |
| **Output Layer** | Single linear logit neuron `Linear(16→1)` $\to$ `Sigmoid` probability $\hat{p}_i \in (0, 1)$ estimating 48–72h ignition risk `fire_ignition_48h`. | Single linear logit neuron `Linear(16→1)` $\to$ `Sigmoid` probability $\hat{p}_i \in (0, 1)$ estimating 48–72h ignition risk `fire_ignition_48h`. |
| **Activation Functions** | **SiLU (Swish)** $\text{SiLU}(x) = x \cdot \sigma(x)$ across all 4 hidden layers (smooth non-zero negative curvature); **Sigmoid** $\sigma(z)$ at output probability inference. | **ReLU** $\max(0, x)$ across all 3 `Conv1d` layers and the 16D dense bottleneck (sparse temporal impulse extraction); **Sigmoid** $\sigma(z)$ at output probability inference. |

---

## 4. Model Training (Phase 2 — Step 3)

### 4.1 Cost-Sensitive Optimization & Overfitting Control Protocol
Because wildfires represent only **$4.79\%$** of all daily observations ($1 : 19.86$ imbalance), unweighted Binary Cross-Entropy collapses toward predicting the majority class. Rather than artificially duplicating training rows (as required by Scikit-Learn's `MLPClassifier` in Activity 7), PyTorch allows exact **end-to-end cost-sensitive gradient weighting** via **Focal-Weighted Binary Cross-Entropy Loss** (`pos_weight` $w_+ = 5.0$, focusing parameter $\gamma = 1.0$):

$$\mathcal{L}_{\text{Focal-BCE}} = -\frac{1}{N}\sum_{i=1}^{N} (1 - p_{t,i})^{\gamma} \left[ w_+ \, y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \right]$$

where $p_{t,i} = \hat{p}_i$ if $y_i = 1$ and $p_{t,i} = 1 - \hat{p}_i$ otherwise. Parameters $\theta$ are updated via **AdamW** (decoupled weight decay $\lambda = 10^{-4}$, Loshchilov & Hutter, 2019) paired with gradient clipping ($\|\nabla\|_2 \le 2.0$) and **Cosine Annealing Learning Rate Scheduling**:

$$\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)$$

To enforce zero data leakage, an internal stratified **Validation Set ($N_{\text{val}} = 2,193$, $105$ ignitions)** is carved exclusively from the $14,620$ training rows (`Inner Train = 12,427`, $596$ ignitions). Early Stopping monitors the composite validation score $S_{\text{val}} = 0.60 \cdot \text{PR-AUC}_{\text{val}} + 0.40 \cdot \text{ROC-AUC}_{\text{val}}$ with warmup guard (`min_epochs = 35–45`) and patience $P = 18$, automatically restoring the highest-generalizing checkpoint before touching the holdout test set.

### 4.2 Deliverable 3 — Deep Learning Training Report

| Parameter | Model DL-1 (`DeepWildfireDNN`, 12D) | Model DL-1b (`DeepWildfireDNN`, PCA 3D) | Model DL-2 (`TemporalWildfire1DCNN`, 7d×12D) |
| :--- | :--- | :--- | :--- |
| **Epochs** | Max `110` (Trained `110`; **Best Checkpoint: Epoch 99**) | Max `90` (Early Stopped at `69`; **Best Checkpoint: Epoch 53**) | Max `110` (Trained `110`; **Best Checkpoint: Epoch 100**) |
| **Batch Size** | `128` (shuffled deterministically, `seed = 42`) | `128` (shuffled deterministically, `seed = 42`) | `128` (shuffled deterministically, `seed = 42`) |
| **Optimizer** | **AdamW** ($\eta_0 = 2.5 \times 10^{-3}$, weight decay $\lambda = 10^{-4}$, `CosineAnnealingLR` to $10^{-5}$, grad clip $2.0$) | **AdamW** ($\eta_0 = 2.5 \times 10^{-3}$, weight decay $\lambda = 10^{-4}$, `CosineAnnealingLR` to $10^{-5}$) | **AdamW** ($\eta_0 = 2.0 \times 10^{-3}$, weight decay $\lambda = 10^{-4}$, `CosineAnnealingLR` to $10^{-5}$, grad clip $2.0$) |
| **Loss Function** | **Focal-Weighted BCE** (`pos_weight = 5.0`, $\gamma = 1.0$) | **Focal-Weighted BCE** (`pos_weight = 5.0`, $\gamma = 1.0$) | **Focal-Weighted BCE** (`pos_weight = 5.0`, $\gamma = 1.0$) |
| **Wall-Clock Training Time** | **`33.71 s`** (CPU, `23,265` params) | **`20.03 s`** (CPU, `22,113` params) | **`55.35 s`** (CPU, `21,793` params) |
| **Best Validation Performance** | Val Loss `0.1805` \| Val ROC-AUC **`0.9085`** \| Val PR-AUC **`0.4299`** | Val Loss `0.2301` \| Val ROC-AUC **`0.8345`** \| Val PR-AUC **`0.2623`** | Val Loss `0.1539` \| Val ROC-AUC **`0.9388`** \| Val PR-AUC **`0.5021`** |
| **Serialized Checkpoint** | `models/deep_dnn_model.pt` (`200.9 KB`, dual 12D+3D) | Stored inside `models/deep_dnn_model.pt` | `models/temporal_1d_cnn_model.pt` (`97.1 KB`) |

---

## 5. Model Evaluation (Phase 2 — Step 4)

### 5.1 Formal Classification Evaluation Equations
All Deep Learning architectures are evaluated strictly out-of-sample on the **untouched Holdout Test Set ($N_{\text{test}} = 3,655$; $3,480$ baselines, $175$ ignitions)** using threshold-dependent classification metrics alongside threshold-independent ranking curves ($\text{ROC-AUC}$ and $\text{PR-AUC}$):

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1-Score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Because Focal-Weighted BCE ($w_+ = 5.0$) calibrates the natural $\tau = 0.50$ boundary directly toward minority-class detection, we transparently report **three operational regimes** per model (all thresholds determined strictly without observing `y_test`):
1. **Balanced Operational Regime ($\tau = 0.500$):** Natural Focal-Weighted decision boundary maximizing balanced wildfire detection (`F1-Score` & `Recall`).
2. **Precision-Calibrated Regime ($\tau^*$ learned on `X_val`):** High-specificity operating point minimizing false dispatches (`Accuracy > 93.7%`, `Specificity > 96.3%`).
3. **High-Sensitivity Screening Regime ($\tau_{\text{sens}}$ at 20th percentile of validation positive probabilities):** Early-warning civil-protection mode prioritizing $\ge 75\%–82\%$ wildfire capture.

### 5.2 Deliverable 4 — Deep Learning Evaluation Matrix (Holdout Test Set $N = 3,655$)

| Metric | Model DL-1: Deep DNN (12D) — Balanced ($\tau = 0.500$) | Model DL-1: Deep DNN (12D) — Calibrated ($\tau^* = 0.605$) | Model DL-1b: Deep DNN (PCA 3D, $\tau^* = 0.525$) | Model DL-2: Temporal 1D-CNN (7d×12D) — Balanced ($\tau = 0.500$) | Model DL-2: Temporal 1D-CNN (7d×12D) — Calibrated ($\tau^* = 0.615$) | Model DL-2: Temporal 1D-CNN — High-Sens. ($\tau_{\text{sens}} = 0.454$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | $90.15\%$ | **$93.87\%$** | $92.80\%$ | $90.23\%$ | $93.73\%$ | $88.70\%$ |
| **Precision** | $25.59\%$ | $34.97\%$ | $25.82\%$ | $29.96\%$ | **$36.36\%$** | $27.38\%$ |
| **Recall (Sensitivity)** | $55.43\%$ | $32.57\%$ | $26.86\%$ | **$77.71\%$** | $41.14\%$ | **$82.29\%$** |
| **F1 Score** | $0.3502$ | $0.3373$ | $0.2633$ | **$0.4324$** | $0.3861$ | $0.4108$ |
| **Specificity** | $91.90\%$ | **$96.95\%$** | $96.12\%$ | $90.86\%$ | $96.38\%$ | $89.02\%$ |
| **ROC-AUC** | $0.8871$ | $0.8871$ | $0.8256$ | **$0.9296$** | **$0.9296$** | **$0.9296$** |
| **PR-AUC (Average Prec.)** | $0.2666$ ($5.57\times$) | $0.2666$ ($5.57\times$) | $0.1859$ ($3.88\times$) | **$0.3495$ ($7.30\times$)** | **$0.3495$ ($7.30\times$)** | **$0.3495$ ($7.30\times$)** |
| **Brier Score** | $0.0752$ | $0.0752$ | $0.0811$ | **$0.0621$** | **$0.0621$** | **$0.0621$** |
| **Confusion Matrix (TN/FP/FN/TP)** | $3198 / 282 / 78 / 97$ | $3374 / 106 / 118 / 57$ | $3345 / 135 / 128 / 47$ | **$3162 / 318 / 39 / 136$** | $3354 / 126 / 103 / 72$ | **$3098 / 382 / 31 / 144$** |
| **Inference Latency ($3,655$ rows)** | **$8.88\text{ ms}$** ($2.43\ \mu\text{s/row}$) | $8.88\text{ ms}$ | $8.74\text{ ms}$ | $16.17\text{ ms}$ ($4.42\ \mu\text{s/row}$) | $16.17\text{ ms}$ | $16.17\text{ ms}$ |

### 5.3 Learning Curves, Convergence Analysis & Overfitting Control (`fig38`)
As shown in **Figure 38**, both architectures exhibit smooth, monotonic convergence governed cleanly by `AdamW` + `CosineAnnealingLR` + `Dropout` + `BatchNorm1d`:
- **Model DL-1 (Panels A–C):** Training and validation Focal-Weighted BCE losses descend tightly in tandem from $0.266 / 0.236$ (Epoch 1) to $0.179 / 0.180$ (Epoch 99), with virtually zero train-validation loss divergence ($\Delta_{\text{loss}} = 0.0014$). Validation ROC-AUC tracks training ROC-AUC almost identically ($0.9085$ vs. $0.9065$), confirming that $p=0.25$ Dropout and weight decay prevent memorization on the 12D static feature space.
- **Model DL-2 (Panels D–F):** Incorporating 7-day causal convolutional windows accelerates deep feature discovery: Validation Loss plunges to $0.1539$ (vs. $0.1805$ for DL-1), Validation ROC-AUC breaks past the Activity 7 MLP benchmark ($0.9049$) by Epoch 38 and climbs to **$0.9388$** at Epoch 100, and Validation PR-AUC surges to **$0.5021$** (vs. $0.2839$ Activity 7 baseline). A mild train-validation gap after Epoch 80 ($0.1348$ vs. $0.1539$) is cleanly bounded by the cosine learning rate decay and checkpoint restoration at Epoch 100.

![Activity 9 Deep Learning Training and Validation Learning Curves (DL-1 Deep DNN vs DL-2 Temporal 1D-CNN)](figures/fig38_dl_architecture_and_training_history.png)

### 5.4 Confusion Matrices & Overlaid ROC / Precision-Recall Curves (`fig39`)
**Figure 39** compares the holdout test confusion matrices (Top Row) and threshold-independent ROC and Precision-Recall curves (Bottom Row) directly against Activity 7's `SVC (RBF)` and `MLPClassifier (64×32)`:
- **Confusion Matrix Breakthrough:** At its natural balanced operating threshold ($\tau = 0.500$), **Model DL-2 (Temporal 1D-CNN)** correctly anticipates **$136$ of $175$ unseen wildfires ($77.71\%$ Recall)**—reducing missed wildfires (False Negatives) by **$-53.6\%$** compared to Activity 7's calibrated MLP ($84 \to 39$ missed fires) and by **$-45.1\%$** compared to Activity 7's default $\tau=0.50$ MLP ($71 \to 39$ missed fires)—while simultaneously maintaining **$90.23\%$ Accuracy** and lifting **F1-Score to $0.4324$**.
- **Dominance Across the Entire ROC & PR Frontier:** In Panel D, the orange `Temporal 1D-CNN` ROC curve strictly dominates all competing models across every False Positive Rate ($\text{AUC} = 0.9296$). In Panel E, under $4.79\%$ class imbalance, `Temporal 1D-CNN` maintains substantially higher Precision across the critical $0.10–0.85$ Recall operating band ($\text{AP} = 0.3495$, **$7.3\times$ lift** over the no-skill prevalence line).

![Activity 9 Holdout Test Confusion Matrices and Overlaid ROC / Precision-Recall Curves](figures/fig39_dl_confusion_matrices_and_roc_pr.png)

---

## 6. Benchmark Comparison (Phase 3 — Step 5)

### 6.1 Quantitative Side-by-Side Model Comparison (Activity 7 ML vs. Activity 9 DL)

| Model Family & Feature Representation | Trainable Params | Disk Size | Train Time | Test Inference ($3,655$ rows) | Test ROC-AUC | Test PR-AUC (Lift) | Best Test F1 | Recall (Operational / Screening) | Test Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Act. 7: `SVC (RBF, balanced)` (12D)** | Support Vecs | $1,200.3\text{ KB}$ | $18.41\text{ s}$ | $1,623.2\text{ ms}$ | $0.8432$ | $0.1826$ ($3.81\times$) | $0.2937$ | $60.00\%$ / $79.43\%$ | **$0.0415$** |
| **Act. 7: `MLPClassifier (64×32)` (PCA 3D)** | $2,369$ | $147.2\text{ KB}$* | **$0.70\text{ s}$** | **$1.39\text{ ms}$** | $0.8205$ | $0.1715$ ($3.58\times$) | $0.2622$ | $40.00\%$ / $73.14\%$ | $0.0739$ |
| **Act. 7: `MLPClassifier (64×32)` (12D Baseline)** | $2,945$ | $147.2\text{ KB}$* | $5.01\text{ s}$ | $3.00\text{ ms}$ | $0.9049$ | $0.2839$ ($5.93\times$) | $0.3974$ | $52.00\%$ / $59.43\%$ | $0.0640$ |
| **Act. 9: Model DL-1b `Deep DNN` (PCA 3D)** | $22,113$ | $200.9\text{ KB}$* | $20.03\text{ s}$ | $8.74\text{ ms}$ | $0.8256$ | $0.1859$ ($3.88\times$) | $0.2633$ | $26.86\%$ / $76.00\%$ | $0.0811$ |
| **Act. 9: Model DL-1 `Deep DNN` (12D)** | $23,265$ | $200.9\text{ KB}$* | $33.71\text{ s}$ | $8.88\text{ ms}$ | $0.8871$ | $0.2666$ ($5.57\times$) | $0.3502$ | $55.43\%$ / $72.57\%$ | $0.0752$ |
| **Act. 9: Model DL-2 `Temporal 1D-CNN` (7d×12D)** | $21,793$ | **$97.1\text{ KB}$** | $55.35\text{ s}$ | $16.17\text{ ms}$ | **$0.9296$** | **$0.3495$ ($7.30\times$)** | **$0.4324$** | **$77.71\%$ / $82.29\%$** | $0.0621$ |

*\*Note: `mlp_ann_model.pkl` ($147.2\text{ KB}$) and `deep_dnn_model.pt` ($200.9\text{ KB}$) each bundle both the 12D and PCA 3D models plus preprocessing scalers.*

### 6.2 Deliverable 5 — Benchmark Comparison Matrix

| Criterion | ML Model (Activity 7 Baseline: `MLPClassifier 64×32` & `SVC RBF`) | DL Model (Activity 9 Innovation: `Model DL-2 Temporal 1D-CNN` & `Model DL-1 Deep DNN`) |
| :--- | :--- | :--- |
| **Performance** | Strong static tabular baseline: `MLP (12D)` reaches **$\text{ROC-AUC} = 0.9049$**, **$\text{PR-AUC} = 0.2839$ ($5.93\times$)**, **$\text{F1} = 0.3974$**, **$\text{Recall} = 52.00\%$** ($\tau^*$), and **$\text{Accuracy} = 92.45\%$**. `SVC (RBF)` offers best raw Brier calibration ($0.0415$) and $79.43\%$ balanced recall, but weaker ranking ($\text{ROC-AUC} = 0.8432$). | **Decisive spatiotemporal leap with `Temporal 1D-CNN` (DL-2):** **$\text{ROC-AUC} = 0.9296$ ($+2.47\text{ pts}$)**, **$\text{PR-AUC} = 0.3495$ ($+23.1\%$ relative; $7.30\times$ lift)**, **$\text{F1} = 0.4324$ ($+8.8\%$ relative)**, **$77.71\%$ balanced Recall ($82.29\%$ screening)**, and improved Brier ($0.0621$). Static `Deep DNN` (DL-1) trails slightly on 12D ($\text{ROC-AUC} = 0.8871$) but edges out MLP on PCA 3D ($0.8256$ vs. $0.8205$). |
| **Complexity** | Low architectural and engineering complexity: $2,945$ parameters in `MLPClassifier` (2 hidden layers, single Scikit-Learn estimator, static daily row input $\mathbf{x}_i \in \mathbb{R}^{12}$, no temporal window buffer required). | Moderate complexity: $21,793$ parameters (`Temporal 1D-CNN`) / $23,265$ parameters (`Deep DNN`) in PyTorch with BatchNorm, residual skips, Dropout, Focal-Weighted BCE, and a **7-day causal rolling state buffer** ($\mathbb{R}^{7 \times 12}$) per monitoring voxel. |
| **Training Cost** | Very low training overhead: **`5.01 s`** for `MLPClassifier (12D)` (`0.70 s` on PCA 3D) and `18.41 s` for `SVC (RBF)` on standard CPU; batch inference takes **`3.00 ms`** (`MLP`) vs. `1,623.2 ms` (`SVC`). | Reasonable CPU training cost (~$6.7\times–11\times$ higher than shallow MLP): **`33.71 s`** (`DL-1`) and **`55.35 s`** (`DL-2`) for 110 epochs on CPU without requiring a GPU. Inference remains ultra-fast at **`8.88–16.17 ms`** for $3,655$ rows ($2.4–4.4\ \mu\text{s/row}$), **$100\times$ faster than `SVC (RBF)`**, with an ultra-compact **`97.1 KB`** checkpoint. |
| **Practical Value** | Ideal ultra-lightweight fallback when only single-day weather snapshots exist (cold-start nodes without 7-day history) or when simple Scikit-Learn maintainability is prioritized. | **High tactical value for CONAFOR & Civil Protection:** Cuts missed 48–72h wildfire ignitions from $84$ down to **$39$** ($-53.6\%$ FN reduction) at $90.23\%$ accuracy, automatically captures multi-day heatwave desiccation ramps without manual lag engineering, and still fits effortlessly ($97.1\text{ KB}$, $4.4\ \mu\text{s/row}$) inside TERRA-FIRE's offline tactical PWA via ONNX/WebAssembly. |

---

## 7. Deep Learning Insights (Phase 3 — Step 6)

### 7.1 Representation Learning & Latent Geometry Analysis (`fig40`)
A foundational question of Deep Learning is whether hidden layers learn **superior internal feature representations** compared with raw variables or linear PCA. In **Figure 40 (Panels A & B)**, we extract the **16-dimensional penultimate latent embeddings** from both `DeepWildfireDNN` and `TemporalWildfire1DCNN` on the untouched holdout test set ($N = 3,655$) and project them via 2D PCA:
- **Linear PCA Reference (Activity 6):** The composite linear super-feature $\text{Pyro\_PC\_Index} = \text{PC1} - \text{PC2}$ achieved an effect size separation of **Cohen's $d = +1.0586$** between ignition and baseline observations.
- **Model DL-1 (`DeepWildfireDNN`, Panel A):** Compresses ignition risk onto a crisp low-dimensional manifold ($89.7\%$ variance in 2 latent axes) with **Latent PC1 Cohen's $d = +1.0841$** (`Centroid Distance = 2.311`), concentrating almost all $175$ unseen ignitions into the high-risk right apex (`Latent Axis 1 > +1.5`).
- **Model DL-2 (`TemporalWildfire1DCNN`, Panel B):** Achieves the sharpest class separation ever observed across all 9 TERRA-FIRE activities—**Latent PC1 Cohen's $d = +1.3487$** (**$+27.4\%$ stronger** than Activity 6's linear PCA index and **$+24.4\%$ stronger** than static DL-1) with `Centroid Distance = 2.684`—proving that 1D temporal filters actively disentangle acute multi-day fire-weather escalations from benign single-day temperature spikes.

![Activity 9 Deep Representation Learning 16D Latent Geometry and Multi-Criteria ML vs DL Benchmark](figures/fig40_dl_representation_learning_and_benchmark.png)

### 7.2 Auxiliary Scientific Integrity Audit: Strict Chronological Block Holdout (`2024-08-07`)
To honor strict scientific transparency and guard against temporal proximity inflation under random 80/20 stratification, our Python engine executes an **auxiliary strict chronological block split** (training strictly on `2023-01-01` to `2024-08-06` [$14,600$ rows, $708$ fires] and testing strictly on future unseen dates `2024-08-07` to `2024-12-31` [$3,675$ rows, $168$ fires] with **zero adjacent-day overlap**):
- Under this severe out-of-season shift (late monsoon $\to$ winter cured-biomass transition), **DL-1 (Deep DNN)** achieves `Test ROC-AUC = 0.8600`, `PR-AUC = 0.3063`, `F1 = 0.3582`, whereas **DL-2 (Temporal 1D-CNN)** achieves `Test ROC-AUC = 0.8459`, `PR-AUC = 0.2179`, `Brier = 0.0556` (improving calibration over DL-1's `0.0656`, but losing ranking margin).
- **Critical Interpretation:** This audit reveals **two vital engineering truths**: (1) part of the 1D-CNN's stratified-split boost ($\text{ROC-AUC} = 0.9296$) leverages synoptic multi-day weather continuity across adjacent calendar dates, and (2) because our dataset currently spans only **two annual cycles (2023–2024)**, the 1D-CNN sees only *one* prior autumn-winter transition in chronological training—making **multi-year (5–10 year) ERA5/CONAFOR historical expansion** essential before deploying temporal convolutions in operational multi-season forecasting.

### 7.3 Deliverable 6 — Deep Learning Insights Matrix

| Insight | Quantitative Evidence | Practical Meaning for TERRA-FIRE |
| :--- | :--- | :--- |
| **1. Inductive Bias Matters More Than Raw Depth on Tabular Data** | Static `DL-1 (Deep DNN, 4 layers, 23,265 params)` scored $\text{ROC-AUC} = 0.8871$ / $\text{PR-AUC} = 0.2666$, trailing Activity 7's compact 2-layer `MLP (64×32, 2,945 params)` ($\text{ROC-AUC} = 0.9049$ / $\text{PR-AUC} = 0.2839$). By contrast, `DL-2 (Temporal 1D-CNN, 21,793 params)` jumped to **$\text{ROC-AUC} = 0.9296$** and **$\text{PR-AUC} = 0.3495$ ($+23.1\%$)**. | On structured environmental tables of $N \approx 15\text{k}$ rows, blindly adding dense layers yields diminishing returns (consistent with Grinsztajn et al., 2022). Deep Learning delivers genuine ROI only when the architecture matches domain physics—here, **1D temporal convolutions** matching multi-day fuel desiccation dynamics. |
| **2. Dramatic Reduction in Missed Wildfires via Focal-Weighted 1D-CNN** | At $\tau = 0.500$, `DL-2` detects **$136/175$ test wildfires ($77.71\%$ Recall, $\text{F1} = 0.4324$)** vs. $91/175$ ($52.00\%$) for calibrated Act. 7 MLP—cutting missed fires by **$-53.6\%$**. At $\tau_{\text{sens}} = 0.454$, `DL-2` reaches **$82.29\%$ Recall ($144/175$)**, outperforming `SVC (RBF)`'s $79.43\%$. | In wildfire early warning, a missed ignition (False Negative) risks catastrophic forest loss and human danger, whereas a False Positive triggers low-cost brigade readiness. `Temporal 1D-CNN` delivers superior operational safety without collapsing precision ($29.96\%$ vs. $13.03\%$ for `SVC RBF` balanced). |
| **3. Deep Representation Learning Disentangles Ignition Manifolds** | Extracting the 16D penultimate layer shows `DL-2` increases class separation to **Latent PC1 Cohen's $d = +1.3487$** ($+27.4\%$ over Activity 6's linear `Pyro_PC_Index` $d = +1.0586$; $+24.4\%$ over `DL-1` $d = +1.0841$). | The 16D temporal embedding serves as a rich learned pyro-climatic risk signature that can feed downstream hybrid dashboards, anomaly alerts, and explainable risk attribution without manual lag-feature engineering. |
| **4. Edge-Ready Lightweight Footprint & Sub-Millisecond Speed** | `models/temporal_1d_cnn_model.pt` occupies just **$97.1\text{ KB}$** ($12.4\times$ smaller than `SVC RBF`'s $1,200.3\text{ KB}$) and scores all $3,655$ test records in **$16.17\text{ ms}$ ($4.42\ \mu\text{s/voxel}$)** on pure CPU. | Refutes the myth that Deep Learning always requires cloud GPUs. A compact 1D-CNN exports cleanly to ONNX/WebAssembly to execute 100% offline on rural brigade tablets and smartphones in Sierra Fría. |
| **5. Inter-Annual Seasonal Shift Requires Multi-Year Sequence History** | Under strict future chronological holdout (`2024-08-07` to `2024-12-31`), `DL-2` dropped from $0.9296$ to $0.8459$ ROC-AUC (`PR-AUC = 0.2179`) while `DL-1` held $0.8600$ (`PR-AUC = 0.3063`). | Two years (2023–2024) contain only one complete seasonal cycle in chronological training. Before TRL 7 field deployment, expanding the Parquet feature store to 2015–2025 ERA5-Land + CONAFOR records is mandatory so 1D-CNN temporal filters generalize across El Niño/La Niña cycles. |

---

## 8. Innovation Assessment (Phase 4 — Step 7 & Step 8)

### 8.1 Deliverable 7 — Innovation Assessment Matrix

| Criterion | Assessment | Quantitative Evidence |
| :--- | :---: | :--- |
| **Predictive Improvement** | **HIGH (Validated on Sequence Architecture)** | **Model DL-2 (`Temporal 1D-CNN`)** decisively beats Activity 7's best baseline (`MLP 64×32, 12D`): **ROC-AUC $+2.47\text{ pts}$ ($0.9049 \to 0.9296$)**, **PR-AUC $+23.1\%$ relative ($0.2839 \to 0.3495$; $7.30\times$ lift)**, **F1-Score $+8.8\%$ relative ($0.3974 \to 0.4324$ at $\tau=0.50$)**, **Balanced Recall $+25.7\text{ pts}$ ($52.00\% \to 77.71\%$)**, and **Screening Recall $82.29\%$** ($> 79.43\%$ `SVC RBF`). *(Static `DL-1` alone does not beat shallow MLP on 12D, confirming temporal sequence modeling is the true performance driver.)* |
| **Technical Feasibility** | **HIGH** | Implemented cleanly in standard modular **PyTorch** (`src/deep_learning_innovation_lab.py`), fully deterministic (`seed = 42`), requiring only a 7-day rolling window of existing ERA5-Land + Sentinel-2 telemetry already ingested daily by TERRA-FIRE's ETL pipeline. Maintains seamless fallback to Activity 7's `MLPClassifier` for cold-start monitoring stations with $< 7$ days of history. |
| **Computational Feasibility** | **HIGH** | Trains from scratch in **$55.35\text{ s}$** (`DL-2`) / **$33.71\text{ s}$** (`DL-1`) on a standard **CPU workstation** (zero GPU dependency). Produces an ultra-compact **`97.1 KB`** checkpoint (`models/temporal_1d_cnn_model.pt`) with **$16.17\text{ ms}$** batch inference across $3,655$ observations (**$4.42\ \mu\text{s/node}$**), $100\times$ faster than `SVC (RBF)`. |
| **Potential Impact** | **HIGH** | Reduces undetected 48–72h wildfire ignitions by **$-53.6\%$ ($84 \to 39$ missed fires on holdout test)** while elevating precision to $29.96\%–36.36\%$ and unlocking a **16D temporal risk embedding ($d = +1.35$)** that enables automated multi-day drought-to-ignition transition tracking for CONAFOR dispatchers and rural NOM-015 burn advisories. |

### 8.2 Deliverable 8 — Deep Learning Innovation Assessment and Recommendation

> [!important] Formal Innovation Classification: **`DEEP LEARNING RECOMMENDED`**
> **Recommended Architecture:** **Spatiotemporal 1D-Convolutional Neural Network (`Model DL-2: TemporalWildfire1DCNN`)** as the primary next-generation wildfire hazard engine for **TERRA-FIRE**, deployed in a **Hybrid Dual-Tier Architecture** alongside Activity 7's lightweight `MLPClassifier (64×32)` as a single-day static cold-start fallback.
>
> **Quantitative Evidence Supporting This Decision:**
> 1. **Significant Predictive Gain Where It Matters Most:** Under extreme $4.79\%$ wildfire class imbalance, `TemporalWildfire1DCNN` lifts **PR-AUC by $+23.1\%$ ($0.2839 \to 0.3495$, $7.30\times$ lift)**, **ROC-AUC by $+2.47\text{ pts}$ ($0.9049 \to 0.9296$)**, and **operational F1-Score by $+8.8\%$ ($0.3974 \to 0.4324$)** while catching **$77.71\%$ to $82.29\%$** of imminent wildfires 48–72 hours ahead.
> 2. **Superior Automated Feature Representation:** Without manual multi-day lag engineering, `Conv1d` kernels + `GlobalMaxPool1d` boost penultimate latent-space ignition separation to **Cohen's $d = +1.3487$** ($+27.4\%$ above Activity 6's linear PCA index).
> 3. **Negligible Deployment Penalty:** At **$97.1\text{ KB}$** and **$4.42\ \mu\text{s/sample}$** on pure CPU ($55.35\text{ s}$ training), the innovation incurs zero GPU infrastructure cost and remains 100% compatible with TERRA-FIRE's offline field cartography mission.
> 4. **Mandatory Engineering Prerequisite for Production (TRL 4+):** Based on our strict chronological holdout audit (`2024-08-07` cutoff), we explicitly condition operational field release on **expanding training history from 2 years (2023–2024) to 5–10 years (2015–2025)** and validating under **Spatially Blocked `GroupKFold` (by `voxel_id`) + Multi-Year Rolling Chronological Folds** to guarantee cross-season robustness.

---

## 9. Reproducibility and Notebook Documentation

### 9.1 End-to-End Reproducibility Commands
Any instructor, auditor, or engineering team can deterministically reproduce both PyTorch model checkpoints (`models/deep_dnn_model.pt`, `models/temporal_1d_cnn_model.pt`), `models/activity9_dl_metrics_summary.json`, all 8 deliverable matrices, all 300 DPI dashboards (`fig38`–`fig40`), and the native OMML Word document by executing:

```bash
# 1. Clone repository and configure virtual environment
git clone https://github.com/AngelGTZ28/TERRA-FIRE.git
cd TERRA-FIRE
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# 2. Run the deterministic Activity 9 PyTorch Deep Learning Engine (Seed = 42)
python src/deep_learning_innovation_lab.py

# 3. Build & XML-verify the Native Word Document with OMML Equations
python src/build_activity9_docx.py

# 4. Launch the executed interactive Jupyter Notebook
jupyter lab notebooks/deep_learning_innovation_lab.ipynb
```

### 9.2 Notebook Organization & Atomic Git Commit Traceability
- **Notebook Structure (`notebooks/deep_learning_innovation_lab.ipynb`):** Fully executed end-to-end across all 4 rubric phases: **Phase 1** (*Step 1: Deep Learning Strategy Matrix [Deliverable 1]*; *Step 2: Tensor Preparation & Architecture Design Matrix [Deliverable 2]*), **Phase 2** (*Step 3: PyTorch Training Loop & Training Report [Deliverable 3]*; *Step 4: Holdout Evaluation Matrix [Deliverable 4], `fig38` & `fig39`*), **Phase 3** (*Step 5: ML vs. DL Benchmark Comparison Matrix [Deliverable 5]*; *Step 6: Latent Representation Geometry `fig40`, Chronological Audit & Insights Matrix [Deliverable 6]*), **Phase 4** (*Step 7: Innovation Assessment Matrix [Deliverable 7]*; *Step 8: Formal Recommendation [Deliverable 8]*), and the mandatory **Executive Summary**.
- **Atomic Git Commit Guidelines:** Following strict software version-control discipline (avoiding non-descriptive labels like `changes`, `final`, or `last version`), Activity 9 is structured into clean, traceable atomic commits:
  1. `Initialize Deep Learning notebook`
  2. `Create neural network architecture`
  3. `Train CNN model`
  4. `Generate benchmark comparison`
  5. `Document Deep Learning insights`

---

## 10. Conclusion (Executive Summary)

1. **Architectures Used:** Designed and implemented two deterministic PyTorch Deep Learning architectures on the immutable TERRA-FIRE spatiotemporal dataset ($N = 18,275 \times 22$, exact Activity 7 80/20 stratified split): **Model DL-1 (`DeepWildfireDNN`)**, a 4-hidden-layer residual-regularized tabular neural network ($\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$, `BatchNorm1d`, `SiLU`, `Dropout(0.25)`, $23,265$ parameters), and **Model DL-2 (`TemporalWildfire1DCNN`)**, a spatiotemporal 1D-Convolutional Neural Network (`Conv1d` $12 \to 64 \to 64 \to 32$ + residual skip + `GlobalMaxPool1d` + dense $32 \to 16 \to 1$, $21,793$ parameters) ingesting causal 7-day multivariate weather/biophysical tensors ($\mathbb{R}^{7 \times 12}$), both trained with **Focal-Weighted BCE Loss** (`pos_weight = 5.0`, $\gamma = 1.0$) and **AdamW + CosineAnnealingLR**.
2. **Results Obtained:** On the untouched holdout test set ($N = 3,655$, $175$ ignitions), **Model DL-2 (`Temporal 1D-CNN`)** achieves **$\text{ROC-AUC} = 0.9296$**, **$\text{PR-AUC} = 0.3495$ ($7.30\times$ prevalence lift)**, **$\text{F1-Score} = 0.4324$**, **$\text{Recall} = 77.71\%$ ($136/175$ ignitions)**, and **$\text{Accuracy} = 90.23\%$** at $\tau=0.500$ (or **$93.73\%$ Accuracy / $36.36\%$ Precision** at $\tau^*=0.615$; **$82.29\%$ Recall** at $\tau_{\text{sens}}=0.454$) in **$16.17\text{ ms}$** batch inference ($97.1\text{ KB}$ checkpoint). **Model DL-1 (`Deep DNN`, 12D)** achieves $\text{ROC-AUC} = 0.8871$, $\text{PR-AUC} = 0.2666$, and $\text{Accuracy} = 93.87\%$ ($\tau^*=0.605$) in **$8.88\text{ ms}$**.
3. **Benchmark Comparison:** Compared against Activity 7's best ML baseline (`MLPClassifier 64×32, 12D`: $\text{ROC-AUC} = 0.9049$, $\text{PR-AUC} = 0.2839$, $\text{F1} = 0.3974$), **Model DL-2** delivers **$+2.47\text{ pts}$ ROC-AUC**, **$+23.1\%$ relative PR-AUC**, **$+8.8\%$ relative F1**, and **$-53.6\%$ fewer missed wildfires** ($84 \to 39$ FN) at $100\times$ lower latency than `SVC (RBF)` ($16.17\text{ ms}$ vs. $1,623.2\text{ ms}$), while static **Model DL-1** confirms that tabular depth alone without temporal structure does not outperform a tuned shallow MLP.
4. **Main Insights & Limitations:** (a) **Temporal inductive bias (`Conv1d` over 7-day drying sequences)**—not merely adding dense layers—drives Deep Learning innovation in wildfire prediction, elevating latent representation separability to **Cohen's $d = +1.3487$** ($+27.4\%$ over Activity 6 PCA); (b) **Limitation:** Our strict chronological block audit (`2024-08-07` cutoff) reveals sensitivity to unseen seasonal transitions when trained on only 2 years (2023–2024), establishing multi-year (2015–2025) chronological data expansion and spatial `GroupKFold` validation as the key next step.
5. **Recommended Approach:** **`DEEP LEARNING RECOMMENDED`** — adopt **Model DL-2 (`TemporalWildfire1DCNN`)** as TERRA-FIRE's core multi-day predictive intelligence engine (paired with multi-year historical data expansion), retaining Activity 7's `MLPClassifier (64×32)` as a lightweight static cold-start fallback for newly deployed offline sensor nodes.

---

## 11. References (APA 7th Edition)

1. **Comisión Nacional Forestal [CONAFOR].** (2024). *Reporte del Sistema de Predicción de Peligro de Incendios Forestales y Registro Histórico Nacional de Incendios Forestales 2012–2024*. Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT).
2. **Copernicus Climate Change Service [C3S].** (2024). *ERA5-Land: Atmospheric reanalysis of the land surface at 9 km spatial resolution*. European Centre for Medium-Range Weather Forecasts (ECMWF). https://doi.org/10.24381/cds.e2161bac
3. **European Space Agency [ESA].** (2024). *Copernicus DEM GLO-30: Global 30-meter Digital Elevation Model & Sentinel-2 MSI Level-2A Technical Guide*. Copernicus Space Component. https://doi.org/10.5270/ESA-c5d3d65
4. **Goodfellow, I., Bengio, Y., & Courville, A.** (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/
5. **Grinsztajn, L., Oyallon, E., & Varoquaux, G.** (2022). Why do tree-based models still outperform deep learning on typical tabular data? In *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 507–520.
6. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90
7. **Hendrycks, D., & Gimpel, K.** (2016). Gaussian error linear units (GELUs) & Sigmoid-weighted linear units (SiLU). *arXiv preprint arXiv:1606.08415*.
8. **Ioffe, S., & Szegedy, C.** (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (pp. 448–456). PMLR.
9. **Kiranyaz, S., Avci, O., Abdeljaber, O., Ince, T., Gabbouj, M., & Inman, D. J.** (2021). 1D convolutional neural networks and applications: A survey. *Mechanical Systems and Signal Processing*, 151, 107398. https://doi.org/10.1016/j.ymssp.2020.107398
10. **LeCun, Y., Bengio, Y., & Hinton, G.** (2015). Deep learning. *Nature*, 521(7553), 436–444. https://doi.org/10.1038/nature14539
11. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P.** (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 2980–2988). https://doi.org/10.1109/ICCV.2017.324
12. **Loshchilov, I., & Hutter, F.** (2019). Decoupled weight decay regularization (AdamW). In *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1711.05101
13. **National Aeronautics and Space Administration [NASA].** (2024). *Visible Infrared Imaging Radiometer Suite (VIIRS) Active Fire Detections (S-NPP)*. LANCE FIRMS. https://doi.org/10.5067/FIRMS/VIIRS/VJ114IMGTDL_NRT.002
14. **Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S.** (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 8024–8035. https://pytorch.org/docs/stable/
15. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E.** (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
16. **Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R.** (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929–1958.
