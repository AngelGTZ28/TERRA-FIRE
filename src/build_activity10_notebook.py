"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Engine
Activity 10: Reproducible Jupyter Notebook Generator & Executor
Creates and executes:
  - notebooks/explainable_ai_workshop.ipynb
  - Work/explainable_ai_workshop.ipynb
==============================================================================
"""

import os
import shutil
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
NB_REPO_PATH = os.path.join(PROJECT_ROOT, "notebooks", "explainable_ai_workshop.ipynb")
NB_WORK_PATH = os.path.join(PROJECT_ROOT, "Work", "explainable_ai_workshop.ipynb")


def build_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # ------------------------------------------------------------------
    # HEADER & CONTINUITY
    # ------------------------------------------------------------------
    md("""
# 🔥 TERRA-FIRE — Activity 10: Explainable AI Workshop
### **Predictive Performance $\\rightarrow$ Model Explainability (Global & Local SHAP + LIME)**

- **Institution:** Universidad Tecnológica El Retoño (UTR) — Information Technologies and Digital Innovation Engineering
- **Subject:** Data Science (`LITD9A`) | **Term:** September – December 2026
- **Professor:** Dr. Sergio Valadez Godínez
- **Students:** Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)
- **Repository:** [https://github.com/AngelGTZ28/TERRA-FIRE](https://github.com/AngelGTZ28/TERRA-FIRE)

---

### Strict Methodological Mandate
1. **Zero Retraining / Zero Tuning:** This notebook does **NOT** train new predictive models, does **NOT** modify hyperparameters, and does **NOT** optimize accuracy. It loads the pre-trained, validated model bundle persisted in `models/mlp_ann_model.pkl` (Activity 7), cross-referenced read-only with `models/kmeans_segmentation_model.pkl` (Activity 8) and `models/deep_dnn_model.pt` (Activity 9).
2. **No Duplication of Earlier Activities:** Dataset discovery, ETL, EDA, PCA derivation, K-Means clustering, and model validation benchmarks are already completed in Activities 3–9.
3. **Conditional Image-Processing Note:** Because `terra_fire_spatiotemporal_matrix_v1.parquet` ($18,275 \\times 22$) is a structured spatiotemporal tabular feature store with pre-extracted satellite biophysical/topographic indices (`ndmi`, `elevation_m`, `slope_deg`), pixel-level Grad-CAM saliency maps do not apply; instead, **SHAP** and **LIME** operate directly on the 12 standardized physical predictors.
""")

    # ------------------------------------------------------------------
    # PHASE 1: EXPLAINABILITY DESIGN (STEP 1)
    # ------------------------------------------------------------------
    md("""
---
## Phase 1: Explainability Design
### Step 1 — Explainability Strategy Definition

We load the immutable Parquet dataset in read-only mode, reconstruct the exact deterministic **80/20 stratified train/test split** (`random_state=42`: $14,620$ train / $3,655$ holdout test), and verify 100% prediction parity with the persisted Activity 7 `MLPClassifier (64×32 ReLU)` without retraining.
""")

    code("""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from IPython.display import display, Image, Markdown

warnings.filterwarnings("ignore")

# Resolve project root cleanly whether launched from notebooks/ or Work/
CWD = os.getcwd()
if os.path.exists(os.path.join(CWD, "src", "explainable_ai_workshop.py")):
    PROJECT_ROOT = CWD
elif os.path.exists(os.path.join(os.path.dirname(CWD), "src", "explainable_ai_workshop.py")):
    PROJECT_ROOT = os.path.dirname(CWD)
else:
    raise FileNotFoundError("Could not locate TERRA-FIRE project root.")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import shap
import lime
import sklearn
import torch
from src.explainable_ai_workshop import (
    load_immutable_dataset_and_models,
    select_four_audit_cases,
    run_shap_analysis,
    run_lime_analysis,
    CORE_FEATURES_12,
    FEATURE_LABELS,
)

print(f"Project Root : {PROJECT_ROOT}")
print(f"Python       : {sys.version.split()[0]}")
print(f"SHAP         : {shap.__version__}")
print(f"Scikit-Learn : {sklearn.__version__}")
print(f"PyTorch      : {torch.__version__}")
""")

    code("""
# Load immutable dataset & persisted pre-trained models (STRICT READ-ONLY, NO RETRAINING)
bundle = load_immutable_dataset_and_models()
vm = bundle["verified_metrics"]

parity_df = pd.DataFrame([
    {"Metric": "Model Explained", "Value": vm["model_name"]},
    {"Metric": "Persisted Artifact", "Value": vm["model_artifact"]},
    {"Metric": "Trainable Parameters (Frozen)", "Value": f"{vm['n_params_12d']:,}"},
    {"Metric": "Train / Holdout Test Partition", "Value": f"{vm['n_train']:,} / {vm['n_test']:,} ({vm['pos_test']} test fires)"},
    {"Metric": "12D Holdout ROC-AUC", "Value": f"{vm['roc_auc_12d']:.4f}"},
    {"Metric": "12D Holdout PR-AUC (5.93x lift)", "Value": f"{vm['pr_auc_12d']:.4f}"},
    {"Metric": "12D Calibrated F1 / Accuracy (tau*=0.615)", "Value": f"{vm['f1_cal_12d']:.4f} / {vm['accuracy_cal_12d']*100:.2f}%"},
    {"Metric": "12D Precision / Recall (tau*=0.615)", "Value": f"{vm['precision_cal_12d']*100:.2f}% / {vm['recall_cal_12d']*100:.2f}%"},
    {"Metric": "3D PCA Companion ROC-AUC", "Value": f"{vm['roc_auc_pca3']:.4f}"},
    {"Metric": "Activity 9 DeepWildfireDNN Cross-Ref ROC-AUC", "Value": f"{vm['dl1_crossref_roc_auc']:.4f}"},
])
display(parity_df)
""")

    md("""
#### Deliverable 1 — Explainability Strategy Matrix

| Element | Description |
| :--- | :--- |
| **Model** | Persisted Activity 7 **`MLPClassifier (64×32 ReLU)`** (`models/mlp_ann_model.pkl`, $2,945$ frozen parameters, Test $\\text{ROC-AUC}=0.9049$, $\\text{PR-AUC}=0.2839$, $\\text{Accuracy}=92.45\\%$ at $\\tau^*=0.615$) operating on the 12 standardized physical predictors via its fitted `StandardScaler`, cross-referenced read-only against its **3D Orthogonal PCA MLP companion** ($\\text{ROC-AUC}=0.8205$), Activity 8 **`KMeans (K*=4)`** regimes, and Activity 9 **`DeepWildfireDNN`** ($23,265$ params). |
| **Prediction Objective** | Estimate calibrated 48–72 hour forward-looking wildfire ignition probability $\\hat{f}(\\mathbf{x}) = \\hat{P}(\\text{fire\\_ignition\\_48h}=1 \\mid \\mathbf{x})$ across 25 regional monitoring nodes (`AGS_V01`–`AGS_V25`) in Aguascalientes & Sierra Fría under $4.79\\%$ class prevalence. |
| **Explainability Goal** | Decompose the black-box neural network's global feature hierarchy and local per-observation risk drivers using **SHAP** (game-theoretic exact additivity) and **LIME** (local linear surrogate perturbations) to verify alignment with wildfire physics, audit False Positives and False Negatives, and diagnose collinearity risks before operational deployment. |
| **Stakeholders** | (1) **CONAFOR & Civil Protection Dispatchers** (justify anticipatory brigade pre-positioning); (2) **Rural Ejidatarios & Agricultural Producers** (transparent NOM-015-SEMARNAT/AGRICULTURA-2023 burn advisories); (3) **Community Fire Brigades** (offline tactical risk trust); (4) **Data Science Auditors & Academic Evaluators** (Responsible AI governance). |
""")

    # ------------------------------------------------------------------
    # PHASE 1: STEP 2 — SHAP ANALYSIS
    # ------------------------------------------------------------------
    md("""
---
### Step 2 — SHAP Analysis (Global & Local Explanations)

We apply model-agnostic **KernelSHAP** (`shap.KernelExplainer`) anchored on a deterministic $K=50$ `shap.kmeans(X_train_scaled, 50)` background summary, computing exact additive Shapley values $\\phi_j(\\mathbf{x}_i)$ across a stratified out-of-sample test subset ($N_{\\text{SHAP}} = 300$) plus high-precision local explanations ($600$ coalition samples) for 4 selected representative and critical test observations. We also compute exact 3D PCA SHAP ($2^3=8$ coalitions) and cross-model SHAP concordance against Activity 9's `DeepWildfireDNN`.
""")

    code("""
# Select 4 deterministic representative & critical out-of-sample test cases
cases = select_four_audit_cases(bundle)

# Execute Global & Local SHAP Analysis (deterministic random_state=42)
shap_res = run_shap_analysis(bundle, cases, n_shap=300, nsamples_global=250, nsamples_local=600)

print(f"\\nSHAP Efficiency Audit -> Base Value phi_0 = {shap_res['expected_value']:.5f} | "
      f"Max Additivity Error = {shap_res['max_additivity_error']:.2e} | "
      f"Mean Error = {shap_res['mean_additivity_error']:.2e}")
""")

    code("""
# Display Deliverable 2 — SHAP Interpretation Matrix (All 12 Physical Predictors)
shap_table = pd.DataFrame([
    {
        "Rank": d["shap_rank"],
        "Feature": d["feature"],
        "Physical Variable": d["label"],
        "Mean |SHAP|": round(d["mean_abs_shap"], 5),
        "Share (%)": round(d["share_pct"], 2),
        "Spearman rho(x, phi)": round(d["spearman_val_vs_shap"], 3),
        "Mean phi (True Fires)": round(d["mean_shap_true_fires"], 4),
        "Mean phi (Baselines)": round(d["mean_shap_baselines"], 4),
        "Direction": d["direction"],
    }
    for d in shap_res["global_ranking"]
])
display(shap_table)

print("\\n3D Orthogonal PCA MLP Exact SHAP (Zero Collinearity Verification):")
pca_df = pd.DataFrame([
    {
        "Component": comp,
        "Mean |SHAP|": round(shap_res["pca3_shap"]["mean_abs_shap"][comp], 5),
        "Spearman rho(PC, phi)": round(shap_res["pca3_shap"]["spearman_val_vs_shap"][comp], 3),
    }
    for comp in ["PC1", "PC2", "PC3"]
])
display(pca_df)
""")

    # ------------------------------------------------------------------
    # PHASE 2: LOCAL AND GLOBAL INTERPRETABILITY (STEP 3 — LIME)
    # ------------------------------------------------------------------
    md("""
---
## Phase 2: Local and Global Interpretability
### Step 3 — LIME Analysis (4 Representative & Critical Test Cases + 60-Sample Consistency Audit)

We fit `LimeTabularExplainer` on `X_train_scaled` with instance-centered continuous perturbation (`discretize_continuous=False`, `sample_around_instance=True`, `kernel_width=1.5`, $5,000$ perturbations) and explain:
- **Case 1 (Representative True Positive):** Quadrant IV extreme heatwave & agricultural interface ignition (`AGS_V14 @ 2023-06-03`, $y=1, \\hat{p}=0.968$).
- **Case 2 (Representative True Negative):** High-altitude Sierra Fría forest sanctuary clearance (`AGS_V16 @ 2024-10-28`, $y=0, \\hat{p}<0.001$).
- **Case 3 (Critical False Positive):** Unignited extreme fire-weather day (`AGS_V19 @ 2023-06-20`, $y=0, \\hat{p}=0.985$) auditing false-alarm drivers.
- **Case 4 (Critical False Negative / Borderline):** Missed winter cured-biomass ignition (`AGS_V14 @ 2023-01-01`, $y=1, \\hat{p}=0.415 < \\tau^*=0.615$) auditing blind spots.
""")

    code("""
# Execute LIME local explanations + 60-observation stratified cross-method consistency audit
lime_res = run_lime_analysis(bundle, cases, shap_res, n_lime_audit=60, num_samples=5000)

# Display Deliverable 3 — LIME Explanation Matrix across the 4 audit cases
lime_rows = []
for c in lime_res["cases"]:
    top4 = c["lime_ordered_factors"][:4]
    key_str = "; ".join(f"{f['feature']} ({f['lime_weight']:+.3f})" for f in top4)
    lime_rows.append({
        "Case": f"{c['case_id']} ({c['category']})",
        "Observation": f"{c['voxel_id']} @ {c['timestamp']} ({c['fuel_type']}, C{c['cluster_id']})",
        "y_true": c["y_true"],
        "Model p_hat": round(c["prob_mlp_12d"], 4),
        "LIME g_hat": round(c["lime_local_pred"], 4),
        "LIME R^2": round(c["lime_r2_fidelity"], 3),
        "Local SHAP-LIME rho": round(c["local_shap_lime_spearman_signed"], 3),
        "Top 4 LIME Contributors (w_j * z_ij)": key_str,
    })
display(pd.DataFrame(lime_rows))
""")

    # ------------------------------------------------------------------
    # PHASE 2: STEP 4 — EXPLAINABILITY DASHBOARD
    # ------------------------------------------------------------------
    md("""
---
### Step 4 — Explainability Visualization (Deliverable 4 — Explainability Dashboard)

We display the 4 publication-grade (300 DPI) Explainability Dashboard figures (`fig41`–`fig44`) generated from the exact SHAP and LIME tensors above.
""")

    code("""
fig_dir = os.path.join(PROJECT_ROOT, "Work", "figures")
if not os.path.exists(os.path.join(fig_dir, "fig41_xai_shap_global_summary_and_bar.png")):
    fig_dir = os.path.join(PROJECT_ROOT, "reports", "figures")

dashboard_specs = [
    (
        "fig41_xai_shap_global_summary_and_bar.png",
        "Figure 41 — Global SHAP Feature Importance & Beeswarm Impact Summary",
        "Explains global feature dominance and directional polarity across N=300 stratified holdout records.",
        "dist_agri_m (#1, 22.15%, rho=-0.960) and dist_roads_m (#2, 19.02%) dominate spatial gating, followed by elevation_m (#3, 13.12%), slope_deg (#4, 8.44%), soil_moist_mean (#5, 7.73%), and days_since_rain (#6, 7.03%).",
        "Confirms agricultural interface proximity is the #1 actionable lever for NOM-015 burn advisories while exposing collinear sign-inversion on dist_roads_m."
    ),
    (
        "fig42_xai_shap_local_waterfall_and_dependence.png",
        "Figure 42 — Local SHAP Waterfall Breakdowns (Case 1 TP vs. Case 4 FN) & Interaction Dependence",
        "Decomposes exact additive probability paths from phi_0=0.153 to p_hat for TP vs. FN and maps non-linear interactions.",
        "Case 1 accumulates +0.814 risk coherently across agri proximity (+0.227), valley elevation (+0.126), NDMI (+0.100), VPD (+0.095), and soil moisture (+0.086). Case 4 is suppressed below tau*=0.615 by mild winter VPD (-0.101).",
        "Provides dispatchers an auditable reason why winter cured-biomass fires require a lower advisory watch threshold (p >= 0.35 when NDMI < 0)."
    ),
    (
        "fig43_xai_lime_local_explanations_4cases.png",
        "Figure 43 — LIME Local Surrogate Explanations Across 4 Representative & Critical Test Cases",
        "Visualizes local linear surrogate feature weights w_j*z_ij across TP, TN, FP, and FN cases.",
        "LIME flags dist_agri_m as the #1 driver in all 4 cases (+0.163 TP, -0.113 TN, +0.154 FP, +0.186 FN), with local signed SHAP-LIME concordance rho=+0.45 to +0.89 and R^2=0.160-0.345.",
        "Demonstrates Case 3 (FP, p=0.985) is a physically genuine extreme fire-weather day lacking only a human spark, not a model malfunction."
    ),
    (
        "fig44_xai_shap_vs_lime_consistency_and_trust.png",
        "Figure 44 — Cross-Method Attribution Consistency & Ecological Regime Trust Audit",
        "Compares SHAP vs. LIME vs. Act. 7 Permutation Importance and audits mean signed SHAP across Activity 8 Clusters 0-3.",
        "Global SHAP vs. LIME reaches Spearman rho=0.909 (p=4.19e-5), Kendall tau=0.758, SHAP vs. PermImp rho=0.909, and MLP vs. Act. 9 Deep DNN rho=0.755.",
        "Proves multi-method convergence and confirms physically coherent monsoon suppression (C3 soil moisture -0.041) and heatwave amplification (C2 VPD/RH/soil all positive)."
    ),
]

for fname, title, what, obs, rel in dashboard_specs:
    display(Markdown(f"#### {title}\\n- **What is being explained:** {what}\\n- **Key observations:** {obs}\\n- **Practical relevance:** {rel}"))
    display(Image(filename=os.path.join(fig_dir, fname), width=920))
""")

    # ------------------------------------------------------------------
    # PHASE 3: TRANSPARENCY ASSESSMENT & INSIGHTS (STEPS 5 & 6)
    # ------------------------------------------------------------------
    md("""
---
## Phase 3: Transparency Assessment & Explainability Insights
### Steps 5 & 6 — Cross-Method Consistency, Regime-Conditioned Audit & Risk Disclosure
""")

    code("""
cm = lime_res["consistency_metrics"]
consistency_df = pd.DataFrame([
    {"Verification Axis": "Global SHAP vs. Aggregated LIME (|w*z|, N=60)", "Statistic": f"Spearman rho = {cm['global_shap_vs_lime_spearman_rho']:.4f}", "p-value / Notes": f"p = {cm['global_shap_vs_lime_spearman_p']:.2e} (Very Strong)"},
    {"Verification Axis": "Global SHAP vs. Aggregated LIME (Rank Concordance)", "Statistic": f"Kendall tau = {cm['global_shap_vs_lime_kendall_tau']:.4f}", "p-value / Notes": f"p = {cm['global_shap_vs_lime_kendall_p']:.2e}"},
    {"Verification Axis": "Matched-Sample SHAP vs. LIME (Same N=60 rows)", "Statistic": f"Spearman rho = {cm['matched_shap_vs_lime_spearman_rho']:.4f}", "p-value / Notes": f"p = {cm['matched_shap_vs_lime_spearman_p']:.2e}"},
    {"Verification Axis": "Global SHAP vs. Act. 7 Permutation Importance", "Statistic": f"Spearman rho = {cm['global_shap_vs_perm_spearman_rho']:.4f}", "p-value / Notes": f"p = {cm['global_shap_vs_perm_spearman_p']:.2e}"},
    {"Verification Axis": "Cross-Model: Act. 7 MLP vs. Act. 9 DeepWildfireDNN SHAP", "Statistic": f"Spearman rho = {shap_res['mlp_vs_dl_spearman']['spearman_rho']:.4f}", "p-value / Notes": f"p = {shap_res['mlp_vs_dl_spearman']['p_value']:.2e}"},
    {"Verification Axis": "Local Signed SHAP vs. LIME Agreement (N=60)", "Statistic": f"Median rho = {cm['median_local_signed_shap_lime_rho']:.4f}", "p-value / Notes": f"Mean rho = {cm['mean_local_signed_shap_lime_rho']:.4f}"},
    {"Verification Axis": "Local LIME Linear Surrogate Fidelity (N=60)", "Statistic": f"Mean R^2 = {cm['mean_local_lime_r2']:.4f}", "p-value / Notes": f"Median = {cm['median_local_lime_r2']:.4f} (SD = {cm['std_local_lime_r2']:.4f})"},
    {"Verification Axis": "SHAP Exact Additivity Efficiency Error (N=300)", "Statistic": f"Max Err = {shap_res['max_additivity_error']:.2e}", "p-value / Notes": "Machine precision exact"},
])
display(consistency_df)

# Regime-Conditioned Mean Signed SHAP table across Activity 8 Clusters 0-3
regime_df = pd.DataFrame({
    f"C{cid}: {info['cluster_name'].split(': ')[1]} (p={info['mean_pred_prob']:.2f})": info["mean_signed_shap"]
    for cid, info in sorted(shap_res["regime_shap"].items())
}).round(4)
print("\\nRegime-Conditioned Mean Signed SHAP E[phi_j | Cluster]:")
display(regime_df)
""")

    # ------------------------------------------------------------------
    # PHASE 4: RESPONSIBLE AI ASSESSMENT & EXECUTIVE SUMMARY (STEPS 7 & 8)
    # ------------------------------------------------------------------
    md("""
---
## Phase 4: Responsible AI Assessment & Final Recommendation
### Step 7 — Explainable AI Assessment Matrix

| Criterion | Assessment | Evidence |
| :--- | :---: | :--- |
| **Interpretability** | **HIGH** | Every single prediction of the 2,945-parameter `MLPClassifier (64×32)` is decomposed into exact probability contributions ($\\max|\\text{err}| = 2.16 \\times 10^{-15}$) across 12 physical variables in native units (m, °C, %, kPa, NDMI), complemented by local LIME feature rules. |
| **Transparency** | **HIGH** | Full end-to-end traceability from immutable Parquet data $\\rightarrow$ frozen Activity 7 model (`models/mlp_ann_model.pkl`) $\\rightarrow$ deterministic KernelSHAP ($K=50$) & LIME ($5,000$ perturbations) $\\rightarrow$ explicit disclosure of collinear weight cancellation (`dist_roads_m`, `days_since_rain`) and moderate LIME $R^2$ ($0.286$). |
| **Stakeholder Readiness** | **HIGH (With UI Translation Layer)** | Waterfall and LIME charts translate seamlessly into human-actionable CONAFOR dispatch briefs and NOM-015 rural burn advisories (*"High alert driven by 350 m agricultural interface + 3.4 kPa VPD + 0.154 soil moisture"*), provided collinear spatial features (`dist_agri_m` + `dist_roads_m`) are grouped into a single *"Anthropogenic Interface"* indicator for non-technical users. |
| **Ethical Considerations** | **MANAGED / AUDITED** | Audited 3 key Responsible AI risks: (1) *Territorial/Rural Bias* — model heavily penalizes agricultural proximity (`22.15%` SHAP share), requiring advisories to empower safe NOM-015 burning rather than stigmatize ejidatarios; (2) *Collinear Sign-Inversion* — raw `dist_roads_m` local sign should never be misread as "roads prevent fires" without showing its pairing with `dist_agri_m`; (3) *Asymmetric Error Harm* — winter cured-biomass FNs (Case 4) warrant a lower Cluster 0 Advisory Watch threshold ($\\hat{p} \\ge 0.35$). |

---

### Step 8 — Formal Explainability Recommendation & Mandatory Executive Summary

> **Formal Classification:** **`EXPLAINABLE AND READY`**

#### Executive Summary
1. **Model Explained:** Persisted Activity 7 **`MLPClassifier (64×32 ReLU, 12D)`** (`models/mlp_ann_model.pkl`, $2,945$ frozen parameters, Test $\\text{ROC-AUC}=0.9049$, $\\text{PR-AUC}=0.2839$, $\\text{Accuracy}=92.45\\%$, $\\tau^*=0.615$), loaded strictly read-only without retraining and cross-referenced against its **3D Orthogonal PCA MLP companion** ($\\text{ROC-AUC}=0.8205$), Activity 8 **K-Means regimes**, and Activity 9 **`DeepWildfireDNN`**.
2. **SHAP Findings:** KernelSHAP ($N=300$ stratified holdout records, $K=50$ background, max additivity error $= 2.16 \\times 10^{-15}$, base value $\\phi_0 = 0.1534$) proves that anthropogenic-topographic gating (`dist_agri_m` $22.15\\%$, `dist_roads_m` $19.02\\%$, `elevation_m` $13.12\\%$, `slope_deg` $8.44\\%$) establishes territorial ignition susceptibility ($62.74\\%$ combined share), while dynamic fuel-weather desiccation (`soil_moist_mean` $7.73\\%$, `days_since_rain` $7.03\\%$, `vpd_72h_max_kpa` $4.41\\%$, `ndmi` $4.24\\%$, `vpd_max_kpa` $4.18\\%$, `rh_2m_min_pct` $3.85\\%$, `temp_2m_max_c` $3.71\\%$, `precip_72h_sum_mm` $2.10\\%$) modulates daily ignition timing ($37.26\\%$ share). Exact 3D PCA SHAP confirms monotonic, zero-inversion behavior (`PC1` $\\rho=+0.958$, `PC2` $\\rho=-0.919$, `PC3` $\\rho=-0.818$).
3. **LIME Findings:** Across 4 representative and critical cases (TP, TN, FP, FN), LIME consistently places `dist_agri_m` as the #1 local driver ($+0.163$ in Case 1 TP; $-0.113$ in Case 2 TN; $+0.154$ in Case 3 FP; $+0.186$ in Case 4 FN) with strong local signed agreement against SHAP (median $\\rho = +0.730$, up to $+0.893$ in Case 2 and $+0.813$ in Case 4). Moderate linear surrogate fidelity (mean $R^2 = 0.286$) reflects MLP sigmoid curvature, validating SHAP as primary attribution engine and LIME as a complementary directional sanity-check.
4. **Key Predictive Drivers:** (a) **Agricultural Parcel Proximity (`dist_agri_m < 1,000 m`)**, (b) **Valley Elevation & Low Slope Terrain**, (c) **Volumetric Soil Moisture Depletion (`soil_moist_mean`)**, and (d) **Atmospheric Desiccation (`vpd_max_kpa`, `rh_2m_min_pct`, `temp_2m_max_c`) & Canopy Curing (`ndmi`)**.
5. **Transparency Assessment:** **HIGH** — supported by statistically rigorous multi-method convergence (SHAP vs. LIME Spearman $\\rho = 0.9091, p = 4.19 \\times 10^{-5}$; SHAP vs. Permutation Importance $\\rho = 0.9091$; MLP vs. Activity 9 Deep DNN $\\rho = 0.7552, p = 0.0045$), physically coherent regime-conditioned attribution across Clusters 0–3, and transparent disclosure of collinearity suppressor artifacts and winter cured-biomass blind spots.
6. **Explainability Recommendation:** **`EXPLAINABLE AND READY`** — approve TERRA-FIRE's XAI explanation layer for operational decision-support prototyping alongside two concrete governance guardrails: (1) group collinear spatial covariates (`dist_agri_m` + `dist_roads_m`) into a unified *"Anthropogenic Interface"* factor in field UIs (or pair with orthogonal PCA explanations), and (2) enable a Cluster 0 winter cured-biomass Advisory Watch tier ($\\hat{p} \\ge 0.35$ when `NDMI < 0`) to mitigate Case 4-style False Negatives.
""")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14.2",
        },
    }

    os.makedirs(os.path.dirname(NB_REPO_PATH), exist_ok=True)
    with open(NB_REPO_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[NB] Wrote unexecuted notebook -> {NB_REPO_PATH}")

    # Execute all cells deterministically
    ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
    with open(NB_REPO_PATH, "r", encoding="utf-8") as f:
        nb_exec = nbf.read(f, as_version=4)
    ep.preprocess(nb_exec, {"metadata": {"path": os.path.dirname(NB_REPO_PATH)}})

    with open(NB_REPO_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb_exec, f)
    os.makedirs(os.path.dirname(NB_WORK_PATH), exist_ok=True)
    shutil.copy2(NB_REPO_PATH, NB_WORK_PATH)
    print(f"[NB] Executed and saved -> {NB_REPO_PATH}")
    print(f"[NB] Mirrored executed notebook -> {NB_WORK_PATH}")


if __name__ == "__main__":
    build_notebook()
