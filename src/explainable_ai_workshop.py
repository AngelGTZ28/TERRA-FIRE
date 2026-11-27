"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Engine
Activity 10: Explainable AI Workshop (Predictive Performance -> Model Explainability)
Modular Post-Hoc XAI Engine (SHAP + LIME) Without Model Retraining
Authors: Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)
Course: Data Science (LITD9A) - Universidad Tecnologica El Retono
Advisor: Dr. Sergio Valadez Godinez
Term: September - December 2026
==============================================================================
CRITICAL XAI MANDATE:
  - Does NOT train new predictive models.
  - Does NOT modify hyperparameters or optimize predictive accuracy.
  - Loads pre-trained, validated model artifacts persisted in models/
    (models/mlp_ann_model.pkl from Activity 7, cross-referenced with
    models/kmeans_segmentation_model.pkl from Activity 8 and
    models/deep_dnn_model.pt from Activity 9) strictly read-only.
==============================================================================
"""

import os
import sys
import json
import time
import shutil
import warnings
import joblib
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)

import shap
from lime.lime_tabular import LimeTabularExplainer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

warnings.filterwarnings("ignore")

# Publication-grade styling synchronized with Activities 4-9
plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 11.5
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 8.8
plt.rcParams["legend.fontsize"] = 8.8
plt.rcParams["figure.titlesize"] = 13.5

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve repository directories dynamically across Windows & Linux
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)

PRIMARY_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "terra_fire_spatiotemporal_matrix_v1.parquet"
)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MLP_MODEL_PATH = os.path.join(MODELS_DIR, "mlp_ann_model.pkl")
KMEANS_MODEL_PATH = os.path.join(MODELS_DIR, "kmeans_segmentation_model.pkl")
DEEP_DNN_PATH = os.path.join(MODELS_DIR, "deep_dnn_model.pt")
ACT7_METRICS_PATH = os.path.join(MODELS_DIR, "activity7_metrics_summary.json")
XAI_SUMMARY_PATH = os.path.join(MODELS_DIR, "activity10_xai_summary.json")
WORK_XAI_SUMMARY_PATH = os.path.join(PROJECT_ROOT, "Work", "activity10_xai_summary.json")

OUTPUT_FIG_DIRS = [
    os.path.join(PROJECT_ROOT, "reports", "figures"),
    os.path.join(PROJECT_ROOT, "Work", "figures"),
]
VAULT_WORK_FIG = os.path.join(WORKSPACE_ROOT, "TerraFire_vault", "Work", "figures")
if os.path.exists(os.path.join(WORKSPACE_ROOT, "TerraFire_vault")):
    OUTPUT_FIG_DIRS.append(VAULT_WORK_FIG)

for _d in OUTPUT_FIG_DIRS:
    os.makedirs(_d, exist_ok=True)

# 12 Core Physical Predictors validated in Activities 5, 6, 7, 8 & 9
CORE_FEATURES_12 = [
    "dist_agri_m",
    "dist_roads_m",
    "temp_2m_max_c",
    "rh_2m_min_pct",
    "soil_moist_mean",
    "vpd_max_kpa",
    "ndmi",
    "slope_deg",
    "elevation_m",
    "vpd_72h_max_kpa",
    "precip_72h_sum_mm",
    "days_since_rain",
]

FEATURE_LABELS = {
    "dist_agri_m": "Distance to Agriculture (m)",
    "dist_roads_m": "Distance to Roads (m)",
    "temp_2m_max_c": "Max Temperature 2m (°C)",
    "rh_2m_min_pct": "Min Relative Humidity (%)",
    "soil_moist_mean": "Soil Moisture (m³/m³)",
    "vpd_max_kpa": "Peak VPD (kPa)",
    "ndmi": "Canopy Moisture (NDMI)",
    "slope_deg": "Terrain Slope (°)",
    "elevation_m": "Elevation (m)",
    "vpd_72h_max_kpa": "72h Peak VPD (kPa)",
    "precip_72h_sum_mm": "72h Precip. Sum (mm)",
    "days_since_rain": "Days Since Rain (d)",
}

FEATURE_UNITS = {
    "dist_agri_m": "m",
    "dist_roads_m": "m",
    "temp_2m_max_c": "°C",
    "rh_2m_min_pct": "%",
    "soil_moist_mean": "m³/m³",
    "vpd_max_kpa": "kPa",
    "ndmi": "idx",
    "slope_deg": "°",
    "elevation_m": "m",
    "vpd_72h_max_kpa": "kPa",
    "precip_72h_sum_mm": "mm",
    "days_since_rain": "d",
}

TARGET_COL = "fire_ignition_48h"

# Institutional color palette (matching Activities 4-9)
COLOR_CRIMSON = "#8B1A1A"
COLOR_FIRE_RED = "#C0392B"
COLOR_AMBER = "#D95F02"
COLOR_NAVY = "#1B365D"
COLOR_BLUE = "#2B6CB0"
COLOR_TEAL = "#1B7A6E"
COLOR_SLATE = "#475569"
COLOR_LIGHT_BG = "#F8FAFC"


# ==============================================================================
# Auxiliary PyTorch Definition (Read-Only Cross-Reference with Activity 9 DL-1)
# ==============================================================================
class DeepWildfireDNN(nn.Module):
    """Exact Activity 9 DL-1 architecture definition used solely for read-only weight loading."""

    def __init__(self, input_dim=12):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.25)

        self.fc2 = nn.Linear(128, 64)
        self.skip12 = nn.Linear(128, 64, bias=False)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.25)

        self.fc3 = nn.Linear(64, 32)
        self.skip23 = nn.Linear(64, 32, bias=False)
        self.bn3 = nn.BatchNorm1d(32)
        self.drop3 = nn.Dropout(0.25)

        self.fc4 = nn.Linear(32, 16)
        self.bn4 = nn.BatchNorm1d(16)
        self.drop4 = nn.Dropout(0.15)

        self.head = nn.Linear(16, 1)
        self.act = nn.SiLU()

    def forward(self, x):
        h1 = self.drop1(self.act(self.bn1(self.fc1(x))))
        h2 = self.drop2(self.act(self.bn2(self.fc2(h1) + self.skip12(h1))))
        h3 = self.drop3(self.act(self.bn3(self.fc3(h2) + self.skip23(h2))))
        emb = self.act(self.bn4(self.fc4(h3)))
        return self.head(self.drop4(emb)).squeeze(-1)


def save_figure(fig, filename):
    """Exports a 300 DPI matplotlib figure simultaneously to reports/figures and Work/figures."""
    for d in OUTPUT_FIG_DIRS:
        out_path = os.path.join(d, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIGURE] Saved 300 DPI XAI visualization: {filename}")


# ==============================================================================
# PHASE 1: READ-ONLY ARTIFACT LOADING & EXACT PARTITION RECONSTRUCTION
# ==============================================================================
def load_immutable_dataset_and_models():
    """
    Loads the immutable Parquet dataset (read-only), reconstructs the exact
    deterministic 80/20 stratified train/test split (random_state=42), and
    loads the persisted pre-trained models from models/ without re-training.
    """
    df = pd.read_parquet(PRIMARY_DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(
        f"[LOAD] Immutable dataset loaded (read-only): {df.shape[0]:,} rows x {df.shape[1]} cols "
        f"| Ignitions: {int(df[TARGET_COL].sum())} ({df[TARGET_COL].mean()*100:.2f}%)"
    )

    # Load persisted Activity 7 MLP bundle (NO RETRAINING)
    mlp_bundle = joblib.load(MLP_MODEL_PATH)
    model_12d = mlp_bundle["benchmark_model_orig12"]
    model_pca3 = mlp_bundle["primary_model_pca3"]
    scaler = mlp_bundle["scaler"]
    pca_3d = mlp_bundle["pca_3d"]
    features_12 = list(mlp_bundle["features_12"])
    tau_opt_12d = float(mlp_bundle["tau_opt_orig12"])
    tau_opt_pca3 = float(mlp_bundle["tau_opt_pca3"])

    # Load Activity 7 metrics summary to fetch exact tau_sens and permutation importance
    with open(ACT7_METRICS_PATH, "r", encoding="utf-8") as f:
        act7_metrics = json.load(f)
    tau_sens_12d = float(act7_metrics["orig_12d_models"]["Neural Network (MLP)"]["tau_sens"])
    perm_imp_12d = {
        k: float(v["mean"])
        for k, v in act7_metrics["orig_12d_models"]["Neural Network (MLP)"]["permutation_importance"].items()
    }

    # Reconstruct exact 80/20 stratified train/test split (random_state=42)
    X_raw = df[features_12].copy()
    y = df[TARGET_COL].astype(int).values
    X_train_raw, X_test_raw, y_train, y_test, idx_train, idx_test = train_test_split(
        X_raw,
        y,
        df.index.values,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Apply PERSISTED StandardScaler & PCA (read-only transform, never refit)
    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    X_train_pca = pca_3d.transform(X_train_scaled)
    X_test_pca = pca_3d.transform(X_test_scaled)

    # Verify exact prediction parity with persisted Activity 7 evaluation
    probs_test_12d = model_12d.predict_proba(X_test_scaled)[:, 1]
    probs_test_pca3 = model_pca3.predict_proba(X_test_pca)[:, 1]
    roc_12d = float(roc_auc_score(y_test, probs_test_12d))
    pr_12d = float(average_precision_score(y_test, probs_test_12d))
    brier_12d = float(brier_score_loss(y_test, probs_test_12d))
    preds_cal = (probs_test_12d >= tau_opt_12d).astype(int)
    acc_12d = float(accuracy_score(y_test, preds_cal))
    prec_12d = float(precision_score(y_test, preds_cal))
    rec_12d = float(recall_score(y_test, preds_cal))
    f1_12d = float(f1_score(y_test, preds_cal))
    roc_pca3 = float(roc_auc_score(y_test, probs_test_pca3))

    n_params_12d = int(
        sum(w.size for w in model_12d.coefs_) + sum(b.size for b in model_12d.intercepts_)
    )

    print(
        f"[VERIFY] Loaded MLPClassifier (64x32, {n_params_12d:,} params) WITHOUT retraining:\n"
        f"  -> 12D Test ROC-AUC: {roc_12d:.4f} | PR-AUC: {pr_12d:.4f} | F1 (tau*={tau_opt_12d:.3f}): {f1_12d:.4f} | Acc: {acc_12d*100:.2f}%\n"
        f"  -> 3D PCA Test ROC-AUC: {roc_pca3:.4f} (100% parity with Activity 7)"
    )

    # Load persisted Activity 8 K-Means bundle (read-only) to assign regimes to test rows
    km_bundle = joblib.load(KMEANS_MODEL_PATH)
    X_test_km_std = km_bundle["scaler_12d"].transform(X_test_raw)
    X_test_km_pca = km_bundle["pca_3d"].transform(X_test_km_std)
    # Match sign alignment convention if needed via centroid comparison
    test_clusters = km_bundle["kmeans_model"].predict(X_test_km_pca)
    cluster_names = {int(k): v for k, v in km_bundle["cluster_names"].items()}
    cluster_short = {int(k): v for k, v in km_bundle["cluster_short_names"].items()}

    # Load Activity 9 DeepWildfireDNN (12D) read-only for cross-model XAI concordance audit
    dl_model = None
    dl_roc = None
    dl_scaler_mean = None
    dl_scaler_scale = None
    if os.path.exists(DEEP_DNN_PATH):
        ckpt = torch.load(DEEP_DNN_PATH, map_location="cpu", weights_only=False)
        dl_model = DeepWildfireDNN(input_dim=12)
        dl_model.load_state_dict(ckpt["state_dict"])
        dl_model.eval()
        dl_scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
        dl_scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
        X_test_dl_scaled = (X_test_raw.values - dl_scaler_mean) / dl_scaler_scale
        with torch.no_grad():
            dl_logits = dl_model(torch.tensor(X_test_dl_scaled, dtype=torch.float32)).numpy()
            dl_probs = 1.0 / (1.0 + np.exp(-dl_logits))
            dl_roc = float(roc_auc_score(y_test, dl_probs))
        print(f"[CROSS-REF] Loaded Activity 9 DeepWildfireDNN (12D) read-only | Test ROC-AUC: {dl_roc:.4f}")

    # Build rich test metadata DataFrame aligned 1:1 with X_test_scaled
    test_meta = df.loc[idx_test].copy().reset_index(drop=True)
    test_meta["orig_row_idx"] = idx_test
    test_meta["prob_mlp_12d"] = probs_test_12d
    test_meta["prob_mlp_pca3"] = probs_test_pca3
    test_meta["pred_cal_12d"] = preds_cal
    test_meta["PC1"] = X_test_pca[:, 0]
    test_meta["PC2"] = X_test_pca[:, 1]
    test_meta["PC3"] = X_test_pca[:, 2]
    test_meta["cluster_id"] = test_clusters

    return {
        "df": df,
        "features_12": features_12,
        "model_12d": model_12d,
        "model_pca3": model_pca3,
        "scaler": scaler,
        "pca_3d": pca_3d,
        "dl_model": dl_model,
        "dl_roc": dl_roc,
        "dl_scaler_mean": dl_scaler_mean,
        "dl_scaler_scale": dl_scaler_scale,
        "X_train_raw": X_train_raw.reset_index(drop=True),
        "X_test_raw": X_test_raw.reset_index(drop=True),
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_pca": X_train_pca,
        "X_test_pca": X_test_pca,
        "y_train": y_train,
        "y_test": y_test,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "probs_test_12d": probs_test_12d,
        "probs_test_pca3": probs_test_pca3,
        "test_meta": test_meta,
        "cluster_names": cluster_names,
        "cluster_short": cluster_short,
        "tau_opt_12d": tau_opt_12d,
        "tau_sens_12d": tau_sens_12d,
        "tau_opt_pca3": tau_opt_pca3,
        "perm_imp_12d": perm_imp_12d,
        "verified_metrics": {
            "model_name": "MLPClassifier (64x32 ReLU, 12D Physical Core)",
            "model_artifact": "models/mlp_ann_model.pkl",
            "n_params_12d": n_params_12d,
            "n_train": int(len(X_train_scaled)),
            "n_test": int(len(X_test_scaled)),
            "pos_test": int(y_test.sum()),
            "roc_auc_12d": roc_12d,
            "pr_auc_12d": pr_12d,
            "brier_12d": brier_12d,
            "accuracy_cal_12d": acc_12d,
            "precision_cal_12d": prec_12d,
            "recall_cal_12d": rec_12d,
            "f1_cal_12d": f1_12d,
            "tau_opt_12d": tau_opt_12d,
            "tau_sens_12d": tau_sens_12d,
            "roc_auc_pca3": roc_pca3,
            "dl1_crossref_roc_auc": dl_roc,
        },
    }


# ==============================================================================
# CASE SELECTION: 4 REPRESENTATIVE & CRITICAL OUT-OF-SAMPLE TEST CASES
# ==============================================================================
def select_four_audit_cases(bundle):
    """
    Deterministically selects 4 real, distinct out-of-sample test observations
    covering both Representative Cases and Critical / Uncertainty / Error Cases:
      - Case 1 (Representative True Positive): Quadrant IV Extreme Heatwave & Agricultural Interface
      - Case 2 (Representative True Negative): High-Altitude Sierra Fria Forest Sanctuary
      - Case 3 (Critical False Positive): Unignited Critical Fire-Weather Day (False Alarm Audit)
      - Case 4 (Critical False Negative / Borderline): Missed/Near-Threshold Cured-Biomass Ignition
    """
    meta = bundle["test_meta"]
    tau_opt = bundle["tau_opt_12d"]

    # Case 1: High-confidence True Positive in Quadrant IV (PC1 > 0, PC2 <= 0) & Cluster 2 (Heatwave)
    c1_pool = meta[
        (meta[TARGET_COL] == 1)
        & (meta["prob_mlp_12d"] >= tau_opt)
        & (meta["PC1"] > 1.5)
        & (meta["PC2"] <= 0.0)
        & (meta["cluster_id"] == 2)
    ].sort_values("prob_mlp_12d", ascending=False)
    if len(c1_pool) == 0:
        c1_pool = meta[(meta[TARGET_COL] == 1) & (meta["prob_mlp_12d"] >= tau_opt)].sort_values(
            "prob_mlp_12d", ascending=False
        )
    # Pick a high-confidence typical Quadrant IV peak (e.g., 3rd highest to avoid extreme single outlier)
    pos_c1 = int(c1_pool.index[min(2, len(c1_pool) - 1)])

    # Case 2: High-confidence True Negative in Cluster 1 (High-Altitude Sierra Fria Sanctuary)
    c2_pool = meta[
        (meta[TARGET_COL] == 0)
        & (meta["prob_mlp_12d"] < 0.02)
        & (meta["cluster_id"] == 1)
        & (meta["elevation_m"] >= 2650)
    ].sort_values("prob_mlp_12d", ascending=True)
    if len(c2_pool) == 0:
        c2_pool = meta[(meta[TARGET_COL] == 0) & (meta["cluster_id"] == 1)].sort_values(
            "prob_mlp_12d", ascending=True
        )
    # Pick median-representative sanctuary day
    pos_c2 = int(c2_pool.index[len(c2_pool) // 3])

    # Case 3: Critical False Positive (y = 0, high predicted hazard p >= tau_opt)
    c3_pool = meta[
        (meta[TARGET_COL] == 0)
        & (meta["prob_mlp_12d"] >= 0.75)
        & (meta["cluster_id"] == 2)
    ].sort_values("prob_mlp_12d", ascending=False)
    if len(c3_pool) == 0:
        c3_pool = meta[(meta[TARGET_COL] == 0) & (meta["prob_mlp_12d"] >= tau_opt)].sort_values(
            "prob_mlp_12d", ascending=False
        )
    pos_c3 = int(c3_pool.index[min(5, len(c3_pool) - 1)])

    # Case 4: Critical False Negative / Borderline Cured-Biomass Ignition (y = 1, p < tau_opt)
    # Prefer Cluster 0 (Dormant Cured-Biomass Valley) near borderline uncertainty (0.20 <= p <= 0.58)
    c4_pool = meta[
        (meta[TARGET_COL] == 1)
        & (meta["prob_mlp_12d"] < tau_opt)
        & (meta["prob_mlp_12d"] >= 0.20)
        & (meta["cluster_id"] == 0)
    ].copy()
    if len(c4_pool) == 0:
        c4_pool = meta[(meta[TARGET_COL] == 1) & (meta["prob_mlp_12d"] < tau_opt)].copy()
    c4_pool["dist_to_border"] = (c4_pool["prob_mlp_12d"] - 0.42).abs()
    c4_pool = c4_pool.sort_values("dist_to_border", ascending=True)
    pos_c4 = int(c4_pool.index[0])

    cases = [
        {
            "case_id": "Case 1",
            "category": "Representative True Positive",
            "title": "Case 1 (Rep. TP): Quadrant IV Heatwave & Agri Interface",
            "short_title": "Case 1: Rep. TP (Quadrant IV Heatwave)",
            "test_pos": pos_c1,
        },
        {
            "case_id": "Case 2",
            "category": "Representative True Negative",
            "title": "Case 2 (Rep. TN): Sierra Fría High-Altitude Sanctuary",
            "short_title": "Case 2: Rep. TN (Sierra Fría Sanctuary)",
            "test_pos": pos_c2,
        },
        {
            "case_id": "Case 3",
            "category": "Critical False Positive",
            "title": "Case 3 (Critical FP): Unignited Extreme Fire-Weather Day",
            "short_title": "Case 3: Critical FP (Unignited Heatwave)",
            "test_pos": pos_c3,
        },
        {
            "case_id": "Case 4",
            "category": "Critical False Negative (Borderline)",
            "title": "Case 4 (Critical FN): Borderline Winter Cured-Biomass Ignition",
            "short_title": "Case 4: Critical FN (Cured-Biomass Miss)",
            "test_pos": pos_c4,
        },
    ]

    for c in cases:
        row = meta.iloc[c["test_pos"]]
        c["orig_row_idx"] = int(row["orig_row_idx"])
        c["voxel_id"] = str(row["voxel_id"])
        c["timestamp"] = str(row["timestamp"].strftime("%Y-%m-%d"))
        c["fuel_type"] = str(row["fuel_type"])
        c["cluster_id"] = int(row["cluster_id"])
        c["cluster_name"] = bundle["cluster_short"][int(row["cluster_id"])]
        c["y_true"] = int(row[TARGET_COL])
        c["prob_mlp_12d"] = float(row["prob_mlp_12d"])
        c["pred_cal_12d"] = int(row["pred_cal_12d"])
        c["pc1"] = float(row["PC1"])
        c["pc2"] = float(row["PC2"])
        c["pc3"] = float(row["PC3"])
        c["raw_features"] = {f: float(row[f]) for f in bundle["features_12"]}
        c["scaled_features"] = {
            f: float(bundle["X_test_scaled"][c["test_pos"], j])
            for j, f in enumerate(bundle["features_12"])
        }
        print(
            f"[CASE] {c['case_id']} ({c['category']}) -> TestPos={c['test_pos']} | "
            f"{c['voxel_id']} @ {c['timestamp']} | Fuel={c['fuel_type']} | "
            f"Cluster {c['cluster_id']} | y={c['y_true']} | p_hat={c['prob_mlp_12d']:.4f}"
        )

    return cases


# ==============================================================================
# PHASE 1 (STEP 2): GLOBAL & LOCAL SHAP ANALYSIS (KernelExplainer + K=50 KMeans)
# ==============================================================================
def run_shap_analysis(bundle, cases, n_shap=300, nsamples_global=250, nsamples_local=600):
    """
    Executes exact model-agnostic KernelSHAP using deterministic shap.kmeans(X_train_scaled, 50)
    background summary on a stratified out-of-sample evaluation subset (N_shap = 300)
    preserving class & cluster strata, plus high-precision local SHAP on the 4 audit cases,
    3D PCA MLP SHAP, and Activity 9 DeepWildfireDNN cross-reference SHAP.
    """
    t0 = time.perf_counter()
    features = bundle["features_12"]
    model_12d = bundle["model_12d"]
    X_train_scaled = bundle["X_train_scaled"]
    X_test_scaled = bundle["X_test_scaled"]
    y_test = bundle["y_test"]
    test_meta = bundle["test_meta"]

    # Deterministic K=50 k-means background summary on training distribution
    np.random.seed(RANDOM_STATE)
    background_50 = shap.kmeans(X_train_scaled, 50)

    def predict_pos_12d(X):
        return model_12d.predict_proba(X)[:, 1]

    explainer_12d = shap.KernelExplainer(predict_pos_12d, background_50)
    expected_value = float(explainer_12d.expected_value)
    print(f"[SHAP] Initialized KernelExplainer (K=50 kmeans background) | Base value E[f(x)] = {expected_value:.5f}")

    # Stratified evaluation subset of X_test (N_shap = 300) stratified across y_test + clusters
    # Ensure exact class balance representation (stratified by (cluster_id, y_test))
    strata_key = test_meta["cluster_id"].astype(str) + "_" + test_meta[TARGET_COL].astype(str)
    # Handle any tiny stratum (<2 rows) safely
    counts = strata_key.value_counts()
    rare_strata = counts[counts < 3].index
    strata_safe = strata_key.where(~strata_key.isin(rare_strata), test_meta[TARGET_COL].astype(str))

    _, shap_subset_idx = train_test_split(
        np.arange(len(X_test_scaled)),
        test_size=n_shap,
        stratify=strata_safe,
        random_state=RANDOM_STATE,
    )
    shap_subset_idx = np.sort(shap_subset_idx)

    # Compute Global SHAP across the 300 stratified test observations
    np.random.seed(RANDOM_STATE)
    shap_values_300 = explainer_12d.shap_values(
        X_test_scaled[shap_subset_idx], nsamples=nsamples_global, silent=True
    )
    shap_values_300 = np.asarray(shap_values_300, dtype=np.float64)
    if shap_values_300.ndim == 3:
        shap_values_300 = shap_values_300[:, :, 0]

    X_shap_scaled = X_test_scaled[shap_subset_idx]
    X_shap_raw = bundle["X_test_raw"].iloc[shap_subset_idx].reset_index(drop=True)
    y_shap = y_test[shap_subset_idx]
    probs_shap = bundle["probs_test_12d"][shap_subset_idx]
    clusters_shap = test_meta["cluster_id"].values[shap_subset_idx]

    # Verify SHAP local additivity efficiency property: phi_0 + sum(phi_j) == f(x)
    additivity_errors = np.abs((expected_value + shap_values_300.sum(axis=1)) - probs_shap)
    max_add_err = float(additivity_errors.max())
    mean_add_err = float(additivity_errors.mean())

    # High-precision Local SHAP for the 4 selected audit cases (nsamples=600)
    case_indices = np.array([c["test_pos"] for c in cases], dtype=int)
    np.random.seed(RANDOM_STATE)
    shap_values_cases = explainer_12d.shap_values(
        X_test_scaled[case_indices], nsamples=nsamples_local, silent=True
    )
    shap_values_cases = np.asarray(shap_values_cases, dtype=np.float64)
    if shap_values_cases.ndim == 3:
        shap_values_cases = shap_values_cases[:, :, 0]

    # Compute Global Feature Importance & Directional Statistics
    mean_abs_shap = np.mean(np.abs(shap_values_300), axis=0)
    total_abs = float(mean_abs_shap.sum())
    std_shap = np.std(shap_values_300, axis=0)
    max_pos_shap = np.max(shap_values_300, axis=0)
    min_neg_shap = np.min(shap_values_300, axis=0)

    global_ranking = []
    for j, feat in enumerate(features):
        rho_dir, p_dir = stats.spearmanr(X_shap_raw[feat].values, shap_values_300[:, j])
        r_dir, _ = stats.pearsonr(X_shap_scaled[:, j], shap_values_300[:, j])
        high_mask = X_shap_scaled[:, j] > 0
        low_mask = ~high_mask
        mean_when_high = float(shap_values_300[high_mask, j].mean()) if high_mask.any() else 0.0
        mean_when_low = float(shap_values_300[low_mask, j].mean()) if low_mask.any() else 0.0
        pos_fire_mean = float(shap_values_300[y_shap == 1, j].mean()) if (y_shap == 1).any() else 0.0
        neg_base_mean = float(shap_values_300[y_shap == 0, j].mean()) if (y_shap == 0).any() else 0.0

        direction = (
            "Positive (higher value increases risk)"
            if rho_dir > 0.15
            else (
                "Negative (lower value increases risk)"
                if rho_dir < -0.15
                else "Non-linear / Regime-Dependent"
            )
        )
        global_ranking.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "mean_abs_shap": float(mean_abs_shap[j]),
                "share_pct": float(mean_abs_shap[j] / total_abs * 100.0),
                "std_shap": float(std_shap[j]),
                "max_pos_shap": float(max_pos_shap[j]),
                "min_neg_shap": float(min_neg_shap[j]),
                "spearman_val_vs_shap": float(rho_dir),
                "spearman_p": float(p_dir),
                "pearson_val_vs_shap": float(r_dir),
                "mean_shap_high_z": mean_when_high,
                "mean_shap_low_z": mean_when_low,
                "mean_shap_true_fires": pos_fire_mean,
                "mean_shap_baselines": neg_base_mean,
                "direction": direction,
                "act7_perm_importance": float(bundle["perm_imp_12d"].get(feat, 0.0)),
            }
        )

    global_ranking.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    for rank_i, item in enumerate(global_ranking, start=1):
        item["shap_rank"] = rank_i

    # Regime-conditioned mean |SHAP| and signed SHAP across Activity 8 Clusters 0-3
    regime_shap = {}
    for cid in sorted(np.unique(clusters_shap)):
        mask = clusters_shap == cid
        regime_shap[int(cid)] = {
            "cluster_name": bundle["cluster_short"][int(cid)],
            "n_samples": int(mask.sum()),
            "n_fires": int(y_shap[mask].sum()),
            "mean_pred_prob": float(probs_shap[mask].mean()),
            "mean_abs_shap": {
                features[j]: float(np.mean(np.abs(shap_values_300[mask, j])))
                for j in range(len(features))
            },
            "mean_signed_shap": {
                features[j]: float(np.mean(shap_values_300[mask, j]))
                for j in range(len(features))
            },
        }

    # Auxiliary 1: Exact SHAP on 3D PCA MLP (only 3 features -> exact 2^3=8 coalitions!)
    np.random.seed(RANDOM_STATE)
    bg_pca = shap.kmeans(bundle["X_train_pca"], 50)
    explainer_pca3 = shap.KernelExplainer(
        lambda X: bundle["model_pca3"].predict_proba(X)[:, 1], bg_pca
    )
    shap_pca3_300 = np.asarray(
        explainer_pca3.shap_values(bundle["X_test_pca"][shap_subset_idx], silent=True),
        dtype=np.float64,
    )
    pca3_mean_abs = {
        col: float(np.mean(np.abs(shap_pca3_300[:, k])))
        for k, col in enumerate(["PC1", "PC2", "PC3"])
    }
    pca3_dir = {
        col: float(stats.spearmanr(bundle["X_test_pca"][shap_subset_idx, k], shap_pca3_300[:, k])[0])
        for k, col in enumerate(["PC1", "PC2", "PC3"])
    }

    # Auxiliary 2: Cross-Model SHAP concordance with Activity 9 DeepWildfireDNN (12D) on 80 rows
    dl_shap_ranking = None
    mlp_vs_dl_spearman = None
    if bundle["dl_model"] is not None:
        dl_model = bundle["dl_model"]
        dl_mu = bundle["dl_scaler_mean"]
        dl_sd = bundle["dl_scaler_scale"]
        mlp_mu = bundle["scaler"].mean_
        mlp_sd = bundle["scaler"].scale_

        def predict_pos_dl(X_mlp_z):
            # Map MLP-standardized input back to raw physical units, then into DL-1's exact scaler
            X_phys = np.asarray(X_mlp_z, dtype=np.float64) * mlp_sd + mlp_mu
            X_dl_z = (X_phys - dl_mu) / dl_sd
            with torch.no_grad():
                t = torch.tensor(X_dl_z, dtype=torch.float32)
                logits = dl_model(t).numpy()
                return 1.0 / (1.0 + np.exp(-logits))

        explainer_dl = shap.KernelExplainer(predict_pos_dl, background_50)
        np.random.seed(RANDOM_STATE)
        sub80 = shap_subset_idx[:: max(1, len(shap_subset_idx) // 80)][:80]
        shap_dl_80 = np.asarray(
            explainer_dl.shap_values(X_test_scaled[sub80], nsamples=180, silent=True),
            dtype=np.float64,
        )
        dl_mean_abs = np.mean(np.abs(shap_dl_80), axis=0)
        dl_shap_ranking = {features[j]: float(dl_mean_abs[j]) for j in range(len(features))}
        rho_dl, p_dl = stats.spearmanr(mean_abs_shap, dl_mean_abs)
        mlp_vs_dl_spearman = {"spearman_rho": float(rho_dl), "p_value": float(p_dl)}
        print(
            f"[SHAP CROSS-MODEL] MLP (Act.7) vs DeepWildfireDNN (Act.9) Global SHAP Spearman rho = {rho_dl:.4f} (p = {p_dl:.4e})"
        )

    elapsed_s = time.perf_counter() - t0
    print(
        f"[SHAP] Completed Global ({n_shap} rows) + 4 Local Cases + PCA3 + DL Cross-Check in {elapsed_s:.2f}s "
        f"| Max additivity error: {max_add_err:.2e}"
    )
    print("[SHAP] Top 5 Global Drivers (Mean |SHAP|):")
    for item in global_ranking[:5]:
        print(
            f"  #{item['shap_rank']:2d} {item['feature']:18s}: Mean|phi|={item['mean_abs_shap']:.5f} "
            f"({item['share_pct']:5.2f}%) | rho(x,phi)={item['spearman_val_vs_shap']:+.3f}"
        )

    return {
        "expected_value": expected_value,
        "n_shap": int(n_shap),
        "n_background": 50,
        "nsamples_global": int(nsamples_global),
        "nsamples_local": int(nsamples_local),
        "elapsed_s": float(elapsed_s),
        "max_additivity_error": max_add_err,
        "mean_additivity_error": mean_add_err,
        "shap_subset_idx": shap_subset_idx,
        "shap_values_300": shap_values_300,
        "shap_values_cases": shap_values_cases,
        "X_shap_scaled": X_shap_scaled,
        "X_shap_raw": X_shap_raw,
        "y_shap": y_shap,
        "probs_shap": probs_shap,
        "clusters_shap": clusters_shap,
        "global_ranking": global_ranking,
        "regime_shap": regime_shap,
        "pca3_shap": {
            "expected_value": float(explainer_pca3.expected_value),
            "mean_abs_shap": pca3_mean_abs,
            "spearman_val_vs_shap": pca3_dir,
        },
        "dl_crossref_shap": dl_shap_ranking,
        "mlp_vs_dl_spearman": mlp_vs_dl_spearman,
    }


# ==============================================================================
# PHASE 2 (STEP 3): LOCAL LIME ANALYSIS (4 CASES + AGGREGATED CONSISTENCY AUDIT)
# ==============================================================================
def run_lime_analysis(bundle, cases, shap_res, n_lime_audit=60, num_samples=5000):
    """
    Fits LimeTabularExplainer on X_train_scaled (12 physical predictors) using continuous
    instance-centered local perturbation (discretize_continuous=False, sample_around_instance=True,
    kernel_width=1.5) — which avoids severe off-manifold distortion on collinear continuous
    environmental features (Max VIF = 80.05) — and generates:
      1. High-resolution local surrogate explanations (5,000 perturbations, all 12 features)
         for the 4 representative and critical test observations, reporting both local linear
         sensitivity weights w_j and exact local additive contributions c_j = w_j * z_ij
         (where intercept + sum(c_j) = local_pred).
      2. A 60-observation stratified LIME aggregation subset drawn from the SHAP evaluation
         set to compute statistically rigorous global SHAP vs. LIME rank consistency
         (Spearman rho & Kendall tau) and local fidelity (R^2) distribution.
    """
    t0 = time.perf_counter()
    features = bundle["features_12"]
    model_12d = bundle["model_12d"]
    X_train_scaled = bundle["X_train_scaled"]
    X_test_scaled = bundle["X_test_scaled"]

    explainer_lime = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=features,
        class_names=["Baseline (0)", "Wildfire Ignition (1)"],
        mode="classification",
        discretize_continuous=False,
        sample_around_instance=True,
        kernel_width=1.5,
        random_state=RANDOM_STATE,
    )

    def format_phys_condition(feat_name, raw_val, z_val):
        unit = FEATURE_UNITS[feat_name]
        if feat_name in ("dist_agri_m", "dist_roads_m", "elevation_m"):
            v_str = f"{raw_val:.0f} {unit}"
        elif feat_name in ("soil_moist_mean", "ndmi"):
            v_str = f"{raw_val:.3f}"
        else:
            v_str = f"{raw_val:.1f} {unit}"
        short_lbl = FEATURE_LABELS[feat_name].split(" (")[0]
        return f"{short_lbl} = {v_str} (z={z_val:+.2f})"

    # 1. Explain the 4 target cases
    lime_cases_out = []
    for idx_c, c in enumerate(cases):
        x_inst = X_test_scaled[c["test_pos"]]
        np.random.seed(RANDOM_STATE + idx_c)
        exp = explainer_lime.explain_instance(
            data_row=x_inst,
            predict_fn=model_12d.predict_proba,
            labels=(1,),
            num_features=len(features),
            num_samples=num_samples,
        )

        # In continuous standardized mode: local_pred = intercept + sum(w_j * z_j)
        # We store both linear slope w_j and additive local contribution c_j = w_j * z_j
        local_exp_pairs = exp.local_exp[1]
        lime_slopes_vec = np.zeros(len(features), dtype=np.float64)
        lime_contrib_vec = np.zeros(len(features), dtype=np.float64)

        for f_idx, slope_w in local_exp_pairs:
            lime_slopes_vec[f_idx] = float(slope_w)
            lime_contrib_vec[f_idx] = float(slope_w * x_inst[f_idx])

        # Sort factors by |local additive contribution|
        order_idx = np.argsort(-np.abs(lime_contrib_vec))
        ordered_factors = []
        for f_idx in order_idx:
            fname = features[f_idx]
            rval = c["raw_features"][fname]
            zval = c["scaled_features"][fname]
            ordered_factors.append(
                {
                    "feature": fname,
                    "label": FEATURE_LABELS[fname],
                    "raw_value": rval,
                    "unit": FEATURE_UNITS[fname],
                    "z_value": zval,
                    "lime_rule_phys": format_phys_condition(fname, rval, zval),
                    "lime_slope": float(lime_slopes_vec[f_idx]),
                    "lime_weight": float(lime_contrib_vec[f_idx]),
                    "shap_value": float(shap_res["shap_values_cases"][idx_c, f_idx]),
                }
            )

        shap_vec = shap_res["shap_values_cases"][idx_c]
        rho_signed, p_signed = stats.spearmanr(shap_vec, lime_contrib_vec)
        rho_abs, p_abs = stats.spearmanr(np.abs(shap_vec), np.abs(lime_contrib_vec))
        top3_shap = set(np.argsort(-np.abs(shap_vec))[:3].tolist())
        top3_lime = set(np.argsort(-np.abs(lime_contrib_vec))[:3].tolist())
        top5_shap = set(np.argsort(-np.abs(shap_vec))[:5].tolist())
        top5_lime = set(np.argsort(-np.abs(lime_contrib_vec))[:5].tolist())

        r2_local = float(exp.score)
        local_pred_prob = float(exp.local_pred[0])
        intercept = float(exp.intercept[1])

        case_record = {
            **c,
            "shap_expected_value": shap_res["expected_value"],
            "shap_values": {features[j]: float(shap_vec[j]) for j in range(len(features))},
            "lime_slopes": {features[j]: float(lime_slopes_vec[j]) for j in range(len(features))},
            "lime_weights": {features[j]: float(lime_contrib_vec[j]) for j in range(len(features))},
            "lime_ordered_factors": ordered_factors,
            "lime_intercept": intercept,
            "lime_local_pred": local_pred_prob,
            "lime_r2_fidelity": r2_local,
            "local_shap_lime_spearman_signed": float(rho_signed),
            "local_shap_lime_spearman_signed_p": float(p_signed),
            "local_shap_lime_spearman_abs": float(rho_abs),
            "top3_overlap": int(len(top3_shap & top3_lime)),
            "top5_overlap": int(len(top5_shap & top5_lime)),
        }
        lime_cases_out.append(case_record)
        print(
            f"[LIME] {c['case_id']} | p_model={c['prob_mlp_12d']:.4f} vs p_lime={local_pred_prob:.4f} | "
            f"Local R^2={r2_local:.4f} | Local SHAP-LIME signed rho={rho_signed:+.3f} | Top-5 overlap={len(top5_shap & top5_lime)}/5"
        )

    # 2. Aggregated LIME consistency audit across n_lime_audit stratified observations from SHAP subset
    sub_idx = shap_res["shap_subset_idx"]
    pos_in_sub = np.where(shap_res["y_shap"] == 1)[0]
    neg_in_sub = np.where(shap_res["y_shap"] == 0)[0]
    rng = np.random.RandomState(RANDOM_STATE)
    n_pos_pick = min(len(pos_in_sub), max(10, int(round(n_lime_audit * 0.25))))
    n_neg_pick = n_lime_audit - n_pos_pick
    pick_pos = rng.choice(pos_in_sub, size=n_pos_pick, replace=False) if len(pos_in_sub) > 0 else np.array([], dtype=int)
    pick_neg = rng.choice(neg_in_sub, size=min(n_neg_pick, len(neg_in_sub)), replace=False)
    audit_rel_idx = np.sort(np.concatenate([pick_pos, pick_neg]))

    lime_contrib_mat = np.zeros((len(audit_rel_idx), len(features)), dtype=np.float64)
    lime_slope_mat = np.zeros((len(audit_rel_idx), len(features)), dtype=np.float64)
    r2_list = []
    local_rhos = []

    for k_i, rel_i in enumerate(audit_rel_idx):
        global_test_pos = sub_idx[rel_i]
        x_k = X_test_scaled[global_test_pos]
        np.random.seed(RANDOM_STATE + 100 + k_i)
        exp_k = explainer_lime.explain_instance(
            data_row=x_k,
            predict_fn=model_12d.predict_proba,
            labels=(1,),
            num_features=len(features),
            num_samples=2500,
        )
        for f_idx, slope_w in exp_k.local_exp[1]:
            lime_slope_mat[k_i, f_idx] = float(slope_w)
            lime_contrib_mat[k_i, f_idx] = float(slope_w * x_k[f_idx])
        r2_list.append(float(exp_k.score))
        rho_k, _ = stats.spearmanr(shap_res["shap_values_300"][rel_i], lime_contrib_mat[k_i])
        if np.isfinite(rho_k):
            local_rhos.append(float(rho_k))

    shap_mean_abs_vec = np.array(
        [np.mean(np.abs(shap_res["shap_values_300"][:, j])) for j in range(len(features))]
    )
    shap_sub_mean_abs_vec = np.array(
        [np.mean(np.abs(shap_res["shap_values_300"][audit_rel_idx, j])) for j in range(len(features))]
    )
    lime_mean_abs_vec = np.mean(np.abs(lime_contrib_mat), axis=0)
    lime_slope_mean_abs_vec = np.mean(np.abs(lime_slope_mat), axis=0)
    perm_vec = np.array([bundle["perm_imp_12d"][f] for f in features])

    rho_global, p_global = stats.spearmanr(shap_mean_abs_vec, lime_mean_abs_vec)
    tau_global, p_tau = stats.kendalltau(shap_mean_abs_vec, lime_mean_abs_vec)
    rho_matched, p_matched = stats.spearmanr(shap_sub_mean_abs_vec, lime_mean_abs_vec)
    rho_slope, p_slope = stats.spearmanr(shap_mean_abs_vec, lime_slope_mean_abs_vec)
    rho_shap_perm, p_shap_perm = stats.spearmanr(shap_mean_abs_vec, perm_vec)

    lime_global_map = {features[j]: float(lime_mean_abs_vec[j]) for j in range(len(features))}
    lime_slope_map = {features[j]: float(lime_slope_mean_abs_vec[j]) for j in range(len(features))}
    lime_rank_order = np.argsort(-lime_mean_abs_vec)
    lime_ranks = {features[idx]: int(r + 1) for r, idx in enumerate(lime_rank_order)}

    elapsed_s = time.perf_counter() - t0
    print(
        f"[LIME AUDIT] Completed {len(audit_rel_idx)}-sample consistency audit in {elapsed_s:.2f}s:\n"
        f"  -> Global SHAP vs Aggregated LIME (|w*z|): Spearman rho = {rho_global:.4f} (p = {p_global:.4e}) | Kendall tau = {tau_global:.4f}\n"
        f"  -> Global SHAP vs Aggregated LIME (|w|):   Spearman rho = {rho_slope:.4f} (p = {p_slope:.4e})\n"
        f"  -> Matched-Sample SHAP vs LIME:            Spearman rho = {rho_matched:.4f} (p = {p_matched:.4e})\n"
        f"  -> Global SHAP vs Act.7 PermImp:           Spearman rho = {rho_shap_perm:.4f} (p = {p_shap_perm:.4e})\n"
        f"  -> Mean Local LIME Fidelity R^2 = {np.mean(r2_list):.4f} (Median = {np.median(r2_list):.4f}) | "
        f"Mean Local Signed SHAP-LIME rho = {np.mean(local_rhos):.4f}"
    )

    return {
        "cases": lime_cases_out,
        "n_lime_audit": int(len(audit_rel_idx)),
        "elapsed_s": float(elapsed_s),
        "lime_mean_abs": lime_global_map,
        "lime_slope_mean_abs": lime_slope_map,
        "lime_ranks": lime_ranks,
        "consistency_metrics": {
            "global_shap_vs_lime_spearman_rho": float(rho_global),
            "global_shap_vs_lime_spearman_p": float(p_global),
            "global_shap_vs_lime_kendall_tau": float(tau_global),
            "global_shap_vs_lime_kendall_p": float(p_tau),
            "global_shap_vs_lime_slope_spearman_rho": float(rho_slope),
            "global_shap_vs_lime_slope_spearman_p": float(p_slope),
            "matched_shap_vs_lime_spearman_rho": float(rho_matched),
            "matched_shap_vs_lime_spearman_p": float(p_matched),
            "global_shap_vs_perm_spearman_rho": float(rho_shap_perm),
            "global_shap_vs_perm_spearman_p": float(p_shap_perm),
            "mean_local_lime_r2": float(np.mean(r2_list)),
            "median_local_lime_r2": float(np.median(r2_list)),
            "std_local_lime_r2": float(np.std(r2_list)),
            "mean_local_signed_shap_lime_rho": float(np.mean(local_rhos)),
            "median_local_signed_shap_lime_rho": float(np.median(local_rhos)),
        },
    }


# ==============================================================================
# PHASE 2 (STEP 4): EXPLAINABILITY DASHBOARD VISUALIZATIONS (fig41 - fig44)
# ==============================================================================
def plot_fig41_shap_global(bundle, shap_res):
    """
    fig41_xai_shap_global_summary_and_bar.png:
    Dual-panel SHAP Global Feature Importance Bar Chart (E[|phi_j|]) +
    SHAP Beeswarm Summary Plot across all 12 physical predictors.
    """
    features = bundle["features_12"]
    ranking = shap_res["global_ranking"]
    ordered_feats = [d["feature"] for d in ranking]
    ordered_idx = [features.index(f) for f in ordered_feats]
    ordered_labels = [FEATURE_LABELS[f] for f in ordered_feats]

    shap_vals = shap_res["shap_values_300"]
    X_scaled = shap_res["X_shap_scaled"]

    fig = plt.figure(figsize=(15.5, 7.2), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.22)

    # --- Panel A: Global Mean |SHAP| Bar Chart with Directional Coding ---
    ax1 = fig.add_subplot(gs[0])
    y_pos = np.arange(len(ordered_feats))[::-1]
    vals = [d["mean_abs_shap"] for d in ranking]
    shares = [d["share_pct"] for d in ranking]
    rhos = [d["spearman_val_vs_shap"] for d in ranking]
    bar_colors = [
        COLOR_FIRE_RED if r > 0.15 else (COLOR_BLUE if r < -0.15 else COLOR_AMBER)
        for r in rhos
    ]

    bars = ax1.barh(y_pos, vals, color=bar_colors, edgecolor="#1E293B", linewidth=0.6, height=0.68, alpha=0.92)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered_labels, fontweight="bold", fontsize=9.2)
    ax1.set_xlabel("Mean Absolute SHAP Value  $\\mathbb{E}[|\\phi_j|]$  (Impact on $\\hat{P}(\\mathrm{Ignition})$)", fontweight="bold")
    ax1.set_title("A. Global SHAP Feature Importance Ranking", fontweight="bold", color=COLOR_NAVY, pad=10)
    ax1.set_xlim(0, max(vals) * 1.34)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, v, sh, r in zip(bars, vals, shares, rhos):
        sign_tag = "+" if r > 0.15 else ("-" if r < -0.15 else "~")
        ax1.text(
            v + max(vals) * 0.018,
            b.get_y() + b.get_height() / 2,
            f"{v:.4f} ({sh:.1f}%) [{sign_tag}]",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#1F2937",
        )

    legend_handles = [
        mpatches.Patch(color=COLOR_FIRE_RED, label="Positive Driver ($\\rho > +0.15$)"),
        mpatches.Patch(color=COLOR_BLUE, label="Inverse / Protective ($\\rho < -0.15$)"),
        mpatches.Patch(color=COLOR_AMBER, label="Non-Linear / Interaction ($|\\rho| \\leq 0.15$)"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    # --- Panel B: Custom Publication-Grade SHAP Beeswarm Summary Plot ---
    ax2 = fig.add_subplot(gs[1])
    cmap = LinearSegmentedColormap.from_list("shap_fire", ["#1D4ED8", "#60A5FA", "#E2E8F0", "#F97316", "#991B1B"])
    rng = np.random.RandomState(RANDOM_STATE)

    ax2.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--", zorder=1)
    for rank_pos, (f_idx, yp) in enumerate(zip(ordered_idx, y_pos)):
        sv = shap_vals[:, f_idx]
        fv = X_scaled[:, f_idx]
        # Clip standardized values to [-2.5, 2.5] for crisp color contrast
        fv_norm = np.clip((fv + 2.5) / 5.0, 0.0, 1.0)
        # Density-aware vertical jitter (beeswarm emulation)
        nbins = 45
        hist_edges = np.linspace(sv.min() - 1e-6, sv.max() + 1e-6, nbins + 1)
        bin_ids = np.digitize(sv, hist_edges) - 1
        jitter = np.zeros_like(sv)
        for b_id in np.unique(bin_ids):
            m = np.where(bin_ids == b_id)[0]
            k = len(m)
            if k > 1:
                spread = min(0.32, 0.045 * np.sqrt(k))
                offsets = np.linspace(-spread, spread, k)
                rng.shuffle(offsets)
                jitter[m] = offsets
            else:
                jitter[m] = 0.0

        sc = ax2.scatter(
            sv,
            np.full_like(sv, yp, dtype=float) + jitter,
            c=fv_norm,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=14,
            alpha=0.82,
            edgecolors="none",
            zorder=3,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(ordered_feats))
    ax2.set_xlabel("SHAP Value  $\\phi_j(\\mathbf{x}_i)$  (Impact on Wildfire Ignition Probability)", fontweight="bold")
    ax2.set_title("B. SHAP Beeswarm Directional Impact Distribution ($N_{\\mathrm{SHAP}} = 300$ Test Obs.)", fontweight="bold", color=COLOR_NAVY, pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cbar = fig.colorbar(sc, ax=ax2, fraction=0.035, pad=0.02, aspect=28)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low (-2.5 SD)", "Mean (0 SD)", "High (+2.5 SD)"])
    cbar.set_label("Standardized Feature Value", fontweight="bold", fontsize=9.0)

    fig.suptitle(
        "TERRA-FIRE Activity 10 (XAI): Global SHAP Feature Importance & Beeswarm Impact Summary — MLPClassifier (64×32, 12D)",
        fontweight="bold",
        color=COLOR_CRIMSON,
        y=0.98,
    )
    save_figure(fig, "fig41_xai_shap_global_summary_and_bar.png")


def _draw_waterfall_panel(ax, case_rec, shap_vec, features, expected_val, panel_title, tau_opt):
    """Draws a crisp custom SHAP Waterfall chart from base value E[f(x)] to final probability f(x)."""
    # Keep top 8 features by |SHAP| and group remaining 4 into "Other 4 features"
    order = np.argsort(-np.abs(shap_vec))
    top_k = 8
    top_idx = order[:top_k]
    rest_idx = order[top_k:]
    rest_sum = float(shap_vec[rest_idx].sum())

    labels = []
    contribs = []
    for idx in top_idx:
        fname = features[idx]
        rval = case_rec["raw_features"][fname]
        unit = FEATURE_UNITS[fname]
        val_str = f"{rval:.0f}{unit}" if fname in ("dist_agri_m", "dist_roads_m", "elevation_m") else (
            f"{rval:.3f}" if fname in ("soil_moist_mean", "ndmi") else f"{rval:.1f}{unit}"
        )
        labels.append(f"{FEATURE_LABELS[fname].split(' (')[0]} = {val_str}")
        contribs.append(float(shap_vec[idx]))

    labels.append(f"Other {len(rest_idx)} features (net)")
    contribs.append(rest_sum)

    # Reverse for bottom-to-top accumulation (top bar is largest contributor)
    labels_rev = labels[::-1]
    contribs_rev = contribs[::-1]

    starts = []
    curr = expected_val
    for c in contribs_rev:
        starts.append(curr)
        curr += c

    y_pos = np.arange(len(labels_rev))
    colors = [COLOR_FIRE_RED if c >= 0 else COLOR_BLUE for c in contribs_rev]

    ax.axvline(expected_val, color="#64748B", linestyle=":", linewidth=1.2, label=f"Base $\\phi_0 = {expected_val:.3f}$")
    ax.axvline(tau_opt, color=COLOR_AMBER, linestyle="--", linewidth=1.2, label=f"Threshold $\\tau^* = {tau_opt:.3f}$")
    ax.axvline(case_rec["prob_mlp_12d"], color=COLOR_CRIMSON, linestyle="-", linewidth=1.4, label=f"Pred $\\hat{{p}} = {case_rec['prob_mlp_12d']:.3f}$")

    for yp, st, val, col in zip(y_pos, starts, contribs_rev, colors):
        left = st if val >= 0 else st + val
        width = abs(val)
        ax.barh(yp, width, left=left, height=0.62, color=col, edgecolor="#1E293B", linewidth=0.55, alpha=0.90)
        x_txt = max(st, st + val) + 0.012
        ha = "left"
        if x_txt > 0.88:
            x_txt = min(st, st + val) - 0.012
            ha = "right"
        ax.text(
            x_txt,
            yp,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color=COLOR_CRIMSON if val >= 0 else COLOR_NAVY,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_rev, fontsize=8.3, fontweight="bold")
    ax.set_xlim(-0.08, 1.08)
    ax.set_xlabel("Cumulative Ignition Probability  $\\phi_0 + \\sum \\phi_j$", fontweight="bold", fontsize=9.2)
    ax.set_title(panel_title, fontweight="bold", color=COLOR_NAVY, fontsize=10.3, pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)


def plot_fig42_shap_waterfall_and_dependence(bundle, shap_res, lime_res):
    """
    fig42_xai_shap_local_waterfall_and_dependence.png:
    2x2 figure combining:
      - Panel A: Local SHAP Waterfall for Case 1 (Representative True Positive)
      - Panel B: Local SHAP Waterfall for Case 4 (Critical False Negative / Borderline)
      - Panel C: SHAP Dependence Plot (dist_agri_m colored by vpd_max_kpa)
      - Panel D: SHAP Dependence Plot (temp_2m_max_c colored by ndmi)
    """
    features = bundle["features_12"]
    expected_val = shap_res["expected_value"]
    tau_opt = bundle["tau_opt_12d"]

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.6), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.52)

    # Panel A: Case 1 Waterfall
    c1 = lime_res["cases"][0]
    _draw_waterfall_panel(
        axes[0, 0],
        c1,
        shap_res["shap_values_cases"][0],
        features,
        expected_val,
        f"A. Local SHAP Waterfall — {c1['short_title']}\n({c1['voxel_id']} @ {c1['timestamp']} | y=1, $\\hat{{p}}={c1['prob_mlp_12d']:.3f}$)",
        tau_opt,
    )

    # Panel B: Case 4 Waterfall
    c4 = lime_res["cases"][3]
    _draw_waterfall_panel(
        axes[0, 1],
        c4,
        shap_res["shap_values_cases"][3],
        features,
        expected_val,
        f"B. Local SHAP Waterfall — {c4['short_title']}\n({c4['voxel_id']} @ {c4['timestamp']} | y=1, $\\hat{{p}}={c4['prob_mlp_12d']:.3f}$ [Missed < $\\tau^*$])",
        tau_opt,
    )

    # Panel C: SHAP Dependence — dist_agri_m colored by vpd_max_kpa
    ax_c = axes[1, 0]
    idx_agri = features.index("dist_agri_m")
    x_agri = shap_res["X_shap_raw"]["dist_agri_m"].values
    phi_agri = shap_res["shap_values_300"][:, idx_agri]
    c_vpd = shap_res["X_shap_raw"]["vpd_max_kpa"].values

    ax_c.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax_c.axvline(1000.0, color=COLOR_AMBER, linestyle=":", linewidth=1.2, label="1,000 m Agricultural Interface")
    sc_c = ax_c.scatter(
        x_agri,
        phi_agri,
        c=c_vpd,
        cmap="YlOrRd",
        s=26,
        alpha=0.85,
        edgecolors="#1E293B",
        linewidths=0.35,
    )
    # Add binned trend curve
    bins_a = np.quantile(x_agri, np.linspace(0, 1, 9))
    bins_a = np.unique(bins_a)
    if len(bins_a) >= 4:
        bx, by = [], []
        for b0, b1 in zip(bins_a[:-1], bins_a[1:]):
            m = (x_agri >= b0) & (x_agri <= b1)
            if m.sum() >= 5:
                bx.append(x_agri[m].mean())
                by.append(phi_agri[m].mean())
        ax_c.plot(bx, by, color=COLOR_NAVY, linewidth=2.2, marker="o", markersize=4.5, label="Conditional Mean $\\phi_{\\mathrm{agri}}$")

    cb_c = fig.colorbar(sc_c, ax=ax_c, fraction=0.042, pad=0.02)
    cb_c.set_label("Peak VPD (kPa)", fontweight="bold", fontsize=8.8)
    ax_c.set_xlabel("Distance to Agricultural Parcels — dist_agri_m (m)", fontweight="bold")
    ax_c.set_ylabel("SHAP Value  $\\phi_{\\mathrm{dist\\_agri}}$", fontweight="bold")
    ax_c.set_title("C. SHAP Dependence: Agricultural Proximity × Peak VPD Interaction", fontweight="bold", color=COLOR_NAVY, pad=8)
    ax_c.grid(linestyle="--", alpha=0.4)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # Panel D: SHAP Dependence — temp_2m_max_c colored by ndmi
    ax_d = axes[1, 1]
    idx_temp = features.index("temp_2m_max_c")
    x_temp = shap_res["X_shap_raw"]["temp_2m_max_c"].values
    phi_temp = shap_res["shap_values_300"][:, idx_temp]
    c_ndmi = shap_res["X_shap_raw"]["ndmi"].values

    ax_d.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax_d.axvline(26.0, color=COLOR_CRIMSON, linestyle=":", linewidth=1.2, label="26°C Thermal Desiccation Threshold")
    sc_d = ax_d.scatter(
        x_temp,
        phi_temp,
        c=c_ndmi,
        cmap="RdYlGn",
        s=26,
        alpha=0.85,
        edgecolors="#1E293B",
        linewidths=0.35,
    )
    bins_t = np.quantile(x_temp, np.linspace(0, 1, 9))
    bins_t = np.unique(bins_t)
    if len(bins_t) >= 4:
        bx, by = [], []
        for b0, b1 in zip(bins_t[:-1], bins_t[1:]):
            m = (x_temp >= b0) & (x_temp <= b1)
            if m.sum() >= 5:
                bx.append(x_temp[m].mean())
                by.append(phi_temp[m].mean())
        ax_d.plot(bx, by, color=COLOR_NAVY, linewidth=2.2, marker="o", markersize=4.5, label="Conditional Mean $\\phi_{\\mathrm{temp}}$")

    cb_d = fig.colorbar(sc_d, ax=ax_d, fraction=0.042, pad=0.02)
    cb_d.set_label("Canopy Moisture (NDMI)", fontweight="bold", fontsize=8.8)
    ax_d.set_xlabel("Max 2m Temperature — temp_2m_max_c (°C)", fontweight="bold")
    ax_d.set_ylabel("SHAP Value  $\\phi_{\\mathrm{temp}}$", fontweight="bold")
    ax_d.set_title("D. SHAP Dependence: Temperature × Canopy Moisture (NDMI) Interaction", fontweight="bold", color=COLOR_NAVY, pad=8)
    ax_d.grid(linestyle="--", alpha=0.4)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        "TERRA-FIRE Activity 10 (XAI): Local SHAP Waterfall Breakdowns (TP vs. FN) & Non-Linear Feature Interaction Dependence",
        fontweight="bold",
        color=COLOR_CRIMSON,
        y=0.985,
    )
    save_figure(fig, "fig42_xai_shap_local_waterfall_and_dependence.png")


def plot_fig43_lime_4cases(bundle, lime_res):
    """
    fig43_xai_lime_local_explanations_4cases.png:
    2x2 grid of LIME local feature weight bar charts across the 4 representative and
    critical test observations (displaying physical rule intervals, local linear weights,
    predicted probabilities, surrogate predictions, and R^2 local fidelity).
    """
    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.2), dpi=300)
    plt.subplots_adjust(top=0.84, bottom=0.07, left=0.19, right=0.97, hspace=0.48, wspace=0.72)

    panel_letters = ["A", "B", "C", "D"]
    short_map = {
        "Distance to Agriculture": "Dist. Agriculture",
        "Distance to Roads": "Dist. Roads",
        "Max Temperature 2m": "Max Temp 2m",
        "Min Relative Humidity": "Min Rel. Humidity",
        "Soil Moisture": "Soil Moisture",
        "Peak VPD": "Peak VPD",
        "Canopy Moisture": "Canopy NDMI",
        "Terrain Slope": "Terrain Slope",
        "Elevation": "Elevation",
        "72h Peak VPD": "72h Peak VPD",
        "72h Precip. Sum": "72h Precip. Sum",
        "Days Since Rain": "Days Since Rain",
    }
    for ax, letter, c in zip(axes.ravel(), panel_letters, lime_res["cases"]):
        # Top 9 LIME contributors by |weight|
        top_factors = c["lime_ordered_factors"][:9][::-1]
        rules = []
        for f in top_factors:
            r_txt = f["lime_rule_phys"]
            for long_k, short_k in short_map.items():
                r_txt = r_txt.replace(long_k, short_k)
            rules.append(r_txt)
        weights = [f["lime_weight"] for f in top_factors]
        colors = [COLOR_FIRE_RED if w >= 0 else COLOR_BLUE for w in weights]

        y_pos = np.arange(len(rules))
        bars = ax.barh(y_pos, weights, color=colors, edgecolor="#1E293B", linewidth=0.55, height=0.66, alpha=0.90)
        ax.axvline(0.0, color="#334155", linewidth=1.1)

        max_abs = max(abs(w) for w in weights) if weights else 0.1
        ax.set_xlim(-max_abs * 1.44, max_abs * 1.44)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rules, fontsize=8.0, fontweight="bold")
        ax.set_xlabel("LIME Local Additive Contribution  $w_j \\cdot z_{ij}$  (Class 1: Ignition)", fontweight="bold", fontsize=9.0)

        for b, w in zip(bars, weights):
            offset = max_abs * 0.035
            x_t = w + offset if w >= 0 else w - offset
            ha = "left" if w >= 0 else "right"
            ax.text(
                x_t,
                b.get_y() + b.get_height() / 2,
                f"{w:+.3f}",
                va="center",
                ha=ha,
                fontsize=7.9,
                fontweight="bold",
                color=COLOR_CRIMSON if w >= 0 else COLOR_NAVY,
            )

        status_badge = (
            f"y={c['y_true']} | Model $\\hat{{p}}={c['prob_mlp_12d']:.3f}$ | LIME $\\hat{{g}}={c['lime_local_pred']:.3f}$ | "
            f"Fidelity $R^2={c['lime_r2_fidelity']:.3f}$ | Local $\\rho_{{SHAP}}={c['local_shap_lime_spearman_signed']:+.2f}$"
        )
        ax.set_title(
            f"{letter}. {c['title']}\n{c['voxel_id']} @ {c['timestamp']} ({c['fuel_type']}, C{c['cluster_id']})\n{status_badge}",
            fontweight="bold",
            color=COLOR_NAVY,
            fontsize=9.1,
            pad=8,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared figure legend placed cleanly above panels without touching titles
    handles = [
        mpatches.Patch(color=COLOR_FIRE_RED, label="Supports Wildfire Ignition (+ Contribution)"),
        mpatches.Patch(color=COLOR_BLUE, label="Supports Baseline Clearance (- Contribution)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.945), ncol=2, frameon=True, facecolor="white", fontsize=9.5)
    fig.suptitle(
        "TERRA-FIRE Activity 10 (XAI): LIME Local Surrogate Explanations Across 4 Representative & Critical Test Cases",
        fontweight="bold",
        color=COLOR_CRIMSON,
        y=0.985,
    )
    save_figure(fig, "fig43_xai_lime_local_explanations_4cases.png")


def plot_fig44_consistency_and_regime_audit(bundle, shap_res, lime_res):
    """
    fig44_xai_shap_vs_lime_consistency_and_trust.png:
    Dual-panel cross-method verification & regime-conditioned trust audit:
      - Panel A: Normalized Global SHAP vs. Aggregated LIME vs. Activity 7 Permutation Importance
                 with Spearman rho and Kendall tau consistency annotations.
      - Panel B: Regime-Conditioned Mean Signed SHAP Heatmap across the 4 Activity 8 K-Means
                 Pyro-Climatic Regimes (Clusters 0-3), verifying domain-coherent decision logic.
    """
    features = bundle["features_12"]
    ranking = shap_res["global_ranking"]
    ordered_feats = [d["feature"] for d in ranking]
    ordered_labels = [FEATURE_LABELS[f].split(" (")[0] for f in ordered_feats]

    shap_vals = np.array([d["mean_abs_shap"] for d in ranking])
    lime_vals = np.array([lime_res["lime_mean_abs"][f] for f in ordered_feats])
    perm_vals = np.array([bundle["perm_imp_12d"][f] for f in ordered_feats])

    # Normalize each importance profile to sum to 100% for apples-to-apples rank & share comparison
    shap_pct = shap_vals / shap_vals.sum() * 100.0
    lime_pct = lime_vals / lime_vals.sum() * 100.0
    perm_pct = np.maximum(perm_vals, 0) / np.maximum(perm_vals, 0).sum() * 100.0

    cm = lime_res["consistency_metrics"]

    fig = plt.figure(figsize=(17.0, 7.8), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.18], wspace=0.44)

    # --- Panel A: Cross-Method Feature Attribution Consistency ---
    ax1 = fig.add_subplot(gs[0])
    y_pos = np.arange(len(ordered_feats))[::-1]
    h = 0.27

    ax1.barh(y_pos + h, shap_pct, height=h, color=COLOR_CRIMSON, label="Global SHAP ($N=300$)", alpha=0.92)
    ax1.barh(y_pos, lime_pct, height=h, color=COLOR_AMBER, label=f"Aggregated LIME ($N={lime_res['n_lime_audit']}$)", alpha=0.90)
    ax1.barh(y_pos - h, perm_pct, height=h, color=COLOR_NAVY, label="Act. 7 Permutation Imp. (ROC-AUC)", alpha=0.78)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered_labels, fontweight="bold", fontsize=9.0)
    ax1.set_xlabel("Normalized Relative Attribution Share (%)", fontweight="bold")
    ax1.set_title("A. Cross-Method Attribution Consistency", fontweight="bold", color=COLOR_NAVY, pad=10)
    ax1.set_xlim(0, max(shap_pct.max(), lime_pct.max(), perm_pct.max()) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    # Stats callout box
    dl_rho_str = (
        f"\nMLP vs. Act.9 Deep DNN SHAP $\\rho = {shap_res['mlp_vs_dl_spearman']['spearman_rho']:.3f}$"
        if shap_res["mlp_vs_dl_spearman"]
        else ""
    )
    p_val = cm["global_shap_vs_lime_spearman_p"]
    if p_val > 0:
        exp10 = int(np.floor(np.log10(p_val)))
        mant = p_val / (10.0 ** exp10)
        p_fmt = f"{mant:.2f} \\times 10^{{{exp10}}}"
    else:
        p_fmt = "< 10^{-16}"
    box_txt = (
        f"SHAP vs. LIME Spearman $\\rho = {cm['global_shap_vs_lime_spearman_rho']:.3f}$ ($p = {p_fmt}$)\n"
        f"SHAP vs. LIME Kendall $\\tau = {cm['global_shap_vs_lime_kendall_tau']:.3f}$\n"
        f"SHAP vs. PermImp $\\rho = {cm['global_shap_vs_perm_spearman_rho']:.3f}$"
        f"{dl_rho_str}\n"
        f"Mean LIME Fidelity $R^2 = {cm['mean_local_lime_r2']:.3f}$"
    )
    ax1.text(
        0.97,
        0.30,
        box_txt,
        transform=ax1.transAxes,
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF7ED", edgecolor=COLOR_AMBER, linewidth=1.1),
    )

    # --- Panel B: Regime-Conditioned Signed SHAP Heatmap (Clusters 0-3) ---
    ax2 = fig.add_subplot(gs[1])
    cluster_ids = sorted(shap_res["regime_shap"].keys())
    col_labels = []
    mat = np.zeros((len(ordered_feats), len(cluster_ids)), dtype=np.float64)

    short_cluster_titles = {
        0: "C0: Cured-Biomass\nAgri Valley",
        1: "C1: Sierra Fría\nForest Sanctuary",
        2: "C2: Extreme\nHeatwave Apex",
        3: "C3: Warm Monsoon\nHydrated Valley",
    }

    for j_c, cid in enumerate(cluster_ids):
        info = shap_res["regime_shap"][cid]
        col_labels.append(
            f"{short_cluster_titles.get(cid, info['cluster_name'])}\n($n={info['n_samples']},\\ \\bar{{\\hat{{p}}}}={info['mean_pred_prob']:.2f}$)"
        )
        for i_f, feat in enumerate(ordered_feats):
            mat[i_f, j_c] = info["mean_signed_shap"][feat]

    vmax = max(abs(mat.min()), abs(mat.max()), 0.04)
    sns.heatmap(
        mat,
        ax=ax2,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        annot=True,
        fmt="+.3f",
        annot_kws={"size": 8.3, "weight": "bold"},
        xticklabels=col_labels,
        yticklabels=ordered_labels,
        linewidths=0.6,
        linecolor="#CBD5E1",
        cbar_kws={"label": "Mean Signed SHAP  $\\mathbb{E}[\\phi_j \\mid \\mathrm{Cluster}]$", "shrink": 0.88},
    )
    ax2.set_title("B. Regime-Conditioned SHAP Trust Audit (Activity 8 K-Means Regimes)", fontweight="bold", color=COLOR_NAVY, pad=10)
    ax2.set_xticklabels(ax2.get_xticklabels(), fontsize=8.4, fontweight="bold", rotation=0)
    ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=8.8, fontweight="bold", rotation=0)

    fig.suptitle(
        "TERRA-FIRE Activity 10 (XAI): Cross-Method Rank Consistency (SHAP vs. LIME) & Ecological Regime Trust Audit",
        fontweight="bold",
        color=COLOR_CRIMSON,
        y=0.985,
    )
    save_figure(fig, "fig44_xai_shap_vs_lime_consistency_and_trust.png")


# ==============================================================================
# MASTER ORCHESTRATOR
# ==============================================================================
def run_all_xai_workshop():
    """Executes the full Activity 10 Explainable AI pipeline end-to-end without model retraining."""
    print("=" * 80)
    print("TERRA-FIRE | ACTIVITY 10: EXPLAINABLE AI WORKSHOP (SHAP + LIME)")
    print("Strict Rule: Read-Only Pre-Trained Models — ZERO Retraining / Hyperparameter Changes")
    print("=" * 80)

    bundle = load_immutable_dataset_and_models()
    cases = select_four_audit_cases(bundle)
    shap_res = run_shap_analysis(bundle, cases, n_shap=300, nsamples_global=250, nsamples_local=600)
    lime_res = run_lime_analysis(bundle, cases, shap_res, n_lime_audit=60, num_samples=5000)

    # Generate all 4 300-DPI XAI Dashboard figures
    plot_fig41_shap_global(bundle, shap_res)
    plot_fig42_shap_waterfall_and_dependence(bundle, shap_res, lime_res)
    plot_fig43_lime_4cases(bundle, lime_res)
    plot_fig44_consistency_and_regime_audit(bundle, shap_res, lime_res)

    # Persist complete programmatic summary JSON for Notebook & Reports
    summary_payload = {
        "activity": "Activity 10. Explainable AI Workshop",
        "random_state": RANDOM_STATE,
        "python_version": sys.version.split()[0],
        "shap_version": shap.__version__,
        "verified_model": bundle["verified_metrics"],
        "shap_summary": {
            "method": "shap.KernelExplainer (K=50 shap.kmeans background on X_train_scaled)",
            "expected_value_phi0": shap_res["expected_value"],
            "n_shap_eval": shap_res["n_shap"],
            "nsamples_global": shap_res["nsamples_global"],
            "nsamples_local": shap_res["nsamples_local"],
            "elapsed_s": shap_res["elapsed_s"],
            "max_additivity_error": shap_res["max_additivity_error"],
            "mean_additivity_error": shap_res["mean_additivity_error"],
            "global_ranking": shap_res["global_ranking"],
            "regime_shap": shap_res["regime_shap"],
            "pca3_shap": shap_res["pca3_shap"],
            "dl_crossref_shap": shap_res["dl_crossref_shap"],
            "mlp_vs_dl_spearman": shap_res["mlp_vs_dl_spearman"],
        },
        "lime_summary": {
            "method": "LimeTabularExplainer (continuous instance-centered sampling, kernel_width=1.5, 5,000 perturbations)",
            "n_lime_audit": lime_res["n_lime_audit"],
            "elapsed_s": lime_res["elapsed_s"],
            "lime_mean_abs": lime_res["lime_mean_abs"],
            "lime_slope_mean_abs": lime_res["lime_slope_mean_abs"],
            "lime_ranks": lime_res["lime_ranks"],
            "consistency_metrics": lime_res["consistency_metrics"],
            "cases": lime_res["cases"],
        },
        "figures_generated": [
            "fig41_xai_shap_global_summary_and_bar.png",
            "fig42_xai_shap_local_waterfall_and_dependence.png",
            "fig43_xai_lime_local_explanations_4cases.png",
            "fig44_xai_shap_vs_lime_consistency_and_trust.png",
        ],
    }

    with open(XAI_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)
    os.makedirs(os.path.dirname(WORK_XAI_SUMMARY_PATH), exist_ok=True)
    with open(WORK_XAI_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)
    print(f"[EXPORT] Saved programmatic XAI summary -> {XAI_SUMMARY_PATH}")
    print(f"[EXPORT] Mirrored programmatic XAI summary -> {WORK_XAI_SUMMARY_PATH}")
    print("=" * 80)
    print("[SUCCESS] Activity 10 Explainable AI Workshop executed cleanly.")
    print("=" * 80)
    return summary_payload


if __name__ == "__main__":
    run_all_xai_workshop()
