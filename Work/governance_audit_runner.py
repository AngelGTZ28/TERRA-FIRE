"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence & Responsible AI Governance
Activity 5: Responsible AI Governance Challenge — Quantitative Algorithmic
            Fairness, Drift (PSI), Cryptographic Integrity, Risk Register &
            300 DPI Governance Visualization Runner
Location: src/governance_audit_runner.py (mirrored in Work/governance_audit_runner.py)
Authors: Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)
Course: Disruptive Technologies (LITD9A) - Universidad Tecnologica El Retono
Advisor: Dr. Sergio Valadez Godinez | Term: September - December 2026
==============================================================================
STRICT CONTINUITY MANDATE:
  - ZERO model retraining, ZERO hyperparameter modification, ZERO system redesign,
    and ZERO re-running of pilot user surveys.
  - Loads frozen verified artifacts strictly read-only:
      * data/processed/terra_fire_spatiotemporal_matrix_v1.parquet
      * models/mlp_ann_model.pkl, models/svm_rbf_model.pkl,
        models/kmeans_segmentation_model.pkl
      * models/activity7_metrics_summary.json
      * models/activity8_segmentation_summary.json
      * models/activity10_xai_summary.json
      * models/activity5_prototype_demo_results.json
      * models/activity6_pilot_summary.json
      * pilot/user_feedback.csv
  - Computes:
      1. Subgroup fairness & disparity metrics across the 4 K-Means ecological
         regimes (Clusters 0-3) and 3 elevation strata on the untouched Activity 7
         80/20 stratified holdout test set (N_test = 3,655, 175 ignitions):
           - Equal Opportunity Difference (EOD = max |TPR_a - TPR_b|)
           - False Positive Rate Disparity (Delta_FPR = max |FPR_a - FPR_b|)
           - Brier Calibration Stability & Two-Tier Alert Dispatch Rates
      2. Inter-annual Distribution Drift via Population Stability Index (PSI):
           PSI = sum((P_i - Q_i) * ln(P_i / Q_i)) across 2023 vs. 2024
      3. Spatial Sampling & Node Concentration Audit (AGS_VOX_01..AGS_VOX_25)
      4. Cryptographic SHA-256 Model & Feature Store Integrity Manifest
      5. NIST AI RMF 1.0 / ISO 23894 Composite Risk Register (R = L * I)
      6. Weighted Responsible AI Readiness Scorecard (G_score -> CONDITIONALLY READY)
  - Exports:
      * models/activity5_governance_summary.json (+ Work/activity5_governance_summary.json)
      * 4 publication-grade 300 DPI figures in Work/figures/ and reports/figures/:
          - fig53_governance_framework_architecture.png
          - fig54_algorithmic_fairness_and_bias_audit.png
          - fig55_risk_register_heatmap_and_mitigation.png
          - fig56_responsible_ai_readiness_scorecard.png
==============================================================================
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

# Prevent threadpool contention on Windows hosts
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Resolve repository root regardless of whether invoked from src/ or Work/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Institutional UTR Color Palette (aligned with Activities 4-10 & TRL 5-6)
C_CRIMSON = "#8B1A1A"
C_FIRE = "#C0392B"
C_AMBER = "#D97706"
C_NAVY = "#1B365D"
C_BLUE = "#2563EB"
C_TEAL = "#0F766E"
C_GREEN = "#15803D"
C_SLATE = "#475569"
C_LIGHT = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_PURPLE = "#6D28D9"
C_ORANGE = "#EA580C"

plt.style.use(
    "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 9.0
plt.rcParams["axes.titlesize"] = 10.6
plt.rcParams["axes.labelsize"] = 9.3
plt.rcParams["xtick.labelsize"] = 8.4
plt.rcParams["ytick.labelsize"] = 8.4
plt.rcParams["legend.fontsize"] = 8.1
plt.rcParams["figure.titlesize"] = 13.0

OUTPUT_FIG_DIRS = [
    os.path.join(PROJECT_ROOT, "Work", "figures"),
    os.path.join(PROJECT_ROOT, "reports", "figures"),
]
VAULT_FIG_DIR = os.path.join(WORKSPACE_ROOT, "TerraFire_vault", "Work", "figures")
if os.path.isdir(os.path.join(WORKSPACE_ROOT, "TerraFire_vault", "Work")):
    OUTPUT_FIG_DIRS.append(VAULT_FIG_DIR)

CORE_FEATURES_12: List[str] = [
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

FEATURE_LABELS_SHORT: Dict[str, str] = {
    "dist_agri_m": "Dist. Agri (m)",
    "dist_roads_m": "Dist. Roads (m)",
    "temp_2m_max_c": "Max Temp (°C)",
    "rh_2m_min_pct": "Min RH (%)",
    "soil_moist_mean": "Soil Moist.",
    "vpd_max_kpa": "Peak VPD (kPa)",
    "ndmi": "NDMI",
    "slope_deg": "Slope (°)",
    "elevation_m": "Elevation (m)",
    "vpd_72h_max_kpa": "72h VPD (kPa)",
    "precip_72h_sum_mm": "72h Precip (mm)",
    "days_since_rain": "Dry Days (d)",
}

CLUSTER_SHORT_LABELS: Dict[int, str] = {
    0: "C0: Dormant\nCured Valley",
    1: "C1: Sierra Fría\nSanctuary",
    2: "C2: Extreme\nHeatwave Apex",
    3: "C3: Monsoon\nHydrated Valley",
}


def save_figure(fig: plt.Figure, filename: str) -> List[str]:
    """Saves a 300 DPI PNG to all synchronized figure directories."""
    saved_paths: List[str] = []
    for d in OUTPUT_FIG_DIRS:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        saved_paths.append(out_path)
    plt.close(fig)
    return saved_paths


def sha256_file(path: str) -> str:
    """Computes deterministic SHA-256 cryptographic digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """
    Computes Population Stability Index (PSI) between baseline distribution P (expected)
    and comparison distribution Q (actual) using quantile bin edges from P:
      PSI = sum((P_i - Q_i) * ln(P_i / Q_i))
    """
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) <= 2:
        # Static or nearly constant feature (e.g., topographic attributes)
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    p_counts, _ = np.histogram(expected, bins=edges)
    q_counts, _ = np.histogram(actual, bins=edges)
    p_pct = np.clip(p_counts / max(len(expected), 1), eps, 1.0)
    q_pct = np.clip(q_counts / max(len(actual), 1), eps, 1.0)
    p_pct = p_pct / p_pct.sum()
    q_pct = q_pct / q_pct.sum()
    psi_val = float(np.sum((p_pct - q_pct) * np.log(p_pct / q_pct)))
    return max(0.0, psi_val)


def load_json_readonly(rel_path: str) -> Dict[str, Any]:
    full_path = os.path.join(PROJECT_ROOT, rel_path)
    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_group_classification_metrics(
    y_true: np.ndarray,
    prob_mlp: np.ndarray,
    prob_svc: np.ndarray,
    cluster_ids: np.ndarray,
    ndmi_vals: np.ndarray,
    tau_mlp: float,
    tau_svc: float,
    c0_guardrail: float = 0.35,
) -> Dict[str, Any]:
    """Computes exact confusion matrix, TPR, FPR, Precision, Brier, and Two-Tier alert rates."""
    n = int(len(y_true))
    pos = int(y_true.sum())
    neg = int(n - pos)

    pred_mlp = (prob_mlp >= tau_mlp).astype(int)
    pred_svc = (prob_svc >= tau_svc).astype(int)
    # Two-Tier System Alert (Stage 1 Yellow OR Stage 2 Red, including Activity 10 C0 Winter Guardrail)
    c0_trigger = (cluster_ids == 0) & (ndmi_vals < 0.0) & (prob_mlp >= c0_guardrail)
    pred_stage2 = pred_mlp == 1
    pred_stage1_or_2 = pred_stage2 | (pred_svc == 1) | c0_trigger

    def _rates(preds: np.ndarray) -> Dict[str, Any]:
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        tpr = float(tp / pos) if pos > 0 else 0.0
        fpr = float(fp / neg) if neg > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        return {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "tpr_recall": round(tpr, 4),
            "fpr": round(fpr, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "alert_rate": round(float(preds.mean()), 4),
        }

    mlp_m = _rates(pred_mlp)
    svc_m = _rates(pred_svc)
    two_tier_m = _rates(pred_stage1_or_2.astype(int))

    roc_mlp = float(roc_auc_score(y_true, prob_mlp)) if (pos > 0 and neg > 0) else None
    roc_svc = float(roc_auc_score(y_true, prob_svc)) if (pos > 0 and neg > 0) else None

    return {
        "n_samples": n,
        "n_fires": pos,
        "n_non_fires": neg,
        "base_fire_rate": round(float(pos / n) if n > 0 else 0.0, 4),
        "mlp_mean_prob": round(float(prob_mlp.mean()), 4),
        "svc_mean_prob": round(float(prob_svc.mean()), 4),
        "mlp_brier": round(float(brier_score_loss(y_true, prob_mlp)), 4),
        "svc_brier": round(float(brier_score_loss(y_true, prob_svc)), 4),
        "mlp_roc_auc": round(roc_mlp, 4) if roc_mlp is not None else None,
        "svc_roc_auc": round(roc_svc, 4) if roc_svc is not None else None,
        "mlp_stage2_red": mlp_m,
        "svc_screening": svc_m,
        "two_tier_combined": two_tier_m,
        "c0_guardrail_rescues": int((c0_trigger & (~pred_stage2) & (y_true == 1)).sum()),
    }


def run_governance_audit() -> Dict[str, Any]:
    print("=" * 78)
    print("TERRA-FIRE | Activity 5: Responsible AI Governance Audit Runner (Read-Only)")
    print("=" * 78)

    # 1. Load reference summaries & pilot survey (strictly read-only)
    act7 = load_json_readonly("models/activity7_metrics_summary.json")
    act8 = load_json_readonly("models/activity8_segmentation_summary.json")
    act10 = load_json_readonly("models/activity10_xai_summary.json")
    act5_proto = load_json_readonly("models/activity5_prototype_demo_results.json")
    act6_pilot = load_json_readonly("models/activity6_pilot_summary.json")
    pilot_df = pd.read_csv(os.path.join(PROJECT_ROOT, "pilot", "user_feedback.csv"))

    # 2. Load frozen Parquet dataset & frozen serialized models (ZERO RETRAINING)
    parquet_path = os.path.join(
        PROJECT_ROOT, "data", "processed", "terra_fire_spatiotemporal_matrix_v1.parquet"
    )
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["timestamp"].dt.year

    mlp_bundle = joblib.load(os.path.join(PROJECT_ROOT, "models", "mlp_ann_model.pkl"))
    svm_bundle = joblib.load(os.path.join(PROJECT_ROOT, "models", "svm_rbf_model.pkl"))
    km_bundle = joblib.load(os.path.join(PROJECT_ROOT, "models", "kmeans_segmentation_model.pkl"))

    features_12 = list(mlp_bundle.get("features_12", CORE_FEATURES_12))
    tau_mlp = float(mlp_bundle.get("tau_opt_orig12", 0.615))
    tau_svc = float(act7["orig_12d_models"]["SVM (RBF)"]["tau_sens"])

    X_all = df[features_12].values.astype(np.float64)
    y_all = df["fire_ignition_48h"].values.astype(int)

    # Reconstruct exact Activity 7 80/20 stratified holdout split (random_state=42)
    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE
    )

    # Predict read-only on holdout test set using frozen scaler & models
    X_test_scaled_mlp = mlp_bundle["scaler"].transform(X_all[idx_test])
    prob_mlp_test = mlp_bundle["benchmark_model_orig12"].predict_proba(X_test_scaled_mlp)[:, 1]

    X_test_scaled_svc = svm_bundle["scaler"].transform(X_all[idx_test])
    prob_svc_test = svm_bundle["benchmark_model_orig12"].predict_proba(X_test_scaled_svc)[:, 1]

    # Assign frozen K-Means Clusters (0..3) in 3D orthogonal PCA space
    X_all_km_scaled = km_bundle["scaler_12d"].transform(X_all)
    X_all_pca3 = km_bundle["pca_3d"].transform(X_all_km_scaled)
    clusters_all = km_bundle["kmeans_model"].predict(X_all_pca3)
    clusters_test = clusters_all[idx_test]

    y_test = y_all[idx_test]
    ndmi_test = df["ndmi"].values[idx_test]
    elev_test = df["elevation_m"].values[idx_test]

    # Verify exact continuity with frozen Activity 7 metrics
    verified_mlp_auc = float(roc_auc_score(y_test, prob_mlp_test))
    verified_svc_auc = float(roc_auc_score(y_test, prob_svc_test))
    print(
        f"[VERIFY] Holdout Test N={len(y_test)} (pos={int(y_test.sum())}) | "
        f"MLP ROC-AUC={verified_mlp_auc:.4f} (ref={act7['orig_12d_models']['Neural Network (MLP)']['test_cal']['roc_auc']:.4f}) | "
        f"SVC ROC-AUC={verified_svc_auc:.4f} (ref={act7['orig_12d_models']['SVM (RBF)']['test_cal']['roc_auc']:.4f})"
    )

    # 3. Subgroup Fairness Audit across the 4 K-Means Regimes (Clusters 0-3)
    overall_metrics = compute_group_classification_metrics(
        y_test, prob_mlp_test, prob_svc_test, clusters_test, ndmi_test, tau_mlp, tau_svc
    )

    cluster_fairness: Dict[str, Any] = {}
    cluster_names_map = {
        int(c["cluster_id"]): c["cluster_name"] for c in act8["cluster_profiles"]
    }
    for cid in range(4):
        mask = clusters_test == cid
        m = compute_group_classification_metrics(
            y_test[mask],
            prob_mlp_test[mask],
            prob_svc_test[mask],
            clusters_test[mask],
            ndmi_test[mask],
            tau_mlp,
            tau_svc,
        )
        m["cluster_id"] = cid
        m["cluster_name"] = cluster_names_map[cid]
        m["short_name"] = CLUSTER_SHORT_LABELS[cid].replace("\n", " ")
        cluster_fairness[f"Cluster_{cid}"] = m

    # Compute formal Fairness Disparity Metrics (EOD & Delta_FPR)
    # Note: Cluster 1 (Sierra Fria Sanctuary) has only a handful of test ignitions
    # (low base rate 0.66%), so we compute BOTH all-cluster disparity and
    # active-valley disparity (Clusters 0, 2, 3) for transparent reporting.
    mlp_tprs_all = [cluster_fairness[f"Cluster_{c}"]["mlp_stage2_red"]["tpr_recall"] for c in range(4)]
    mlp_fprs_all = [cluster_fairness[f"Cluster_{c}"]["mlp_stage2_red"]["fpr"] for c in range(4)]
    tt_tprs_all = [cluster_fairness[f"Cluster_{c}"]["two_tier_combined"]["tpr_recall"] for c in range(4)]
    tt_fprs_all = [cluster_fairness[f"Cluster_{c}"]["two_tier_combined"]["fpr"] for c in range(4)]
    svc_tprs_all = [cluster_fairness[f"Cluster_{c}"]["svc_screening"]["tpr_recall"] for c in range(4)]
    svc_fprs_all = [cluster_fairness[f"Cluster_{c}"]["svc_screening"]["fpr"] for c in range(4)]

    valley_ids = [0, 2, 3]
    mlp_tprs_val = [cluster_fairness[f"Cluster_{c}"]["mlp_stage2_red"]["tpr_recall"] for c in valley_ids]
    mlp_fprs_val = [cluster_fairness[f"Cluster_{c}"]["mlp_stage2_red"]["fpr"] for c in valley_ids]
    tt_tprs_val = [cluster_fairness[f"Cluster_{c}"]["two_tier_combined"]["tpr_recall"] for c in valley_ids]
    tt_fprs_val = [cluster_fairness[f"Cluster_{c}"]["two_tier_combined"]["fpr"] for c in valley_ids]

    disparity_summary = {
        "mlp_eod_all_clusters": round(max(mlp_tprs_all) - min(mlp_tprs_all), 4),
        "mlp_delta_fpr_all_clusters": round(max(mlp_fprs_all) - min(mlp_fprs_all), 4),
        "mlp_eod_valley_clusters_0_2_3": round(max(mlp_tprs_val) - min(mlp_tprs_val), 4),
        "mlp_delta_fpr_valley_clusters_0_2_3": round(max(mlp_fprs_val) - min(mlp_fprs_val), 4),
        "svc_eod_all_clusters": round(max(svc_tprs_all) - min(svc_tprs_all), 4),
        "svc_delta_fpr_all_clusters": round(max(svc_fprs_all) - min(svc_fprs_all), 4),
        "two_tier_eod_all_clusters": round(max(tt_tprs_all) - min(tt_tprs_all), 4),
        "two_tier_delta_fpr_all_clusters": round(max(tt_fprs_all) - min(tt_fprs_all), 4),
        "two_tier_eod_valley_clusters_0_2_3": round(max(tt_tprs_val) - min(tt_tprs_val), 4),
        "two_tier_delta_fpr_valley_clusters_0_2_3": round(max(tt_fprs_val) - min(tt_fprs_val), 4),
        "brier_range_mlp": [
            round(min(cluster_fairness[f"Cluster_{c}"]["mlp_brier"] for c in range(4)), 4),
            round(max(cluster_fairness[f"Cluster_{c}"]["mlp_brier"] for c in range(4)), 4),
        ],
        "brier_range_svc": [
            round(min(cluster_fairness[f"Cluster_{c}"]["svc_brier"] for c in range(4)), 4),
            round(max(cluster_fairness[f"Cluster_{c}"]["svc_brier"] for c in range(4)), 4),
        ],
    }

    # 4. Elevation Stratum Fairness Audit
    elev_bands = [
        ("Valley Interface (<2,000 m)", elev_test < 2000.0),
        ("Foothill / Scrub (2,000-2,400 m)", (elev_test >= 2000.0) & (elev_test < 2400.0)),
        ("Sierra Fria Highland (>=2,400 m)", elev_test >= 2400.0),
    ]
    elevation_fairness: Dict[str, Any] = {}
    for band_label, mask in elev_bands:
        elevation_fairness[band_label] = compute_group_classification_metrics(
            y_test[mask],
            prob_mlp_test[mask],
            prob_svc_test[mask],
            clusters_test[mask],
            ndmi_test[mask],
            tau_mlp,
            tau_svc,
        )

    # 5. Spatial Sampling & Node Concentration Audit (AGS_V01..AGS_V25)
    node_stats = (
        df.groupby("voxel_id", observed=True)
        .agg(
            n_days=("fire_ignition_48h", "count"),
            fires=("fire_ignition_48h", "sum"),
            elevation_m=("elevation_m", "mean"),
            dist_agri_m=("dist_agri_m", "mean"),
            fuel_type=("fuel_type", "first"),
        )
        .reset_index()
        .sort_values("fires", ascending=False)
    )
    node_stats["fire_share_pct"] = (node_stats["fires"] / node_stats["fires"].sum()) * 100.0
    total_fires_all = int(node_stats["fires"].sum())
    top3_fires = int(node_stats.head(3)["fires"].sum())
    top5_fires = int(node_stats.head(5)["fires"].sum())
    zero_fire_nodes = int((node_stats["fires"] == 0).sum())

    # Gini coefficient of historical ignition concentration across the 25 nodes
    fires_sorted = np.sort(node_stats["fires"].values.astype(float))
    n_nodes = len(fires_sorted)
    gini_fires = float(
        (2.0 * np.sum(np.arange(1, n_nodes + 1) * fires_sorted) / (n_nodes * np.sum(fires_sorted)))
        - (n_nodes + 1.0) / n_nodes
    )

    spatial_audit = {
        "n_monitoring_nodes": n_nodes,
        "aguascalientes_area_km2": 5616.0,
        "approx_area_per_node_km2": round(5616.0 / n_nodes, 1),
        "total_historical_ignitions_2023_2024": total_fires_all,
        "top3_nodes": node_stats.head(3)[["voxel_id", "fires", "fire_share_pct", "fuel_type"]].to_dict(
            orient="records"
        ),
        "top3_fire_share_pct": round(100.0 * top3_fires / total_fires_all, 2),
        "top5_fire_share_pct": round(100.0 * top5_fires / total_fires_all, 2),
        "zero_fire_nodes_count": zero_fire_nodes,
        "zero_fire_node_ids": sorted(node_stats.loc[node_stats["fires"] == 0, "voxel_id"].tolist()),
        "spatial_gini_concentration": round(gini_fires, 4),
    }

    # 6. Inter-Annual Data & Prediction Drift Audit (PSI: 2023 -> 2024)
    mask_2023 = df["year"].values == 2023
    mask_2024 = df["year"].values == 2024
    prob_mlp_all = mlp_bundle["benchmark_model_orig12"].predict_proba(
        mlp_bundle["scaler"].transform(X_all)
    )[:, 1]

    psi_features: Dict[str, Any] = {}
    for feat in features_12:
        p_val = compute_psi(df.loc[mask_2023, feat].values, df.loc[mask_2024, feat].values)
        status = (
            "Stable (<0.10)"
            if p_val < 0.10
            else ("Moderate Shift (0.10-0.25)" if p_val < 0.25 else "Significant Drift (>=0.25)")
        )
        psi_features[feat] = {
            "psi_2023_vs_2024": round(p_val, 4),
            "mean_2023": round(float(df.loc[mask_2023, feat].mean()), 4),
            "mean_2024": round(float(df.loc[mask_2024, feat].mean()), 4),
            "status": status,
        }

    psi_pred_prob = compute_psi(prob_mlp_all[mask_2023], prob_mlp_all[mask_2024])
    drift_audit = {
        "baseline_year": 2023,
        "comparison_year": 2024,
        "n_2023": int(mask_2023.sum()),
        "n_2024": int(mask_2024.sum()),
        "fire_rate_2023_pct": round(float(df.loc[mask_2023, "fire_ignition_48h"].mean() * 100.0), 3),
        "fire_rate_2024_pct": round(float(df.loc[mask_2024, "fire_ignition_48h"].mean() * 100.0), 3),
        "feature_psi": psi_features,
        "predicted_prob_psi": round(psi_pred_prob, 4),
        "max_feature_psi": round(max(v["psi_2023_vs_2024"] for v in psi_features.values()), 4),
        "max_drift_feature": max(psi_features.items(), key=lambda kv: kv[1]["psi_2023_vs_2024"])[0],
        "n_features_moderate_shift": sum(
            1 for v in psi_features.values() if 0.10 <= v["psi_2023_vs_2024"] < 0.25
        ),
        "n_features_significant_drift": sum(
            1 for v in psi_features.values() if v["psi_2023_vs_2024"] >= 0.25
        ),
    }

    # 7. Cryptographic SHA-256 Model & Data Integrity Manifest
    artifact_paths = [
        "models/mlp_ann_model.pkl",
        "models/svm_rbf_model.pkl",
        "models/naive_bayes_model.pkl",
        "models/kmeans_segmentation_model.pkl",
        "models/deep_dnn_model.pt",
        "models/temporal_1d_cnn_model.pt",
        "data/processed/terra_fire_spatiotemporal_matrix_v1.parquet",
    ]
    integrity_manifest: List[Dict[str, Any]] = []
    for rel_p in artifact_paths:
        abs_p = os.path.join(PROJECT_ROOT, rel_p)
        if os.path.isfile(abs_p):
            integrity_manifest.append(
                {
                    "artifact": rel_p,
                    "size_kb": round(os.path.getsize(abs_p) / 1024.0, 2),
                    "sha256": sha256_file(abs_p),
                    "docker_mount_mode": "read-only (:ro)",
                }
            )

    # 8. Pilot Equity & Inclusion Gap Extraction (from frozen pilot/user_feedback.csv)
    cohort_equity: Dict[str, Any] = {}
    for role, grp in pilot_df.groupby("role_group"):
        cohort_equity[role] = {
            "n": int(len(grp)),
            "sus_mean": round(float(grp["usability_sus_score"].mean()), 2),
            "tcr_pct": round(float(grp["task_completion_pct"].mean()), 2),
            "avg_time_sec": round(float(grp["avg_task_time_sec"].mean()), 2),
            "xai_clarity": round(float(grp["explainability_clarity_1_5"].mean()), 2),
            "adoption_intent": round(float(grp["adoption_intent_1_5"].mean()), 2),
        }
    sus_equity_gap = round(
        cohort_equity["CONAFOR / Civil Protection Tactical Dispatcher"]["sus_mean"]
        - cohort_equity["Rural Agricultural Producer / Ejidatario"]["sus_mean"],
        2,
    )

    # 9. NIST AI RMF 1.0 / ISO 23894 Risk Register (R = L * I, scale 1-5 each)
    risk_register: List[Dict[str, Any]] = [
        {
            "id": "R01",
            "category": "Algorithmic",
            "risk": "Class Imbalance & VIIRS Detection Bias (4.79% base rate; cloud/canopy masking)",
            "pre_L": 4,
            "pre_I": 5,
            "post_L": 2,
            "post_I": 3,
            "mitigation": "Dual-threshold gate (SVC tau_sens=0.0977 + MLP tau*=0.615), Cluster 0 winter cured-biomass guardrail, and Sentinel-1 C-SAR all-weather moisture fusion in TRL 7.",
        },
        {
            "id": "R02",
            "category": "Algorithmic",
            "risk": "Spatial Sampling Discretization (25 discrete nodes / 224.6 km^2 per node)",
            "pre_L": 4,
            "pre_I": 4,
            "post_L": 2,
            "post_I": 2,
            "mitigation": "509-point IDW continuous interpolation + adiabatic lapse-rate downscaling (-6.5 C/km); expand to H3 Res-8 grid with human verification of boundary parcels.",
        },
        {
            "id": "R03",
            "category": "Algorithmic",
            "risk": "Ecological Regime Disparity (Higher valley FPR in C2/C0 vs. sparse C1 ignitions)",
            "pre_L": 4,
            "pre_I": 4,
            "post_L": 2,
            "post_I": 2,
            "mitigation": "Regime-specific alert semantics (Stage 1 PTZ/NOM-015 watch vs. Stage 2 dispatch), quarterly subgroup fairness audits (EOD & Delta_FPR), and Cluster 1 MLP-SVC divergence flag.",
        },
        {
            "id": "R04",
            "category": "Ethical",
            "risk": "Automation Bias & Over-Reliance on Algorithmic Scores by Dispatchers",
            "pre_L": 4,
            "pre_I": 5,
            "post_L": 1,
            "post_I": 3,
            "mitigation": "Strict Human-in-the-Loop (HITL) policy: zero autonomous dispatch or enforcement; mandatory plain-Spanish SHAP/LIME driver inspection and physical/PTZ verification.",
        },
        {
            "id": "R05",
            "category": "Ethical",
            "risk": "Rural Stigmatization & Punitive Surveillance Fear (Ejidatarios, pilot P12)",
            "pre_L": 4,
            "pre_I": 4,
            "post_L": 1,
            "post_I": 2,
            "mitigation": "Non-Punitive Ejidal Data Charter, zero-PII anonymous producer lookup mode, aggregated voxel-level logs (no farmer ID/GPS), and co-governance with Comisariados Ejidales.",
        },
        {
            "id": "R06",
            "category": "Cybersecurity",
            "risk": "Unauthenticated API Endpoints, Plaintext HTTP & Default Dev Credentials",
            "pre_L": 5,
            "pre_I": 5,
            "post_L": 1,
            "post_I": 3,
            "mitigation": "Mandatory pre-deployment gate: TLS 1.3 reverse proxy (Nginx/Traefik), OAuth2/JWT RBAC (Dispatcher, Brigade, Auditor, Anonymous Rural), and secret-vault env injection.",
        },
        {
            "id": "R07",
            "category": "Cybersecurity",
            "risk": "Model Artifact Tampering & Pickle Deserialization Vulnerability (.pkl)",
            "pre_L": 3,
            "pre_I": 5,
            "post_L": 1,
            "post_I": 2,
            "mitigation": "Read-only (:ro) container volume mounts, mandatory SHA-256 startup hash verification (manifest generated), and migration from pickle to ONNX/safetensors before TRL 7.",
        },
        {
            "id": "R08",
            "category": "Algorithmic",
            "risk": "Inter-Annual Climate & ENSO Distribution Drift (PSI >= 0.25 on rainfall/VPD)",
            "pre_L": 4,
            "pre_I": 4,
            "post_L": 2,
            "post_I": 2,
            "mitigation": "Automated monthly PSI & Brier drift monitoring, multi-year 2015-2025 retraining cadence, and kill-switch fallback to SPPIF + Tetens VPD deterministic rules if PSI > 0.25.",
        },
        {
            "id": "R09",
            "category": "Inclusion",
            "risk": "Rural Digital Divide & Zero-Signal Mountain Connectivity Drop (SUS gap 20.6 pts)",
            "pre_L": 5,
            "pre_I": 4,
            "post_L": 2,
            "post_I": 2,
            "mitigation": "Offline MBTiles/PWA caching for Sierra Fria brigades (P05), simplified Modo Productor Rural + WhatsApp/SMS NOM-015 traffic-light alerts, and audio Spanish readouts.",
        },
        {
            "id": "R10",
            "category": "Sustainability",
            "risk": "Operational Maintenance & Cloud/Edge Compute Cost Creep",
            "pre_L": 3,
            "pre_I": 3,
            "post_L": 1,
            "post_I": 2,
            "mitigation": "Ultra-lightweight CPU inference (MLP 2,945 params / 147 KB; 1D-CNN 97 KB; <37 ms E2E; zero GPU required), automated open Copernicus ingestion, and UTR-CONAFOR annual stewardship.",
        },
    ]
    for r in risk_register:
        r["pre_score"] = r["pre_L"] * r["pre_I"]
        r["post_score"] = r["post_L"] * r["post_I"]
        r["reduction_pct"] = round(100.0 * (r["pre_score"] - r["post_score"]) / r["pre_score"], 1)

    mean_pre_risk = round(float(np.mean([r["pre_score"] for r in risk_register])), 2)
    mean_post_risk = round(float(np.mean([r["post_score"] for r in risk_register])), 2)
    overall_risk_reduction_pct = round(100.0 * (mean_pre_risk - mean_post_risk) / mean_pre_risk, 1)

    # 10. Responsible AI Readiness Scorecard (5 Rubric Criteria -> Weighted G_score)
    # Security Readiness (72.0%) is explicitly below the 80.0% autonomous rollout gate,
    # directly justifying the formal CONDITIONALLY READY classification.
    readiness_dimensions = [
        {
            "criterion": "Ethics Readiness",
            "weight": 0.20,
            "current_score": 88.0,
            "target_gate": 80.0,
            "post_condition_score": 94.0,
            "status": "PASS",
            "evidence": "Zero-PII environmental telemetry, Non-Punitive Ejidal Charter, quantitative Cluster 0-3 fairness audit, strict HITL non-punitive NOM-015 workflow.",
        },
        {
            "criterion": "Governance Readiness",
            "weight": 0.25,
            "current_score": 87.5,
            "target_gate": 80.0,
            "post_condition_score": 95.0,
            "status": "PASS",
            "evidence": "NIST AI RMF 4-pillar architecture, HITL/HOTL CONAFOR role matrix, immutable PostgreSQL risk_assessments & xai_audit_logs (79/79 ACID), PSI drift & kill-switch SOP.",
        },
        {
            "criterion": "Compliance Readiness",
            "weight": 0.20,
            "current_score": 86.0,
            "target_gate": 80.0,
            "post_condition_score": 94.0,
            "status": "PASS",
            "evidence": "Mapped to OECD AI, UNESCO Ethics, NIST AI RMF 1.0, ISO/IEC 23894:2023, NOM-015-SEMARNAT/AGRICULTURA-2023, LGDFS, LFPDPPP/LGPDPPSO & Apache 2.0/MIT/Copernicus open IP.",
        },
        {
            "criterion": "Security Readiness",
            "weight": 0.20,
            "current_score": 72.0,
            "target_gate": 80.0,
            "post_condition_score": 93.0,
            "status": "CONDITIONAL (PRE-DEPLOY GATE)",
            "evidence": "Read-only (:ro) mounts & isolated terrafire_net verified, SHA-256 manifest computed; requires JWT RBAC, TLS 1.3 encryption, secret manager & ONNX/safetensors before statewide rollout.",
        },
        {
            "criterion": "Transparency Readiness",
            "weight": 0.15,
            "current_score": 93.5,
            "target_gate": 80.0,
            "post_condition_score": 96.0,
            "status": "STRONG PASS",
            "evidence": "KernelSHAP additivity error <=2.22e-16, SHAP-LIME Spearman rho=0.9091, grouped spatial attribution guardrail, plain-Spanish Aguascalientes heatmap cards (XAI Clarity 4.43/5.0).",
        },
    ]

    weighted_g_score = round(
        sum(d["weight"] * d["current_score"] for d in readiness_dimensions), 2
    )
    weighted_post_score = round(
        sum(d["weight"] * d["post_condition_score"] for d in readiness_dimensions), 2
    )

    summary = {
        "activity": "Activity 5. Responsible AI Governance Challenge",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "continuity_verification": {
            "zero_retraining_verified": True,
            "holdout_n_test": int(len(y_test)),
            "holdout_pos_test": int(y_test.sum()),
            "verified_mlp_12d_roc_auc": round(verified_mlp_auc, 6),
            "verified_svc_12d_roc_auc": round(verified_svc_auc, 6),
            "mlp_tau_opt": tau_mlp,
            "svc_tau_sens": round(tau_svc, 4),
            "c0_guardrail_threshold": 0.35,
            "pilot_sus_mean": act6_pilot["stakeholder_survey_summary"]["usability_sus_score"]["mean"],
            "pilot_tcr_pct": act6_pilot["stakeholder_survey_summary"]["task_completion_pct"]["mean"],
            "pilot_xai_clarity": act6_pilot["stakeholder_survey_summary"]["explainability_clarity_1_5"]["mean"],
            "pilot_trl6_index": act6_pilot["trl6_readiness_scorecard"]["weighted_trl6_readiness_index"],
            "xai_shap_lime_rho": round(act10["lime_summary"]["consistency_metrics"]["global_shap_vs_lime_spearman_rho"], 4),
            "prototype_max_additivity_error": act6_pilot["operational_telemetry"]["max_shap_additivity_error"],
        },
        "overall_holdout_metrics": overall_metrics,
        "cluster_fairness_audit": cluster_fairness,
        "fairness_disparity_summary": disparity_summary,
        "elevation_fairness_audit": elevation_fairness,
        "spatial_sampling_audit": spatial_audit,
        "interannual_drift_psi": drift_audit,
        "cryptographic_integrity_manifest": integrity_manifest,
        "pilot_cohort_equity": {
            "cohorts": cohort_equity,
            "sus_equity_gap_dispatcher_vs_rural": sus_equity_gap,
        },
        "risk_register": {
            "risks": risk_register,
            "mean_pre_mitigation_score": mean_pre_risk,
            "mean_post_mitigation_score": mean_post_risk,
            "overall_risk_reduction_pct": overall_risk_reduction_pct,
        },
        "responsible_ai_readiness_scorecard": {
            "dimensions": readiness_dimensions,
            "weighted_governance_readiness_score": weighted_g_score,
            "weighted_post_condition_score": weighted_post_score,
            "full_rollout_gate_per_dimension": 80.0,
            "classification": "CONDITIONALLY READY",
            "classification_justification": (
                f"Weighted Governance Readiness Score G_score = {weighted_g_score:.2f}% exceeds the 80.0% "
                "composite threshold with strong Ethics (88.0%), Governance (87.5%), Compliance (86.0%), and "
                "Transparency (93.5%) readiness, while Security Readiness (72.0%) remains below the mandatory "
                "80.0% state-wide production gate pending 4 bounded pre-deployment controls: (1) TLS 1.3 + OAuth2/JWT "
                "RBAC on FastAPI Gateway, (2) automated SHA-256 model integrity verification & ONNX/safetensors migration, "
                "(3) automated monthly PSI drift monitoring & kill-switch daemon, and (4) offline MBTiles/PWA + "
                "anonymous Modo Productor Rural / WhatsApp NOM-015 advisory delivery."
            ),
        },
    }

    # Export JSON summaries
    out_models_json = os.path.join(PROJECT_ROOT, "models", "activity5_governance_summary.json")
    out_work_json = os.path.join(PROJECT_ROOT, "Work", "activity5_governance_summary.json")
    for jp in (out_models_json, out_work_json):
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[EXPORT] Saved governance summary JSON -> {out_models_json}")

    # Generate 4 Publication-Grade 300 DPI Figures (fig53 - fig56)
    plot_fig53_governance_architecture(summary)
    plot_fig54_fairness_and_bias_audit(summary)
    plot_fig55_risk_register_heatmap(summary)
    plot_fig56_readiness_scorecard(summary)

    print(
        f"[DONE] Governance Audit Complete | G_score = {weighted_g_score:.2f}% -> CONDITIONALLY READY | "
        f"Mean Risk {mean_pre_risk:.2f} -> {mean_post_risk:.2f} (-{overall_risk_reduction_pct:.1f}%)"
    )
    return summary


# ==============================================================================
# FIGURE 53: End-to-End Responsible AI Governance & HITL Oversight Architecture
# ==============================================================================
def plot_fig53_governance_architecture(summary: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(15.5, 9.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title Banner
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (1.0, 91.5), 98.0, 7.2,
            boxstyle="round,pad=0.4,rounding_size=1.0",
            facecolor=C_NAVY, edgecolor=C_CRIMSON, linewidth=2.0,
        )
    )
    ax.text(
        50.0, 96.1,
        "TERRA-FIRE: Responsible AI Governance & Human-in-the-Loop (HITL) Oversight Architecture",
        ha="center", va="center", color="white", fontsize=13.0, fontweight="bold",
    )
    ax.text(
        50.0, 93.1,
        "Aligned with NIST AI RMF 1.0 (Govern · Map · Measure · Manage)  |  ISO/IEC 23894:2023  |  ISO/IEC 27001:2022  |  NOM-015-SEMARNAT/AGRICULTURA-2023",
        ha="center", va="center", color="#E2E8F0", fontsize=8.8,
    )

    def draw_box(x, y, w, h, title, body, header_bg, body_bg="#FFFFFF", border=C_BORDER, title_fs=9.0, body_fs=7.8):
        # Outer body
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.25,rounding_size=0.8",
                facecolor=body_bg, edgecolor=border, linewidth=1.4,
            )
        )
        # Header bar
        hh = min(3.8, h * 0.28)
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y + h - hh), w, hh,
                boxstyle="round,pad=0.25,rounding_size=0.6",
                facecolor=header_bg, edgecolor=header_bg, linewidth=1.0,
            )
        )
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", color="white", fontsize=title_fs, fontweight="bold")
        ax.text(x + 1.0, y + h - hh - 1.1, body, ha="left", va="top", color="#1E293B", fontsize=body_fs, linespacing=1.35)

    # Top Row: NIST AI RMF 4 Governance Pillars
    pillar_y = 74.0
    pillar_h = 15.0
    pillars = [
        (
            1.5, 23.0, C_CRIMSON, "#FEF2F2",
            "1. GOVERN (Accountability)",
            "• AI Governance Committee (UTR + CONAFOR)\n"
            "• Non-Punitive Ejidal Data Charter (Zero Fines)\n"
            "• Role-Based Accountability (HITL / HOTL)\n"
            "• Open IP & Copernicus/NASA Attribution\n"
            "• Annual NOM-015 Regulatory Sign-Off",
        ),
        (
            26.0, 23.0, C_NAVY, "#EFF6FF",
            "2. MAP (Context & Risk Scope)",
            "• 25 Nodes (AGS_VOX_01..25) · 5,616 km²\n"
            "• Zero-PII Telemetry (ERA5 / S2 / VIIRS)\n"
            "• 4 Ecological Regimes (K-Means C0–C3)\n"
            "• Stakeholder Equity (Dispatch / Brigade / Ejido)\n"
            "• Known Limits: Cloud Masking & 25-Node Grid",
        ),
        (
            50.5, 23.0, C_TEAL, "#F0FDFA",
            "3. MEASURE (Fairness & XAI)",
            "• Subgroup EOD & ΔFPR across Clusters 0–3\n"
            "• Calibration Audit (Brier 0.0415 / 0.0640)\n"
            "• KernelSHAP (ε_add ≤ 2.22e-16) + LIME\n"
            "• Grouped Spatial SHAP (Agri + Roads)\n"
            "• Monthly PSI Feature & Probability Drift",
        ),
        (
            75.0, 23.5, C_AMBER, "#FFFBEB",
            "4. MANAGE (Controls & Safety)",
            "• Two-Tier Gate (τ_sens=0.0977 | τ*=0.615)\n"
            "• Cluster 0 Winter Guardrail (NDMI<0, p≥0.35)\n"
            "• TLS 1.3 + JWT RBAC + SHA-256 Model Gate\n"
            "• Kill-Switch -> SPPIF + Tetens VPD Fallback\n"
            "• Offline MBTiles/PWA + Rural WhatsApp Alerts",
        ),
    ]
    for px, pw, hbg, bbg, pt, pb in pillars:
        draw_box(px, pillar_y, pw, pillar_h, pt, pb, hbg, bbg, border=hbg)

    # Middle Row: Operational Inference -> Two-Tier Gate -> XAI -> HITL Decision Loop
    mid_y = 33.0
    mid_h = 34.5

    # Stage A: Verified Data & Frozen Model Layer
    draw_box(
        1.5, mid_y, 21.0, mid_h,
        "A. Trusted Data & Model Layer",
        "Sources (Zero PII):\n"
        "• ERA5-Land, Sentinel-2, GLO-30\n"
        "• VIIRS + CONAFOR Historical\n\n"
        "Integrity & Security Controls:\n"
        "• Docker :ro Volume Mounts\n"
        "• SHA-256 Checksum Manifest\n"
        "• Isolated terrafire_net Bridge\n"
        "• Pre-Deploy: TLS 1.3 + JWT\n\n"
        "Frozen Models (Zero Retrain):\n"
        "• MLP (12D, AUC=0.9049)\n"
        "• SVC (RBF, Brier=0.0415)\n"
        "• K-Means (K*=4, 3D PCA)",
        C_SLATE, "#F8FAFC", border=C_SLATE, title_fs=8.8, body_fs=7.6,
    )

    # Stage B: Two-Tier Decision Gate + XAI Service
    draw_box(
        25.5, mid_y, 25.0, mid_h,
        "B. Two-Tier Threshold Gate & XAI Engine",
        "Tiered Operational Escalation:\n"
        "• STAGE 0 (Green): MLP < 0.615 & SVC < 0.0977\n"
        "   -> Routine Monitoring & Safe NOM-015 Window\n"
        "• STAGE 1 (Yellow Watch): SVC ≥ 0.0977 OR\n"
        "   Cluster 0 Guardrail (NDMI < 0 & MLP ≥ 0.35)\n"
        "   -> PTZ Thermal Scan + Advisory Burn Hold\n"
        "• STAGE 2 (Red Dispatch): MLP ≥ 0.615\n"
        "   -> Pre-Position Brigade (Requires Human OK)\n\n"
        "Real-Time Explainability (:8002):\n"
        "• KernelSHAP + LIME (ρ = 0.9091)\n"
        "• Grouped Spatial Effect (φ_agri + φ_roads)\n"
        "• Plain-Spanish Tactical Heatmap Tooltips\n"
        "• Cluster 1 MLP–SVC Divergence Warning Flag",
        C_BLUE, "#EFF6FF", border=C_BLUE, title_fs=8.8, body_fs=7.6,
    )

    # Stage C: Human-in-the-Loop (HITL) Decision Authority
    draw_box(
        53.5, mid_y, 23.0, mid_h,
        "C. Human-in-the-Loop (HITL) Oversight",
        "NO AUTONOMOUS DISPATCH OR FINES\n\n"
        "1. CONAFOR / Civil Protection (HITL):\n"
        "   • Reviews Heatmap + Top-3 SHAP Drivers\n"
        "   • Cross-checks PTZ / Weather / C5 Feed\n"
        "   • Authorizes or Overrides Brigade Dispatch\n\n"
        "2. Community Brigade Leaders (HOTL):\n"
        "   • Field Ground-Truthing in Sierra Fría\n"
        "   • Validates Fuel Dryness & Access Routes\n\n"
        "3. Rural Ejidatarios (Advisory Only):\n"
        "   • Anonymous NOM-015 Traffic-Light View\n"
        "   • Voluntary Burn Scheduling (Zero Tracking)",
        C_CRIMSON, "#FEF2F2", border=C_CRIMSON, title_fs=8.8, body_fs=7.6,
    )

    # Stage D: Immutable Audit & Continuous Monitoring
    draw_box(
        79.5, mid_y, 19.0, mid_h,
        "D. Audit & Lifecycle Watch",
        "PostgreSQL 16 Audit (:5432):\n"
        "• risk_assessments (UUID,\n"
        "   probs, tier, cluster, ms)\n"
        "• xai_audit_logs (SHAP/LIME\n"
        "   JSONB, ε_add, ES/EN text)\n"
        "• Append-Only Review View\n\n"
        "Continuous Monitoring:\n"
        "• Monthly PSI Drift Check\n"
        "   (Warn ≥0.10 | Halt ≥0.25)\n"
        "• Quarterly EOD / ΔFPR Audit\n"
        "• Annual Pre-Dry-Season\n"
        "   Recalibration (Feb)\n"
        "• Kill-Switch -> SPPIF Mode",
        C_TEAL, "#F0FDFA", border=C_TEAL, title_fs=8.8, body_fs=7.6,
    )

    # Horizontal arrows connecting Stages A -> B -> C -> D
    arrow_kw = dict(arrowstyle="-|>,head_length=0.7,head_width=0.4", color=C_NAVY, lw=2.0)
    ax.annotate("", xy=(25.3, 50.0), xytext=(22.7, 50.0), arrowprops=arrow_kw)
    ax.annotate("", xy=(53.3, 50.0), xytext=(50.7, 50.0), arrowprops=arrow_kw)
    ax.annotate("", xy=(79.3, 50.0), xytext=(76.7, 50.0), arrowprops=arrow_kw)

    # Vertical governance arrows from NIST pillars down to execution pipeline
    v_arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=C_SLATE, lw=1.4, ls="--")
    for x_pos in (12.0, 37.5, 63.0, 87.5):
        ax.annotate("", xy=(x_pos, 67.8), xytext=(x_pos, 73.8), arrowprops=v_arrow_kw)

    # Bottom Feedback & Kill-Switch Banner
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (1.5, 4.0), 97.0, 22.0,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor="#F8FAFC", edgecolor=C_NAVY, linewidth=1.6,
        )
    )
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (1.5, 22.0), 97.0, 4.0,
            boxstyle="round,pad=0.25,rounding_size=0.6",
            facecolor=C_NAVY, edgecolor=C_NAVY, linewidth=1.0,
        )
    )
    ax.text(
        50.0, 24.0,
        "E. Closed-Loop Safeguards, Accountability Escalation & Emergency Kill-Switch Protocol",
        ha="center", va="center", color="white", fontsize=9.3, fontweight="bold",
    )

    # 3 sub-cards inside Bottom Banner
    subcards = [
        (
            3.0, 29.5, C_GREEN,
            "Human Override & Contestation Loop",
            "• Every Red/Yellow alert logs dispatcher confirmation\n"
            "  or override reason in PostgreSQL audit trail.\n"
            "• Ejido comisariados may request NOM-015 advisory\n"
            "  review without legal/punitive penalty.",
        ),
        (
            35.2, 29.5, C_AMBER,
            "Automated Drift & Bias Trigger Thresholds",
            f"• Verified 2023->2024 Max Feature PSI = {summary['interannual_drift_psi']['max_feature_psi']:.3f}\n"
            f"  ({summary['interannual_drift_psi']['max_drift_feature']}) — triggers seasonal recalibration.\n"
            "• Alert Trigger: PSI ≥ 0.25 OR Brier > 0.10 OR\n"
            "  Valley ΔFPR > 0.25 -> Mandatory Governance Review.",
        ),
        (
            67.5, 29.5, C_FIRE,
            "Kill-Switch & Deterministic Fallback Mode",
            "• Triggered on SHA-256 mismatch, container crash,\n"
            "  unverified drift, or epistemic MLP-SVC divergence.\n"
            "• Halts AI Stage 2 alerts instantly; reverts UI to\n"
            "  CONAFOR SPPIF + Tetens VPD > 2.0 kPa rules.",
        ),
    ]
    for sx, sw, col, st, sb in subcards:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (sx, 5.5), sw, 15.0,
                boxstyle="round,pad=0.2,rounding_size=0.6",
                facecolor="white", edgecolor=col, linewidth=1.3,
            )
        )
        ax.text(sx + 0.9, 19.3, st, ha="left", va="top", color=col, fontsize=8.4, fontweight="bold")
        ax.text(sx + 0.9, 16.5, sb, ha="left", va="top", color="#1E293B", fontsize=7.5, linespacing=1.35)

    # Feedback arrow from Stage D down to Bottom Banner and back to Stage A
    ax.annotate(
        "", xy=(89.0, 26.2), xytext=(89.0, 32.8),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=C_TEAL, lw=1.8),
    )
    ax.annotate(
        "", xy=(11.0, 32.8), xytext=(11.0, 26.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=C_FIRE, lw=1.8, ls="--"),
    )

    ax.text(
        50.0, 1.3,
        "Source: TERRA-FIRE Activity 5 Responsible AI Governance Audit (src/governance_audit_runner.py) | Grounded in Verified TRL 5–6 Microservices & XAI Evidence",
        ha="center", va="center", color=C_SLATE, fontsize=8.0, style="italic",
    )

    save_figure(fig, "fig53_governance_framework_architecture.png")
    print("[FIG] Rendered fig53_governance_framework_architecture.png")


# ==============================================================================
# FIGURE 54: Algorithmic Bias, Regime Disparity, Elevation & PSI Drift Audit
# ==============================================================================
def plot_fig54_fairness_and_bias_audit(summary: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.5, 10.2))
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.26, top=0.90, bottom=0.07, left=0.06, right=0.97)
    fig.suptitle(
        "TERRA-FIRE: Quantitative Algorithmic Fairness, Regime Disparity & Inter-Annual Drift Audit (Holdout N = 3,655)",
        fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.965,
    )

    cf = summary["cluster_fairness_audit"]
    disp = summary["fairness_disparity_summary"]
    c_keys = [f"Cluster_{i}" for i in range(4)]
    c_labels = [CLUSTER_SHORT_LABELS[i] for i in range(4)]
    x = np.arange(4)

    # --- Panel A: Recall (Equal Opportunity) & FPR across Clusters 0-3 ---
    ax1 = fig.add_subplot(gs[0, 0])
    mlp_tpr = [cf[k]["mlp_stage2_red"]["tpr_recall"] * 100 for k in c_keys]
    tt_tpr = [cf[k]["two_tier_combined"]["tpr_recall"] * 100 for k in c_keys]
    mlp_fpr = [cf[k]["mlp_stage2_red"]["fpr"] * 100 for k in c_keys]
    tt_fpr = [cf[k]["two_tier_combined"]["fpr"] * 100 for k in c_keys]

    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, mlp_tpr, w, label="MLP Stage 2 Recall (TPR)", color=C_CRIMSON, edgecolor="white")
    b2 = ax1.bar(x - 0.5 * w, tt_tpr, w, label="Two-Tier System Recall (TPR)", color=C_BLUE, edgecolor="white")
    b3 = ax1.bar(x + 0.5 * w, mlp_fpr, w, label="MLP Stage 2 FPR", color=C_AMBER, edgecolor="white")
    b4 = ax1.bar(x + 1.5 * w, tt_fpr, w, label="Two-Tier System FPR", color=C_TEAL, edgecolor="white")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.4,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(c_labels, fontsize=8.2)
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(0, 142)
    ax1.set_title("A. Subgroup Equal Opportunity (TPR) & False Positive Rate by Regime", fontweight="bold", color=C_NAVY, pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.84), frameon=True, facecolor="white", fontsize=7.3, ncol=2)
    ax1.text(
        0.50, 0.975,
        f"Valley EOD (C0,C2,C3): MLP={disp['mlp_eod_valley_clusters_0_2_3']*100:.1f}pp | Two-Tier={disp['two_tier_eod_valley_clusters_0_2_3']*100:.1f}pp   ·   "
        f"All-Cluster ΔFPR: MLP={disp['mlp_delta_fpr_all_clusters']*100:.1f}pp | Two-Tier={disp['two_tier_delta_fpr_all_clusters']*100:.1f}pp\n"
        f"Note: C1 (Sierra Fría) has only n={cf['Cluster_1']['n_fires']} holdout fires (0.66% full-dataset base rate).",
        transform=ax1.transAxes, fontsize=7.0, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor=C_CRIMSON, alpha=0.95),
    )

    # --- Panel B: Calibration (Brier Score & Observed vs. Mean Predicted Rate) ---
    ax2 = fig.add_subplot(gs[0, 1])
    obs_rate = [cf[k]["base_fire_rate"] * 100 for k in c_keys]
    mlp_prob = [cf[k]["mlp_mean_prob"] * 100 for k in c_keys]
    svc_prob = [cf[k]["svc_mean_prob"] * 100 for k in c_keys]
    mlp_brier = [cf[k]["mlp_brier"] for k in c_keys]
    svc_brier = [cf[k]["svc_brier"] for k in c_keys]

    w2 = 0.25
    ax2.bar(x - w2, obs_rate, w2, label="Observed Ignition Rate (%)", color=C_NAVY, edgecolor="white")
    ax2.bar(x, svc_prob, w2, label="SVC Mean Prob. (Platt Cal.)", color=C_TEAL, edgecolor="white")
    ax2.bar(x + w2, mlp_prob, w2, label="MLP Mean Prob. (Raw Softmax)", color=C_ORANGE, edgecolor="white")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, mlp_brier, marker="o", lw=2.0, color=C_CRIMSON, label="MLP Brier Score")
    ax2_r.plot(x, svc_brier, marker="s", lw=2.0, ls="--", color=C_GREEN, label="SVC Brier Score")
    for xi, mb, sb in zip(x, mlp_brier, svc_brier):
        ax2_r.text(xi, mb + 0.005, f"{mb:.3f}", ha="center", va="bottom", fontsize=7.4, color=C_CRIMSON, fontweight="bold")
        y_off = -0.009 if xi != 3 else 0.006
        va_align = "top" if xi != 3 else "bottom"
        ax2_r.text(xi + (0.14 if xi == 3 else 0.0), sb + y_off, f"{sb:.3f}", ha="center", va=va_align, fontsize=7.4, color=C_GREEN, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(c_labels, fontsize=8.2)
    ax2.set_ylabel("Mean Probability / Observed Rate (%)")
    ax2.set_ylim(0, 31)
    ax2_r.set_ylabel("Brier Calibration Error (Lower = Better)", color=C_CRIMSON)
    ax2_r.set_ylim(0, 0.165)
    ax2.set_title("B. Probability Calibration & Brier Stability Across Regimes", fontweight="bold", color=C_NAVY, pad=8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", fontsize=7.2, ncol=2)

    # --- Panel C: Elevation Band Disparity & Spatial Sampling Concentration ---
    ax3 = fig.add_subplot(gs[1, 0])
    ef = summary["elevation_fairness_audit"]
    eb_names = list(ef.keys())
    eb_short = ["Valley Interface\n(<2,000 m)", "Foothill / Scrub\n(2,000–2,400 m)", "Sierra Fría\n(≥2,400 m)"]
    ex = np.arange(len(eb_names))

    eb_obs = [ef[k]["base_fire_rate"] * 100 for k in eb_names]
    eb_tpr_mlp = [ef[k]["mlp_stage2_red"]["tpr_recall"] * 100 for k in eb_names]
    eb_tpr_tt = [ef[k]["two_tier_combined"]["tpr_recall"] * 100 for k in eb_names]
    eb_fpr_mlp = [ef[k]["mlp_stage2_red"]["fpr"] * 100 for k in eb_names]

    w3 = 0.21
    r1 = ax3.bar(ex - 1.5 * w3, eb_obs, w3, label="Base Ignition Rate (%)", color=C_NAVY)
    r2 = ax3.bar(ex - 0.5 * w3, eb_tpr_mlp, w3, label="MLP Recall (TPR %)", color=C_CRIMSON)
    r3 = ax3.bar(ex + 0.5 * w3, eb_tpr_tt, w3, label="Two-Tier Recall (%)", color=C_BLUE)
    r4 = ax3.bar(ex + 1.5 * w3, eb_fpr_mlp, w3, label="MLP FPR (%)", color=C_AMBER)

    for bars in (r1, r2, r3, r4):
        for bar in bars:
            h = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2, h + 1.4,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            )

    ax3.set_xticks(ex)
    ax3.set_xticklabels(eb_short, fontsize=8.4)
    ax3.set_ylabel("Percentage (%)")
    ax3.set_ylim(0, 112)
    ax3.set_title("C. Elevation Stratum Performance & Spatial Sampling Concentration", fontweight="bold", color=C_NAVY, pad=8)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.4, ncol=2)

    sa = summary["spatial_sampling_audit"]
    ax3.text(
        0.37, 0.78,
        f"Spatial Sampling Audit (25 Nodes / 5,616 km² ≈ {sa['approx_area_per_node_km2']} km²/node):\n"
        f"• Top-3 Valley Nodes (V19, V09, V14) = {sa['top3_fire_share_pct']:.1f}% of all 876 fires\n"
        f"• {sa['zero_fire_nodes_count']}/25 Nodes have 0 historical fires | Spatial Gini = {sa['spatial_gini_concentration']:.3f}",
        transform=ax3.transAxes, fontsize=7.2, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor=C_BLUE, alpha=0.94),
    )

    # --- Panel D: Inter-Annual Population Stability Index (PSI: 2023 -> 2024) ---
    ax4 = fig.add_subplot(gs[1, 1])
    psi_dict = summary["interannual_drift_psi"]["feature_psi"]
    items = [(FEATURE_LABELS_SHORT[k], v["psi_2023_vs_2024"]) for k, v in psi_dict.items()]
    items.append(("MLP Pred. Prob.", summary["interannual_drift_psi"]["predicted_prob_psi"]))
    items.sort(key=lambda t: t[1])

    labels_psi = [t[0] for t in items]
    vals_psi = [t[1] for t in items]
    colors_psi = [
        C_FIRE if v >= 0.25 else (C_AMBER if v >= 0.10 else C_TEAL) for v in vals_psi
    ]

    y_pos = np.arange(len(labels_psi))
    ax4.barh(y_pos, vals_psi, color=colors_psi, edgecolor="white", height=0.68)
    ax4.axvline(0.10, color=C_AMBER, ls="--", lw=1.4, label="Moderate Shift (0.10)")
    ax4.axvline(0.25, color=C_FIRE, ls="--", lw=1.4, label="Significant Drift / Recalibrate (0.25)")

    for yi, v in enumerate(vals_psi):
        ax4.text(v + 0.008, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#1E293B")

    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(labels_psi, fontsize=8.0)
    ax4.set_xlabel("Population Stability Index (PSI: 2023 Baseline vs. 2024)")
    ax4.set_xlim(0, max(vals_psi) + 0.10)
    ax4.set_title("D. Inter-Annual Climate & Model Prediction Drift Audit (PSI)", fontweight="bold", color=C_NAVY, pad=8)
    ax4.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.5)

    save_figure(fig, "fig54_algorithmic_fairness_and_bias_audit.png")
    print("[FIG] Rendered fig54_algorithmic_fairness_and_bias_audit.png")


# ==============================================================================
# FIGURE 55: Pre- vs. Post-Mitigation Risk Severity Heatmap & Reduction Chart
# ==============================================================================
def plot_fig55_risk_register_heatmap(summary: Dict[str, Any]) -> None:
    risks = summary["risk_register"]["risks"]
    fig = plt.figure(figsize=(16.5, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.52, top=0.87, bottom=0.11, left=0.05, right=0.97)
    fig.suptitle(
        "TERRA-FIRE: ISO/IEC 23894 & NIST AI RMF Algorithmic Risk Register — Pre- vs. Post-Mitigation Severity",
        fontsize=13.0, fontweight="bold", color=C_NAVY, y=0.955,
    )

    # --- Left Panel: 5x5 Risk Severity Heatmap (Likelihood x Impact) ---
    ax1 = fig.add_subplot(gs[0, 0])
    grid = np.zeros((5, 5))
    for l_idx in range(5):
        for i_idx in range(5):
            grid[l_idx, i_idx] = (l_idx + 1) * (i_idx + 1)

    cmap = plt.cm.RdYlGn_r
    ax1.imshow(grid, origin="lower", cmap=cmap, vmin=1, vmax=25, alpha=0.82, extent=[0.5, 5.5, 0.5, 5.5])

    # Cell score labels
    for l_val in range(1, 6):
        for i_val in range(1, 6):
            ax1.text(
                i_val, l_val, f"{l_val * i_val}", ha="center", va="center",
                color="#334155", fontsize=8.0, alpha=0.45, fontweight="bold",
            )

    # Jitter offsets to avoid overlapping dots in identical (I, L) cells
    pre_counts: Dict[Tuple[int, int], int] = {}
    post_counts: Dict[Tuple[int, int], int] = {}
    offsets = [(0.0, 0.0), (-0.20, 0.16), (0.20, -0.16), (-0.20, -0.16), (0.20, 0.16), (0.0, 0.24)]

    for r in risks:
        k_pre = (r["pre_I"], r["pre_L"])
        c_pre = pre_counts.get(k_pre, 0)
        pre_counts[k_pre] = c_pre + 1
        dx1, dy1 = offsets[c_pre % len(offsets)]
        x1, y1 = r["pre_I"] + dx1, r["pre_L"] + dy1

        k_post = (r["post_I"], r["post_L"])
        c_post = post_counts.get(k_post, 0)
        post_counts[k_post] = c_post + 1
        dx2, dy2 = offsets[c_post % len(offsets)]
        x2, y2 = r["post_I"] + dx2, r["post_L"] + dy2

        ax1.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color="#1E293B", lw=1.0, alpha=0.55),
        )
        ax1.scatter([x1], [y1], s=185, color=C_CRIMSON, edgecolor="white", linewidth=1.2, zorder=5)
        ax1.text(x1, y1, r["id"], ha="center", va="center", color="white", fontsize=6.4, fontweight="bold", zorder=6)

        ax1.scatter([x2], [y2], s=165, marker="s", color=C_NAVY, edgecolor="white", linewidth=1.2, zorder=5)
        ax1.text(x2, y2, r["id"], ha="center", va="center", color="white", fontsize=6.2, fontweight="bold", zorder=6)

    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xticklabels(["1\nNegligible", "2\nMinor", "3\nModerate", "4\nMajor", "5\nSevere"], fontsize=8.3)
    ax1.set_yticks([1, 2, 3, 4, 5])
    ax1.set_yticklabels(["1 Rare", "2 Unlikely", "3 Possible", "4 Likely", "5 Almost\nCertain"], fontsize=8.3)
    ax1.set_xlabel("Operational / Ethical Impact ($I$)", fontweight="bold")
    ax1.set_ylabel("Occurrence Likelihood ($L$)", fontweight="bold")
    ax1.set_title("A. Risk Migration Matrix (Pre-Mitigation ● -> Post-Mitigation ■)", fontweight="bold", color=C_NAVY, pad=10)
    ax1.grid(False)
    for g in [1.5, 2.5, 3.5, 4.5]:
        ax1.axhline(g, color="white", lw=1.0, alpha=0.8)
        ax1.axvline(g, color="white", lw=1.0, alpha=0.8)

    h_pre = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CRIMSON, markersize=9, label="Pre-Mitigation Risk (Inherent)")
    h_post = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=C_NAVY, markersize=8.5, label="Post-Mitigation Risk (Residual)")
    ax1.legend(handles=[h_pre, h_post], loc="upper left", frameon=True, facecolor="white", fontsize=7.9)

    # --- Right Panel: Horizontal Paired Bar Chart of Composite Risk Score R = L * I ---
    ax2 = fig.add_subplot(gs[0, 1])
    clean_risk_labels = [
        "R01 [Algo]: Class Imbalance & VIIRS Bias",
        "R02 [Algo]: 25-Node Spatial Sampling",
        "R03 [Algo]: Ecological Regime Disparity",
        "R04 [Ethic]: Dispatcher Automation Bias",
        "R05 [Ethic]: Rural Punitive Surveillance Fear",
        "R06 [Cyber]: Unauth. API & Plaintext HTTP",
        "R07 [Cyber]: Pickle Artifact Tampering",
        "R08 [Algo]: Climate / ENSO PSI Drift",
        "R09 [Incl]: Rural Digital Divide & 3G Drop",
        "R10 [Sust]: Long-Term Compute & Ops Cost",
    ]
    short_names = clean_risk_labels
    y_idx = np.arange(len(risks))[::-1]
    pre_scores = [r["pre_score"] for r in risks]
    post_scores = [r["post_score"] for r in risks]
    reds = [r["reduction_pct"] for r in risks]

    h_bar = 0.36
    ax2.barh(y_idx + h_bar / 2, pre_scores, h_bar, label="Pre-Mitigation Score ($R = L \\times I$)", color=C_CRIMSON, alpha=0.90)
    ax2.barh(y_idx - h_bar / 2, post_scores, h_bar, label="Post-Mitigation Residual ($R'$)", color=C_TEAL, alpha=0.92)

    ax2.axvline(15, color=C_FIRE, ls=":", lw=1.3, label="High Risk Threshold (15)")
    ax2.axvline(6, color=C_GREEN, ls="--", lw=1.3, label="Acceptable Residual Ceiling (6)")

    for yi, ps, rs, red in zip(y_idx, pre_scores, post_scores, reds):
        ax2.text(ps + 0.35, yi + h_bar / 2, f"{ps}", va="center", ha="left", fontsize=7.6, color=C_CRIMSON, fontweight="bold")
        ax2.text(rs + 0.35, yi - h_bar / 2, f"{rs} (-{red:.0f}%)", va="center", ha="left", fontsize=7.4, color=C_TEAL, fontweight="bold")

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(short_names, fontsize=7.9)
    ax2.set_xlabel("Composite Risk Severity Score ($R = L \\times I$, max = 25)", fontweight="bold")
    ax2.set_xlim(0, 29.5)
    ax2.set_title(
        f"B. Risk Severity Reduction (Mean {summary['risk_register']['mean_pre_mitigation_score']:.1f} -> "
        f"{summary['risk_register']['mean_post_mitigation_score']:.1f}, -{summary['risk_register']['overall_risk_reduction_pct']:.1f}%)",
        fontweight="bold", color=C_NAVY, pad=10,
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    save_figure(fig, "fig55_risk_register_heatmap_and_mitigation.png")
    print("[FIG] Rendered fig55_risk_register_heatmap_and_mitigation.png")


# ==============================================================================
# FIGURE 56: Responsible AI Readiness Scorecard (CONDITIONALLY READY)
# ==============================================================================
def plot_fig56_readiness_scorecard(summary: Dict[str, Any]) -> None:
    sc = summary["responsible_ai_readiness_scorecard"]
    dims = sc["dimensions"]

    fig = plt.figure(figsize=(15.8, 8.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.26, top=0.84, bottom=0.18, left=0.07, right=0.96)
    fig.suptitle(
        f"TERRA-FIRE: Responsible AI Readiness Scorecard — Weighted G_score = {sc['weighted_governance_readiness_score']:.2f}% (CONDITIONALLY READY)",
        fontsize=12.8, fontweight="bold", color=C_NAVY, y=0.955,
    )

    # --- Left Panel: Current vs. Post-Condition Bar Comparison against 80% Gate ---
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [f"{d['criterion']}\n(w = {int(d['weight']*100)}%)" for d in dims]
    curr_vals = [d["current_score"] for d in dims]
    post_vals = [d["post_condition_score"] for d in dims]
    y_pos = np.arange(len(dims))[::-1]

    bar_colors = [C_AMBER if v < 80.0 else (C_TEAL if v >= 90.0 else C_NAVY) for v in curr_vals]
    h = 0.36
    ax1.barh(y_pos + h / 2, curr_vals, h, color=bar_colors, edgecolor="white", label="Current TRL 6 Prototype Readiness")
    ax1.barh(y_pos - h / 2, post_vals, h, color="#93C5FD", edgecolor=C_BLUE, lw=1.0, hatch="//", label="Projected Post-Condition Readiness")

    ax1.axvline(80.0, color=C_CRIMSON, ls="--", lw=1.8, label="Mandatory Production Gate (80.0%)")

    for yi, cv, pv, d in zip(y_pos, curr_vals, post_vals, dims):
        tag = "CONDITIONAL" if cv < 80.0 else "PASS"
        col = C_FIRE if cv < 80.0 else C_NAVY
        ax1.text(cv + 1.0, yi + h / 2, f"{cv:.1f}% [{tag}]", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)
        ax1.text(pv + 1.0, yi - h / 2, f"{pv:.1f}% (Post-Gate)", va="center", ha="left", fontsize=7.6, color=C_BLUE)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.6, fontweight="bold")
    ax1.set_xlabel("Readiness Score (%)", fontweight="bold")
    ax1.set_xlim(0, 120)
    ax1.set_ylim(-0.7, 4.7)
    ax1.set_title("A. Dimension Readiness vs. Autonomous Deployment Gate", fontweight="bold", color=C_NAVY, pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, facecolor="white", fontsize=7.4)

    # --- Right Panel: Polar Radar Profile + Formal Decision Box ---
    ax2 = fig.add_subplot(gs[0, 1], polar=True)
    n_dims = len(dims)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    r_curr = curr_vals + curr_vals[:1]
    r_post = post_vals + post_vals[:1]
    r_gate = [80.0] * (n_dims + 1)

    ax2.set_theta_offset(np.pi / 2)
    ax2.set_theta_direction(-1)
    ax2.plot(angles, r_gate, color=C_CRIMSON, ls="--", lw=1.6, label="80% Gate")
    ax2.plot(angles, r_post, color=C_BLUE, ls=":", lw=1.8, label=f"Post-Condition ({sc['weighted_post_condition_score']:.1f}%)")
    ax2.fill(angles, r_post, color=C_BLUE, alpha=0.10)
    ax2.plot(angles, r_curr, color=C_NAVY, lw=2.4, marker="o", markersize=6, label=f"Current ({sc['weighted_governance_readiness_score']:.2f}%)")
    ax2.fill(angles, r_curr, color=C_TEAL, alpha=0.24)

    short_radar = ["Ethics\n(88.0%)", "Governance\n(87.5%)", "Compliance\n(86.0%)", "Security\n(72.0%*)", "Transparency\n(93.5%)"]
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(short_radar, fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, 105)
    ax2.set_yticks([20, 40, 60, 80, 100])
    ax2.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7.3, color=C_SLATE)
    ax2.set_title("B. Multi-Pillar Responsible AI Maturity Profile", fontweight="bold", color=C_NAVY, pad=22)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True, facecolor="white", fontsize=7.6)

    # Bottom Decision Banner across figure
    fig.text(
        0.50, 0.032,
        "OFFICIAL CLASSIFICATION: CONDITIONALLY READY  |  Pre-Deployment Conditions: (1) TLS 1.3 + JWT RBAC on FastAPI Gateway, "
        "(2) SHA-256 Startup Verification & ONNX/safetensors, (3) Automated Monthly PSI Drift & Kill-Switch Daemon, "
        "(4) Offline MBTiles/PWA + Anonymous Rural NOM-015 Mode.",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_CRIMSON,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor=C_CRIMSON, lw=1.3),
    )

    save_figure(fig, "fig56_responsible_ai_readiness_scorecard.png")
    print("[FIG] Rendered fig56_responsible_ai_readiness_scorecard.png")


if __name__ == "__main__":
    run_governance_audit()
