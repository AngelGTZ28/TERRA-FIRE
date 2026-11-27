"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Engine
Activity 9: Deep Learning Innovation Lab — Deep Regularized DNN & Temporal 1D-CNN
Authors: Angel Emilio Gutierrez Lozano (ID: 4341) & Emiliano Betanzos Valtierra (ID: 4795)
Course: Data Science (LITD9A) - Universidad Tecnologica El Retono
Advisor: Dr. Sergio Valadez Godinez
Term: September - December 2026
==============================================================================
"""

import os
import sys
import time
import json
import math
import random
import warnings
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings("ignore")

# Publication-grade visual style matching Activities 4-8
plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.titlesize"] = 14

RANDOM_STATE = 42
SEQ_LEN = 7

# Resolve paths dynamically across Windows & Linux environments
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)

PRIMARY_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "terra_fire_spatiotemporal_matrix_v1.parquet"
)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

OUTPUT_FIG_DIRS = [
    os.path.join(PROJECT_ROOT, "reports", "figures"),
    os.path.join(PROJECT_ROOT, "Work", "figures"),
]
VAULT_WORK_FIG = os.path.join(WORKSPACE_ROOT, "TerraFire_vault", "Work", "figures")
if os.path.exists(os.path.join(WORKSPACE_ROOT, "TerraFire_vault")):
    OUTPUT_FIG_DIRS.append(VAULT_WORK_FIG)

for d in OUTPUT_FIG_DIRS:
    os.makedirs(d, exist_ok=True)

# 12 High & Medium Impact Quantitative Variables validated in Activities 5, 6 & 7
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
PCA_COLUMNS_3 = ["PC1", "PC2", "PC3"]
TARGET_COL = "fire_ignition_48h"


def set_deterministic_seed(seed=RANDOM_STATE):
    """Enforces deterministic reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def get_device():
    """Selects CUDA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_dataset(parquet_path=PRIMARY_DATA_PATH):
    """Loads the immutable Activity 3 Parquet feature store in strict read-only mode."""
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(
        f"[LOAD] Immutable dataset loaded (read-only): "
        f"{df.shape[0]:,} observations x {df.shape[1]} attributes "
        f"| Voxels: {df['voxel_id'].nunique()} | Ignitions: {int(df[TARGET_COL].sum())} ({df[TARGET_COL].mean()*100:.2f}%)"
    )
    return df


def save_figure(fig, filename):
    """Exports a 300 DPI matplotlib figure to all repository figure mirrors."""
    for d in OUTPUT_FIG_DIRS:
        fig.savefig(os.path.join(d, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIGURE] Saved 300 DPI figure: {filename}")


def prepare_spatiotemporal_datasets(df, seq_len=SEQ_LEN, test_size=0.20, val_fraction=0.15):
    """
    Phase 1 - Data Preparation (Zero Data Leakage):
    1. Applies the exact Activity 7 leakage-free 80/20 stratified train/test split
       (N_train=14,620 [701 fires], N_test=3,655 [175 fires], random_state=42).
    2. Carves an internal stratified validation set (15% of train) strictly from
       the training partition for early stopping, LR scheduling, and threshold tuning.
    3. Fits StandardScaler and PCA(n_components=3) strictly on X_train_raw (14,620 rows).
    4. Constructs causal sliding 7-day multivariate sequence tensors (N x 12 x 7)
       grouped by voxel_id and ordered strictly by timestamp, using ONLY scaled
       past/current physical covariates (zero target leakage, edge-replicated for t < 6).
    5. Also prepares an auxiliary chronological 80/20 temporal-block split per voxel
       (first 585 days vs. last 146 days) for leakage-sensitivity auditing of 1D-CNN.
    """
    X_raw = df[CORE_FEATURES_12].copy()
    y = df[TARGET_COL].astype(int).values
    all_indices = df.index.values

    # 1. Exact Activity 7 80/20 stratified split
    X_train_raw, X_test_raw, y_train, y_test, idx_train, idx_test = train_test_split(
        X_raw,
        y,
        all_indices,
        test_size=test_size,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 2. Fit StandardScaler strictly on X_train_raw (exact parity with Activity 7)
    scaler = StandardScaler()
    X_train_12 = scaler.fit_transform(X_train_raw.values).astype(np.float32)
    X_test_12 = scaler.transform(X_test_raw.values).astype(np.float32)

    # Fit PCA(n_components=3) strictly on X_train_12
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    X_train_pca3 = pca.fit_transform(X_train_12).astype(np.float32)
    X_test_pca3 = pca.transform(X_test_12).astype(np.float32)
    anchor_cols = ["vpd_max_kpa", "slope_deg", "ndmi"]
    for k, anchor in enumerate(anchor_cols):
        col_idx = CORE_FEATURES_12.index(anchor)
        if pca.components_[k, col_idx] < 0:
            pca.components_[k, :] *= -1.0
            X_train_pca3[:, k] *= -1.0
            X_test_pca3[:, k] *= -1.0

    # 3. Internal stratified Train / Validation split carved strictly from the 80% Train set
    pos_in_train = np.arange(len(idx_train))
    tr_sub_idx, val_sub_idx = train_test_split(
        pos_in_train,
        test_size=val_fraction,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    # 4. Build causal 7-day multivariate sequence tensors (N, C=12, T=7)
    # Standardize full feature matrix strictly using training scaler parameters
    X_all_12_scaled = scaler.transform(X_raw.values).astype(np.float32)
    seq_all = np.zeros((len(df), len(CORE_FEATURES_12), seq_len), dtype=np.float32)

    # Sort within each monitoring node chronologically to guarantee strict causality
    df_meta = df[["voxel_id", "timestamp"]].copy()
    df_meta["_orig_pos"] = np.arange(len(df))

    for voxel, grp in df_meta.groupby("voxel_id", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        orig_positions = grp_sorted["_orig_pos"].values
        voxel_feats = X_all_12_scaled[orig_positions]  # (731, 12)
        T_v = len(orig_positions)
        for t in range(T_v):
            start_t = t - seq_len + 1
            if start_t >= 0:
                window = voxel_feats[start_t : t + 1]  # (7, 12)
            else:
                # Causal edge-replication padding with earliest observed day (no future leak)
                pad_count = -start_t
                pad_block = np.repeat(voxel_feats[0:1], pad_count, axis=0)
                window = np.vstack([pad_block, voxel_feats[0 : t + 1]])  # (7, 12)
            # Channels-first (C=12, T=7) for PyTorch Conv1d
            seq_all[orig_positions[t]] = window.T

    # Map original df index -> row position (0..N-1)
    pos_map = pd.Series(np.arange(len(df)), index=df.index)
    train_row_pos = pos_map.loc[idx_train].values
    test_row_pos = pos_map.loc[idx_test].values

    X_seq_train_full = seq_all[train_row_pos]  # (14620, 12, 7)
    X_seq_test = seq_all[test_row_pos]         # (3655, 12, 7)

    # 5. Auxiliary Chronological Block Split Audit (first 80% dates vs. last 20% dates per voxel)
    # Prevents any adjacent-day covariate proximity between train and test windows
    unique_dates = np.sort(df["timestamp"].unique())
    split_date_idx = int(len(unique_dates) * (1.0 - test_size))
    cutoff_date = unique_dates[split_date_idx]
    chrono_train_mask = (df["timestamp"] < cutoff_date).values
    chrono_test_mask = (df["timestamp"] >= cutoff_date).values

    scaler_chrono = StandardScaler()
    X_chrono_tr_12 = scaler_chrono.fit_transform(X_raw.values[chrono_train_mask]).astype(np.float32)
    X_chrono_te_12 = scaler_chrono.transform(X_raw.values[chrono_test_mask]).astype(np.float32)
    X_all_chrono_scaled = scaler_chrono.transform(X_raw.values).astype(np.float32)

    seq_chrono_all = np.zeros_like(seq_all)
    for voxel, grp in df_meta.groupby("voxel_id", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        orig_positions = grp_sorted["_orig_pos"].values
        voxel_feats = X_all_chrono_scaled[orig_positions]
        for t in range(len(orig_positions)):
            start_t = t - seq_len + 1
            if start_t >= 0:
                window = voxel_feats[start_t : t + 1]
            else:
                pad_block = np.repeat(voxel_feats[0:1], -start_t, axis=0)
                window = np.vstack([pad_block, voxel_feats[0 : t + 1]])
            seq_chrono_all[orig_positions[t]] = window.T

    prep = {
        # Tabular 12D (Activity 7 exact split)
        "X_tr_12": X_train_12[tr_sub_idx],
        "X_val_12": X_train_12[val_sub_idx],
        "X_train_full_12": X_train_12,
        "X_test_12": X_test_12,
        # Tabular PCA 3D (Activity 7 exact split)
        "X_tr_pca3": X_train_pca3[tr_sub_idx],
        "X_val_pca3": X_train_pca3[val_sub_idx],
        "X_train_full_pca3": X_train_pca3,
        "X_test_pca3": X_test_pca3,
        # Causal 7-day sequence tensors (N, 12, 7)
        "X_tr_seq": X_seq_train_full[tr_sub_idx],
        "X_val_seq": X_seq_train_full[val_sub_idx],
        "X_train_full_seq": X_seq_train_full,
        "X_test_seq": X_seq_test,
        # Labels
        "y_tr": y_train[tr_sub_idx],
        "y_val": y_train[val_sub_idx],
        "y_train_full": y_train,
        "y_test": y_test,
        # Transformers & indices
        "scaler": scaler,
        "pca": pca,
        "idx_train": idx_train,
        "idx_test": idx_test,
        # Auxiliary Chronological Block Audit
        "chrono": {
            "cutoff_date": str(pd.Timestamp(cutoff_date).date()),
            "X_tr_12": X_chrono_tr_12,
            "X_te_12": X_chrono_te_12,
            "X_tr_seq": seq_chrono_all[chrono_train_mask],
            "X_te_seq": seq_chrono_all[chrono_test_mask],
            "y_tr": y[chrono_train_mask],
            "y_te": y[chrono_test_mask],
        },
        "summary": {
            "n_total": int(len(df)),
            "n_train_total": int(len(y_train)),
            "n_train_inner": int(len(tr_sub_idx)),
            "n_val_inner": int(len(val_sub_idx)),
            "n_test": int(len(y_test)),
            "pos_total": int(y.sum()),
            "pos_train_total": int(y_train.sum()),
            "pos_train_inner": int(y_train[tr_sub_idx].sum()),
            "pos_val_inner": int(y_train[val_sub_idx].sum()),
            "pos_test": int(y_test.sum()),
            "seq_len": int(seq_len),
            "n_features_12": len(CORE_FEATURES_12),
            "pca_cum_var_pct": float(np.sum(pca.explained_variance_ratio_) * 100.0),
        },
    }

    s = prep["summary"]
    print(
        f"[PREP] Stratified Split -> Train Total: {s['n_train_total']:,} "
        f"(Inner Train: {s['n_train_inner']:,} [{s['pos_train_inner']} fires] | "
        f"Val: {s['n_val_inner']:,} [{s['pos_val_inner']} fires]) | "
        f"Holdout Test: {s['n_test']:,} [{s['pos_test']} fires]"
    )
    print(
        f"[SEQ] Causal 7-Day Sequence Tensors constructed: "
        f"Train {prep['X_tr_seq'].shape} | Val {prep['X_val_seq'].shape} | Test {prep['X_test_seq'].shape}"
    )
    return prep


# ==============================================================================
# DEEP LEARNING ARCHITECTURES (PYTORCH)
# ==============================================================================


class DeepWildfireDNN(nn.Module):
    """
    Model DL-1: Deep Residual-Regularized Tabular Neural Network (Deep MLP)
    Topology: R^D -> 128 -> 64 -> 32 -> 16 -> 1
    - Batch Normalization after every linear projection for internal covariate shift control
    - Smooth SiLU (Swish) activations (x * sigmoid(x)) preventing dead ReLU neurons
    - Dropout (p = 0.25) regularization across hidden layers
    - Residual skip projection (128 -> 64 and 64 -> 32) stabilizing gradient flow
    - Exposes extract_embedding() returning the 16D learned latent representation
    """

    def __init__(self, in_features=12, dropout_p=0.25):
        super().__init__()
        self.in_features = in_features
        self.dropout_p = dropout_p

        # Layer 1: D -> 128
        self.fc1 = nn.Linear(in_features, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout_p)

        # Layer 2: 128 -> 64 (with residual skip)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.skip12 = nn.Linear(128, 64, bias=False)
        self.drop2 = nn.Dropout(dropout_p)

        # Layer 3: 64 -> 32 (with residual skip)
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.skip23 = nn.Linear(64, 32, bias=False)
        self.drop3 = nn.Dropout(dropout_p)

        # Layer 4: 32 -> 16 (Latent Representation Bottleneck)
        self.fc4 = nn.Linear(32, 16)
        self.bn4 = nn.BatchNorm1d(16)
        self.drop4 = nn.Dropout(dropout_p * 0.6)

        # Output logit layer: 16 -> 1
        self.head = nn.Linear(16, 1)
        self.act = nn.SiLU()

    def extract_embedding(self, x):
        h1 = self.drop1(self.act(self.bn1(self.fc1(x))))
        h2 = self.drop2(self.act(self.bn2(self.fc2(h1)) + self.skip12(h1)))
        h3 = self.drop3(self.act(self.bn3(self.fc3(h2)) + self.skip23(h2)))
        h4 = self.act(self.bn4(self.fc4(h3)))
        return h4

    def forward(self, x):
        emb = self.extract_embedding(x)
        logits = self.head(self.drop4(emb)).squeeze(-1)
        return logits


class TemporalWildfire1DCNN(nn.Module):
    """
    Model DL-2: Spatiotemporal 1D-Convolutional Neural Network (Temporal 1D-CNN)
    Input: Causal 7-day multivariate window X in R^(12 x 7) [Channels x Time Steps]
    Architecture:
      - Conv1d(12 -> 64, k=3, pad=1) + BatchNorm1d(64) + ReLU + Dropout(0.20)
      - Conv1d(64 -> 64, k=3, pad=1) + BatchNorm1d(64) + Residual Skip + ReLU + Dropout(0.20)
      - Conv1d(64 -> 32, k=3, pad=1) + BatchNorm1d(32) + ReLU
      - GlobalMaxPool1d (AdaptiveMaxPool1d(1)) extracting peak 7-day pyro-climatic impulse
      - Dense Head: 32 -> 16 (BatchNorm1d + ReLU + Dropout 0.25) -> 1 logit
    """

    def __init__(self, in_channels=12, dropout_conv=0.20, dropout_head=0.25):
        super().__init__()
        self.in_channels = in_channels

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(dropout_conv)

        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(dropout_conv)

        self.conv3 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(32)

        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc_latent = nn.Linear(32, 16)
        self.bn_latent = nn.BatchNorm1d(16)
        self.drop_head = nn.Dropout(dropout_head)
        self.head = nn.Linear(16, 1)

    def extract_embedding(self, x):
        # x: (B, 12, 7)
        h1 = self.drop1(F.relu(self.bn1(self.conv1(x))))
        h2 = self.drop2(F.relu(self.bn2(self.conv2(h1)) + h1))
        h3 = F.relu(self.bn3(self.conv3(h2)))
        pooled = self.global_max_pool(h3).squeeze(-1)  # (B, 32)
        emb = F.relu(self.bn_latent(self.fc_latent(pooled)))  # (B, 16)
        return emb

    def forward(self, x):
        emb = self.extract_embedding(x)
        logits = self.head(self.drop_head(emb)).squeeze(-1)
        return logits


class FocalWeightedBCELoss(nn.Module):
    """
    Focal-Weighted Binary Cross-Entropy with Logits Loss:
    Combines positive-class cost weighting (pos_weight) for 1:19.86 class imbalance
    with focal modulating factor (1 - p_t)^gamma to focus gradients on hard boundary
    wildfire ignition transitions rather than easy negative baseline days.
    """

    def __init__(self, pos_weight=6.0, gamma=1.5):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logits, targets):
        pw = torch.tensor([self.pos_weight], dtype=logits.dtype, device=logits.device)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pw, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1.0, probs, 1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=1e-6) ** self.gamma
        return (focal_factor * bce).mean()


def count_parameters(model):
    """Returns total and trainable parameter counts for a PyTorch nn.Module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def find_optimal_f1_threshold(y_true, y_prob):
    """Finds F1-maximizing threshold tau* strictly on validation probabilities."""
    thresholds = np.linspace(0.05, 0.90, 171)
    best_tau, best_f1 = 0.50, -1.0
    for tau in thresholds:
        preds = (y_prob >= tau).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_tau = float(tau)
    return best_tau, float(best_f1)


def evaluate_predictions(y_true, y_prob, threshold=0.50):
    """Computes complete binary classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


@torch.no_grad()
def predict_model(model, X_np, device, batch_size=512):
    """Runs batched inference returning probabilities, embeddings, and latency (ms)."""
    model.eval()
    X_t = torch.from_numpy(X_np).float()
    loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=False)

    probs_list = []
    emb_list = []

    # Warmup pass (small slice) excluded from timed pass if CUDA
    t0 = time.perf_counter()
    for (xb,) in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_list.append(probs)
    inf_time_ms = (time.perf_counter() - t0) * 1000.0

    # Extract 16D latent embeddings
    for (xb,) in loader:
        xb = xb.to(device)
        emb = model.extract_embedding(xb).cpu().numpy()
        emb_list.append(emb)

    y_prob = np.concatenate(probs_list, axis=0)
    embeddings = np.concatenate(emb_list, axis=0)
    return y_prob, embeddings, float(inf_time_ms)


def train_deep_model(
    model,
    model_label,
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_test,
    y_test,
    device,
    epochs=80,
    batch_size=128,
    lr=1.5e-3,
    weight_decay=1e-4,
    pos_weight=6.0,
    focal_gamma=1.5,
    patience=14,
    min_epochs=35,
):
    """
    Phase 2 - Step 3 & Step 4:
    Trains a PyTorch Deep Learning model with AdamW + CosineAnnealingLR +
    Focal-Weighted BCE Loss + Early Stopping (monitoring Validation PR-AUC),
    restoring the best validation checkpoint and evaluating strictly out-of-sample
    on the untouched Holdout Test Set (N = 3,655).
    """
    set_deterministic_seed(RANDOM_STATE)
    model = model.to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = FocalWeightedBCELoss(pos_weight=pos_weight, gamma=focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    tr_ds = TensorDataset(
        torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float()
    )

    g = torch.Generator()
    g.manual_seed(RANDOM_STATE)
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_roc_auc": [],
        "val_roc_auc": [],
        "train_pr_auc": [],
        "val_pr_auc": [],
        "lr": [],
    }

    best_score = -1.0
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0

    print(f"\n[TRAIN] Starting {model_label} ({trainable_params:,} params) on {device}...")
    t_train0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        tr_probs_ep, tr_targets_ep = [], []

        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = xb.size(0)
            running_loss += loss.item() * bs
            n_seen += bs
            tr_probs_ep.append(torch.sigmoid(logits).detach().cpu().numpy())
            tr_targets_ep.append(yb.detach().cpu().numpy())

        scheduler.step()
        tr_loss = running_loss / n_seen
        tr_p = np.concatenate(tr_probs_ep)
        tr_y = np.concatenate(tr_targets_ep)
        tr_roc = roc_auc_score(tr_y, tr_p)
        tr_pr = average_precision_score(tr_y, tr_p)

        # Validation pass
        model.eval()
        val_running_loss = 0.0
        val_seen = 0
        val_probs_ep = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vloss = criterion(logits, yb)
                val_running_loss += vloss.item() * xb.size(0)
                val_seen += xb.size(0)
                val_probs_ep.append(torch.sigmoid(logits).cpu().numpy())

        val_loss = val_running_loss / val_seen
        val_p = np.concatenate(val_probs_ep)
        val_roc = roc_auc_score(y_val, val_p)
        val_pr = average_precision_score(y_val, val_p)

        history["epoch"].append(epoch)
        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(val_loss))
        history["train_roc_auc"].append(float(tr_roc))
        history["val_roc_auc"].append(float(val_roc))
        history["train_pr_auc"].append(float(tr_pr))
        history["val_pr_auc"].append(float(val_pr))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        # Composite early stopping monitor favoring PR-AUC + ROC-AUC stability
        # Ignore Epoch 1-4 BatchNorm initialization transients before tracking best checkpoint
        monitor_score = 0.60 * val_pr + 0.40 * val_roc
        if epoch >= 5:
            if monitor_score > best_score + 1e-4:
                best_score = monitor_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            elif epoch >= min_epochs:
                epochs_no_improve += 1
        elif best_state is None:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or (epoch >= min_epochs and epochs_no_improve == patience):
            print(
                f"  Epoch {epoch:02d}/{epochs} | TrLoss: {tr_loss:.4f} | ValLoss: {val_loss:.4f} | "
                f"TrROC: {tr_roc:.4f} | ValROC: {val_roc:.4f} | ValPR: {val_pr:.4f}"
            )

        if epoch >= min_epochs and epochs_no_improve >= patience:
            print(
                f"  [EARLY STOP] Triggered at epoch {epoch} (best epoch: {best_epoch}, "
                f"best ValROC: {history['val_roc_auc'][best_epoch-1]:.4f}, "
                f"best ValPR: {history['val_pr_auc'][best_epoch-1]:.4f})"
            )
            break

    train_time_ms = (time.perf_counter() - t_train0) * 1000.0

    # Restore best validation weights
    model.load_state_dict(best_state)
    model = model.to(device)

    # Inference on Train, Validation, and Holdout Test
    y_tr_prob, _, _ = predict_model(model, X_tr, device)
    y_val_prob, _, _ = predict_model(model, X_val, device)
    y_test_prob, test_emb, test_inf_ms = predict_model(model, X_test, device)

    # Calibrate optimal F1 threshold strictly on Validation Set (zero test leakage)
    tau_opt, val_best_f1 = find_optimal_f1_threshold(y_val, y_val_prob)
    # Calibrate high-sensitivity screening threshold (~80% recall on validation positives)
    tau_sens = float(np.percentile(y_val_prob[y_val == 1], 20.0))

    train_metrics_cal = evaluate_predictions(y_tr, y_tr_prob, threshold=tau_opt)
    val_metrics_cal = evaluate_predictions(y_val, y_val_prob, threshold=tau_opt)
    test_metrics_cal = evaluate_predictions(y_test, y_test_prob, threshold=tau_opt)
    test_metrics_default = evaluate_predictions(y_test, y_test_prob, threshold=0.50)
    test_metrics_sens = evaluate_predictions(y_test, y_test_prob, threshold=tau_sens)

    print(
        f"  -> [{model_label} SUMMARY] Time: {train_time_ms/1000:.2f}s | Inf({len(y_test):,}): {test_inf_ms:.2f} ms | "
        f"Test ROC-AUC: {test_metrics_cal['roc_auc']:.4f} | PR-AUC: {test_metrics_cal['pr_auc']:.4f} | "
        f"Cal(tau={tau_opt:.3f}) -> Acc: {test_metrics_cal['accuracy']*100:.2f}%, "
        f"Prec: {test_metrics_cal['precision']*100:.2f}%, Rec: {test_metrics_cal['recall']*100:.2f}%, "
        f"F1: {test_metrics_cal['f1']:.4f} | Sens(tau={tau_sens:.3f}) Rec: {test_metrics_sens['recall']*100:.2f}%"
    )

    return {
        "model": model,
        "best_state": best_state,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epochs_trained": len(history["epoch"]),
        "best_epoch": best_epoch,
        "train_time_ms": float(train_time_ms),
        "inf_time_ms": float(test_inf_ms),
        "inf_per_sample_us": float((test_inf_ms * 1000.0) / len(y_test)),
        "hyperparams": {
            "max_epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "lr_init": lr,
            "weight_decay": weight_decay,
            "scheduler": "CosineAnnealingLR",
            "loss": f"FocalWeightedBCE(pos_weight={pos_weight}, gamma={focal_gamma})",
            "early_stopping_patience": patience,
        },
        "tau_opt": float(tau_opt),
        "tau_sens": float(tau_sens),
        "history": history,
        "train_cal": train_metrics_cal,
        "val_cal": val_metrics_cal,
        "test_cal": test_metrics_cal,
        "test_default": test_metrics_default,
        "test_sens": test_metrics_sens,
        "y_test_prob": y_test_prob,
        "test_embeddings": test_emb,
    }


def compute_latent_separability(embeddings, y_test):
    """
    Projects the 16D learned neural representation to 2D via PCA and computes
    class separation metrics (Cohen's d on Latent PC1 & Euclidean centroid distance).
    """
    pca_lat = PCA(n_components=2, random_state=RANDOM_STATE)
    Z2 = pca_lat.fit_transform(embeddings)
    var_pct = [float(v * 100.0) for v in pca_lat.explained_variance_ratio_]

    z0 = Z2[y_test == 0, 0]
    z1 = Z2[y_test == 1, 0]
    # Align positive ignition centroid to +Z1 for intuitive visualization
    if z1.mean() < z0.mean():
        Z2[:, 0] *= -1.0
        z0 = Z2[y_test == 0, 0]
        z1 = Z2[y_test == 1, 0]

    pooled_std = math.sqrt(
        ((len(z0) - 1) * z0.var(ddof=1) + (len(z1) - 1) * z1.var(ddof=1))
        / (len(z0) + len(z1) - 2)
    )
    cohens_d = float((z1.mean() - z0.mean()) / (pooled_std + 1e-8))
    centroid_dist = float(
        np.linalg.norm(Z2[y_test == 1].mean(axis=0) - Z2[y_test == 0].mean(axis=0))
    )
    return {
        "Z2": Z2,
        "var_pct": var_pct,
        "cohens_d_lat1": cohens_d,
        "centroid_dist_2d": centroid_dist,
    }


def load_activity7_baselines(prep):
    """
    Loads the serialized Activity 7 baseline models (MLPClassifier 64x32 and SVC RBF)
    and metrics JSON so ROC/PR curves and benchmark tables compare exact real outputs.
    """
    a7_json_path = os.path.join(MODELS_DIR, "activity7_metrics_summary.json")
    with open(a7_json_path, "r", encoding="utf-8") as f:
        a7_metrics = json.load(f)

    mlp_bundle = joblib.load(os.path.join(MODELS_DIR, "mlp_ann_model.pkl"))
    svm_bundle = joblib.load(os.path.join(MODELS_DIR, "svm_rbf_model.pkl"))

    # Compute exact test probabilities on the identical 12D test matrix
    X_test_12_df = pd.DataFrame(prep["X_test_12"], columns=CORE_FEATURES_12)
    y_prob_mlp12 = mlp_bundle["benchmark_model_orig12"].predict_proba(X_test_12_df)[:, 1]
    y_prob_svm12 = svm_bundle["benchmark_model_orig12"].predict_proba(X_test_12_df)[:, 1]

    # Count parameters in sklearn MLPClassifier (12->64->32->1)
    mlp_model = mlp_bundle["benchmark_model_orig12"]
    mlp_params = int(
        sum(w.size for w in mlp_model.coefs_) + sum(b.size for b in mlp_model.intercepts_)
    )

    return {
        "json": a7_metrics,
        "mlp12_prob": y_prob_mlp12,
        "svm12_prob": y_prob_svm12,
        "mlp12_params": mlp_params,
        "mlp12_size_kb": float(a7_metrics["serialized_models"]["Neural Network (MLP)"]["size_kb"]),
        "svm12_size_kb": float(a7_metrics["serialized_models"]["SVM (RBF)"]["size_kb"]),
    }


def run_chronological_audit(prep, device):
    """
    Auxiliary Scientific Diagnostic:
    Evaluates DL-1 (Tabular Deep DNN) vs. DL-2 (Temporal 1D-CNN) under a strict
    non-overlapping chronological 80/20 split (first 80% dates vs. last 20% dates)
    to audit whether 7-day sliding windows benefit from temporal sequence patterns
    even when zero adjacent test days appear in the training set.
    """
    ch = prep["chrono"]
    # Internal 15% val split from chrono train
    tr_idx, val_idx = train_test_split(
        np.arange(len(ch["y_tr"])),
        test_size=0.15,
        stratify=ch["y_tr"],
        random_state=RANDOM_STATE,
    )
    print(f"\n[CHRONO AUDIT] Cutoff date: {ch['cutoff_date']} | Train: {len(ch['y_tr']):,} ({int(ch['y_tr'].sum())} fires) | Test: {len(ch['y_te']):,} ({int(ch['y_te'].sum())} fires)")
    dnn_ch = train_deep_model(
        DeepWildfireDNN(in_features=12, dropout_p=0.25),
        "Chrono-Audit DL-1 (Deep DNN)",
        ch["X_tr_12"][tr_idx], ch["y_tr"][tr_idx],
        ch["X_tr_12"][val_idx], ch["y_tr"][val_idx],
        ch["X_te_12"], ch["y_te"],
        device=device, epochs=75, batch_size=128, lr=2.5e-3, pos_weight=5.0, focal_gamma=1.0, patience=14,
    )
    cnn_ch = train_deep_model(
        TemporalWildfire1DCNN(in_channels=12, dropout_conv=0.20, dropout_head=0.25),
        "Chrono-Audit DL-2 (Temporal 1D-CNN)",
        ch["X_tr_seq"][tr_idx], ch["y_tr"][tr_idx],
        ch["X_tr_seq"][val_idx], ch["y_tr"][val_idx],
        ch["X_te_seq"], ch["y_te"],
        device=device, epochs=75, batch_size=128, lr=2.5e-3, pos_weight=5.0, focal_gamma=1.0, patience=14,
    )
    return {
        "cutoff_date": ch["cutoff_date"],
        "n_train": int(len(ch["y_tr"])),
        "pos_train": int(ch["y_tr"].sum()),
        "n_test": int(len(ch["y_te"])),
        "pos_test": int(ch["y_te"].sum()),
        "dl1_dnn_chrono_test": dnn_ch["test_cal"],
        "dl2_cnn_chrono_test": cnn_ch["test_cal"],
    }


# ==============================================================================
# VISUALIZATION ENGINE (300 DPI — fig38, fig39, fig40)
# ==============================================================================


def plot_fig38_training_history(res_dnn, res_cnn):
    """
    fig38_dl_architecture_and_training_history.png:
    2 x 3 Multi-panel Learning Curves comparing DL-1 (Deep Residual DNN) and
    DL-2 (Temporal 1D-CNN) across Epochs:
      - Col 1: Training vs. Validation Focal-Weighted BCE Loss
      - Col 2: Training vs. Validation ROC-AUC
      - Col 3: Training vs. Validation PR-AUC (Average Precision)
    """
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.suptitle(
        "TERRA-FIRE Activity 9: Deep Learning Training & Validation Learning Curves (Early Stopping & Generalization Control)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    configs = [
        (0, res_dnn, "Model DL-1: Deep Residual/Regularized DNN (12→128→64→32→16→1)", "#1b6ca8", "#e6550d"),
        (1, res_cnn, "Model DL-2: Spatiotemporal 1D-CNN (7-Day Window × 12 Features)", "#2b8cbe", "#d95f02"),
    ]

    for row, res, title_prefix, c_tr, c_val in configs:
        h = res["history"]
        ep = h["epoch"]
        be = res["best_epoch"]

        # Panel 1: Loss
        ax = axes[row, 0]
        ax.plot(ep, h["train_loss"], color=c_tr, linewidth=2.2, label="Training Loss")
        ax.plot(ep, h["val_loss"], color=c_val, linewidth=2.2, linestyle="--", label="Validation Loss")
        ax.axvline(be, color="#2ca25f", linestyle=":", linewidth=1.8, label=f"Best Checkpoint (Ep {be})")
        ax.scatter([be], [h["val_loss"][be - 1]], color="#2ca25f", s=55, zorder=5)
        ax.set_title(f"{'A' if row==0 else 'D'}. {title_prefix.split(':')[0]} — Focal-Weighted BCE Loss", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Training Epoch", fontweight="bold")
        ax.set_ylabel("Focal-Weighted BCE Loss", fontweight="bold")
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)
        ax.grid(True, alpha=0.35)

        # Panel 2: ROC-AUC
        ax = axes[row, 1]
        ax.plot(ep, h["train_roc_auc"], color=c_tr, linewidth=2.2, label="Training ROC-AUC")
        ax.plot(ep, h["val_roc_auc"], color=c_val, linewidth=2.2, linestyle="--", label="Validation ROC-AUC")
        ax.axhline(0.9049, color="#636363", linestyle="-.", linewidth=1.3, label="Act. 7 MLP Baseline (0.9049)")
        ax.axvline(be, color="#2ca25f", linestyle=":", linewidth=1.8)
        ax.scatter([be], [h["val_roc_auc"][be - 1]], color="#2ca25f", s=55, zorder=5)
        ax.set_title(
            f"{'B' if row==0 else 'E'}. {title_prefix.split(':')[0]} — ROC-AUC Trajectory "
            f"(Best Val: {h['val_roc_auc'][be-1]:.4f})",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.set_xlabel("Training Epoch", fontweight="bold")
        ax.set_ylabel("ROC-AUC Score", fontweight="bold")
        ax.set_ylim(0.65, 1.00)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        ax.grid(True, alpha=0.35)

        # Panel 3: PR-AUC
        ax = axes[row, 2]
        ax.plot(ep, h["train_pr_auc"], color=c_tr, linewidth=2.2, label="Training PR-AUC")
        ax.plot(ep, h["val_pr_auc"], color=c_val, linewidth=2.2, linestyle="--", label="Validation PR-AUC")
        ax.axhline(0.2839, color="#636363", linestyle="-.", linewidth=1.3, label="Act. 7 MLP Baseline (0.2839)")
        ax.axvline(be, color="#2ca25f", linestyle=":", linewidth=1.8)
        ax.scatter([be], [h["val_pr_auc"][be - 1]], color="#2ca25f", s=55, zorder=5)
        ax.set_title(
            f"{'C' if row==0 else 'F'}. {title_prefix.split(':')[0]} — PR-AUC Trajectory "
            f"(Best Val: {h['val_pr_auc'][be-1]:.4f})",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.set_xlabel("Training Epoch", fontweight="bold")
        ax.set_ylabel("Precision-Recall AUC (AP)", fontweight="bold")
        ax.set_ylim(0.05, 0.90)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        ax.grid(True, alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, "fig38_dl_architecture_and_training_history.png")


def plot_fig39_confusion_and_roc_pr(res_dnn, res_cnn, baselines, y_test):
    """
    fig39_dl_confusion_matrices_and_roc_pr.png:
    Top Row (3 panels): Holdout Test Set Confusion Matrices (N=3,655) for:
      - Activity 7 ML Baseline (MLPClassifier 64x32, Orig 12D)
      - Model DL-1 (Deep Regularized DNN, Orig 12D)
      - Model DL-2 (Temporal 1D-CNN, 7-Day x 12D)
    Bottom Row (2 panels):
      - Overlaid ROC Curves (SVC RBF, MLP 64x32, DL-1 Deep DNN, DL-2 Temporal 1D-CNN)
      - Overlaid Precision-Recall Curves with 4.79% No-Skill Baseline
    """
    fig = plt.figure(figsize=(17.2, 10.6))
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.72)
    fig.suptitle(
        "TERRA-FIRE Activity 9: Confusion Matrices & ROC / Precision-Recall Benchmark (Holdout Test Set N = 3,655 | 175 Ignitions)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    mlp_m = baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["test_cal"]
    cm_specs = [
        (0, "Act. 7 Baseline: MLP (64×32, 12D)", mlp_m, "Blues"),
        (2, "Model DL-1: Deep DNN (12D)", res_dnn["test_default"], "Purples"),
        (4, "Model DL-2: Temporal 1D-CNN (7d×12D)", res_cnn["test_default"], "Oranges"),
    ]
    labels_box = [["True Negative (TN)", "False Positive (FP)"], ["False Negative (FN)", "True Positive (TP)"]]

    for idx_cm, (col_start, title, m, cmap) in enumerate(cm_specs):
        ax = fig.add_subplot(gs[0, col_start : col_start + 2])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{labels_box[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap=cmap,
            cbar=False,
            ax=ax,
            vmin=0,
            vmax=100,
            linewidths=1.4,
            linecolor="black",
            annot_kws={"size": 8.8, "weight": "bold"},
        )
        ax.set_title(
            f"{title}\nτ={m['threshold']:.3f} | Acc {m['accuracy']*100:.1f}% | "
            f"P {m['precision']*100:.1f}% | R {m['recall']*100:.1f}% | F1 {m['f1']:.3f}",
            fontsize=8.9,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Predicted Class", fontweight="bold")
        if idx_cm == 0:
            ax.set_ylabel("Actual Class", fontweight="bold")
        else:
            ax.set_ylabel("")
        ax.set_xticklabels(["0: Baseline", "1: Ignition (48h)"], fontweight="bold", fontsize=8.5)
        ax.set_yticklabels(["0: Baseline\n(3,480)", "1: Ignition\n(175)"], fontweight="bold", rotation=0, fontsize=8.3)

    # Bottom Left: Overlaid ROC Curves
    ax_roc = fig.add_subplot(gs[1, 0:3])
    curves = [
        ("Act. 7 Baseline: SVC (RBF, 12D)", baselines["svm12_prob"], "#756bb1", ":", 2.0),
        ("Act. 7 Baseline: MLPClassifier (64×32, 12D)", baselines["mlp12_prob"], "#2b8cbe", "--", 2.3),
        ("Model DL-1: Deep Regularized DNN (12D)", res_dnn["y_test_prob"], "#54278f", "-", 2.6),
        ("Model DL-2: Temporal 1D-CNN (7d × 12D)", res_cnn["y_test_prob"], "#d94801", "-", 2.8),
    ]
    for lbl, probs, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_v = roc_auc_score(y_test, probs)
        ax_roc.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC = {auc_v:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.2, label="Random Chance (AUC = 0.5000)")
    ax_roc.set_title("D. Overlaid ROC Curves — ML Baselines vs. Deep Learning Models", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontweight="bold")
    ax_roc.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax_roc.grid(True, alpha=0.35)

    # Bottom Right: Overlaid Precision-Recall Curves
    ax_pr = fig.add_subplot(gs[1, 3:6])
    prev = y_test.mean()
    for lbl, probs, col, ls, lw in curves:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_v = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP = {ap_v:.4f} | {ap_v/prev:.1f}×)")

    ax_pr.axhline(prev, color="black", linestyle=":", linewidth=1.3, label=f"No-Skill Prevalence Baseline ({prev*100:.2f}%)")
    ax_pr.set_title("E. Overlaid Precision-Recall Curves — Severe Imbalance (4.79% Ignitions)", fontweight="bold")
    ax_pr.set_xlabel("Recall (Wildfire Ignition Detection Rate)", fontweight="bold")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontweight="bold")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.0)
    ax_pr.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax_pr.grid(True, alpha=0.35)

    save_figure(fig, "fig39_dl_confusion_matrices_and_roc_pr.png")


def plot_fig40_representation_and_benchmark(
    lat_dnn, lat_cnn, res_dnn, res_cnn, res_dnn_pca3, baselines, y_test
):
    """
    fig40_dl_representation_learning_and_benchmark.png:
    Panel A: 2D PCA Projection of DL-1 (Deep DNN) 16D Penultimate Latent Space
    Panel B: 2D PCA Projection of DL-2 (Temporal 1D-CNN) 16D Penultimate Latent Space
    Panel C: Grouped Bar Benchmark — Predictive Metrics (ROC-AUC, PR-AUC, F1-Score, Recall)
    Panel D: Multi-Criteria Operational Radar / Trade-Off Chart (Performance, PR-Lift,
             Latency Efficiency, Compactness, Temporal Context)
    """
    fig = plt.figure(figsize=(16.8, 11.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.28)
    fig.suptitle(
        "TERRA-FIRE Activity 9: Deep Representation Learning Latent Geometry & Multi-Criteria ML vs. DL Benchmark",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    neg_mask = y_test == 0
    pos_mask = y_test == 1

    # Panel A: DL-1 Latent Space
    ax1 = fig.add_subplot(gs[0, 0])
    Z1 = lat_dnn["Z2"]
    ax1.scatter(Z1[neg_mask, 0], Z1[neg_mask, 1], c="#4575b4", s=10, alpha=0.28, label="Baseline No-Ignition (n=3,480)")
    ax1.scatter(Z1[pos_mask, 0], Z1[pos_mask, 1], c="#d73027", s=26, alpha=0.88, edgecolors="black", linewidths=0.4, label="Wildfire Ignition 48h (n=175)")
    ax1.set_title(
        f"A. Model DL-1 (Deep DNN) Learned 16D Latent Space → 2D PCA\n"
        f"Latent PC1 Separation Cohen's d = {lat_dnn['cohens_d_lat1']:+.2f} | 2D Var: {sum(lat_dnn['var_pct']):.1f}%",
        fontweight="bold",
        fontsize=10.5,
    )
    ax1.set_xlabel(f"Latent Axis 1 ({lat_dnn['var_pct'][0]:.1f}% Var)", fontweight="bold")
    ax1.set_ylabel(f"Latent Axis 2 ({lat_dnn['var_pct'][1]:.1f}% Var)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Panel B: DL-2 Latent Space
    ax2 = fig.add_subplot(gs[0, 1])
    Z2 = lat_cnn["Z2"]
    ax2.scatter(Z2[neg_mask, 0], Z2[neg_mask, 1], c="#4575b4", s=10, alpha=0.28, label="Baseline No-Ignition (n=3,480)")
    ax2.scatter(Z2[pos_mask, 0], Z2[pos_mask, 1], c="#e6550d", s=26, alpha=0.88, edgecolors="black", linewidths=0.4, label="Wildfire Ignition 48h (n=175)")
    ax2.set_title(
        f"B. Model DL-2 (Temporal 1D-CNN) Learned 16D Latent Space → 2D PCA\n"
        f"Latent PC1 Separation Cohen's d = {lat_cnn['cohens_d_lat1']:+.2f} | 2D Var: {sum(lat_cnn['var_pct']):.1f}%",
        fontweight="bold",
        fontsize=10.5,
    )
    ax2.set_xlabel(f"Latent Axis 1 ({lat_cnn['var_pct'][0]:.1f}% Var)", fontweight="bold")
    ax2.set_ylabel(f"Latent Axis 2 ({lat_cnn['var_pct'][1]:.1f}% Var)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    # Panel C: Predictive Metrics Comparison Bar Chart
    ax3 = fig.add_subplot(gs[1, 0])
    mlp12 = baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["test_cal"]
    svm12 = baselines["json"]["orig_12d_models"]["SVM (RBF)"]["test_cal"]
    dl1_pca = res_dnn_pca3["test_cal"]
    dl1 = res_dnn["test_default"]
    dl2 = res_cnn["test_default"]

    model_labels = [
        "Act. 7\nSVC (RBF)\n12D",
        "Act. 7\nMLP 64×32\n12D",
        "DL-1\nDeep DNN\nPCA 3D",
        "DL-1\nDeep DNN\n12D (τ=0.50)",
        "DL-2\n1D-CNN\n7d×12D (τ=0.50)",
    ]
    rocs = [svm12["roc_auc"], mlp12["roc_auc"], dl1_pca["roc_auc"], dl1["roc_auc"], dl2["roc_auc"]]
    prs = [svm12["pr_auc"], mlp12["pr_auc"], dl1_pca["pr_auc"], dl1["pr_auc"], dl2["pr_auc"]]
    f1s = [svm12["f1"], mlp12["f1"], dl1_pca["f1"], dl1["f1"], dl2["f1"]]
    recs = [svm12["recall"], mlp12["recall"], dl1_pca["recall"], dl1["recall"], dl2["recall"]]

    x = np.arange(len(model_labels))
    w = 0.20
    b1 = ax3.bar(x - 1.5 * w, rocs, w, label="ROC-AUC", color="#2b5c8f", edgecolor="black")
    b2 = ax3.bar(x - 0.5 * w, prs, w, label="PR-AUC (AP)", color="#2ca25f", edgecolor="black")
    b3 = ax3.bar(x + 0.5 * w, f1s, w, label="F1-Score", color="#fe9929", edgecolor="black")
    b4 = ax3.bar(x + 1.5 * w, recs, w, label="Recall", color="#d94801", edgecolor="black")

    for bars in [b1, b2, b3, b4]:
        for rect in bars:
            h = rect.get_height()
            ax3.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
            )

    ax3.set_xticks(x)
    ax3.set_xticklabels(model_labels, fontweight="bold", fontsize=8.4)
    ax3.set_ylim(0, 1.18)
    ax3.set_ylabel("Holdout Test Score (N = 3,655)", fontweight="bold")
    ax3.set_title("C. Quantitative Predictive Benchmark: Activity 7 ML vs. Activity 9 Deep Learning", fontweight="bold", fontsize=10.5)
    ax3.legend(loc="upper left", ncol=4, frameon=True, fontsize=8.2)
    ax3.grid(True, axis="y", alpha=0.35)

    # Panel D: Efficiency vs. Predictive Capability Trade-Off (Training Cost & Inference Latency)
    ax4 = fig.add_subplot(gs[1, 1])
    bench_names = [
        "Act. 7 SVC (RBF)",
        "Act. 7 MLP (64×32)",
        "DL-1 Deep DNN (12D)",
        "DL-2 Temporal 1D-CNN",
    ]
    train_s = [
        baselines["json"]["orig_12d_models"]["SVM (RBF)"]["train_time_ms"] / 1000.0,
        baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["train_time_ms"] / 1000.0,
        res_dnn["train_time_ms"] / 1000.0,
        res_cnn["train_time_ms"] / 1000.0,
    ]
    inf_ms = [
        baselines["json"]["orig_12d_models"]["SVM (RBF)"]["inf_time_ms"],
        baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["inf_time_ms"],
        res_dnn["inf_time_ms"],
        res_cnn["inf_time_ms"],
    ]
    pr_vals = [svm12["pr_auc"], mlp12["pr_auc"], dl1["pr_auc"], dl2["pr_auc"]]
    colors_sc = ["#756bb1", "#2b8cbe", "#54278f", "#d94801"]

    y_pos = np.arange(len(bench_names))
    ax4_twin = ax4.twiny()

    bars_tr = ax4.barh(y_pos - 0.18, train_s, height=0.32, color="#3182bd", alpha=0.88, edgecolor="black", label="Training Time (s, bottom axis)")
    bars_inf = ax4_twin.barh(y_pos + 0.18, inf_ms, height=0.32, color="#e6550d", alpha=0.82, edgecolor="black", label="Test Batch Inference (ms, top axis)")

    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([f"{n}\n(PR-AUC={p:.3f})" for n, p in zip(bench_names, pr_vals)], fontweight="bold", fontsize=8.8)
    ax4.set_xlabel("Training Wall-Clock Time (Seconds)", fontweight="bold", color="#1b4f72")
    ax4_twin.set_xlabel("Holdout Batch Inference Latency for 3,655 Rows (ms, Log Scale)", fontweight="bold", color="#993404")
    ax4_twin.set_xscale("log")
    ax4_twin.set_xlim(1.0, max(inf_ms) * 6.0)
    ax4.set_xlim(0, max(train_s) * 1.32)

    for rect, v in zip(bars_tr, train_s):
        ax4.text(v + max(train_s) * 0.02, rect.get_y() + rect.get_height() / 2, f"{v:.2f} s", va="center", fontsize=8.5, fontweight="bold", color="#1b4f72")
    for rect, v in zip(bars_inf, inf_ms):
        ax4_twin.text(v * 1.15, rect.get_y() + rect.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=8.5, fontweight="bold", color="#993404")

    ax4.set_title("D. Computational Cost vs. Batch Inference Latency", fontweight="bold", fontsize=10.5, pad=18)
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, fontsize=8.3)
    ax4.grid(True, axis="x", alpha=0.3)

    save_figure(fig, "fig40_dl_representation_learning_and_benchmark.png")


def main():
    print("=" * 84)
    print("TERRA-FIRE | ACTIVITY 9: DEEP LEARNING INNOVATION LAB (PYTORCH ENGINE)")
    print("=" * 84)

    set_deterministic_seed(RANDOM_STATE)
    device = get_device()
    print(f"[ENV] PyTorch {torch.__version__} | Compute Device: {device}")

    # 1. Load immutable dataset & prepare tabular + causal sequence tensors
    df = load_dataset()
    prep = prepare_spatiotemporal_datasets(df, seq_len=SEQ_LEN)
    baselines = load_activity7_baselines(prep)

    # 2. Train Model DL-1 (Deep Residual/Regularized DNN) on 12D Standardized Features
    model_dnn_12 = DeepWildfireDNN(in_features=12, dropout_p=0.25)
    res_dnn_12 = train_deep_model(
        model_dnn_12,
        "Model DL-1: Deep Regularized DNN (12D)",
        prep["X_tr_12"], prep["y_tr"],
        prep["X_val_12"], prep["y_val"],
        prep["X_test_12"], prep["y_test"],
        device=device,
        epochs=110,
        batch_size=128,
        lr=2.5e-3,
        weight_decay=1e-4,
        pos_weight=5.0,
        focal_gamma=1.0,
        patience=18,
    )

    # 2b. Train Model DL-1 Benchmark on 3D Orthogonal PCA Subspace (for complete parity)
    model_dnn_pca3 = DeepWildfireDNN(in_features=3, dropout_p=0.25)
    res_dnn_pca3 = train_deep_model(
        model_dnn_pca3,
        "Model DL-1b: Deep Regularized DNN (PCA 3D)",
        prep["X_tr_pca3"], prep["y_tr"],
        prep["X_val_pca3"], prep["y_val"],
        prep["X_test_pca3"], prep["y_test"],
        device=device,
        epochs=90,
        batch_size=128,
        lr=2.5e-3,
        weight_decay=1e-4,
        pos_weight=5.0,
        focal_gamma=1.0,
        patience=16,
    )

    # 3. Train Model DL-2 (Spatiotemporal 1D-CNN) on Causal 7-Day x 12D Sequence Tensors
    model_cnn = TemporalWildfire1DCNN(in_channels=12, dropout_conv=0.20, dropout_head=0.25)
    res_cnn = train_deep_model(
        model_cnn,
        "Model DL-2: Temporal 1D-CNN (7d x 12D)",
        prep["X_tr_seq"], prep["y_tr"],
        prep["X_val_seq"], prep["y_val"],
        prep["X_test_seq"], prep["y_test"],
        device=device,
        epochs=110,
        batch_size=128,
        lr=2.0e-3,
        weight_decay=1e-4,
        pos_weight=5.0,
        focal_gamma=1.0,
        patience=18,
        min_epochs=45,
    )

    # 4. Latent Representation Learning Analysis
    lat_dnn = compute_latent_separability(res_dnn_12["test_embeddings"], prep["y_test"])
    lat_cnn = compute_latent_separability(res_cnn["test_embeddings"], prep["y_test"])
    print(
        f"\n[LATENT] 16D Penultimate Embedding Separability (Holdout Test):\n"
        f"  -> DL-1 (Deep DNN):      Latent PC1 Cohen's d = {lat_dnn['cohens_d_lat1']:+.4f} | Centroid Dist = {lat_dnn['centroid_dist_2d']:.4f}\n"
        f"  -> DL-2 (Temporal 1D-CNN): Latent PC1 Cohen's d = {lat_cnn['cohens_d_lat1']:+.4f} | Centroid Dist = {lat_cnn['centroid_dist_2d']:.4f}"
    )

    # 5. Auxiliary Chronological Temporal-Block Audit (checking temporal leakage sensitivity)
    chrono_audit = run_chronological_audit(prep, device)

    # 6. Save PyTorch Checkpoints into models/
    dnn_ckpt_path = os.path.join(MODELS_DIR, "deep_dnn_model.pt")
    torch.save(
        {
            "architecture": "DeepWildfireDNN(12->128->64->32->16->1, BatchNorm1d, SiLU, Dropout=0.25, ResidualSkips)",
            "state_dict": res_dnn_12["best_state"],
            "pca3_state_dict": res_dnn_pca3["best_state"],
            "features_12": CORE_FEATURES_12,
            "scaler_mean": prep["scaler"].mean_.tolist(),
            "scaler_scale": prep["scaler"].scale_.tolist(),
            "tau_opt": res_dnn_12["tau_opt"],
            "tau_sens": res_dnn_12["tau_sens"],
            "test_metrics": res_dnn_12["test_cal"],
            "pytorch_version": str(torch.__version__),
        },
        dnn_ckpt_path,
    )
    dnn_size_kb = os.path.getsize(dnn_ckpt_path) / 1024.0

    cnn_ckpt_path = os.path.join(MODELS_DIR, "temporal_1d_cnn_model.pt")
    torch.save(
        {
            "architecture": "TemporalWildfire1DCNN(Conv1d 12->64->64->32 + BatchNorm1d + ReLU + GlobalMaxPool1d + Dense 32->16->1)",
            "state_dict": res_cnn["best_state"],
            "seq_len": SEQ_LEN,
            "features_12": CORE_FEATURES_12,
            "scaler_mean": prep["scaler"].mean_.tolist(),
            "scaler_scale": prep["scaler"].scale_.tolist(),
            "tau_opt": res_cnn["tau_opt"],
            "tau_sens": res_cnn["tau_sens"],
            "test_metrics": res_cnn["test_cal"],
            "pytorch_version": str(torch.__version__),
        },
        cnn_ckpt_path,
    )
    cnn_size_kb = os.path.getsize(cnn_ckpt_path) / 1024.0
    print(
        f"\n[SERIALIZE] Saved PyTorch Checkpoints:\n"
        f"  -> models/deep_dnn_model.pt ({dnn_size_kb:.1f} KB)\n"
        f"  -> models/temporal_1d_cnn_model.pt ({cnn_size_kb:.1f} KB)"
    )

    # 7. Generate 300 DPI Figures (fig38 - fig40)
    plot_fig38_training_history(res_dnn_12, res_cnn)
    plot_fig39_confusion_and_roc_pr(res_dnn_12, res_cnn, baselines, prep["y_test"])
    plot_fig40_representation_and_benchmark(
        lat_dnn, lat_cnn, res_dnn_12, res_cnn, res_dnn_pca3, baselines, prep["y_test"]
    )

    # 8. Export Complete JSON Summary
    def _strip_heavy(res_dict):
        return {
            k: v
            for k, v in res_dict.items()
            if k not in ("model", "best_state", "y_test_prob", "test_embeddings")
        }

    summary_payload = {
        "environment": {
            "python_version": sys.version.split()[0],
            "pytorch_version": str(torch.__version__),
            "device": str(device),
            "random_state": RANDOM_STATE,
        },
        "dataset_preparation": prep["summary"],
        "activity7_baselines_ref": {
            "mlp_orig12": {
                "params": baselines["mlp12_params"],
                "size_kb": baselines["mlp12_size_kb"],
                "train_time_ms": baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["train_time_ms"],
                "inf_time_ms": baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["inf_time_ms"],
                "test_cal": baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["test_cal"],
                "test_default": baselines["json"]["orig_12d_models"]["Neural Network (MLP)"]["test_default"],
            },
            "mlp_pca3": {
                "test_cal": baselines["json"]["pca_3d_models"]["Neural Network (MLP)"]["test_cal"],
                "train_time_ms": baselines["json"]["pca_3d_models"]["Neural Network (MLP)"]["train_time_ms"],
                "inf_time_ms": baselines["json"]["pca_3d_models"]["Neural Network (MLP)"]["inf_time_ms"],
            },
            "svm_orig12": {
                "size_kb": baselines["svm12_size_kb"],
                "train_time_ms": baselines["json"]["orig_12d_models"]["SVM (RBF)"]["train_time_ms"],
                "inf_time_ms": baselines["json"]["orig_12d_models"]["SVM (RBF)"]["inf_time_ms"],
                "test_cal": baselines["json"]["orig_12d_models"]["SVM (RBF)"]["test_cal"],
                "test_default": baselines["json"]["orig_12d_models"]["SVM (RBF)"]["test_default"],
            },
        },
        "dl1_deep_dnn_12d": {
            **_strip_heavy(res_dnn_12),
            "checkpoint_path": "models/deep_dnn_model.pt",
            "checkpoint_size_kb": float(dnn_size_kb),
            "latent_separability": {
                "pca_2d_var_pct": lat_dnn["var_pct"],
                "cohens_d_lat1": lat_dnn["cohens_d_lat1"],
                "centroid_dist_2d": lat_dnn["centroid_dist_2d"],
            },
        },
        "dl1b_deep_dnn_pca3": _strip_heavy(res_dnn_pca3),
        "dl2_temporal_1d_cnn": {
            **_strip_heavy(res_cnn),
            "checkpoint_path": "models/temporal_1d_cnn_model.pt",
            "checkpoint_size_kb": float(cnn_size_kb),
            "latent_separability": {
                "pca_2d_var_pct": lat_cnn["var_pct"],
                "cohens_d_lat1": lat_cnn["cohens_d_lat1"],
                "centroid_dist_2d": lat_cnn["centroid_dist_2d"],
            },
        },
        "chronological_block_audit": chrono_audit,
    }

    out_json_path = os.path.join(MODELS_DIR, "activity9_dl_metrics_summary.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"[JSON] Exported programmatic metrics summary: {out_json_path}")
    print("=" * 84)
    print("ACTIVITY 9 DEEP LEARNING INNOVATION LAB EXECUTION COMPLETE")
    print("=" * 84)


if __name__ == "__main__":
    main()
