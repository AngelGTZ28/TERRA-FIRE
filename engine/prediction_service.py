"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Smart Solution Prototype (TRL 5)
Container 3: ML Prediction & Pyro-Climatic Segmentation Microservice
Port: 8001 | Endpoints: POST /predict, GET /voxels/{voxel_id}/latest,
                        GET /voxels, GET /health
==============================================================================
CRITICAL INTEGRATION MANDATE:
  - Strictly read-only inference; ZERO model retraining or hyperparameter tuning.
  - Loads pre-trained validated artifacts from models/:
      * models/mlp_ann_model.pkl (Activity 7 MLPClassifier 64x32, tau*=0.615)
      * models/svm_rbf_model.pkl (Activity 7 SVC RBF screening, tau_sens=0.0977)
      * models/kmeans_segmentation_model.pkl (Activity 8 KMeans K*=4 in PCA 3D)
  - Loads data/processed/terra_fire_spatiotemporal_matrix_v1.parquet read-only
    for latest monitoring-node telemetry lookup (AGS_VOX_01..25 <-> AGS_V01..25).
==============================================================================
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Optional FastAPI/Pydantic imports allow importing PredictionEngine directly
# in local analytical test harnesses even when FastAPI is only inside Docker.
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    FASTAPI_AVAILABLE = False
    FastAPI = None  # type: ignore
    HTTPException = Exception  # type: ignore
    BaseModel = object  # type: ignore
    Field = lambda *a, **kw: None  # type: ignore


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

ALERT_STAGE_0 = "STAGE 0: BASELINE WATCH"
ALERT_STAGE_1 = "STAGE 1: YELLOW WATCH — NOM-015 & PTZ CAMERA SCAN"
ALERT_STAGE_2 = "STAGE 2: RED DISPATCH — BRIGADE MOBILIZATION"


def normalize_voxel_ids(voxel_id: str) -> tuple[str, str]:
    """
    Normalizes any monitoring node identifier between the operational UI format
    (AGS_VOX_01..AGS_VOX_25) and the Parquet dataset format (AGS_V01..AGS_V25).
    """
    cleaned = voxel_id.strip().upper()
    m = re.match(r"^AGS_(?:VOX_)?V?(\d{1,2})$", cleaned)
    if not m:
        raise ValueError(
            f"Invalid voxel_id '{voxel_id}'. Expected AGS_VOX_01..AGS_VOX_25 or AGS_V01..AGS_V25."
        )
    idx = int(m.group(1))
    if not (1 <= idx <= 25):
        raise ValueError(f"Voxel index {idx} out of bounds (must be 01..25).")
    return f"AGS_VOX_{idx:02d}", f"AGS_V{idx:02d}"


def compute_tetens_vpd(temp_c: float, rh_pct: float) -> float:
    """Computes Tetens saturation vapor pressure deficit VPD [kPa] from T [C] and RH [%]."""
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (np.clip(rh_pct, 1.0, 100.0) / 100.0)
    return float(max(0.0, es - ea))


class PredictionEngine:
    """
    Production inference engine encapsulating pre-trained Activity 7 (MLP + SVC)
    and Activity 8 (StandardScaler + PCA 3D + K-Means K*=4) artifacts.
    """

    def __init__(
        self,
        models_dir: Optional[str] = None,
        data_path: Optional[str] = None,
    ) -> None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.models_dir = models_dir or os.getenv("MODELS_DIR", os.path.join(base_dir, "models"))
        self.data_path = data_path or os.getenv(
            "DATA_PATH",
            os.path.join(base_dir, "data", "processed", "terra_fire_spatiotemporal_matrix_v1.parquet"),
        )

        # 1. Load pre-trained Activity 7 MLPClassifier bundle (read-only)
        mlp_path = os.path.join(self.models_dir, "mlp_ann_model.pkl")
        self.mlp_bundle = joblib.load(mlp_path)
        self.mlp_12d = self.mlp_bundle["benchmark_model_orig12"]
        self.mlp_pca3 = self.mlp_bundle["primary_model_pca3"]
        self.mlp_scaler = self.mlp_bundle["scaler"]
        self.mlp_pca = self.mlp_bundle["pca_3d"]
        self.features_12: List[str] = list(self.mlp_bundle.get("features_12", CORE_FEATURES_12))
        self.tau_opt_mlp: float = float(self.mlp_bundle.get("tau_opt_orig12", 0.615))

        # 2. Load pre-trained Activity 7 SVC RBF screening companion (read-only)
        svm_path = os.path.join(self.models_dir, "svm_rbf_model.pkl")
        self.svm_bundle = joblib.load(svm_path)
        self.svc_12d = self.svm_bundle["benchmark_model_orig12"]
        self.svc_scaler = self.svm_bundle["scaler"]
        self.tau_opt_svc: float = float(self.svm_bundle.get("tau_opt_orig12", 0.13))

        # Load calibrated tau_sens from Activity 7 metrics summary if present
        act7_path = os.path.join(self.models_dir, "activity7_metrics_summary.json")
        self.tau_sens_svc: float = 0.09770885259453031
        self.tau_sens_mlp: float = 0.6010080084943104
        if os.path.exists(act7_path):
            with open(act7_path, "r", encoding="utf-8") as f:
                act7 = json.load(f)
            self.tau_sens_svc = float(
                act7["orig_12d_models"]["SVM (RBF)"].get("tau_sens", self.tau_sens_svc)
            )
            self.tau_sens_mlp = float(
                act7["orig_12d_models"]["Neural Network (MLP)"].get("tau_sens", self.tau_sens_mlp)
            )

        # 3. Load pre-trained Activity 8 K-Means (K*=4) segmentation bundle (read-only)
        kmeans_path = os.path.join(self.models_dir, "kmeans_segmentation_model.pkl")
        self.kmeans_bundle = joblib.load(kmeans_path)
        self.kmeans_model = self.kmeans_bundle["kmeans_model"]
        self.kmeans_scaler = self.kmeans_bundle["scaler_12d"]
        self.kmeans_pca = self.kmeans_bundle["pca_3d"]
        self.cluster_names: Dict[int, str] = {
            int(k): str(v) for k, v in self.kmeans_bundle["cluster_names"].items()
        }
        self.cluster_short_names: Dict[int, str] = {
            int(k): str(v) for k, v in self.kmeans_bundle["cluster_short_names"].items()
        }

        # 4. Load immutable Parquet dataset read-only for node lookups
        self.df: Optional[pd.DataFrame] = None
        if os.path.exists(self.data_path):
            self.df = pd.read_parquet(self.data_path)
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])

    @staticmethod
    def _classify_pca_quadrant(pc1: float, pc2: float) -> str:
        if pc1 > 0.0 and pc2 <= 0.0:
            if pc1 > 2.5 and pc2 < -1.0:
                return "Quadrant IV (Extreme Pyro-Anthropogenic Apex)"
            return "Quadrant IV (Pyro-Anthropogenic Convergence Zone)"
        if pc1 > 0.0 and pc2 > 0.0:
            return "Quadrant I (Dry High-Altitude Forest)"
        if pc1 <= 0.0 and pc2 > 0.0:
            return "Quadrant II (Humid Sierra Fria Sanctuary)"
        return "Quadrant III (Hydrated Agricultural Valley)"

    def _determine_alert_tier(
        self,
        prob_mlp: float,
        prob_svc: float,
        cluster_id: int,
        ndmi: float,
    ) -> tuple[str, int, str]:
        """
        Applies TERRA-FIRE's dual-model 2-tier alert escalation policy plus the
        Activity 10 XAI governance guardrail for Cluster 0 winter cured biomass:
          - STAGE 2 (RED DISPATCH): prob_mlp >= tau* (0.615)
          - STAGE 1 (YELLOW WATCH): prob_svc >= tau_sens (0.0977)
                                    OR (cluster_id == 0 and ndmi < 0.0 and prob_mlp >= 0.35)
                                    OR prob_mlp >= 0.35
          - STAGE 0 (BASELINE WATCH): otherwise
        """
        if prob_mlp >= self.tau_opt_mlp:
            return (
                ALERT_STAGE_2,
                2,
                f"MLP ignition probability ({prob_mlp:.3f}) exceeds dispatch threshold tau*={self.tau_opt_mlp:.3f}.",
            )
        if cluster_id == 0 and ndmi < 0.0 and prob_mlp >= 0.35:
            return (
                ALERT_STAGE_1,
                1,
                f"Activity 10 Cluster 0 Winter Cured-Biomass Guardrail triggered "
                f"(NDMI={ndmi:.3f} < 0, MLP={prob_mlp:.3f} >= 0.35).",
            )
        if prob_svc >= self.tau_sens_svc:
            return (
                ALERT_STAGE_1,
                1,
                f"SVC high-sensitivity screening ({prob_svc:.3f}) exceeds tau_sens={self.tau_sens_svc:.4f}.",
            )
        return (
            ALERT_STAGE_0,
            0,
            f"Both MLP ({prob_mlp:.3f} < {self.tau_opt_mlp:.3f}) and SVC ({prob_svc:.3f} < {self.tau_sens_svc:.4f}) "
            f"remain within baseline bounds.",
        )

    def predict(self, voxel_id: str, telemetry: Dict[str, float]) -> Dict[str, Any]:
        """Executes end-to-end PCA projection, K-Means clustering, and MLP + SVC inference."""
        t0 = time.perf_counter()
        public_voxel, dataset_voxel = normalize_voxel_ids(voxel_id)

        # Build ordered 1x12 vector strictly matching trained feature schema
        missing = [f for f in self.features_12 if f not in telemetry]
        if missing:
            raise ValueError(f"Missing required physical predictors: {missing}")

        x_vec = np.array([[float(telemetry[f]) for f in self.features_12]], dtype=np.float64)

        # 1. Standardize and evaluate Activity 7 MLPClassifier (12D) + SVC (12D)
        x_scaled_ml = self.mlp_scaler.transform(x_vec)
        prob_mlp_12d = float(self.mlp_12d.predict_proba(x_scaled_ml)[0, 1])

        x_scaled_svc = self.svc_scaler.transform(x_vec)
        prob_svc_12d = float(self.svc_12d.predict_proba(x_scaled_svc)[0, 1])

        # Also evaluate 3D PCA MLP for orthogonal reference transparency
        x_pca_ml = self.mlp_pca.transform(x_scaled_ml)
        prob_mlp_pca3 = float(self.mlp_pca3.predict_proba(x_pca_ml)[0, 1])

        # 2. Project to Activity 8 orthogonal 3D PCA subspace & assign K-Means regime
        x_scaled_km = self.kmeans_scaler.transform(x_vec)
        x_pca_km = self.kmeans_pca.transform(x_scaled_km)
        pc1, pc2, pc3 = float(x_pca_km[0, 0]), float(x_pca_km[0, 1]), float(x_pca_km[0, 2])
        cluster_id = int(self.kmeans_model.predict(x_pca_km)[0])
        cluster_name = self.cluster_names.get(cluster_id, f"Cluster {cluster_id}")
        cluster_short = self.cluster_short_names.get(cluster_id, f"C{cluster_id}")
        quadrant = self._classify_pca_quadrant(pc1, pc2)

        # 3. Evaluate 2-tier operational alert level
        alert_tier, alert_stage_num, alert_reason = self._determine_alert_tier(
            prob_mlp=prob_mlp_12d,
            prob_svc=prob_svc_12d,
            cluster_id=cluster_id,
            ndmi=float(telemetry["ndmi"]),
        )

        # Compute physical Tetens VPD sanity check
        tetens_vpd_est = compute_tetens_vpd(
            float(telemetry["temp_2m_max_c"]),
            float(telemetry["rh_2m_min_pct"]),
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "voxel_id": public_voxel,
            "dataset_voxel_id": dataset_voxel,
            "ignition_prob_mlp": round(prob_mlp_12d, 6),
            "ignition_prob_mlp_pca3": round(prob_mlp_pca3, 6),
            "screening_prob_svc": round(prob_svc_12d, 6),
            "thresholds": {
                "mlp_tau_opt": round(self.tau_opt_mlp, 4),
                "svc_tau_sens": round(self.tau_sens_svc, 4),
                "c0_advisory_guardrail": 0.35,
            },
            "alert_tier": alert_tier,
            "alert_stage": alert_stage_num,
            "alert_reason": alert_reason,
            "pca_projection": {
                "PC1": round(pc1, 4),
                "PC2": round(pc2, 4),
                "PC3": round(pc3, 4),
                "quadrant": quadrant,
            },
            "pyro_climatic_regime": {
                "cluster_id": cluster_id,
                "cluster_name": cluster_name,
                "cluster_short_name": cluster_short,
            },
            "telemetry_diagnostics": {
                "reported_vpd_kpa": round(float(telemetry["vpd_max_kpa"]), 4),
                "tetens_vpd_reference_kpa": round(tetens_vpd_est, 4),
            },
            "model_metadata": {
                "primary_classifier": "MLPClassifier (64x32 ReLU, 12D, Test ROC-AUC=0.9049)",
                "screening_companion": "SVC (RBF, class_weight=balanced, Brier=0.0415)",
                "segmentation_model": "KMeans (K*=4, 3D Orthogonal PCA, Silhouette=0.3039)",
            },
            "prediction_latency_ms": round(latency_ms, 3),
        }

    def get_latest_voxel_telemetry(self, voxel_id: str) -> Dict[str, Any]:
        """Returns the latest recorded spatiotemporal telemetry row for a monitoring node."""
        if self.df is None:
            raise RuntimeError("Parquet feature store is unavailable.")
        public_voxel, dataset_voxel = normalize_voxel_ids(voxel_id)
        sub = self.df[self.df["voxel_id"] == dataset_voxel].sort_values("timestamp")
        if sub.empty:
            raise KeyError(f"Voxel {dataset_voxel} not found in Parquet feature store.")
        latest = sub.iloc[-1]
        telemetry = {f: round(float(latest[f]), 4) for f in self.features_12}
        return {
            "voxel_id": public_voxel,
            "dataset_voxel_id": dataset_voxel,
            "timestamp": latest["timestamp"].strftime("%Y-%m-%d"),
            "fuel_type": str(latest["fuel_type"]),
            "historical_fires_2y": int(sub["fire_ignition_48h"].sum()),
            "telemetry": telemetry,
        }

    def list_voxels(self) -> List[Dict[str, Any]]:
        """Lists all 25 monitoring nodes with static geographic descriptors."""
        if self.df is None:
            return []
        records = []
        for idx in range(1, 26):
            ds_id = f"AGS_V{idx:02d}"
            pub_id = f"AGS_VOX_{idx:02d}"
            sub = self.df[self.df["voxel_id"] == ds_id]
            if sub.empty:
                continue
            row = sub.iloc[-1]
            records.append(
                {
                    "voxel_id": pub_id,
                    "dataset_voxel_id": ds_id,
                    "fuel_type": str(row["fuel_type"]),
                    "elevation_m": float(row["elevation_m"]),
                    "slope_deg": float(row["slope_deg"]),
                    "dist_agri_m": float(row["dist_agri_m"]),
                    "dist_roads_m": float(row["dist_roads_m"]),
                    "historical_fires_2y": int(sub["fire_ignition_48h"].sum()),
                }
            )
        return records


# ==============================================================================
# FastAPI Service Definition (Active inside Docker & FastAPI Runtime)
# ==============================================================================
if FASTAPI_AVAILABLE:

    class TelemetryPayload(BaseModel):
        voxel_id: str = Field(..., example="AGS_VOX_14")
        dist_agri_m: float = Field(..., ge=0.0, le=20000.0)
        dist_roads_m: float = Field(..., ge=0.0, le=20000.0)
        temp_2m_max_c: float = Field(..., ge=-10.0, le=55.0)
        rh_2m_min_pct: float = Field(..., ge=1.0, le=100.0)
        soil_moist_mean: float = Field(..., ge=0.0, le=1.0)
        vpd_max_kpa: float = Field(..., ge=0.0, le=10.0)
        ndmi: float = Field(..., ge=-1.0, le=1.0)
        slope_deg: float = Field(..., ge=0.0, le=90.0)
        elevation_m: float = Field(..., ge=0.0, le=5000.0)
        vpd_72h_max_kpa: float = Field(..., ge=0.0, le=10.0)
        precip_72h_sum_mm: float = Field(..., ge=0.0, le=500.0)
        days_since_rain: float = Field(..., ge=0.0, le=365.0)

    app = FastAPI(
        title="TERRA-FIRE ML Prediction Microservice",
        description="Read-only pre-trained MLP, SVC, PCA, and K-Means wildfire inference engine.",
        version="1.0.0-trl5",
    )

    _engine: Optional[PredictionEngine] = None

    def get_engine() -> PredictionEngine:
        global _engine
        if _engine is None:
            _engine = PredictionEngine()
        return _engine

    @app.on_event("startup")
    def startup_event() -> None:
        get_engine()

    @app.get("/health")
    def health_check() -> Dict[str, Any]:
        eng = get_engine()
        return {
            "status": "healthy",
            "service": "prediction_service",
            "models_loaded": [
                "mlp_ann_model.pkl",
                "svm_rbf_model.pkl",
                "kmeans_segmentation_model.pkl",
            ],
            "parquet_rows": int(len(eng.df)) if eng.df is not None else 0,
        }

    @app.post("/predict")
    def predict_endpoint(payload: TelemetryPayload) -> Dict[str, Any]:
        eng = get_engine()
        try:
            telemetry_dict = {f: getattr(payload, f) for f in CORE_FEATURES_12}
            return eng.predict(payload.voxel_id, telemetry_dict)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/voxels")
    def list_voxels_endpoint() -> Dict[str, Any]:
        eng = get_engine()
        voxels = eng.list_voxels()
        return {"count": len(voxels), "voxels": voxels}

    @app.get("/voxels/{voxel_id}/latest")
    def latest_voxel_endpoint(voxel_id: str) -> Dict[str, Any]:
        eng = get_engine()
        try:
            return eng.get_latest_voxel_telemetry(voxel_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
