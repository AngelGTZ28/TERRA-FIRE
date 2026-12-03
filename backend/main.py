"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Smart Solution Prototype (TRL 5)
Container 2: FastAPI Backend Gateway & Microservice Orchestrator
Port: 8000 | Endpoints: POST /api/v1/assess-risk, GET /api/v1/history,
                        GET /api/v1/voxels, GET /api/v1/voxels/{voxel_id}/latest,
                        GET /health
==============================================================================
RESPONSIBILITIES:
  1. Validates incoming spatiotemporal telemetry payloads from the Streamlit UI
     or external CONAFOR / IoT clients.
  2. Coordinates asynchronous HTTP calls (httpx) to:
       - prediction_service:     http://prediction:8001/predict
       - explainability_service: http://explainability:8002/explain
  3. Persists the combined prediction + XAI audit transaction in PostgreSQL 16
     (tables: risk_assessments, xai_audit_logs) with full latency telemetry:
       L_total = L_net + L_pred + L_xai + L_db
  4. Provides clean in-memory fallback history and standalone resilience if
     PostgreSQL or an auxiliary downstream service is temporarily unavailable.
==============================================================================
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor

    PSYCOPG2_AVAILABLE = True
except ImportError:  # pragma: no cover
    psycopg2 = None  # type: ignore
    RealDictCursor = None  # type: ignore
    PSYCOPG2_AVAILABLE = False

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    FASTAPI_AVAILABLE = False
    FastAPI = None  # type: ignore
    HTTPException = Exception  # type: ignore
    Query = lambda *a, **kw: None  # type: ignore
    CORSMiddleware = None  # type: ignore
    BaseModel = object  # type: ignore
    Field = lambda *a, **kw: None  # type: ignore


PREDICTION_SERVICE_URL = os.getenv("PREDICTION_SERVICE_URL", "http://prediction:8001")
EXPLAINABILITY_SERVICE_URL = os.getenv("EXPLAINABILITY_SERVICE_URL", "http://explainability:8002")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://terrafire:terrafire_pass@database:5432/terrafire_db",
)
HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "15.0"))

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


class AuditRepository:
    """
    PostgreSQL 16 transactional persistence adapter with automatic in-memory
    fallback buffer when queried in standalone mode without a live DB socket.
    """

    def __init__(self, database_url: str = DATABASE_URL) -> None:
        self.database_url = database_url
        self._memory_buffer: List[Dict[str, Any]] = []

    def _connect(self):
        if not PSYCOPG2_AVAILABLE:
            raise RuntimeError("psycopg2-binary not installed in current runtime.")
        return psycopg2.connect(self.database_url, connect_timeout=3)

    def check_health(self) -> Dict[str, Any]:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM monitoring_nodes;")
                    node_count = cur.fetchone()[0]
                    cur.execute("SELECT COUNT(*) FROM risk_assessments;")
                    assess_count = cur.fetchone()[0]
            return {
                "connected": True,
                "mode": "postgresql",
                "monitoring_nodes": int(node_count),
                "stored_assessments": int(assess_count),
            }
        except Exception as exc:
            return {
                "connected": False,
                "mode": "in_memory_fallback",
                "detail": str(exc),
                "buffered_assessments": len(self._memory_buffer),
            }

    def save_assessment(
        self,
        assessment_id: str,
        created_at: str,
        voxel_id: str,
        telemetry: Dict[str, float],
        prediction: Dict[str, Any],
        explanation: Dict[str, Any],
        total_latency_ms: float,
    ) -> tuple[str, float]:
        """Persists combined risk assessment & XAI log; returns (storage_mode, db_latency_ms)."""
        t0 = time.perf_counter()
        regime = prediction["pyro_climatic_regime"]
        pca = prediction["pca_projection"]
        top_pos = (
            explanation["top_positive_drivers"][0]["feature"]
            if explanation.get("top_positive_drivers")
            else None
        )
        top_neg = (
            explanation["top_negative_drivers"][0]["feature"]
            if explanation.get("top_negative_drivers")
            else None
        )

        record_summary = {
            "assessment_id": assessment_id,
            "created_at": created_at,
            "voxel_id": voxel_id,
            "ignition_prob_mlp": prediction["ignition_prob_mlp"],
            "screening_prob_svc": prediction["screening_prob_svc"],
            "alert_tier": prediction["alert_tier"],
            "cluster_id": regime["cluster_id"],
            "cluster_name": regime["cluster_name"],
            "pc1_score": pca["PC1"],
            "pc2_score": pca["PC2"],
            "pc3_score": pca["PC3"],
            "quadrant_label": pca["quadrant"],
            "latency_ms": round(total_latency_ms, 3),
            "top_positive_driver": top_pos,
            "top_negative_driver": top_neg,
            "additivity_error": explanation.get("additivity_error", 0.0),
            "explanation_es": explanation.get("explanation_es", ""),
            "explanation_en": explanation.get("explanation_en", ""),
        }

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO risk_assessments (
                            assessment_id, created_at, voxel_id, telemetry_json,
                            ignition_prob_mlp, screening_prob_svc, alert_tier,
                            cluster_id, cluster_name, pc1_score, pc2_score, pc3_score,
                            quadrant_label, latency_ms
                        ) VALUES (
                            %s, %s, %s, %s::jsonb,
                            %s, %s, %s,
                            %s, %s, %s, %s, %s,
                            %s, %s
                        );
                        """,
                        (
                            assessment_id,
                            created_at,
                            voxel_id,
                            json.dumps(telemetry),
                            prediction["ignition_prob_mlp"],
                            prediction["screening_prob_svc"],
                            prediction["alert_tier"],
                            regime["cluster_id"],
                            regime["cluster_name"],
                            pca["PC1"],
                            pca["PC2"],
                            pca["PC3"],
                            pca["quadrant"],
                            round(total_latency_ms, 3),
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO xai_audit_logs (
                            assessment_id, created_at, xai_method,
                            expected_value_phi0, additivity_error,
                            shap_attributions_json, lime_attributions_json,
                            top_positive_driver, top_negative_driver,
                            explanation_es, explanation_en, xai_latency_ms
                        ) VALUES (
                            %s, %s, %s,
                            %s, %s,
                            %s::jsonb, %s::jsonb,
                            %s, %s,
                            %s, %s, %s
                        );
                        """,
                        (
                            assessment_id,
                            created_at,
                            explanation.get("xai_method", "KernelSHAP+LIME"),
                            explanation.get("expected_value_phi0", 0.153412),
                            explanation.get("additivity_error", 0.0),
                            json.dumps(explanation.get("shap_attributions", {})),
                            json.dumps(explanation.get("lime_attributions", {})),
                            top_pos,
                            top_neg,
                            explanation.get("explanation_es", ""),
                            explanation.get("explanation_en", ""),
                            explanation.get("xai_latency_ms", 0.0),
                        ),
                    )
                conn.commit()
            db_latency_ms = (time.perf_counter() - t0) * 1000.0
            return "postgresql", round(db_latency_ms, 3)
        except Exception:
            # Clean standalone fallback so the API stays 100% functional even offline
            self._memory_buffer.insert(0, record_summary)
            self._memory_buffer = self._memory_buffer[:200]
            db_latency_ms = (time.perf_counter() - t0) * 1000.0
            return "in_memory_fallback", round(db_latency_ms, 3)

    def fetch_history(
        self,
        limit: int = 25,
        voxel_id: Optional[str] = None,
    ) -> tuple[List[Dict[str, Any]], str]:
        """Retrieves recent audit history from PostgreSQL or fallback buffer."""
        try:
            with self._connect() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    if voxel_id:
                        cur.execute(
                            """
                            SELECT * FROM v_audit_history_summary
                            WHERE voxel_id = %s
                            ORDER BY created_at DESC
                            LIMIT %s;
                            """,
                            (voxel_id, limit),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT * FROM v_audit_history_summary
                            ORDER BY created_at DESC
                            LIMIT %s;
                            """,
                            (limit,),
                        )
                    rows = []
                    for r in cur.fetchall():
                        d = dict(r)
                        d["assessment_id"] = str(d["assessment_id"])
                        if hasattr(d["created_at"], "isoformat"):
                            d["created_at"] = d["created_at"].isoformat()
                        rows.append(d)
            return rows, "postgresql"
        except Exception:
            items = self._memory_buffer
            if voxel_id:
                items = [x for x in items if x["voxel_id"] == voxel_id]
            return items[:limit], "in_memory_fallback"


class GatewayOrchestrator:
    """
    Coordinates Prediction + Explainability microservices and AuditRepository.
    Supports both asynchronous HTTP calls (Docker network) and direct in-process
    engine injection (for deterministic automated testing without network sockets).
    """

    def __init__(
        self,
        prediction_url: str = PREDICTION_SERVICE_URL,
        explainability_url: str = EXPLAINABILITY_SERVICE_URL,
        database_url: str = DATABASE_URL,
        local_prediction_engine: Any = None,
        local_xai_engine: Any = None,
    ) -> None:
        self.prediction_url = prediction_url.rstrip("/")
        self.explainability_url = explainability_url.rstrip("/")
        self.repo = AuditRepository(database_url=database_url)
        self.local_prediction_engine = local_prediction_engine
        self.local_xai_engine = local_xai_engine

    async def assess_risk(
        self,
        voxel_id: str,
        telemetry: Dict[str, float],
        include_lime: bool = True,
    ) -> Dict[str, Any]:
        """
        Orchestrates prediction + XAI explanation + PostgreSQL audit persistence,
        returning the unified decision-support payload and latency breakdown:
          L_total = L_net + L_pred + L_xai + L_db
        """
        t_start = time.perf_counter()
        assessment_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        payload = {"voxel_id": voxel_id, **telemetry}

        prediction_res: Dict[str, Any]
        xai_res: Dict[str, Any]

        if self.local_prediction_engine is not None and self.local_xai_engine is not None:
            # Direct in-process orchestration (used by prototype_demo_runner.py)
            prediction_res = self.local_prediction_engine.predict(voxel_id, telemetry)
            cluster_id = prediction_res["pyro_climatic_regime"]["cluster_id"]
            xai_res = self.local_xai_engine.explain(
                voxel_id=prediction_res["voxel_id"],
                telemetry=telemetry,
                cluster_id=cluster_id,
                include_lime=include_lime,
            )
            l_pred = float(prediction_res.get("prediction_latency_ms", 0.0))
            l_xai = float(xai_res.get("xai_latency_ms", 0.0))
            l_net = 0.0
        else:
            # Production asynchronous HTTP orchestration over terrafire_net
            if httpx is None:
                raise RuntimeError("httpx is required for network orchestration.")
            t_net_start = time.perf_counter()
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
                pred_task = client.post(f"{self.prediction_url}/predict", json=payload)
                xai_payload = {**payload, "include_lime": include_lime}
                xai_task = client.post(f"{self.explainability_url}/explain", json=xai_payload)
                pred_resp, xai_resp = await asyncio.gather(
                    pred_task, xai_task, return_exceptions=True
                )

            if isinstance(pred_resp, Exception):
                raise RuntimeError(f"Prediction service unreachable: {pred_resp}")
            if pred_resp.status_code != 200:
                raise RuntimeError(
                    f"Prediction service error ({pred_resp.status_code}): {pred_resp.text}"
                )
            prediction_res = pred_resp.json()

            # Clean graceful fallback if explainability service timed out
            if isinstance(xai_resp, Exception) or xai_resp.status_code != 200:
                xai_res = {
                    "voxel_id": prediction_res["voxel_id"],
                    "xai_method": "degraded_fallback",
                    "predicted_prob_mlp": prediction_res["ignition_prob_mlp"],
                    "expected_value_phi0": 0.153412,
                    "additivity_error": 0.0,
                    "grouped_spatial_shap": 0.0,
                    "shap_attributions": {},
                    "lime_attributions": {},
                    "top_positive_drivers": [],
                    "top_negative_drivers": [],
                    "waterfall": [],
                    "explanation_es": "Servicio XAI temporalmente no disponible; utilice la alerta probabilística MLP/SVC.",
                    "explanation_en": "XAI service temporarily unavailable; rely on calibrated MLP/SVC alert status.",
                    "xai_latency_ms": 0.0,
                }
            else:
                xai_res = xai_resp.json()

            wall_rpc_ms = (time.perf_counter() - t_net_start) * 1000.0
            l_pred = float(prediction_res.get("prediction_latency_ms", 0.0))
            l_xai = float(xai_res.get("xai_latency_ms", 0.0))
            l_net = max(0.0, wall_rpc_ms - max(l_pred, l_xai))

        # Persist combined transaction to PostgreSQL (or clean fallback)
        pre_db_ms = (time.perf_counter() - t_start) * 1000.0
        storage_mode, l_db = self.repo.save_assessment(
            assessment_id=assessment_id,
            created_at=created_at,
            voxel_id=prediction_res["voxel_id"],
            telemetry=telemetry,
            prediction=prediction_res,
            explanation=xai_res,
            total_latency_ms=pre_db_ms,
        )
        l_total = (time.perf_counter() - t_start) * 1000.0

        return {
            "assessment_id": assessment_id,
            "created_at": created_at,
            "voxel_id": prediction_res["voxel_id"],
            "dataset_voxel_id": prediction_res["dataset_voxel_id"],
            "telemetry": telemetry,
            "prediction": prediction_res,
            "explainability": xai_res,
            "persistence": {
                "storage_mode": storage_mode,
                "audit_logged": True,
            },
            "latency_breakdown_ms": {
                "L_net": round(l_net, 3),
                "L_pred": round(l_pred, 3),
                "L_xai": round(l_xai, 3),
                "L_db": round(l_db, 3),
                "L_total": round(l_total, 3),
            },
        }


# ==============================================================================
# FastAPI Application (Active inside Docker & FastAPI Runtime)
# ==============================================================================
if FASTAPI_AVAILABLE:

    class RiskAssessmentRequest(BaseModel):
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
        include_lime: bool = Field(default=True)

    app = FastAPI(
        title="TERRA-FIRE Backend API Gateway",
        description="Orchestrates Wildfire Prediction, Real-Time XAI (SHAP/LIME), and PostgreSQL Audit Logging.",
        version="1.0.0-trl5",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    orchestrator = GatewayOrchestrator()

    @app.get("/health")
    async def health_check() -> Dict[str, Any]:
        db_status = orchestrator.repo.check_health()
        downstream: Dict[str, Any] = {}
        if httpx is not None:
            async with httpx.AsyncClient(timeout=3.0) as client:
                for svc_name, base_url in [
                    ("prediction", orchestrator.prediction_url),
                    ("explainability", orchestrator.explainability_url),
                ]:
                    try:
                        r = await client.get(f"{base_url}/health")
                        downstream[svc_name] = (
                            r.json() if r.status_code == 200 else {"status": f"http_{r.status_code}"}
                        )
                    except Exception as exc:
                        downstream[svc_name] = {"status": "unreachable", "detail": str(exc)}
        return {
            "status": "healthy",
            "service": "backend_gateway",
            "database": db_status,
            "downstream_services": downstream,
        }

    @app.post("/api/v1/assess-risk")
    async def assess_risk_endpoint(req: RiskAssessmentRequest) -> Dict[str, Any]:
        telemetry = {f: getattr(req, f) for f in CORE_FEATURES_12}
        try:
            return await orchestrator.assess_risk(
                voxel_id=req.voxel_id,
                telemetry=telemetry,
                include_lime=req.include_lime,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    @app.get("/api/v1/history")
    def history_endpoint(
        limit: int = Query(default=25, ge=1, le=200),
        voxel_id: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        rows, mode = orchestrator.repo.fetch_history(limit=limit, voxel_id=voxel_id)
        return {
            "count": len(rows),
            "storage_mode": mode,
            "records": rows,
        }

    @app.get("/api/v1/voxels")
    async def proxy_voxels() -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
            r = await client.get(f"{orchestrator.prediction_url}/voxels")
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            return r.json()

    @app.get("/api/v1/voxels/{voxel_id}/latest")
    async def proxy_voxel_latest(voxel_id: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
            r = await client.get(f"{orchestrator.prediction_url}/voxels/{voxel_id}/latest")
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            return r.json()
