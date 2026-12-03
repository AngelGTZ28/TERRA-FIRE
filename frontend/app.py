"""
==============================================================================
TERRA-FIRE: Predictive Wildfire Intelligence Smart Solution Prototype (TRL 5)
Container 1: Tactical Geospatial Wildfire Heatmap Frontend (Streamlit + PyDeck)
Port: 8501 | Communicates exclusively with Backend Gateway (http://backend:8000)
==============================================================================
FEATURES:
  - Clean single-screen Tactical Wildfire Heatmap of Aguascalientes & Sierra Fría
    (zero-token CartoDB Dark Matter / Positron basemap via PyDeck WebGL).
  - Full 25-node monitoring network (AGS_VOX_01 to AGS_VOX_25) mapped to realistic
    geographic coordinates across Sierra Fría (>2,500 m) and all 11 Aguascalientes
    municipalities (Calvillo, Jesús María, Aguascalientes, Pabellón de Arteaga,
    Rincón de Romos, El Llano, Asientos, Tepezalá, Cosío, San José de Gracia,
    San Francisco de los Romo).
  - Continuous IDW-interpolated 48–72h wildfire probability heatmap layer +
    interactive thermal risk markers (ScatterplotLayer) + hover/click plain-Spanish
    operational cards (Alert Tier, K-Means Cluster 0–3, SHAP/LIME XAI bullets,
    and NOM-015 / CONAFOR recommended field action).
  - All 25 node evaluations route cleanly through Backend Gateway
    (POST /api/v1/assess-risk) for live ML prediction, real-time SHAP/LIME XAI,
    and PostgreSQL audit persistence.
  - Non-intrusive collapsible expander ("Modo Simulación / Auditoría Técnica")
    housing the 12-variable telemetry simulator, Tetens VPD calculator, Plotly
    SHAP/LIME waterfall chart, raw JSON inspector, and PostgreSQL audit history.
==============================================================================
"""

from __future__ import annotations

import inspect
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

# ==============================================================================
# Configuration & Constants
# ==============================================================================
BACKEND_API_URL = os.getenv("BACKEND_API_URL", "http://backend:8000").rstrip("/")
VOXEL_IDS: List[str] = [f"AGS_VOX_{i:02d}" for i in range(1, 26)]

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

PARQUET_CANDIDATE_PATHS: List[str] = [
    os.getenv("DATA_PATH", ""),
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "processed",
        "terra_fire_spatiotemporal_matrix_v1.parquet",
    ),
    "/app/data/processed/terra_fire_spatiotemporal_matrix_v1.parquet",
    "data/processed/terra_fire_spatiotemporal_matrix_v1.parquet",
]

CARTO_BASEMAPS: Dict[str, str] = {
    "Oscuro Táctico (CartoDB Dark Matter)": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    "Claro Cartográfico (CartoDB Positron)": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
}

# ==============================================================================
# Geospatial Catalog: 25 Aguascalientes & Sierra Fría Monitoring Nodes
# Bounding Box: 21.62°N–22.45°N, -102.87°W to -101.84°W
# High-elevation (>2,500 m) nodes placed accurately in Sierra Fría (NW/W)
# ==============================================================================
VOXEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "AGS_VOX_01": {
        "dataset_voxel_id": "AGS_V01",
        "municipality_zone": "San José de Gracia (Piedemonte)",
        "lat": 22.170,
        "lon": -102.500,
        "elevation_m": 2420.0,
        "slope_deg": 22.0,
        "dist_agri_m": 1900.0,
        "dist_roads_m": 850.0,
        "fuel_type": "Bosque de Encino",
        "historical_fires_2y": 6,
    },
    "AGS_VOX_02": {
        "dataset_voxel_id": "AGS_V02",
        "municipality_zone": "Rincón de Romos (Oeste)",
        "lat": 22.240,
        "lon": -102.380,
        "elevation_m": 2150.0,
        "slope_deg": 14.5,
        "dist_agri_m": 1200.0,
        "dist_roads_m": 350.0,
        "fuel_type": "Matorral Submontano",
        "historical_fires_2y": 9,
    },
    "AGS_VOX_03": {
        "dataset_voxel_id": "AGS_V03",
        "municipality_zone": "Pabellón de Arteaga (Valle)",
        "lat": 22.140,
        "lon": -102.280,
        "elevation_m": 1920.0,
        "slope_deg": 8.0,
        "dist_agri_m": 450.0,
        "dist_roads_m": 180.0,
        "fuel_type": "Pastizal Inducido",
        "historical_fires_2y": 16,
    },
    "AGS_VOX_04": {
        "dataset_voxel_id": "AGS_V04",
        "municipality_zone": "Jesús María (Corredor Agrícola)",
        "lat": 21.970,
        "lon": -102.360,
        "elevation_m": 1860.0,
        "slope_deg": 5.5,
        "dist_agri_m": 310.0,
        "dist_roads_m": 120.0,
        "fuel_type": "Pastizal Inducido",
        "historical_fires_2y": 29,
    },
    "AGS_VOX_05": {
        "dataset_voxel_id": "AGS_V05",
        "municipality_zone": "Asientos (Semidesierto Norte)",
        "lat": 22.250,
        "lon": -102.060,
        "elevation_m": 2040.0,
        "slope_deg": 11.0,
        "dist_agri_m": 950.0,
        "dist_roads_m": 410.0,
        "fuel_type": "Matorral Xerófilo",
        "historical_fires_2y": 38,
    },
    "AGS_VOX_06": {
        "dataset_voxel_id": "AGS_V06",
        "municipality_zone": "Sierra Fría (Ladera Norte)",
        "lat": 22.140,
        "lon": -102.630,
        "elevation_m": 2580.0,
        "slope_deg": 26.5,
        "dist_agri_m": 2400.0,
        "dist_roads_m": 1100.0,
        "fuel_type": "Pino-Encino",
        "historical_fires_2y": 23,
    },
    "AGS_VOX_07": {
        "dataset_voxel_id": "AGS_V07",
        "municipality_zone": "Calvillo (Sierra del Laurel)",
        "lat": 21.740,
        "lon": -102.720,
        "elevation_m": 2240.0,
        "slope_deg": 16.0,
        "dist_agri_m": 1500.0,
        "dist_roads_m": 480.0,
        "fuel_type": "Bosque de Encino",
        "historical_fires_2y": 6,
    },
    "AGS_VOX_08": {
        "dataset_voxel_id": "AGS_V08",
        "municipality_zone": "San Francisco de los Romo",
        "lat": 22.070,
        "lon": -102.270,
        "elevation_m": 1980.0,
        "slope_deg": 9.5,
        "dist_agri_m": 600.0,
        "dist_roads_m": 210.0,
        "fuel_type": "Matorral Submontano",
        "historical_fires_2y": 57,
    },
    "AGS_VOX_09": {
        "dataset_voxel_id": "AGS_V09",
        "municipality_zone": "Aguascalientes (Interfaz Este)",
        "lat": 21.880,
        "lon": -102.190,
        "elevation_m": 1880.0,
        "slope_deg": 6.0,
        "dist_agri_m": 280.0,
        "dist_roads_m": 90.0,
        "fuel_type": "Pastizal Inducido",
        "historical_fires_2y": 129,
    },
    "AGS_VOX_10": {
        "dataset_voxel_id": "AGS_V10",
        "municipality_zone": "El Llano (Planicie Xerófila)",
        "lat": 21.930,
        "lon": -102.020,
        "elevation_m": 2120.0,
        "slope_deg": 13.5,
        "dist_agri_m": 1100.0,
        "dist_roads_m": 520.0,
        "fuel_type": "Matorral Xerófilo",
        "historical_fires_2y": 77,
    },
    "AGS_VOX_11": {
        "dataset_voxel_id": "AGS_V11",
        "municipality_zone": "Sierra Fría (Mesa del Águila)",
        "lat": 22.210,
        "lon": -102.690,
        "elevation_m": 2690.0,
        "slope_deg": 29.0,
        "dist_agri_m": 3100.0,
        "dist_roads_m": 1400.0,
        "fuel_type": "Bosque de Pino",
        "historical_fires_2y": 3,
    },
    "AGS_VOX_12": {
        "dataset_voxel_id": "AGS_V12",
        "municipality_zone": "San José de Gracia (Cañón Sur)",
        "lat": 22.080,
        "lon": -102.490,
        "elevation_m": 2350.0,
        "slope_deg": 18.0,
        "dist_agri_m": 1750.0,
        "dist_roads_m": 620.0,
        "fuel_type": "Pino-Encino",
        "historical_fires_2y": 0,
    },
    "AGS_VOX_13": {
        "dataset_voxel_id": "AGS_V13",
        "municipality_zone": "Tepezalá (Lomerío Central)",
        "lat": 22.220,
        "lon": -102.180,
        "elevation_m": 2010.0,
        "slope_deg": 10.0,
        "dist_agri_m": 720.0,
        "dist_roads_m": 240.0,
        "fuel_type": "Matorral Submontano",
        "historical_fires_2y": 25,
    },
    "AGS_VOX_14": {
        "dataset_voxel_id": "AGS_V14",
        "municipality_zone": "Aguascalientes (Valle Agrícola Sur)",
        "lat": 21.760,
        "lon": -102.310,
        "elevation_m": 1910.0,
        "slope_deg": 6.5,
        "dist_agri_m": 350.0,
        "dist_roads_m": 110.0,
        "fuel_type": "Pastizal Inducido",
        "historical_fires_2y": 98,
    },
    "AGS_VOX_15": {
        "dataset_voxel_id": "AGS_V15",
        "municipality_zone": "Cosío (Transición Árida)",
        "lat": 22.380,
        "lon": -102.300,
        "elevation_m": 2280.0,
        "slope_deg": 17.5,
        "dist_agri_m": 1400.0,
        "dist_roads_m": 680.0,
        "fuel_type": "Matorral Xerófilo",
        "historical_fires_2y": 9,
    },
    "AGS_VOX_16": {
        "dataset_voxel_id": "AGS_V16",
        "municipality_zone": "Sierra Fría (Santuario Cumbre)",
        "lat": 22.270,
        "lon": -102.730,
        "elevation_m": 2850.0,
        "slope_deg": 33.5,
        "dist_agri_m": 4800.0,
        "dist_roads_m": 2100.0,
        "fuel_type": "Bosque de Pino",
        "historical_fires_2y": 0,
    },
    "AGS_VOX_17": {
        "dataset_voxel_id": "AGS_V17",
        "municipality_zone": "Sierra Fría (Estación Meteorológica)",
        "lat": 22.190,
        "lon": -102.610,
        "elevation_m": 2595.0,
        "slope_deg": 21.0,
        "dist_agri_m": 2200.0,
        "dist_roads_m": 750.0,
        "fuel_type": "Pino-Encino",
        "historical_fires_2y": 3,
    },
    "AGS_VOX_18": {
        "dataset_voxel_id": "AGS_V18",
        "municipality_zone": "Calvillo (Barranca Encinal)",
        "lat": 21.850,
        "lon": -102.740,
        "elevation_m": 2140.0,
        "slope_deg": 12.5,
        "dist_agri_m": 980.0,
        "dist_roads_m": 380.0,
        "fuel_type": "Bosque de Encino",
        "historical_fires_2y": 3,
    },
    "AGS_VOX_19": {
        "dataset_voxel_id": "AGS_V19",
        "municipality_zone": "Aguascalientes (Corredor NOM-015)",
        "lat": 21.820,
        "lon": -102.260,
        "elevation_m": 1950.0,
        "slope_deg": 7.0,
        "dist_agri_m": 420.0,
        "dist_roads_m": 150.0,
        "fuel_type": "Pastizal Inducido",
        "historical_fires_2y": 285,
    },
    "AGS_VOX_20": {
        "dataset_voxel_id": "AGS_V20",
        "municipality_zone": "Asientos (Meseta Oriental)",
        "lat": 22.140,
        "lon": -101.960,
        "elevation_m": 2340.0,
        "slope_deg": 19.0,
        "dist_agri_m": 1650.0,
        "dist_roads_m": 820.0,
        "fuel_type": "Matorral Xerófilo",
        "historical_fires_2y": 6,
    },
    "AGS_VOX_21": {
        "dataset_voxel_id": "AGS_V21",
        "municipality_zone": "Sierra Fría (Cerro La Ardilla)",
        "lat": 22.320,
        "lon": -102.760,
        "elevation_m": 2920.0,
        "slope_deg": 35.0,
        "dist_agri_m": 5600.0,
        "dist_roads_m": 2600.0,
        "fuel_type": "Bosque de Pino",
        "historical_fires_2y": 0,
    },
    "AGS_VOX_22": {
        "dataset_voxel_id": "AGS_V22",
        "municipality_zone": "Sierra Fría (Reserva Poniente)",
        "lat": 22.100,
        "lon": -102.720,
        "elevation_m": 2680.0,
        "slope_deg": 24.5,
        "dist_agri_m": 2900.0,
        "dist_roads_m": 1200.0,
        "fuel_type": "Pino-Encino",
        "historical_fires_2y": 0,
    },
    "AGS_VOX_23": {
        "dataset_voxel_id": "AGS_V23",
        "municipality_zone": "Calvillo (Loma Alta)",
        "lat": 21.940,
        "lon": -102.680,
        "elevation_m": 2220.0,
        "slope_deg": 14.0,
        "dist_agri_m": 1150.0,
        "dist_roads_m": 450.0,
        "fuel_type": "Bosque de Encino",
        "historical_fires_2y": 0,
    },
    "AGS_VOX_24": {
        "dataset_voxel_id": "AGS_V24",
        "municipality_zone": "Jesús María (Piedemonte Sur)",
        "lat": 21.920,
        "lon": -102.460,
        "elevation_m": 1990.0,
        "slope_deg": 8.0,
        "dist_agri_m": 510.0,
        "dist_roads_m": 180.0,
        "fuel_type": "Matorral Submontano",
        "historical_fires_2y": 27,
    },
    "AGS_VOX_25": {
        "dataset_voxel_id": "AGS_V25",
        "municipality_zone": "El Llano (Frontera Jalisco)",
        "lat": 21.790,
        "lon": -101.950,
        "elevation_m": 2410.0,
        "slope_deg": 20.5,
        "dist_agri_m": 1850.0,
        "dist_roads_m": 940.0,
        "fuel_type": "Matorral Xerófilo",
        "historical_fires_2y": 27,
    },
}

# Simplified geospatial contours [lon, lat] for Aguascalientes State & Sierra Fría ANP
AGUASCALIENTES_BOUNDARY: List[List[float]] = [
    [-102.34, 22.45],
    [-102.22, 22.44],
    [-102.12, 22.36],
    [-102.02, 22.30],
    [-101.92, 22.24],
    [-101.86, 22.14],
    [-101.85, 22.02],
    [-101.88, 21.90],
    [-101.87, 21.78],
    [-101.96, 21.71],
    [-102.08, 21.68],
    [-102.20, 21.64],
    [-102.34, 21.63],
    [-102.46, 21.69],
    [-102.58, 21.68],
    [-102.72, 21.66],
    [-102.83, 21.74],
    [-102.86, 21.86],
    [-102.82, 21.98],
    [-102.80, 22.10],
    [-102.83, 22.23],
    [-102.81, 22.35],
    [-102.67, 22.39],
    [-102.52, 22.37],
    [-102.42, 22.42],
    [-102.34, 22.45],
]

SIERRA_FRIA_BOUNDARY: List[List[float]] = [
    [-102.79, 22.36],
    [-102.64, 22.35],
    [-102.57, 22.24],
    [-102.56, 22.12],
    [-102.63, 22.04],
    [-102.76, 22.05],
    [-102.80, 22.16],
    [-102.81, 22.29],
    [-102.79, 22.36],
]

# ==============================================================================
# Plain-Spanish Operational Labels, Regimes, & Fire-Weather Scenarios
# ==============================================================================
CLUSTER_ES_META: Dict[int, Dict[str, str]] = {
    0: {
        "name": "Clúster 0 — Valle Agrícola con Biomasa Seca (Invernal)",
        "short": "C0 · Biomasa Seca Agrícola",
        "color": "#D97706",
        "bg": "rgba(217, 119, 6, 0.16)",
    },
    1: {
        "name": "Clúster 1 — Santuario Forestal de Alta Montaña (Sierra Fría)",
        "short": "C1 · Santuario Sierra Fría",
        "color": "#10B981",
        "bg": "rgba(16, 185, 129, 0.16)",
    },
    2: {
        "name": "Clúster 2 — Ápice de Ola de Calor y Sequía Extrema",
        "short": "C2 · Ola de Calor y Sequía",
        "color": "#EF4444",
        "bg": "rgba(239, 68, 68, 0.18)",
    },
    3: {
        "name": "Clúster 3 — Valle Hidratado por Temporada de Monzón",
        "short": "C3 · Valle Hidratado Monzón",
        "color": "#38BDF8",
        "bg": "rgba(56, 189, 248, 0.16)",
    },
}

ALERT_ES_META: Dict[int, Dict[str, Any]] = {
    0: {
        "label": "Vigilancia Base",
        "short": "Base",
        "icon": "🟢",
        "hex": "#10B981",
        "rgba": [16, 185, 129, 210],
        "halo_rgba": [16, 185, 129, 55],
    },
    1: {
        "label": "Alerta Amarilla NOM-015",
        "short": "Alerta Amarilla",
        "icon": "🟡",
        "hex": "#F59E0B",
        "rgba": [245, 158, 11, 240],
        "halo_rgba": [245, 158, 11, 85],
    },
    2: {
        "label": "Despliegue Rojo de Brigadas",
        "short": "Despliegue Rojo",
        "icon": "🔴",
        "hex": "#EF4444",
        "rgba": [239, 68, 68, 255],
        "halo_rgba": [220, 38, 38, 110],
    },
}

# Scenario definitions calibrated to real ERA5-Land reference physics at Z_ref = 2595 m
SCENARIO_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "Condiciones Reales Históricas": {
        "mode": "historical",
        "default_date": date(2024, 12, 31),
        "description": "Telemetría real de los 25 nodos desde el almacén Parquet / Backend (2023–2024).",
    },
    "Ola de Calor Primavera — Alerta Roja": {
        "mode": "simulated",
        "ref_date_label": "Simulación Crítica (Ref. 19 Jun — Cuadrante IV)",
        "temp_ref_2595m": 30.1,
        "rh_2m_min_pct": 9.0,
        "vpd_max_kpa": 3.89,
        "vpd_72h_max_kpa": 3.95,
        "soil_moist_mean": 0.139,
        "precip_72h_sum_mm": 0.0,
        "days_since_rain": 14.0,
        "day_of_year": 170,
        "description": "Estrés térmico extremo y VPD > 3.8 kPa con ignición crítica en corredores agrícolas.",
    },
    "Quemas Agrícolas Invierno NOM-015": {
        "mode": "simulated",
        "ref_date_label": "Simulación Invernal (Ref. 07 Feb — Biomasa Curada)",
        "temp_ref_2595m": 20.8,
        "rh_2m_min_pct": 11.0,
        "vpd_max_kpa": 2.21,
        "vpd_72h_max_kpa": 2.28,
        "soil_moist_mean": 0.191,
        "precip_72h_sum_mm": 0.0,
        "days_since_rain": 46.0,
        "day_of_year": 38,
        "description": "Combustible curado invernal (NDMI < 0) y racha seca prolongada en interfaz ejidal.",
    },
    "Temporada de Monzón": {
        "mode": "simulated",
        "ref_date_label": "Simulación Monzónica (Ref. 26 Jul — Hidratación Alta)",
        "temp_ref_2595m": 15.9,
        "rh_2m_min_pct": 84.0,
        "vpd_max_kpa": 0.29,
        "vpd_72h_max_kpa": 0.82,
        "soil_moist_mean": 0.430,
        "precip_72h_sum_mm": 59.7,
        "days_since_rain": 0.0,
        "day_of_year": 208,
        "description": "Lluvia acumulada intensa, dosel verde hidratado y riesgo suprimido en todo el estado.",
    },
}

PLAIN_SPANISH_DRIVER_PHRASES: Dict[str, Dict[str, str]] = {
    "dist_agri_m": {
        "pos": "cercanía a parcelas agrícolas",
        "neg": "distancia segura a parcelas agrícolas",
    },
    "dist_roads_m": {
        "pos": "proximidad a caminos y carreteras",
        "neg": "aislamiento respecto a vialidades",
    },
    "temp_2m_max_c": {
        "pos": "temperatura máxima elevada",
        "neg": "temperatura ambiente moderada",
    },
    "rh_2m_min_pct": {
        "pos": "humedad relativa crítica",
        "neg": "humedad relativa favorable",
    },
    "soil_moist_mean": {
        "pos": "suelo superficial reseco",
        "neg": "buena humedad del suelo",
    },
    "vpd_max_kpa": {
        "pos": "déficit de presión de vapor crítico",
        "neg": "baja demanda evaporativa (VPD)",
    },
    "vpd_72h_max_kpa": {
        "pos": "sequedad atmosférica sostenida 72 h",
        "neg": "VPD acumulado 72 h contenido",
    },
    "ndmi": {
        "pos": "vegetación seca / estrés hídrico del dosel",
        "neg": "alta humedad en el dosel vegetal",
    },
    "slope_deg": {
        "pos": "pendiente del terreno expuesta",
        "neg": "relieve montañoso de baja ignición",
    },
    "elevation_m": {
        "pos": "altitud de valle cálido",
        "neg": "altitud elevada protectora",
    },
    "precip_72h_sum_mm": {
        "pos": "ausencia de lluvia en las últimas 72 h",
        "neg": "precipitación reciente amortiguadora",
    },
    "days_since_rain": {
        "pos": "racha prolongada de días sin lluvia",
        "neg": "lluvias recientes en la zona",
    },
}


# ==============================================================================
# Physics, Geospatial & Plain-Spanish XAI Helper Functions
# ==============================================================================
def compute_tetens_vpd(temp_c: float, rh_pct: float) -> float:
    """Computes saturation vapor pressure deficit VPD [kPa] via Tetens equation."""
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (np.clip(rh_pct, 1.0, 100.0) / 100.0)
    return float(max(0.0, es - ea))


def synthesize_scenario_telemetry(voxel_id: str, scenario_cfg: Dict[str, Any]) -> Dict[str, float]:
    """
    Applies TERRA-FIRE's validated environmental lapse-rate downscaling
    (Gamma = -0.0065 °C/m, Z_ref = 2595 m) and elevation-adjusted NDMI phenology
    to build physically coherent telemetry for each of the 25 monitoring nodes.
    """
    meta = VOXEL_CATALOG[voxel_id]
    elev = float(meta["elevation_m"])
    temp_local = float(scenario_cfg["temp_ref_2595m"]) + (-0.0065 * (elev - 2595.0))
    doy = float(scenario_cfg["day_of_year"])
    seasonal_cycle = float(np.sin((doy - 120.0) * (2.0 * np.pi / 365.0)))
    vpd_val = float(scenario_cfg["vpd_max_kpa"])
    ndmi_val = float(
        np.clip(
            0.15 + (0.25 * seasonal_cycle) + (0.10 * (elev / 3000.0)) - (0.05 * vpd_val),
            -0.35,
            0.65,
        )
    )
    return {
        "dist_agri_m": float(meta["dist_agri_m"]),
        "dist_roads_m": float(meta["dist_roads_m"]),
        "temp_2m_max_c": round(temp_local, 2),
        "rh_2m_min_pct": float(scenario_cfg["rh_2m_min_pct"]),
        "soil_moist_mean": float(scenario_cfg["soil_moist_mean"]),
        "vpd_max_kpa": round(vpd_val, 3),
        "ndmi": round(ndmi_val, 3),
        "slope_deg": float(meta["slope_deg"]),
        "elevation_m": elev,
        "vpd_72h_max_kpa": float(scenario_cfg["vpd_72h_max_kpa"]),
        "precip_72h_sum_mm": float(scenario_cfg["precip_72h_sum_mm"]),
        "days_since_rain": float(scenario_cfg["days_since_rain"]),
    }


def _point_in_polygon(lon: float, lat: float, polygon: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon check for clipping IDW grid to Aguascalientes."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


@st.cache_data(show_spinner=False)
def _generate_aguascalientes_grid(step: float = 0.036) -> np.ndarray:
    """Precomputes interior (lat, lon) grid points clipped to the Aguascalientes polygon."""
    lats = np.arange(21.63, 22.45, step)
    lons = np.arange(-102.86, -101.84, step)
    pts: List[Tuple[float, float]] = []
    for lat in lats:
        for lon in lons:
            if _point_in_polygon(float(lon), float(lat), AGUASCALIENTES_BOUNDARY):
                pts.append((float(lat), float(lon)))
    return np.asarray(pts, dtype=np.float64)


def build_idw_heatmap_df(nodes_df: pd.DataFrame, power: float = 2.6) -> pd.DataFrame:
    """
    Constructs a continuous geospatial risk field across Aguascalientes via
    Inverse Distance Weighting (IDW) over the 25 evaluated monitoring nodes.
    """
    grid_pts = _generate_aguascalientes_grid()
    node_coords = nodes_df[["lat", "lon"]].to_numpy(dtype=np.float64)
    node_weights = nodes_df["heat_weight"].to_numpy(dtype=np.float64)

    # Vectorized IDW matrix: (n_grid, 25)
    diff = grid_pts[:, np.newaxis, :] - node_coords[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2)) + 1e-4
    inv_d = 1.0 / (dist ** power)
    interpolated = (inv_d @ node_weights) / np.sum(inv_d, axis=1)

    grid_df = pd.DataFrame(
        {
            "lat": grid_pts[:, 0],
            "lon": grid_pts[:, 1],
            "weight": np.clip(interpolated, 0.02, 1.0),
        }
    )
    # Include exact monitoring node peaks so active hotspots anchor the thermal gradient
    peaks_df = pd.DataFrame(
        {
            "lat": nodes_df["lat"].to_numpy(dtype=np.float64),
            "lon": nodes_df["lon"].to_numpy(dtype=np.float64),
            "weight": np.clip(node_weights * 1.15, 0.03, 1.0),
        }
    )
    return pd.concat([grid_df, peaks_df], ignore_index=True)


def _format_driver_plain(item: Dict[str, Any], direction: str) -> str:
    feat = str(item.get("feature", ""))
    val_txt = str(item.get("formatted_value", ""))
    phrase = PLAIN_SPANISH_DRIVER_PHRASES.get(feat, {}).get(
        direction, str(item.get("label_es", feat))
    )
    return f"{phrase} ({val_txt})"


def build_plain_spanish_xai_bullets(
    xai: Dict[str, Any],
    telemetry: Dict[str, float],
    alert_stage: int,
    cluster_id: int,
) -> Tuple[str, str]:
    """
    Distills real SHAP/LIME attributions from the explainability microservice into
    1–2 concise, jargon-free operational bullets in plain Spanish, applying
    Activity 10 Governance Guardrail #1 (grouped spatial attribution for
    dist_agri_m + dist_roads_m to prevent collinear sign-cancellation artifacts).
    """
    shap_map: Dict[str, float] = xai.get("shap_attributions") or {}
    grouped_spatial = float(xai.get("grouped_spatial_shap", 0.0))

    # Build deduplicated non-spatial driver lists from real waterfall items
    wf_by_feat = {item["feature"]: item for item in (xai.get("waterfall") or [])}
    pos_entries: List[Tuple[float, str]] = []
    neg_entries: List[Tuple[float, str]] = []

    # 1. Grouped Spatial-Anthropogenic Driver (Activity 10 Guardrail #1)
    agri_m = float(telemetry.get("dist_agri_m", 0.0))
    roads_m = float(telemetry.get("dist_roads_m", 0.0))
    if grouped_spatial > 0.005 and agri_m <= 1500.0:
        pos_entries.append(
            (
                grouped_spatial,
                f"cercanía a parcelas agrícolas ({agri_m:,.0f} m) y caminos ({roads_m:,.0f} m)",
            )
        )
    elif grouped_spatial < -0.005 and agri_m >= 1200.0:
        neg_entries.append(
            (
                grouped_spatial,
                f"aislamiento de zonas agrícolas y vialidades ({agri_m:,.0f} m a parcelas)",
            )
        )

    # 2. All remaining physical meteorological & biophysical drivers
    pos_thresh = 0.008 if alert_stage >= 1 else 0.025
    neg_thresh = -0.008
    for feat, val in shap_map.items():
        if feat in ("dist_agri_m", "dist_roads_m"):
            continue
        item = wf_by_feat.get(feat)
        if not item:
            continue
        if val > pos_thresh:
            pos_entries.append((float(val), _format_driver_plain(item, "pos")))
        elif val < neg_thresh:
            neg_entries.append((float(val), _format_driver_plain(item, "neg")))

    pos_entries.sort(key=lambda t: t[0], reverse=True)
    neg_entries.sort(key=lambda t: t[0])

    if alert_stage >= 1 and pos_entries:
        top_pos = [txt for _, txt in pos_entries[:2]]
        bullet_1 = (
            f"Riesgo impulsado por {top_pos[0]} y {top_pos[1]}."
            if len(top_pos) == 2
            else f"Riesgo impulsado por {top_pos[0]}."
        )
        if len(pos_entries) >= 3:
            bullet_2 = f"Factor adicional: {pos_entries[2][1]}."
        elif neg_entries:
            bullet_2 = f"Amortiguador local: {neg_entries[0][1]}."
        else:
            bullet_2 = "Convergencia piro-antropogénica confirmada por SHAP/LIME."
        return bullet_1, bullet_2

    # Baseline / safe scenario: highlight protective drivers first
    if neg_entries:
        top_neg = [txt for _, txt in neg_entries[:2]]
        bullet_1 = (
            f"Protección activa por {top_neg[0]} y {top_neg[1]}."
            if len(top_neg) == 2
            else f"Protección activa por {top_neg[0]}."
        )
    else:
        bullet_1 = (
            "Condiciones estables dentro de parámetros seguros en Sierra Fría."
            if cluster_id == 1
            else "Sin factores críticos de ignición detectados en la ventana 48–72 h."
        )

    if len(neg_entries) >= 3:
        bullet_2 = f"Amortiguación adicional por {neg_entries[2][1]}."
    elif pos_entries and float(xai.get("predicted_prob_mlp", 0.0)) >= 0.05:
        bullet_2 = f"Vigilancia preventiva sobre {pos_entries[0][1]}."
    else:
        bullet_2 = "Bajo potencial de ignición validado por atribución SHAP/LIME."

    return bullet_1, bullet_2


def build_recommended_action_es(alert_stage: int, cluster_id: int, fuel_type: str) -> str:
    """Plain-Spanish operational recommendation for brigades and agricultural producers."""
    if alert_stage == 2:
        return (
            "Suspender de inmediato quemas agrícolas (NOM-015), preposicionar brigadas "
            "comunitarias y activar barrido térmico PTZ en el corredor."
        )
    if alert_stage == 1:
        if cluster_id == 0:
            return (
                "Restringir quemas invernales NOM-015 por pastizal/biomasa seca, "
                "revisar brechas cortafuego y mantener monitoreo con cámara PTZ."
            )
        return (
            "Activar vigilancia preventiva NOM-015, verificar permisos de quema agrícola "
            "y mantener patrullaje preventivo en accesos rurales."
        )
    if cluster_id == 1:
        return (
            f"Condición segura en zona forestal ({fuel_type}). Mantener monitoreo satelital "
            "rutinario y control ordinario de visitantes."
        )
    return (
        "Condición base segura. Continuar vigilancia satelital rutinaria y "
        "cumplimiento ordinario de horarios NOM-015."
    )


# ==============================================================================
# Data Loading & Backend API Communication (100% Backend Gateway Compatible)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_local_parquet_store() -> Optional[pd.DataFrame]:
    """
    Loads data/processed/terra_fire_spatiotemporal_matrix_v1.parquet read-only
    when accessible in local or volume-mounted deployments.
    """
    for path in PARQUET_CANDIDATE_PATHS:
        if path and os.path.exists(path):
            try:
                df = pd.read_parquet(path)
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                return df
            except Exception:
                continue
    return None


def fetch_backend_health() -> Dict[str, Any]:
    try:
        r = httpx.get(f"{BACKEND_API_URL}/health", timeout=4.0)
        return r.json() if r.status_code == 200 else {"status": "degraded"}
    except Exception as exc:
        return {"status": "offline", "detail": str(exc)}


def fetch_audit_history(limit: int = 25) -> Dict[str, Any]:
    try:
        r = httpx.get(f"{BACKEND_API_URL}/api/v1/history", params={"limit": limit}, timeout=6.0)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {"count": 0, "storage_mode": "unavailable", "records": []}


def fetch_latest_voxels_from_backend() -> Dict[str, Tuple[Dict[str, float], str]]:
    """Concurrently queries GET /api/v1/voxels/{voxel_id}/latest for all 25 nodes."""
    results: Dict[str, Tuple[Dict[str, float], str]] = {}

    def _fetch_one(vid: str) -> Tuple[str, Dict[str, float], str]:
        with httpx.Client(timeout=8.0) as client:
            r = client.get(f"{BACKEND_API_URL}/api/v1/voxels/{vid}/latest")
            if r.status_code == 200:
                data = r.json()
                return vid, data["telemetry"], str(data.get("timestamp", "2024-12-31"))
        fallback = synthesize_scenario_telemetry(
            vid, SCENARIO_DEFINITIONS["Quemas Agrícolas Invierno NOM-015"]
        )
        return vid, fallback, "fallback"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_fetch_one, vid) for vid in VOXEL_IDS]
        for fut in as_completed(futures):
            vid, tel, ts = fut.result()
            results[vid] = (tel, ts)
    return results


def build_25_node_payloads(
    scenario_name: str,
    selected_date: Optional[date],
    parquet_df: Optional[pd.DataFrame],
) -> Tuple[Dict[str, Dict[str, float]], str]:
    """
    Constructs the 25-node telemetry dictionary from either:
      1. Parquet historical matrix for the chosen date (when mounted/local),
      2. Backend GET /api/v1/voxels/{id}/latest (inside Docker without Parquet mount), or
      3. Physically downscaled fire-weather scenario synthesis.
    """
    cfg = SCENARIO_DEFINITIONS[scenario_name]
    if cfg["mode"] == "simulated":
        payloads = {vid: synthesize_scenario_telemetry(vid, cfg) for vid in VOXEL_IDS}
        return payloads, str(cfg["ref_date_label"])

    # Historical mode
    if parquet_df is not None and selected_date is not None:
        ts_target = pd.Timestamp(selected_date)
        day_df = parquet_df[parquet_df["timestamp"] == ts_target]
        if len(day_df) == 25:
            payloads = {}
            for _, row in day_df.iterrows():
                ds_id = str(row["voxel_id"])
                idx = int(ds_id.replace("AGS_V", ""))
                pub_id = f"AGS_VOX_{idx:02d}"
                payloads[pub_id] = {f: round(float(row[f]), 4) for f in CORE_FEATURES_12}
            return payloads, f"Histórico Parquet ({selected_date.isoformat()})"

    # Fallback / Docker standard mode: query Backend Gateway for live latest node telemetry
    latest_map = fetch_latest_voxels_from_backend()
    payloads = {vid: latest_map[vid][0] for vid in VOXEL_IDS}
    sample_ts = next((v[1] for v in latest_map.values() if v[1] != "fallback"), "2024-12-31")
    return payloads, f"Telemetría Real Backend ({sample_ts})"


def assess_single_voxel(
    voxel_id: str,
    telemetry: Dict[str, float],
    include_lime: bool = True,
) -> Dict[str, Any]:
    """Routes a single monitoring-node evaluation through Backend Gateway POST /api/v1/assess-risk."""
    body = {"voxel_id": voxel_id, **telemetry, "include_lime": include_lime}
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(f"{BACKEND_API_URL}/api/v1/assess-risk", json=body)
        resp.raise_for_status()
        return resp.json()


def evaluate_all_25_nodes(
    telemetry_by_voxel: Dict[str, Dict[str, float]],
    include_lime: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """
    Evaluates all 25 monitoring nodes cleanly through Backend Gateway
    (POST /api/v1/assess-risk) with bounded concurrency so predictions,
    SHAP/LIME explanations, and PostgreSQL audit logs stay 100% synchronized.
    """
    results: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    def _run_node(vid: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        try:
            res = assess_single_voxel(vid, telemetry_by_voxel[vid], include_lime=include_lime)
            return vid, res, None
        except Exception as exc:
            return vid, None, f"{vid}: {exc}"

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(_run_node, vid) for vid in VOXEL_IDS]
        for fut in as_completed(futures):
            vid, res, err = fut.result()
            if res is not None:
                results[vid] = res
            elif err:
                errors.append(err)

    return results, errors


def build_nodes_geodataframe(assessments: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Enriches Backend API responses with geospatial coordinates and plain-Spanish UI fields."""
    rows: List[Dict[str, Any]] = []
    for vid in VOXEL_IDS:
        meta = VOXEL_CATALOG[vid]
        res = assessments.get(vid)
        if not res:
            continue

        pred = res["prediction"]
        xai = res["explainability"]
        tel = res["telemetry"]
        regime = pred["pyro_climatic_regime"]
        pca = pred["pca_projection"]

        prob_mlp = float(pred["ignition_prob_mlp"])
        prob_svc = float(pred["screening_prob_svc"])
        stage = int(pred.get("alert_stage", 0))
        cluster_id = int(regime["cluster_id"])

        alert_meta = ALERT_ES_META.get(stage, ALERT_ES_META[0])
        cluster_meta = CLUSTER_ES_META.get(cluster_id, CLUSTER_ES_META[0])
        bullet_1, bullet_2 = build_plain_spanish_xai_bullets(xai, tel, stage, cluster_id)
        action_es = build_recommended_action_es(stage, cluster_id, meta["fuel_type"])

        # Calibrated heatmap intensity matching 3-tier color ramp without false red saturation
        if stage == 2:
            heat_weight = max(0.76, min(1.0, prob_mlp))
            marker_radius = 2500
            halo_radius = 5200
        elif stage == 1:
            heat_weight = max(0.42, min(0.68, prob_mlp + 0.30 * prob_svc))
            marker_radius = 1900
            halo_radius = 3800
        else:
            heat_weight = max(0.06, min(0.24, prob_mlp + 0.14 * prob_svc))
            marker_radius = 1050
            halo_radius = 1600

        rows.append(
            {
                "voxel_id": vid,
                "short_id": vid.replace("AGS_VOX_", "V"),
                "node_title": f"{vid} — {meta['municipality_zone']}",
                "municipality_zone": meta["municipality_zone"],
                "fuel_type": meta["fuel_type"],
                "lat": float(meta["lat"]),
                "lon": float(meta["lon"]),
                "elevation_m": float(tel["elevation_m"]),
                "prob_mlp": prob_mlp,
                "prob_svc": prob_svc,
                "prob_pct": f"{prob_mlp * 100:.1f}%",
                "svc_pct": f"{prob_svc * 100:.1f}%",
                "alert_stage": stage,
                "alert_label_es": alert_meta["label"],
                "alert_icon": alert_meta["icon"],
                "alert_hex": alert_meta["hex"],
                "marker_rgba": alert_meta["rgba"],
                "halo_rgba": alert_meta["halo_rgba"],
                "marker_radius": marker_radius,
                "halo_radius": halo_radius,
                "heat_weight": heat_weight,
                "cluster_id": cluster_id,
                "cluster_name_es": cluster_meta["name"],
                "cluster_short_es": cluster_meta["short"],
                "cluster_hex": cluster_meta["color"],
                "quadrant": pca["quadrant"],
                "xai_bullet_1": bullet_1,
                "xai_bullet_2": bullet_2,
                "action_es": action_es,
                "quick_meteo": (
                    f"T máx {tel['temp_2m_max_c']:.1f} °C · HR {tel['rh_2m_min_pct']:.0f}% · "
                    f"VPD {tel['vpd_max_kpa']:.2f} kPa · NDMI {tel['ndmi']:.2f}"
                ),
                "label_text": f"{vid.replace('AGS_VOX_', 'VOX-')} ({prob_mlp * 100:.0f}%)",
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["alert_stage", "prob_mlp"], ascending=[False, False]).reset_index(
            drop=True
        )
    return df


# ==============================================================================
# PyDeck Tactical Heatmap & Plotly XAI Waterfall Builders
# ==============================================================================
def build_tactical_pydeck_map(
    nodes_df: pd.DataFrame,
    basemap_url: str,
    selected_voxel_id: str,
) -> pdk.Deck:
    """
    Builds the single-screen PyDeck WebGL Tactical Wildfire Heatmap centered on
    Aguascalientes (lat=21.95, lon=-102.35, zoom=8.8) using zero-token CartoDB tiles.
    """
    heatmap_df = build_idw_heatmap_df(nodes_df)
    alerts_df = nodes_df[nodes_df["alert_stage"] >= 1].copy()
    baseline_df = nodes_df[nodes_df["alert_stage"] == 0].copy()
    selected_df = nodes_df[nodes_df["voxel_id"] == selected_voxel_id].copy()

    is_dark = "dark-matter" in basemap_url
    state_line_rgba = [148, 163, 184, 150] if is_dark else [51, 65, 85, 175]
    state_fill_rgba = [15, 23, 42, 30] if is_dark else [148, 163, 184, 22]
    text_rgba = [248, 250, 252, 235] if is_dark else [15, 23, 42, 240]

    # 1. State of Aguascalientes & Sierra Fría Protected Area Polygons
    state_poly_layer = pdk.Layer(
        "PolygonLayer",
        id="aguascalientes_boundary",
        data=[{"name": "Estado de Aguascalientes", "polygon": AGUASCALIENTES_BOUNDARY}],
        get_polygon="polygon",
        get_fill_color=state_fill_rgba,
        get_line_color=state_line_rgba,
        line_width_min_pixels=1.8,
        stroked=True,
        filled=True,
        pickable=False,
    )

    sierra_poly_layer = pdk.Layer(
        "PolygonLayer",
        id="sierra_fria_anp",
        data=[{"name": "ANP Sierra Fría", "polygon": SIERRA_FRIA_BOUNDARY}],
        get_polygon="polygon",
        get_fill_color=[16, 185, 129, 28],
        get_line_color=[52, 211, 153, 145],
        line_width_min_pixels=1.4,
        stroked=True,
        filled=True,
        pickable=False,
    )

    # 2. Continuous Geospatial Wildfire Risk Heatmap Layer (Blue/Green -> Amber -> Red)
    heatmap_layer = pdk.Layer(
        "HeatmapLayer",
        id="wildfire_risk_heatmap",
        data=heatmap_df,
        get_position=["lon", "lat"],
        get_weight="weight",
        aggregation="MEAN",
        radius_pixels=62,
        intensity=1.25,
        threshold=0.04,
        color_range=[
            [14, 116, 144, 70],    # Baseline cool cyan-blue
            [16, 185, 129, 105],   # Low risk translucent green
            [250, 204, 21, 165],   # Elevated watch yellow
            [245, 158, 11, 205],   # Stage 1 NOM-015 amber/orange
            [239, 68, 68, 235],    # High risk bright red
            [185, 28, 28, 255],    # Stage 2 Red Dispatch crimson
        ],
        pickable=False,
    )

    layers: List[pdk.Layer] = [state_poly_layer, sierra_poly_layer, heatmap_layer]

    # 3. Subtle Pickable Baseline Stations (Stage 0)
    if not baseline_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="baseline_nodes",
                data=baseline_df,
                get_position=["lon", "lat"],
                get_radius="marker_radius",
                get_fill_color="marker_rgba",
                get_line_color=[226, 232, 240, 175],
                line_width_min_pixels=1.2,
                stroked=True,
                filled=True,
                radius_min_pixels=5,
                radius_max_pixels=12,
                pickable=True,
                auto_highlight=True,
            )
        )

    # 4. Active Thermal Risk Halos + Interactive Alert Hotspots (Stage 1 & Stage 2)
    if not alerts_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="alert_halos",
                data=alerts_df,
                get_position=["lon", "lat"],
                get_radius="halo_radius",
                get_fill_color="halo_rgba",
                stroked=False,
                filled=True,
                radius_min_pixels=14,
                radius_max_pixels=36,
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="alert_hotspots",
                data=alerts_df,
                get_position=["lon", "lat"],
                get_radius="marker_radius",
                get_fill_color="marker_rgba",
                get_line_color=[255, 255, 255, 235],
                line_width_min_pixels=2.2,
                stroked=True,
                filled=True,
                radius_min_pixels=8,
                radius_max_pixels=19,
                pickable=True,
                auto_highlight=True,
            )
        )
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="alert_labels",
                data=alerts_df,
                get_position=["lon", "lat"],
                get_text="label_text",
                get_size=12,
                get_color=text_rgba,
                get_pixel_offset=[0, -20],
                get_text_anchor="'middle'",
                get_alignment_baseline="'bottom'",
                pickable=False,
            )
        )

    # 5. Selected Node Target Reticle
    if not selected_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="selected_reticle",
                data=selected_df,
                get_position=["lon", "lat"],
                get_radius=3400,
                get_fill_color=[0, 0, 0, 0],
                get_line_color=[56, 189, 248, 255],
                line_width_min_pixels=3,
                stroked=True,
                filled=False,
                radius_min_pixels=14,
                radius_max_pixels=28,
                pickable=False,
            )
        )

    view_state = pdk.ViewState(
        latitude=21.95,
        longitude=-102.35,
        zoom=8.8,
        min_zoom=7.5,
        max_zoom=13.0,
        pitch=18,
        bearing=0,
    )

    tooltip = {
        "html": (
            "<div style='font-family:Inter,system-ui,sans-serif;max-width:340px;line-height:1.38;'>"
            "  <div style='font-size:13.5px;font-weight:700;color:#F8FAFC;margin-bottom:4px;'>"
            "    {alert_icon} {node_title}"
            "  </div>"
            "  <div style='display:flex;justify-content:space-between;align-items:center;"
            "       background:rgba(255,255,255,0.06);padding:6px 8px;border-radius:6px;"
            "       border-left:4px solid {alert_hex};margin-bottom:7px;'>"
            "    <span style='font-weight:700;color:{alert_hex};font-size:12.5px;'>{alert_label_es}</span>"
            "    <span style='font-weight:800;color:#FFFFFF;font-size:13.5px;'>48–72h: {prob_pct}</span>"
            "  </div>"
            "  <div style='font-size:11.5px;color:#CBD5E1;margin-bottom:6px;'>"
            "    <b>Régimen Ambiental:</b> {cluster_name_es}"
            "  </div>"
            "  <div style='font-size:11.5px;color:#E2E8F0;margin-bottom:6px;'>"
            "    <b>Explicación XAI (SHAP/LIME):</b>"
            "    <ul style='margin:3px 0 0 15px;padding:0;'>"
            "      <li>{xai_bullet_1}</li>"
            "      <li>{xai_bullet_2}</li>"
            "    </ul>"
            "  </div>"
            "  <div style='font-size:11.5px;color:#FDE68A;background:rgba(245,158,11,0.12);"
            "       padding:6px 8px;border-radius:6px;margin-bottom:5px;'>"
            "    <b>Acción recomendada:</b> {action_es}"
            "  </div>"
            "  <div style='font-size:10.5px;color:#94A3B8;'>{quick_meteo}</div>"
            "</div>"
        ),
        "style": {
            "backgroundColor": "rgba(15, 23, 42, 0.94)",
            "color": "#F8FAFC",
            "border": "1px solid rgba(148, 163, 184, 0.35)",
            "borderRadius": "10px",
            "padding": "10px 12px",
            "boxShadow": "0 10px 28px rgba(0, 0, 0, 0.55)",
        },
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=basemap_url,
        tooltip=tooltip,
    )


def build_waterfall_chart(
    waterfall: List[Dict[str, Any]],
    phi0: float,
    prob_mlp: float,
) -> go.Figure:
    """Interactive Plotly SHAP + LIME attribution waterfall chart (Technical Audit Mode)."""
    top_items = waterfall[:10][::-1]
    labels = [f"{item['label_es']} ({item['formatted_value']})" for item in top_items]
    shap_vals = [item["shap_value"] for item in top_items]
    lime_vals = [item["lime_weight"] for item in top_items]
    colors = ["#EF4444" if v >= 0 else "#10B981" for v in shap_vals]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=shap_vals,
            orientation="h",
            name="KernelSHAP Local (φ_j)",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in shap_vals],
            textposition="outside",
        )
    )
    if any(abs(v) > 1e-6 for v in lime_vals):
        fig.add_trace(
            go.Scatter(
                y=labels,
                x=lime_vals,
                mode="markers",
                name="Peso Surrogado LIME",
                marker=dict(color="#38BDF8", size=9, symbol="diamond"),
            )
        )

    fig.update_layout(
        title=f"Desglose Local SHAP + LIME | φ₀ = {phi0:.3f} → P(Ignición) = {prob_mlp:.3f}",
        xaxis_title="Contribución Aditiva a la Probabilidad (ΔP)",
        yaxis_title="",
        height=390,
        margin=dict(l=16, r=36, t=48, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#E2E8F0", size=12),
    )
    fig.add_vline(x=0.0, line_width=1.4, line_dash="dash", line_color="#94A3B8")
    return fig


def _extract_selected_voxel_from_pydeck_event(event: Any) -> Optional[str]:
    """Safely extracts voxel_id from Streamlit >=1.38 pydeck click selection event."""
    if not event:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if not selection:
        return None
    objects = getattr(selection, "objects", None)
    if objects is None and isinstance(selection, dict):
        objects = selection.get("objects")
    if not isinstance(objects, dict):
        return None
    for layer_key in ("alert_hotspots", "baseline_nodes"):
        items = objects.get(layer_key)
        if items and isinstance(items, list) and isinstance(items[0], dict):
            vid = items[0].get("voxel_id")
            if vid in VOXEL_CATALOG:
                return str(vid)
    return None


# ==============================================================================
# Main Streamlit Single-Screen Tactical Interface
# ==============================================================================
def inject_tactical_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 0.9rem !important;
                padding-bottom: 1.2rem !important;
                padding-left: 1.4rem !important;
                padding-right: 1.4rem !important;
                max-width: 100% !important;
            }
            header[data-testid="stHeader"] { height: 2.2rem; }
            .tf-topbar {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 10px;
                background: linear-gradient(90deg, #0F172A 0%, #1E293B 62%, #450A0A 100%);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 10px;
                padding: 10px 18px;
                margin-bottom: 10px;
            }
            .tf-title {
                margin: 0;
                font-size: 1.18rem;
                font-weight: 800;
                color: #F8FAFC;
                letter-spacing: 0.2px;
            }
            .tf-subtitle {
                margin: 2px 0 0 0;
                font-size: 0.78rem;
                color: #CBD5E1;
            }
            .tf-pill-row {
                display: flex;
                gap: 8px;
                flex-wrap: wrap;
                align-items: center;
            }
            .tf-pill {
                padding: 4px 10px;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 700;
                border: 1px solid rgba(255,255,255,0.14);
                color: #F8FAFC;
            }
            .tf-card {
                background: #0F172A;
                border: 1px solid rgba(148, 163, 184, 0.26);
                border-radius: 12px;
                padding: 14px 16px;
                color: #F8FAFC;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
            }
            .tf-legend {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 12px;
                background: rgba(15, 23, 42, 0.86);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 8px;
                padding: 7px 14px;
                margin-top: 6px;
                font-size: 0.78rem;
                color: #E2E8F0;
            }
            .tf-grad-bar {
                display: inline-block;
                width: 140px;
                height: 9px;
                border-radius: 999px;
                background: linear-gradient(90deg, #0E7490 0%, #10B981 30%, #FACC15 55%, #F59E0B 74%, #DC2626 100%);
                vertical-align: middle;
                margin: 0 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_operational_detail_card(node_row: pd.Series, assessment: Dict[str, Any]) -> None:
    """Renders the clean plain-Spanish operational card for the hovered/clicked hotspot."""
    stage = int(node_row["alert_stage"])
    alert_meta = ALERT_ES_META.get(stage, ALERT_ES_META[0])
    cluster_id = int(node_row["cluster_id"])
    cluster_meta = CLUSTER_ES_META.get(cluster_id, CLUSTER_ES_META[0])
    tel = assessment["telemetry"]
    lat_ms = assessment.get("latency_breakdown_ms", {}).get("L_total", 0.0)

    st.markdown(
        f"""
        <div class="tf-card">
            <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.7px;color:#94A3B8;font-weight:700;">
                Ficha Operativa del Nodo
            </div>
            <div style="font-size:1.06rem;font-weight:800;color:#FFFFFF;margin-top:3px;">
                {alert_meta['icon']} {node_row['node_title']}
            </div>
            <div style="font-size:0.76rem;color:#94A3B8;margin-bottom:10px;">
                {node_row['fuel_type']} · Elevación {tel['elevation_m']:,.0f} m · ({node_row['lat']:.3f}°N, {node_row['lon']:.3f}°W)
            </div>

            <div style="background:rgba(255,255,255,0.05);border-left:5px solid {alert_meta['hex']};
                        border-radius:8px;padding:10px 12px;margin-bottom:11px;">
                <div style="display:flex;justify-content:space-between;align-items:baseline;">
                    <span style="font-size:0.86rem;font-weight:800;color:{alert_meta['hex']};">
                        {alert_meta['label']}
                    </span>
                    <span style="font-size:1.38rem;font-weight:900;color:#FFFFFF;">
                        {node_row['prob_pct']}
                    </span>
                </div>
                <div style="font-size:0.74rem;color:#CBD5E1;margin-top:2px;">
                    Probabilidad de ignición 48–72 h (Tamizaje SVC: {node_row['svc_pct']})
                </div>
            </div>

            <div style="background:{cluster_meta['bg']};border:1px solid {cluster_meta['color']};
                        border-radius:8px;padding:7px 10px;margin-bottom:11px;">
                <div style="font-size:0.70rem;text-transform:uppercase;color:#CBD5E1;font-weight:700;">
                    Régimen Ambiental (K-Means)
                </div>
                <div style="font-size:0.82rem;font-weight:700;color:{cluster_meta['color']};margin-top:2px;">
                    {cluster_meta['name']}
                </div>
            </div>

            <div style="margin-bottom:11px;">
                <div style="font-size:0.76rem;font-weight:700;color:#E2E8F0;margin-bottom:4px;">
                    🧠 Explicación XAI en lenguaje sencillo
                </div>
                <ul style="margin:0 0 0 16px;padding:0;font-size:0.82rem;color:#E2E8F0;line-height:1.45;">
                    <li style="margin-bottom:4px;">{node_row['xai_bullet_1']}</li>
                    <li>{node_row['xai_bullet_2']}</li>
                </ul>
            </div>

            <div style="background:rgba(245, 158, 11, 0.12);border:1px solid rgba(245, 158, 11, 0.35);
                        border-radius:8px;padding:9px 11px;margin-bottom:10px;">
                <div style="font-size:0.74rem;font-weight:800;color:#FBBF24;margin-bottom:3px;">
                    🚒 Acción recomendada (Brigadas / Agricultores)
                </div>
                <div style="font-size:0.81rem;color:#FEF3C7;line-height:1.4;">
                    {node_row['action_es']}
                </div>
            </div>

            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:0.75rem;color:#CBD5E1;">
                <div style="background:rgba(255,255,255,0.04);padding:6px 8px;border-radius:6px;">
                    🌡️ <b>{tel['temp_2m_max_c']:.1f} °C</b> · HR <b>{tel['rh_2m_min_pct']:.0f}%</b>
                </div>
                <div style="background:rgba(255,255,255,0.04);padding:6px 8px;border-radius:6px;">
                    💨 VPD <b>{tel['vpd_max_kpa']:.2f} kPa</b>
                </div>
                <div style="background:rgba(255,255,255,0.04);padding:6px 8px;border-radius:6px;">
                    🌿 NDMI <b>{tel['ndmi']:.3f}</b>
                </div>
                <div style="background:rgba(255,255,255,0.04);padding:6px 8px;border-radius:6px;">
                    🚜 Parcelas <b>{tel['dist_agri_m']:,.0f} m</b>
                </div>
            </div>

            <div style="font-size:0.69rem;color:#64748B;margin-top:8px;text-align:right;">
                Auditoría Backend: {assessment['persistence']['storage_mode']} · {lat_ms:.1f} ms
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="TERRA-FIRE | Mapa Táctico de Incendios — Aguascalientes",
        page_icon="🔥",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_tactical_css()

    # Load Parquet read-only if present (local/mounted); gracefully None inside stock Docker
    parquet_df = load_local_parquet_store()
    health = fetch_backend_health()
    backend_online = health.get("status") == "healthy"

    # Session state initialization
    st.session_state.setdefault("network_cache", {})
    st.session_state.setdefault("selected_voxel_id", "AGS_VOX_19")

    # --------------------------------------------------------------------------
    # Minimalist Inline Control Strip (Non-Intrusive)
    # --------------------------------------------------------------------------
    c_scen, c_date, c_map, c_btn = st.columns([2.4, 1.3, 1.6, 0.9], gap="small")
    with c_scen:
        scenario_name = st.selectbox(
            "Escenario Operativo",
            list(SCENARIO_DEFINITIONS.keys()),
            index=1,  # Start on Spring Heatwave or switch freely to Historical/NOM-015/Monsoon
            label_visibility="collapsed",
        )

    selected_date: Optional[date] = None
    with c_date:
        if SCENARIO_DEFINITIONS[scenario_name]["mode"] == "historical":
            if parquet_df is not None:
                min_d = parquet_df["timestamp"].min().date()
                max_d = parquet_df["timestamp"].max().date()
                selected_date = st.date_input(
                    "Fecha Histórica",
                    value=max_d,
                    min_value=min_d,
                    max_value=max_d,
                    label_visibility="collapsed",
                )
            else:
                st.caption("📅 Último corte real (`Backend /latest`)")
        else:
            st.caption(f"⚡ {SCENARIO_DEFINITIONS[scenario_name]['ref_date_label']}")

    with c_map:
        basemap_choice = st.selectbox(
            "Mapa Base",
            list(CARTO_BASEMAPS.keys()),
            index=0,
            label_visibility="collapsed",
        )

    with c_btn:
        force_refresh = st.button("🔄 Actualizar", use_container_width=True)

    # --------------------------------------------------------------------------
    # Evaluate all 25 Nodes via Backend Gateway (POST /api/v1/assess-risk)
    # --------------------------------------------------------------------------
    cache_key = f"{scenario_name}|{selected_date.isoformat() if selected_date else 'latest'}"
    if force_refresh or cache_key not in st.session_state["network_cache"]:
        with st.spinner("Evaluando los 25 nodos de Aguascalientes y Sierra Fría vía Backend + XAI..."):
            telemetry_map, source_label = build_25_node_payloads(
                scenario_name=scenario_name,
                selected_date=selected_date,
                parquet_df=parquet_df,
            )
            assessments, eval_errors = evaluate_all_25_nodes(telemetry_map, include_lime=True)
            if assessments:
                st.session_state["network_cache"][cache_key] = {
                    "assessments": assessments,
                    "source_label": source_label,
                    "errors": eval_errors,
                }
            else:
                st.error(
                    f"No se pudo contactar al Backend Gateway en `{BACKEND_API_URL}`. "
                    f"Verifique que los contenedores Docker estén activos. Detalle: {eval_errors[:2]}"
                )
                return

    bundle = st.session_state["network_cache"][cache_key]
    assessments: Dict[str, Dict[str, Any]] = bundle["assessments"]
    source_label: str = bundle["source_label"]
    nodes_df = build_nodes_geodataframe(assessments)

    if nodes_df.empty:
        st.warning("Sin nodos evaluados disponibles.")
        return

    # Ensure selected_voxel_id is valid; auto-focus highest risk node when switching scenario
    if st.session_state.get("last_cache_key") != cache_key:
        st.session_state["selected_voxel_id"] = str(nodes_df.iloc[0]["voxel_id"])
        st.session_state["last_cache_key"] = cache_key

    # Summary Counters for Compact Tactical Header
    n_red = int((nodes_df["alert_stage"] == 2).sum())
    n_yellow = int((nodes_df["alert_stage"] == 1).sum())
    n_base = int((nodes_df["alert_stage"] == 0).sum())
    top_row = nodes_df.iloc[0]
    status_pill_bg = "rgba(16,185,129,0.22)" if backend_online else "rgba(245,158,11,0.22)"
    status_pill_txt = "● Stack 5 Contenedores Activo" if backend_online else "● Conexión Degradada"

    st.markdown(
        f"""
        <div class="tf-topbar">
            <div>
                <div class="tf-title">🔥 TERRA-FIRE — Mapa Táctico de Riesgo de Incendios · Aguascalientes y Sierra Fría</div>
                <div class="tf-subtitle">Ventana anticipatoria 48–72 h · 25 nodos de monitoreo · {source_label}</div>
            </div>
            <div class="tf-pill-row">
                <span class="tf-pill" style="background:rgba(220,38,38,0.28);border-color:#EF4444;">🔴 Rojo: {n_red}</span>
                <span class="tf-pill" style="background:rgba(217,119,6,0.28);border-color:#F59E0B;">🟡 Amarilla: {n_yellow}</span>
                <span class="tf-pill" style="background:rgba(16,185,129,0.22);border-color:#10B981;">🟢 Base: {n_base}</span>
                <span class="tf-pill" style="background:rgba(56,189,248,0.18);border-color:#38BDF8;">
                    Máx: {top_row['prob_pct']} ({top_row['short_id']})
                </span>
                <span class="tf-pill" style="background:{status_pill_bg};">{status_pill_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # Main Single-Screen View (~90% of viewport): Tactical Heatmap + Detail Card
    # --------------------------------------------------------------------------
    col_map, col_card = st.columns([3.15, 1.15], gap="medium")

    with col_map:
        selected_vid = st.session_state["selected_voxel_id"]
        deck = build_tactical_pydeck_map(
            nodes_df=nodes_df,
            basemap_url=CARTO_BASEMAPS[basemap_choice],
            selected_voxel_id=selected_vid,
        )

        # Enable click-to-inspect safely when Streamlit >= 1.38 supports on_select
        pydeck_params = inspect.signature(st.pydeck_chart).parameters
        if "on_select" in pydeck_params:
            chart_event = st.pydeck_chart(
                deck,
                use_container_width=True,
                height=620,
                on_select="rerun",
                selection_mode="single-object",
                key="terrafire_tactical_map",
            )
            clicked_vid = _extract_selected_voxel_from_pydeck_event(chart_event)
            if clicked_vid and clicked_vid != st.session_state["selected_voxel_id"]:
                st.session_state["selected_voxel_id"] = clicked_vid
                st.rerun()
        else:
            st.pydeck_chart(deck, use_container_width=True, height=620)

        st.markdown(
            """
            <div class="tf-legend">
                <div>
                    <b>Mapa de Calor (Prob. 48–72h):</b>
                    <span style="color:#38BDF8;margin-left:4px;">Bajo</span>
                    <span class="tf-grad-bar"></span>
                    <span style="color:#F87171;">Crítico</span>
                </div>
                <div>
                    🔴 <b>Despliegue Rojo</b> (MLP ≥ 61.5%) &nbsp;|&nbsp;
                    🟡 <b>Alerta Amarilla NOM-015</b> (SVC / Clúster 0) &nbsp;|&nbsp;
                    🟢 <b>Vigilancia Base</b> &nbsp;|&nbsp;
                    <span style="color:#34D399;">▢ ANP Sierra Fría</span>
                </div>
                <div style="color:#94A3B8;">Pase el cursor o haga clic en un nodo para inspeccionar</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_card:
        # Concise quick-switch selector prioritized by risk stage
        node_options = nodes_df["voxel_id"].tolist()
        label_lookup = {
            r["voxel_id"]: f"{r['alert_icon']} {r['voxel_id']} · {r['prob_pct']} — {r['municipality_zone']}"
            for _, r in nodes_df.iterrows()
        }
        current_idx = (
            node_options.index(st.session_state["selected_voxel_id"])
            if st.session_state["selected_voxel_id"] in node_options
            else 0
        )
        chosen_vid = st.selectbox(
            "Inspeccionar nodo en el mapa",
            options=node_options,
            index=current_idx,
            format_func=lambda v: label_lookup[v],
            label_visibility="collapsed",
        )
        if chosen_vid != st.session_state["selected_voxel_id"]:
            st.session_state["selected_voxel_id"] = chosen_vid
            st.rerun()

        active_row = nodes_df[nodes_df["voxel_id"] == st.session_state["selected_voxel_id"]].iloc[0]
        active_assessment = assessments[st.session_state["selected_voxel_id"]]
        render_operational_detail_card(active_row, active_assessment)

    # --------------------------------------------------------------------------
    # Collapsible Technical Expander (Sliders, Waterfall XAI, Raw JSON, Audit DB)
    # --------------------------------------------------------------------------
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("⚙️ Modo Simulación / Auditoría Técnica", expanded=False):
        tab_sim, tab_xai, tab_audit = st.tabs(
            [
                "🎛️ Simulador de Telemetría (12 Variables)",
                "📊 Explicabilidad SHAP/LIME y Payload JSON",
                "🗄️ Historial PostgreSQL y Salud del Stack",
            ]
        )

        inspected_vid = st.session_state["selected_voxel_id"]
        inspected_res = assessments[inspected_vid]
        init_tel = inspected_res["telemetry"]

        # Tab 1: Manual 12-Predictor Simulation (updates node live via POST /api/v1/assess-risk)
        with tab_sim:
            st.caption(
                f"Ajuste manual para **{inspected_vid} ({VOXEL_CATALOG[inspected_vid]['municipality_zone']})**. "
                "Al ejecutar, se envía `POST /api/v1/assess-risk`, se registra en PostgreSQL y se actualiza el mapa."
            )
            auto_tetens = st.checkbox(
                "Recalcular VPD automáticamente con la ecuación de Tetens", value=False
            )
            s1, s2, s3 = st.columns(3)
            with s1:
                sim_temp = st.slider("Temp. Máxima 2m (°C)", 5.0, 45.0, float(init_tel["temp_2m_max_c"]), 0.1)
                sim_rh = st.slider("Humedad Relativa Mín. (%)", 3.0, 95.0, float(init_tel["rh_2m_min_pct"]), 1.0)
                calc_vpd = compute_tetens_vpd(sim_temp, sim_rh)
                vpd_init = calc_vpd if auto_tetens else float(init_tel["vpd_max_kpa"])
                sim_vpd = st.slider("VPD Máximo (kPa)", 0.1, 6.0, float(np.clip(vpd_init, 0.1, 6.0)), 0.05)
                sim_vpd72 = st.slider(
                    "VPD Máximo 72h (kPa)",
                    0.1,
                    6.5,
                    float(np.clip(max(sim_vpd, float(init_tel["vpd_72h_max_kpa"])), 0.1, 6.5)),
                    0.05,
                )
            with s2:
                sim_soil = st.slider("Humedad del Suelo (m³/m³)", 0.05, 0.55, float(init_tel["soil_moist_mean"]), 0.005)
                sim_ndmi = st.slider("Humedad del Dosel NDMI", -0.35, 0.65, float(init_tel["ndmi"]), 0.005)
                sim_precip = st.slider("Precipitación Acum. 72h (mm)", 0.0, 90.0, float(init_tel["precip_72h_sum_mm"]), 0.5)
                sim_dsr = st.slider("Días Consecutivos sin Lluvia", 0.0, 120.0, float(init_tel["days_since_rain"]), 1.0)
            with s3:
                sim_agri = st.slider("Distancia a Parcelas (m)", 50.0, 6000.0, float(init_tel["dist_agri_m"]), 10.0)
                sim_roads = st.slider("Distancia a Caminos (m)", 20.0, 3000.0, float(init_tel["dist_roads_m"]), 10.0)
                sim_elev = st.slider("Elevación DEM (m)", 1700.0, 3100.0, float(init_tel["elevation_m"]), 10.0)
                sim_slope = st.slider("Pendiente (°)", 0.5, 45.0, float(init_tel["slope_deg"]), 0.5)

            sim_lime = st.checkbox("Incluir Surrogado Local LIME", value=True)
            if st.button(f"🚀 Simular y Actualizar {inspected_vid} en el Mapa", type="primary"):
                custom_tel = {
                    "dist_agri_m": sim_agri,
                    "dist_roads_m": sim_roads,
                    "temp_2m_max_c": sim_temp,
                    "rh_2m_min_pct": sim_rh,
                    "soil_moist_mean": sim_soil,
                    "vpd_max_kpa": sim_vpd,
                    "ndmi": sim_ndmi,
                    "slope_deg": sim_slope,
                    "elevation_m": sim_elev,
                    "vpd_72h_max_kpa": sim_vpd72,
                    "precip_72h_sum_mm": sim_precip,
                    "days_since_rain": sim_dsr,
                }
                try:
                    updated = assess_single_voxel(inspected_vid, custom_tel, include_lime=sim_lime)
                    st.session_state["network_cache"][cache_key]["assessments"][inspected_vid] = updated
                    st.success(f"Nodo {inspected_vid} recalculado y auditado en PostgreSQL.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error al evaluar {inspected_vid}: {exc}")

        # Tab 2: Detailed XAI Waterfall, PCA Coordinates, Latency Breakdown & Raw JSON
        with tab_xai:
            pred = inspected_res["prediction"]
            xai = inspected_res["explainability"]
            pca = pred["pca_projection"]
            lat = inspected_res["latency_breakdown_ms"]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Prob. MLP (12D)", f"{pred['ignition_prob_mlp'] * 100:.1f}%", f"τ* = {pred['thresholds']['mlp_tau_opt']:.3f}")
            m2.metric("Tamizaje SVC", f"{pred['screening_prob_svc'] * 100:.1f}%", f"τ_sens = {pred['thresholds']['svc_tau_sens']:.4f}")
            m3.metric("SHAP Espacial Agrup.", f"{xai['grouped_spatial_shap']:+.3f}", "Agri + Caminos")
            m4.metric("Error Aditividad SHAP", f"{xai['additivity_error']:.1e}", "Fidelidad Exacta")
            m5.metric("Latencia Total", f"{lat['L_total']:.1f} ms", f"Pred {lat['L_pred']:.1f} | XAI {lat['L_xai']:.1f}")

            st.caption(
                f"Proyección PCA 3D: `PC1={pca['PC1']:+.2f}`, `PC2={pca['PC2']:+.2f}`, `PC3={pca['PC3']:+.2f}` · "
                f"**{pca['quadrant']}** · Assessment ID: `{inspected_res['assessment_id']}`"
            )

            col_wf, col_txt = st.columns([1.35, 1.0])
            with col_wf:
                if xai.get("waterfall"):
                    fig = build_waterfall_chart(
                        xai["waterfall"], xai["expected_value_phi0"], xai["predicted_prob_mlp"]
                    )
                    st.plotly_chart(fig, use_container_width=True)
            with col_txt:
                st.info(f"**Narrativa Completa (Español NOM-015):**\n\n{xai['explanation_es']}")
                st.success(f"**Technical Summary (English):**\n\n{xai['explanation_en']}")

            with st.expander("🔍 Ver Payload JSON Crudo (`POST /api/v1/assess-risk`)", expanded=False):
                st.json(inspected_res)

        # Tab 3: PostgreSQL Audit History & Microservice Health
        with tab_audit:
            col_h1, col_h2 = st.columns([3.0, 1.0])
            with col_h1:
                st.subheader("Bitácora Transaccional (`risk_assessments` + `xai_audit_logs`)")
            with col_h2:
                hist_limit = st.number_input("Registros", min_value=10, max_value=100, value=25, step=5)

            hist = fetch_audit_history(limit=int(hist_limit))
            records = hist.get("records", [])
            st.caption(f"Modo de almacenamiento activo: `{hist.get('storage_mode', 'unknown')}` · Total mostrado: `{len(records)}`")
            if records:
                df_hist = pd.DataFrame(records)
                display_cols = [
                    c
                    for c in [
                        "created_at",
                        "voxel_id",
                        "alert_tier",
                        "ignition_prob_mlp",
                        "screening_prob_svc",
                        "cluster_id",
                        "cluster_name",
                        "top_positive_driver",
                        "latency_ms",
                    ]
                    if c in df_hist.columns
                ]
                st.dataframe(df_hist[display_cols], use_container_width=True, hide_index=True)
            else:
                st.info("Aún no existen registros persistidos en PostgreSQL.")

            with st.expander("🩺 Estado de Salud de Microservicios (`GET /health`)", expanded=False):
                st.json(health)


if __name__ == "__main__":
    main()
