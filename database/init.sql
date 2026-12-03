-- ==============================================================================
-- TERRA-FIRE: Predictive Wildfire Intelligence Smart Solution Prototype (TRL 5)
-- PostgreSQL 16 Alpine Relational & Audit Schema (database/init.sql)
-- Port: 5432 | Database: terrafire_db | User: terrafire
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ------------------------------------------------------------------------------
-- 1. monitoring_nodes: Catalog of the 25 Aguascalientes Spatiotemporal Voxels
--    Maps public operational IDs (AGS_VOX_01..25) to Parquet IDs (AGS_V01..25)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS monitoring_nodes (
    voxel_id            VARCHAR(16) PRIMARY KEY,
    dataset_voxel_id    VARCHAR(16) UNIQUE NOT NULL,
    municipality_zone   VARCHAR(80) NOT NULL,
    fuel_type           VARCHAR(64) NOT NULL,
    elevation_m         REAL NOT NULL,
    slope_deg           REAL NOT NULL,
    dist_agri_m         REAL NOT NULL,
    dist_roads_m        REAL NOT NULL,
    historical_fires_2y INTEGER NOT NULL DEFAULT 0,
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    registered_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ------------------------------------------------------------------------------
-- 2. risk_assessments: Transactional Inference & Alert Decision Audit Table
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS risk_assessments (
    assessment_id       UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    voxel_id            VARCHAR(16) NOT NULL REFERENCES monitoring_nodes(voxel_id) ON UPDATE CASCADE,
    telemetry_json      JSONB NOT NULL,
    ignition_prob_mlp   DOUBLE PRECISION NOT NULL CHECK (ignition_prob_mlp >= 0.0 AND ignition_prob_mlp <= 1.0),
    screening_prob_svc  DOUBLE PRECISION NOT NULL CHECK (screening_prob_svc >= 0.0 AND screening_prob_svc <= 1.0),
    alert_tier          VARCHAR(80) NOT NULL,
    cluster_id          SMALLINT NOT NULL CHECK (cluster_id BETWEEN 0 AND 3),
    cluster_name        VARCHAR(120) NOT NULL,
    pc1_score           DOUBLE PRECISION,
    pc2_score           DOUBLE PRECISION,
    pc3_score           DOUBLE PRECISION,
    quadrant_label      VARCHAR(64),
    latency_ms          DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0.0)
);

CREATE INDEX IF NOT EXISTS idx_risk_assessments_created_at ON risk_assessments (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_risk_assessments_voxel_id   ON risk_assessments (voxel_id);
CREATE INDEX IF NOT EXISTS idx_risk_assessments_alert_tier ON risk_assessments (alert_tier);
CREATE INDEX IF NOT EXISTS idx_risk_assessments_cluster_id ON risk_assessments (cluster_id);

-- ------------------------------------------------------------------------------
-- 3. xai_audit_logs: Post-Hoc SHAP & LIME Attribution & Stakeholder Explanations
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS xai_audit_logs (
    log_id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    assessment_id           UUID NOT NULL REFERENCES risk_assessments(assessment_id) ON DELETE CASCADE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    xai_method              VARCHAR(64) NOT NULL DEFAULT 'KernelSHAP+LIME',
    expected_value_phi0     DOUBLE PRECISION NOT NULL,
    additivity_error        DOUBLE PRECISION NOT NULL,
    shap_attributions_json  JSONB NOT NULL,
    lime_attributions_json  JSONB,
    top_positive_driver     VARCHAR(64),
    top_negative_driver     VARCHAR(64),
    explanation_es          TEXT NOT NULL,
    explanation_en          TEXT NOT NULL,
    xai_latency_ms          DOUBLE PRECISION NOT NULL CHECK (xai_latency_ms >= 0.0)
);

CREATE INDEX IF NOT EXISTS idx_xai_audit_assessment_id ON xai_audit_logs (assessment_id);
CREATE INDEX IF NOT EXISTS idx_xai_audit_created_at    ON xai_audit_logs (created_at DESC);

-- ------------------------------------------------------------------------------
-- 4. Operational Audit Views for CONAFOR Command Dashboard
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_audit_history_summary AS
SELECT
    r.assessment_id,
    r.created_at,
    r.voxel_id,
    m.fuel_type,
    r.ignition_prob_mlp,
    r.screening_prob_svc,
    r.alert_tier,
    r.cluster_id,
    r.cluster_name,
    r.latency_ms,
    x.top_positive_driver,
    x.top_negative_driver,
    x.additivity_error,
    x.explanation_es,
    x.explanation_en
FROM risk_assessments r
JOIN monitoring_nodes m ON r.voxel_id = m.voxel_id
LEFT JOIN xai_audit_logs x ON r.assessment_id = x.assessment_id
ORDER BY r.created_at DESC;

-- ------------------------------------------------------------------------------
-- 5. Seed the 25 Verified Aguascalientes Monitoring Nodes (2023-2024 Catalog)
-- ------------------------------------------------------------------------------
INSERT INTO monitoring_nodes (
    voxel_id, dataset_voxel_id, municipality_zone, fuel_type,
    elevation_m, slope_deg, dist_agri_m, dist_roads_m, historical_fires_2y
) VALUES
    ('AGS_VOX_01', 'AGS_V01', 'San Jose de Gracia (Piedemonte)',    'Bosque de Encino',    2420.0, 22.0, 1900.0,  850.0,   6),
    ('AGS_VOX_02', 'AGS_V02', 'Rincon de Romos (Oeste)',            'Matorral Submontano', 2150.0, 14.5, 1200.0,  350.0,   9),
    ('AGS_VOX_03', 'AGS_V03', 'Pabellon de Arteaga (Valle)',        'Pastizal Inducido',   1920.0,  8.0,  450.0,  180.0,  16),
    ('AGS_VOX_04', 'AGS_V04', 'Jesus Maria (Corredor Agricola)',    'Pastizal Inducido',   1860.0,  5.5,  310.0,  120.0,  29),
    ('AGS_VOX_05', 'AGS_V05', 'Asientos (Semidesierto Norte)',      'Matorral Xerofilo',   2040.0, 11.0,  950.0,  410.0,  38),
    ('AGS_VOX_06', 'AGS_V06', 'Sierra Fria (Ladera Norte)',         'Pino-Encino',         2580.0, 26.5, 2400.0, 1100.0,  23),
    ('AGS_VOX_07', 'AGS_V07', 'Calvillo (Sierra del Laurel)',       'Bosque de Encino',    2240.0, 16.0, 1500.0,  480.0,   6),
    ('AGS_VOX_08', 'AGS_V08', 'San Francisco de los Romo',          'Matorral Submontano', 1980.0,  9.5,  600.0,  210.0,  57),
    ('AGS_VOX_09', 'AGS_V09', 'Aguascalientes (Interfaz Este)',     'Pastizal Inducido',   1880.0,  6.0,  280.0,   90.0, 129),
    ('AGS_VOX_10', 'AGS_V10', 'El Llano (Planicie Xerofila)',       'Matorral Xerofilo',   2120.0, 13.5, 1100.0,  520.0,  77),
    ('AGS_VOX_11', 'AGS_V11', 'Sierra Fria (Mesa del Aguila)',      'Bosque de Pino',      2690.0, 29.0, 3100.0, 1400.0,   3),
    ('AGS_VOX_12', 'AGS_V12', 'San Jose de Gracia (Canon Sur)',     'Pino-Encino',         2350.0, 18.0, 1750.0,  620.0,   0),
    ('AGS_VOX_13', 'AGS_V13', 'Tepezala (Lomerio Central)',         'Matorral Submontano', 2010.0, 10.0,  720.0,  240.0,  25),
    ('AGS_VOX_14', 'AGS_V14', 'Aguascalientes (Valle Agricola Sur)','Pastizal Inducido',   1910.0,  6.5,  350.0,  110.0,  98),
    ('AGS_VOX_15', 'AGS_V15', 'Cosio (Transicion Arida)',           'Matorral Xerofilo',   2280.0, 17.5, 1400.0,  680.0,   9),
    ('AGS_VOX_16', 'AGS_V16', 'Sierra Fria (Santuario Cumbre)',     'Bosque de Pino',      2850.0, 33.5, 4800.0, 2100.0,   0),
    ('AGS_VOX_17', 'AGS_V17', 'Sierra Fria (Estacion Meteorol.)',   'Pino-Encino',         2595.0, 21.0, 2200.0,  750.0,   3),
    ('AGS_VOX_18', 'AGS_V18', 'Calvillo (Barranca Encinal)',        'Bosque de Encino',    2140.0, 12.5,  980.0,  380.0,   3),
    ('AGS_VOX_19', 'AGS_V19', 'Aguascalientes (Corredor NOM-015)',  'Pastizal Inducido',   1950.0,  7.0,  420.0,  150.0, 285),
    ('AGS_VOX_20', 'AGS_V20', 'Asientos (Meseta Oriental)',         'Matorral Xerofilo',   2340.0, 19.0, 1650.0,  820.0,   6),
    ('AGS_VOX_21', 'AGS_V21', 'Sierra Fria (Cerro Ardilla)',        'Bosque de Pino',      2920.0, 35.0, 5600.0, 2600.0,   0),
    ('AGS_VOX_22', 'AGS_V22', 'Sierra Fria (Reserva Poniente)',     'Pino-Encino',         2680.0, 24.5, 2900.0, 1200.0,   0),
    ('AGS_VOX_23', 'AGS_V23', 'Calvillo (Loma Alta)',               'Bosque de Encino',    2220.0, 14.0, 1150.0,  450.0,   0),
    ('AGS_VOX_24', 'AGS_V24', 'Jesus Maria (Piedemonte Sur)',       'Matorral Submontano', 1990.0,  8.0,  510.0,  180.0,  27),
    ('AGS_VOX_25', 'AGS_V25', 'El Llano (Frontera Jalisco)',        'Matorral Xerofilo',   2410.0, 20.5, 1850.0,  940.0,  27)
ON CONFLICT (voxel_id) DO NOTHING;
