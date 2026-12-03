# 🧠 TERRA-FIRE: Master Project Memory & Context (`gemini.md`)
> **AI Assistant Reference Manual & Technical Knowledge Base**  
> **Last Updated:** December 2, 2026 | **Project Status:** **TRL 6 Demonstrated (`89.33%`) & Responsible AI Governance `CONDITIONALLY READY` ($G_{\text{score}} = 85.10\%$)** (Data Science Activities 3–10 + Integrative Project III Activities 5–6 + Disruptive Technologies Activity 5 Complete + Obsidian Vault Synced)

---

## 📌 1. Project Identity & Governance
* **Project Name:** **TERRA-FIRE** (Predictive Wildfire Intelligence & Offline Tactical Cartography Engine)
* **Mission:** Transition Mexico's forest fire management from reactive suppression to anticipatory, micro-territorial (10–20 m) mitigation **48 to 72 hours prior to ignition**.
* **Target Users:** 
  1. *Rural ejidatarios & farmers:* Safe agricultural burn advisories (NOM-015-SEMARNAT/AGRICULTURA-2023).
  2. *Community fire brigades:* 100% offline tactical risk cartography and escape route navigation in remote mountain corridors.
  3. *CONAFOR & Civil Protection dispatchers:* Anticipatory territorial resource pre-allocation.
* **Institution:** Universidad Tecnológica El Retoño (UTR) — Aguascalientes, México.
* **Academic Program:** Information Technologies and Digital Innovation Engineering (`LITD9A`).
* **Course:** Data Science & Integrative Project III (Sep–Dec 2026).
* **Advising Professor:** Dr. Sergio Valadez Godínez.
* **Engineering Team:** 
  - Angel Emilio Gutierrez Lozano (ID: 4341)
  - Emiliano Betanzos Valtierra (ID: 4795)

---

## 🏛️ 2. Architectural Ecosystem & Workspace Directories
The project ecosystem is organized across peer directories in `/home/eduardo/Workspaces/`:

```text
Workspaces/
├── TERRA-FIRE/TERRA-FIRE/  # 🛠️ Primary GitHub Code Repository (ETL, EDA, Regression, PCA, Notebooks, Work/)
├── Terra-Fire databases/   # 📦 External Raw Datasets Storage (>72 MB)
└── TerraFire_vault/        # 📚 Obsidian Knowledge Vault & Official Academic Reports
```

### The 4 Decoupled Computing Layers:
1. **Layer 1: Project Repository (GitHub):** Source code (`src/`), executable notebooks (`notebooks/`), metadata dictionaries (`metadata/`), visual analytics (`reports/figures/`), deliverable reports (`Work/`), `.gitignore`, `requirements.txt`, small representative samples (`data/sample/`), and compressed Parquet artifacts (`data/processed/`).
2. **Layer 2: Development Environment (VS Code / Linux Workstation):** Python 3.12+ virtual environment (`.venv`) with pinned scientific dependencies (`pandas`, `pyarrow`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`).
3. **Layer 3: Data Storage:** Heavy raw tables (>72 MB) stored externally in `Terra-Fire databases/` (excluded from Git).
4. **Layer 4: Data Processing:** Vectorized in-memory compute infrastructure (Python + Pandas/PyArrow/Statsmodels/Scikit-Learn) using a **Scaled Data Pipeline** architecture (executing full ETL, descriptive statistics, 12-model regression suites, and 12-to-3 PCA dimensionality reduction in <4.0 s).

---

## 🛰️ 3. Primary Datasets & Ingestion Peculiarities

| Dataset | Provider | Records & Size | Storage Path | Ingestion Peculiarities & Mitigations |
| :--- | :--- | :---: | :--- | :--- |
| **CONAFOR Historical Fires (2012–2025)** | CONAFOR / SEMARNAT | 101,003 rows<br>(18.6 MB `.xlsx`) | `Terra-Fire databases/CONAFOR_Incendios_2012_2025.xlsx` | • Headers contain corrupted non-ASCII accents (`'Ao'`, `'Herbceo'`).<br>• 48 records have positive longitudes (inverted by $\times -1.0$).<br>• 946 null vegetation rows imputed as `'No Especificado'`.<br>• Strata hectares nulls imputed as `0.0` ha. |
| **NASA FIRMS VIIRS S-NPP (2023–2024)** | NASA LANCE / FIRMS | 657,791 rows<br>(52.4 MB `.csv`) | `Terra-Fire databases/NASA_FIRMS_VIIRS_SNPP_*.csv` | • `acq_time` is integer (e.g. `820`); zero-padded to `08:20:00` and concatenated with `acq_date` to form UTC timestamp.<br>• Filtered to Mexico bounding box $[14.0, 33.5]^\circ\text{N}, [-118.5, -86.0]^\circ\text{W}$. |
| **ECMWF ERA5-Land Hourly** | Copernicus C3S | 17,544 rows<br>(0.93 MB `.csv`) | `Terra-Fire databases/ERA5_Land_Hourly_SierraFria_2023_2024.csv` | • **Crucial:** Lines 1–2 contain station metadata; line 3 is blank; table header is at line 4. Must be loaded using `skiprows=3`.<br>• Local time is GMT-6; UTC offset (+6h) added for satellite alignment. |
| **Copernicus DEM (GLO-30)** | ESA / Airbus | 1°x1° Tile<br>(35.4 MB `.tif`) | `Terra-Fire databases/Copernicus_DEM_GLO30_N22_W103.tif` | • 32-bit float elevation values relative to EGM2008.<br>• Used to compute slope ($0^\circ–90^\circ$), aspect, and lapse-rate thermal downscaling. |
| **Copernicus Sentinel-2 MSI L2A** | ESA / Microsoft PC | Scene Item<br>(0.03 MB `.json`) | `Terra-Fire databases/Sentinel2_L2A_STAC_Item_*.json` | • Multispectral surface reflectance metadata (B04 Red, B08 NIR, B11 SWIR-1, B12 SWIR-2).<br>• Precomputed tabular biophysical indices (`ndmi`, `savi`, `nbr`) integrated in the Parquet feature store. |

---

## ⚗️ 4. Mathematical Formulations & Feature Engineering

### 1. Tetens Equation for Vapor Pressure Deficit ($VPD$)
Evaporative atmospheric suction desiccation force:
$$e_s(T) = 0.61078 \exp\left(\frac{17.27 \cdot T}{T + 237.3}\right) \quad [kPa]$$
$$e_a(T_{dew}) = 0.61078 \exp\left(\frac{17.27 \cdot T_{dew}}{T_{dew} + 237.3}\right) \quad [kPa]$$
$$VPD = \max(0.0, e_s(T) - e_a(T_{dew})) \quad [kPa]$$

### 2. Environmental Lapse-Rate Topographic Downscaling
Correcting coarse 9 km reanalysis temperature to microtopographic elevations:
$$T_{downscaled} = T_{ref} + \Gamma \cdot (Z_{DEM} - Z_{ref})$$
Where $\Gamma = -0.0065 \, ^\circ C/m$, $Z_{ref} = 2595$ m (Sierra Fría station elevation).

### 3. Horizontal Wind Vector Decomposition
Resolves 360° circular discontinuity into continuous Euclidean forces:
$$u_{10} = -(ws_{kmh} / 3.6) \cdot \sin(\theta_{rad}) \quad (\text{zonal, west-to-east})$$
$$v_{10} = -(ws_{kmh} / 3.6) \cdot \cos(\theta_{rad}) \quad (\text{meridional, south-to-north})$$

### 4. Biophysical Indices (Sentinel-2 MSI)
- **Normalized Difference Moisture Index (NDMI):** $NDMI = \frac{B08 - B11}{B08 + B11}$ (Canopy water stress proxy).
- **Soil-Adjusted Vegetation Index (SAVI):** $SAVI = \frac{B08 - B04}{B08 + B04 + 0.5} \times 1.5$ (Foliar density adjusted for bright soil).
- **Normalized Burn Ratio (NBR):** $NBR = \frac{B08 - B12}{B08 + B12}$ (Biomass combustibility proxy; pruned in Activity 5 & 6 due to $\text{VIF} > 100$ collinearity with `ndmi`).

---

## 📊 5. Analysis-Ready Dataset (`matrix_v1.parquet`) Specification

* **Path:** `data/processed/terra_fire_spatiotemporal_matrix_v1.parquet` (Immutable; do not modify)
* **Format:** Apache Parquet with Snappy compression (0.30 MB, 92% compression vs CSV).
* **Dimensions:** 18,275 rows $\times$ 22 columns (25 regional monitoring nodes $\times$ 731 continuous days across 2023–2024).
* **Missing Values:** 0 across all 402,050 cells (100% complete).
* **Target Label (`fire_ignition_48h`):** Binary $\{0, 1\}$. Evaluated via spatial buffer ($r \le 0.08^\circ \approx 8.5$ km) and 48–72h forward-looking predictive window ($t+1$ to $t+3$ days).
  - Positive ignition windows: **876** (4.79% class prevalence; imbalance ratio $1 : 19.86$).
  - Negative baseline windows: **17,399** (95.21%).

### Summary Data Dictionary:
`voxel_id` (string), `timestamp` (date), `fire_ignition_48h` (int32), `ndmi` (float32), `savi` (float32), `nbr` (float32), `vpd_max_kpa` (float32), `vpd_72h_max_kpa` (float32), `temp_2m_max_c` (float32), `rh_2m_min_pct` (float32), `wind_u10_mean` (float32), `wind_v10_mean` (float32), `wind_speed_max_kmh` (float32), `soil_moist_mean` (float32), `days_since_rain` (int32), `precip_72h_sum_mm` (float32), `elevation_m` (float32), `slope_deg` (float32), `aspect_rad` (float32), `dist_roads_m` (float32), `dist_agri_m` (float32), `fuel_type` (category).

---

## 🔬 6. Empirical Intelligence, Variable Impact, PCA, Supervised ML, Segmentation, Deep Learning & Explainable AI Reference (Activities 4–10)

### A. Key Group Contrasts (Activity 4 — Data Intelligence Lab)
- **Anthropogenic Proximity Shift:** `dist_agri_m` drops from a baseline mean of $1,650.7\text{ m}$ (median $1,200\text{ m}$) to **$651.6\text{ m}$** (median **$420\text{ m}$**, $\Delta = -60.53\%, p < 10^{-30}$) during ignitions; `dist_roads_m` drops from median $480\text{ m}$ to **$150\text{ m}$** ($\Delta = -62.32\%$).
- **Ecological Combustible Dominance:** *Pastizal Inducido* accounts for **63.58%** of all statewide ignitions (557 / 876 positive events, 15.24% internal fire rate), followed by *Matorral Xerófilo* (**17.92%**, 157 fires) and *Matorral Submontano* (**13.47%**, 118 fires). Pure temperate forests (*Bosque de Pino* & *Encino*) contribute $< 2.1\%$ combined.
- **Thermodynamic Pre-Conditioning:** In ignition windows, `vpd_max_kpa` surges by **+16.38%** (mean $2.21\text{ kPa}$, median $2.09\text{ kPa}$), `temp_2m_max_c` rises by **+11.33%** ($26.29^\circ\text{C}$ vs $23.61^\circ\text{C}$), `rh_2m_min_pct` plunges by **-25.78%** (median **$18.0\%$** vs $26.0\%$), and `ndmi` drops by **-42.50%** ($0.0760$ vs $0.1322$).

### B. Correlation & Regression Benchmark Reference (Activity 5 — Variable Impact Analysis)
1. **Top Target Correlations with `fire_ignition_48h` ($N = 18,275$):**
   - `dist_agri_m`: Pearson $r = -0.1619$, Spearman $\rho = -0.2155$ ($p = 6.36 \times 10^{-191}$, Cohen's $d = -0.993$)
   - `slope_deg`: Pearson $r = -0.1891$, Spearman $\rho = -0.2109$ ($p = 7.83 \times 10^{-183}$, Confounded)
   - `elevation_m`: Pearson $r = -0.1866$, Spearman $\rho = -0.2070$ ($p = 5.20 \times 10^{-176}$, Confounded)
   - `dist_roads_m`: Pearson $r = -0.1519$, Spearman $\rho = -0.2063$ ($p = 7.89 \times 10^{-175}$, Cohen's $d = -0.922$)
   - `temp_2m_max_c`: Pearson $r = +0.1325$, Spearman $\rho = +0.1281$ ($p = 2.09 \times 10^{-72}$, Cohen's $d = +0.648$)
   - `rh_2m_min_pct`: Pearson $r = -0.0992$, Spearman $\rho = -0.1035$ ($p = 9.62 \times 10^{-45}$, Cohen's $d = -0.507$)
   - `soil_moist_mean`: Pearson $r = -0.0936$, Spearman $\rho = -0.0941$ ($p = 3.20 \times 10^{-37}$, Cohen's $d = -0.475$)
   - `vpd_max_kpa`: Pearson $r = +0.0853$, Spearman $\rho = +0.0857$ ($p = 3.57 \times 10^{-31}$, Cohen's $d = +0.396$)
   - `ndmi`: Pearson $r = -0.0673$, Spearman $\rho = -0.0702$ ($p = 2.18 \times 10^{-21}$, Cohen's $d = -0.331$)
   - `wind_v10_mean`: Pearson $r = -0.0037$, Spearman $\rho = +0.0007$ ($p = 0.621$, **Statistically Non-Significant Noise**)

2. **Validated OLS Regression Equations (`statsmodels.api.OLS`):**
   - **M1 (RH $\to$ VPD):** $\widehat{VPD}_{max} = 3.0514 - 0.03929 \cdot RH_{min}$ ($R^2 = 0.6802, t = -197.13$)
   - **M2 (Temp $\to$ VPD):** $\widehat{VPD}_{max} = -1.4209 + 0.14033 \cdot T_{max}$ ($R^2 = 0.6058, t = +167.56$)
   - **M3 (VPD $\to$ Soil Moisture):** $\hat{\theta}_{soil} = 0.3852 - 0.07682 \cdot VPD_{max}$ ($R^2 = 0.5240, t = -141.83$)
   - **M4 (Soil Moisture $\to$ NDMI):** $\widehat{NDMI} = -0.1767 + 1.28466 \cdot \theta_{soil}$ ($R^2 = 0.3528, t = +99.80$)
   - **M5 (Orographic Lapse Rate):** $\hat{T}_{max} = 38.4385 - 0.00650 \cdot Z_{elev}$ ($R^2 = 0.2155, t = -70.84$, recovers exact $\Gamma = -6.50^\circ\text{C/km}$)
   - **M6 (Valley Spatial Confounding):** $\widehat{\text{Dist}}_{agri} = -7580.90 + 4.06179 \cdot Z_{elev}$ ($R^2 = 0.9000, r = +0.9487, t = +405.51$)
   - **M9–M12 (20-Quantile Binned Ignition Probability % Regressions):**
     - `temp_2m_max_c`: $\hat{P}_{ign}(\%) = -10.6620 + 0.65092 \cdot T_{max}$ ($R^2 = 0.8930, p = 3.59 \times 10^{-10}$)
     - `rh_2m_min_pct`: $\hat{P}_{ign}(\%) = 8.5265 - 0.12904 \cdot RH_{min}$ ($R^2 = 0.8232, p = 3.41 \times 10^{-8}$)
     - `vpd_max_kpa`: $\hat{P}_{ign}(\%) = 0.3326 + 2.33775 \cdot VPD_{max}$ ($R^2 = 0.7816, p = 2.34 \times 10^{-7}$)
     - `soil_moist_mean`: $\hat{P}_{ign}(\%) = 10.5973 - 24.33603 \cdot \theta_{soil}$ ($R^2 = 0.7803, p = 2.47 \times 10^{-7}$)

3. **Variable Impact Classification & Feature Pruning Rules for Future Activities:**
   - **High Impact (7 Quantitative + 1 Categorical — Primary Modeling Core):** `dist_agri_m`, `dist_roads_m`, `temp_2m_max_c`, `rh_2m_min_pct`, `soil_moist_mean`, `vpd_max_kpa`, `ndmi`, and `fuel_type`.
   - **Medium Impact (6 — Include with Spatial Blocking / Non-Linear Trees):** `slope_deg`, `elevation_m`, `vpd_72h_max_kpa`, `precip_72h_sum_mm`, `days_since_rain`, `savi`.
   - **Low Impact / Prune Candidates (5):**
     - *Prune `nbr`:* Extreme spectral multicollinearity with `ndmi` ($r = +0.9833, R^2 = 0.9668, \text{VIF} > 100$).
     - *Prune `wind_v10_mean`:* Non-significant relationship with ignition ($p = 0.621$, 95% CI crosses zero).
     - *Transform `aspect_rad`:* Convert circular radians to solar southness $-\cos(\text{aspect\_rad})$.
     - *Reserve `wind_speed_max_kmh` & `wind_u10_mean`:* Use for post-ignition spread modeling rather than pre-ignition probability.

### C. Principal Component Analysis & Pattern Discovery Reference (Activity 6 — Pattern Discovery Challenge)
1. **Unified 12-to-3 Spatiotemporal PCA Dimensionality Reduction (`StandardScaler` + `PCA(n_components=3)`):**
   - **Explicit Dimensionality Reduction ($12 \to 3\text{ Orthogonal Components}$):** Following exploratory Scree Plot inspection (`pca_exploratory = PCA()`), the definitive reduction model `pca_reduced = PCA(n_components=3)` truncates the 12 standardized High & Medium-Impact variables into the reduced DataFrame `X_pca_reduced` of exact dimensions **$18,275 \times 3$ (`['PC1', 'PC2', 'PC3']`)**, achieving a **75.0% reduction in dimensionality while retaining 87.87% of total variance** ($\text{VIF} = 1.000$) under the Kaiser Criterion ($\lambda_k \ge 1.0$), while pruning `PC4` through `PC12` ($\lambda_4 = 0.6421 < 1.0$, $12.13\%$ discarded residual variance).
   - **Methodological Transparency on Conditional "When Applicable" Image Sections:** Because `terra_fire_spatiotemporal_matrix_v1.parquet` is a tabular spatiotemporal dataset where biophysical (`ndmi`) and topographic (`elevation_m`, `slope_deg`) indices are precomputed continuous numerical columns (and `nbr` was pruned in Activity 5 due to $\text{VIF} > 100$), conditional computer-vision / raw image-processing sections do not apply, maintaining a single unified, rigorous 12-to-3 PCA.
   - **$\text{PC1}$ ($\lambda_1 = 4.8918, 40.76\%$ variance):** *Atmospheric-Edaphic Desiccation & Drought Stress Continuum* (`vpd_max_kpa` $+0.3900$, `vpd_72h_max_kpa` $+0.3685$, `temp_2m_max_c` $+0.3304$, `days_since_rain` $+0.3033$ vs. `rh_2m_min_pct` $-0.3896$, `soil_moist_mean` $-0.3829$). Separates ignitions with $t = +24.02, p = 3.82 \times 10^{-101}$, Cohen's $d = +0.760$.
   - **$\text{PC2}$ ($\lambda_2 = 4.0088, 33.41\%$ variance):** *Orographic Altitude vs. Anthropogenic Agricultural Valley Interface* (`slope_deg` $+0.4592$, `dist_agri_m` $+0.4587$, `elevation_m` $+0.4560$, `dist_roads_m` $+0.4558$). Separates ignitions with $t = -29.05, p = 4.93 \times 10^{-140}$, Cohen's $d = -0.738$.
   - **$\text{PC3}$ ($\lambda_3 = 1.6440, 13.70\%$ variance):** *Vegetative Canopy Phenology & Warm Monsoon Hydration Regime* (`ndmi` $+0.6389$, `temp_2m_max_c` $+0.4598$, `vpd_72h_max_kpa` $+0.3409$, `precip_72h_sum_mm` $+0.3325$).
2. **Hidden Patterns & Separation Zones Discovered (`fig21`–`fig27`, Tables 1–7):**
   - **Quadrant IV Pyro-Anthropogenic Convergence ($\text{PC1} > 0 \land \text{PC2} \le 0$):** Contains $28.50\%$ of observations ($5,208\text{ rows}$) but captures **68.61% of all wildfires ($601 / 876$)** at an **11.54% ignition rate** ($28.1\times$ higher than Quadrant II's $0.41\%$).
   - **Extreme Pyro-Anthropogenic Apex ($\text{PC1} > +2.5 \land \text{PC2} < -1.0, N = 604$):** Reaches a **23.34% wildfire ignition rate** ($141\text{ fires}$, $56.9\times$ Quadrant II).
   - **Composite Latent Super-Feature ($\text{Pyro\_PC\_Index} = \text{PC1} - \text{PC2}$):** Achieves Cohen's $d = +1.0586$ ($t = +35.80, p = 1.29 \times 10^{-195}$).
   - **Hotelling's $T^2$ & Q-Residual Outliers (`fig27`):** Top 1% outliers ($T^2 > 10.96, Q > 8.75$) are high-altitude convective monsoon deluges (`precip_72h_sum_mm` up to $77.7\text{ mm}$, $0.00\%$ fire rate).

### D. Supervised Machine Learning Benchmark Reference (Activity 7 — Machine Learning Challenge)
1. **Leakage-Free 80/20 Stratified Partition (`random_state=42`):**
   - Training Set: $N_{\text{train}} = 14,620$ ($701$ ignitions, $4.79\%$ prevalence). Testing Set: $N_{\text{test}} = 3,655$ ($175$ ignitions, $4.79\%$ prevalence). `StandardScaler` and `PCA(n_components=3)` fitted strictly on `X_train`.
2. **Orthogonal PCA ($p=3$) Rescues Generative Naive Bayes (`GaussianNB`):**
   - In 12D raw space ($\text{Max VIF} = 80.05$), collinearity inflates `GaussianNB` Brier error to $0.2212$ ($\text{PR-AUC} = 0.1269, \text{F1} = 0.2245$). Projecting to `PC1–PC3` ($\text{VIF} = 1.00$) cuts Brier error by **80.5% ($0.2212 \to 0.0430$)**, boosts $\text{PR-AUC}$ by **+25.2% ($0.1589$)**, and lifts $\text{F1-Score}$ by **+18.3% ($0.2655$)**.
3. **Selected Best Overall Predictive Model (`MLPClassifier` $64 \times 32$ ReLU) & Screening Companion (`SVC` RBF):**
   - **3D PCA Subspace (`PC1, PC2, PC3`):** `MLPClassifier` achieves **Test $\text{ROC-AUC} = 0.8205$ ($5\text{-Fold CV } 0.8201 \pm 0.0158$), $\text{PR-AUC} = 0.1715$ ($3.58\times$ lift), $\text{Accuracy} = 89.22\%$** ($1.39\text{ ms}$ test inference). `SVC (RBF, class_weight='balanced')` achieves **Test $\text{ROC-AUC} = 0.8110$, $\text{Brier Score} = 0.0427$, F1-Calibrated Recall $= 61.14\%$, and Balanced Hyperplane Recall $= 77.71\%$**.
   - **12D Standardized Physical Space (`X_12`):** `MLPClassifier` exploits the residual $12.13\%$ micro-territorial variance (`dist_agri_m`, `dist_roads_m`) to reach **Test $\text{ROC-AUC} = 0.9049$ ($5\text{-Fold CV } 0.8946 \pm 0.0166$), $\text{PR-AUC} = 0.2839$ ($5.93\times$ lift), $\text{F1-Score} = 0.3974$, $\text{Precision} = 32.16\%$, $\text{Recall} = 52.00\%$ ($59.43\%$ at $\tau=0.50$), and $\text{Accuracy} = 92.45\%$** ($3.00\text{ ms}$ inference, $147.2\text{ KB}$ artifact in `models/mlp_ann_model.pkl`). `SVC (RBF)` achieves the lowest **$\text{Brier Score} = 0.0415$** and peak **Screening Recall $= 79.43\%$** (`models/svm_rbf_model.pkl`).

### E. Unsupervised Intelligent Segmentation Reference (Activity 8 — Intelligent Segmentation Lab)
1. **Orthogonal 3D PCA K-Means Configuration (`KMeans(n_clusters=4, init='k-means++', n_init=20, max_iter=300, random_state=42)`):**
   - Strictly excludes `fire_ignition_48h` during clustering. Clustering in 3D orthogonal PCA space (`['PC1', 'PC2', 'PC3']`, $87.87\%$ variance, $\text{VIF} = 1.00$) eliminates 12D collinear Euclidean distance distortion ($\text{Max VIF} = 80.10$), lifting Silhouette Score across all $K \in \{2..8\}$ by $+13.2\%$ to $+28.9\%$ (**$+21.7\%$ at $K^*=4$: $0.2496 \to 0.3039$**).
   - **Optimal Cluster Count ($K^* = 4$):** Selected via Elbow inflection ($\text{WCSS} = 73,645.77$, explaining **$61.78\%$** of 3D variance before marginal WCSS drops flatten by $>54\%$ at $K=5$), **Mean Silhouette Score $= 0.3039$** ($97.18\%$ positive sample silhouettes), **global minimum Davies-Bouldin Index ($1.0474$)**, and **global maximum Calinski-Harabasz Index ($9,844.88$)**. Unlocks `PC3` (*Canopy Phenology & Monsoon*) which $K=3$ leaves near zero.
2. **The 4 Discovered Pyro-Climatic & Territorial Regimes (`models/kmeans_segmentation_model.pkl`, `fig34`–`fig37`):**
   - **Cluster 0 (*Dormant Cured-Biomass Agricultural Valley*, $N = 5,815 [31.82\%]$):** Centroid $\boldsymbol{\mu}_0 = (+0.262, -0.602, -1.186)$, $\bar{s}_0 = 0.3373$. Lowest foliar moisture (`ndmi` $= -0.007, Z = -0.77$), cool-dry winter/early-spring weather ($22.17^\circ\text{C}$, $\text{RH} = 26.09\%$, $\text{VPD} = 1.66\text{ kPa}$), close agricultural/road proximity ($\text{Dist}_{\text{agri}} = 1,060.5\text{ m}$). Post-hoc wildfire hazard: **$5.86\%$ ($341$ fires, $38.93\%$ of all fires, $1.22\times$ lift)** — driven by cured grasses and *NOM-015* winter/spring agricultural burns (`Nov–Feb`).
   - **Cluster 1 (*High-Altitude Sierra Fría Forest Sanctuary*, $N = 3,042 [16.65\%]$):** Centroid $\boldsymbol{\mu}_1 = (-1.336, +3.300, +0.002)$, $\bar{s}_1 = 0.2521$. Highest elevation ($2,765.6\text{ m}$), steep canyons ($30.34^\circ$), remote from agriculture ($3,967.9\text{ m}$) and roads ($1,775.2\text{ m}$), cool microclimate ($20.04^\circ\text{C}$), and **$100.0\%$ temperate forest** (*Bosque de Pino* $67.65\%$, *Pino-Encino* $32.35\%$). Post-hoc wildfire hazard: **$0.66\%$ ($20$ fires, $2.28\%$ of all fires, $0.14\times$ lift)**.
   - **Cluster 2 (*Extreme Heatwave & Drought Desiccation Apex*, $N = 4,695 [25.69\%]$):** Centroid $\boldsymbol{\mu}_2 = (+2.662, +0.106, +0.681)$, $\bar{s}_2 = 0.2883$. Peak temperature ($28.62^\circ\text{C}$), extreme atmospheric suction ($\text{VPD}_{\max} = 2.89\text{ kPa}, \text{VPD}_{72\text{h}} = 3.05\text{ kPa}$), minimum RH ($13.54\%$), depleted soil moisture ($0.158\text{ m}^3/\text{m}^3$), and $34.7$ rainless days (`Mar–Jun`). Post-hoc wildfire hazard: **$8.26\%$ ($388$ fires, $44.29\%$ of all fires, $1.72\times$ lift, $12.57\times$ higher than Cluster 1)**. Together, **Clusters 2 and 0 capture $83.22\%$ of all regional wildfires ($729 / 876$)**.
   - **Cluster 3 (*Warm Monsoon Hydrated & Green-Up Valley*, $N = 4,723 [25.84\%]$):** Centroid $\boldsymbol{\mu}_3 = (-2.109, -1.487, +0.782)$, $\bar{s}_3 = 0.3114$. Active summer monsoon rainfall ($\text{Precip}_{72\text{h}} = 14.46\text{ mm}$, $0.8\text{ d}$ since rain), high RH ($48.69\%$), saturated soil ($0.342\text{ m}^3/\text{m}^3$), and peak canopy greenness (`ndmi` $= +0.323$) (`Jul–Oct`). Suppresses valley wildfire hazard by $67.5\%$ relative to Cluster 2 (**$2.69\%$ hazard, $127$ fires, $14.50\%$ share**).

### F. Deep Learning Innovation Reference (Activity 9 — Deep Learning Innovation Lab)
1. **Leakage-Free Experimental Continuity (`PyTorch 2.15.0+cpu`, `RANDOM_STATE = 42`):**
   - Preserves the exact Activity 7 80/20 stratified split ($14,620$ Train $\to 12,427$ Inner Train [$596$ fires] + $2,193$ Validation [$105$ fires]; $3,655$ untouched Holdout Test [$175$ fires]). `StandardScaler` and `PCA(n_components=3)` fitted strictly on `X_train`. Trained via **Focal-Weighted BCE Loss** (`pos_weight = 5.0`, $\gamma = 1.0$) + **AdamW** (`weight_decay = 1e-4`) + **CosineAnnealingLR** + Early Stopping (`patience = 18`).
2. **Model DL-1 (`DeepWildfireDNN` — Static 4-Layer Residual/Regularized MLP, $\mathbb{R}^{12} \to 128 \to 64 \to 32 \to 16 \to 1$):**
   - **Parameters & Footprint:** $23,265$ trainable params (`models/deep_dnn_model.pt`, $200.9\text{ KB}$ including PCA 3D variant), CPU Train `33.71 s` (Best Ep `99`), Holdout Batch Inf `8.88 ms` (`2.43 µs/sample`).
   - **Holdout Test Performance (`Orig 12D`):** **$\text{ROC-AUC} = 0.8871$**, **$\text{PR-AUC} = 0.2666$ ($5.57\times$ lift)**, $\text{Brier} = 0.0752$; at $\tau = 0.500$: $\text{Acc} = 90.15\%$, $\text{Prec} = 25.59\%$, $\text{Rec} = 55.43\%$, $\text{F1} = 0.3502$; at $\tau^* = 0.605$: $\text{Acc} = 93.87\%$, $\text{Prec} = 34.97\%$, $\text{Rec} = 32.57\%$, $\text{F1} = 0.3373$; Latent PC1 Cohen's $d = +1.0841$.
   - **PCA 3D Benchmark (`DL-1b`, $22,113$ params, Best Ep `53`, `20.03 s`):** $\text{ROC-AUC} = 0.8256$ (beats Act. 7 MLP PCA 3D `0.8205`), $\text{PR-AUC} = 0.1859$ ($+8.4\%$ vs. `0.1715`), $\text{Acc} = 92.80\%$, $\text{F1} = 0.2633$.
   - **Key Finding:** Confirming Grinsztajn et al. (2022), deeper static dense layers alone do not surpass Activity 7's compact `MLPClassifier (64×32, 2,945 params, ROC-AUC = 0.9049)` on 12D daily snapshots.
3. **Model DL-2 (`TemporalWildfire1DCNN` — Spatiotemporal 1D-CNN, Causal 7-Day × 12D Sequences):**
   - **Architecture & Footprint:** `Conv1d(12→64→64[skip]→32, k=3) + BatchNorm1d + ReLU + GlobalMaxPool1d + Dense(32→16→1)`, $21,793$ trainable params (`models/temporal_1d_cnn_model.pt`, **$97.1\text{ KB}$**), CPU Train `55.35 s` (Best Ep `100`), Holdout Batch Inf **$16.17\text{ ms}$ (`4.42 µs/sample`, $100\times$ faster than `SVC RBF`)**.
   - **Holdout Test Performance (`N = 3,655`, Decisive Benchmark Winner):** **$\text{ROC-AUC} = 0.9296$ ($+2.47\text{ pts}$ vs. Act. 7 MLP `0.9049`)**, **$\text{PR-AUC} = 0.3495$ ($+23.1\%$ relative lift vs. `0.2839`; $7.30\times$ prevalence lift)**, $\text{Brier} = 0.0621$; at balanced $\tau = 0.500$: **$\text{Acc} = 90.23\%$, $\text{Prec} = 29.96\%$, $\text{Rec} = 77.71\%$ ($136/175$ fires; $-53.6\%$ FN reduction vs. calibrated Act. 7 MLP), $\text{F1} = 0.4324$ ($+8.8\%$ relative)**; at $\tau^* = 0.615$: $\text{Acc} = 93.73\%$, $\text{Prec} = 36.36\%$, $\text{Rec} = 41.14\%$, $\text{F1} = 0.3861$; at $\tau_{\text{sens}} = 0.454$: **Screening Recall $= 82.29\%$ ($144/175$ fires)**. Latent PC1 Cohen's $d = +1.3487$ ($+27.4\%$ vs. Act. 6 PCA).
4. **Auxiliary Chronological Block Audit (`cutoff_date = 2024-08-07`, zero adjacent-day overlap, `N_test = 3,675`):**
   - `DL-1 (Deep DNN)`: $\text{ROC-AUC} = 0.8600$, $\text{PR-AUC} = 0.3063$, $\text{F1} = 0.3582$. `DL-2 (1D-CNN)`: $\text{ROC-AUC} = 0.8459$, $\text{PR-AUC} = 0.2179$, $\text{Brier} = 0.0556$. Confirms multi-year (2015–2025) historical expansion is required before TRL 7 field deployment.
5. **Formal Innovation Classification:** **`DEEP LEARNING RECOMMENDED`** (Hybrid Temporal 1D-CNN core + Activity 7 MLP cold-start fallback; `fig38`–`fig40`, `Work/Activity 9. Deep Learning Innovation Lab.docx` with 518 native `<m:oMath>` equations).

### G. Explainable AI Reference (Activity 10 — Explainable AI Workshop)
1. **Strict Zero-Retraining Post-Hoc Protocol (`shap 0.54.1`, `lime`, `RANDOM_STATE = 42`):**
   - Loads frozen Activity 7 **`MLPClassifier (64×32 ReLU, 12D)`** (`models/mlp_ann_model.pkl`, $2,945$ params, verified Holdout Test $\text{ROC-AUC} = 0.9049$, $\text{PR-AUC} = 0.2839$, $\text{F1} = 0.3974$, $\text{Accuracy} = 92.45\%$ at $\tau^* = 0.615$) and its persisted `StandardScaler` strictly read-only on the exact 80/20 stratified split ($14,620 / 3,655$). Cross-referenced read-only with 3D PCA MLP ($\text{ROC-AUC} = 0.8205$), Activity 8 `KMeans (K*=4)`, and Activity 9 `DeepWildfireDNN`.
2. **Global SHAP Ranking (`shap.KernelExplainer`, $K = 50$ `shap.kmeans` background, $\phi_0 = 0.15341$, $N_{\text{SHAP}} = 300$, max additivity error $= 2.16 \times 10^{-15}$):**
   - **#1 `dist_agri_m`:** $\mathbb{E}[|\phi|] = 0.1050$ ($22.15\%, \rho(x,\phi) = -0.960$, sharp $< 1,000\text{ m}$ risk hinge).
   - **#2 `dist_roads_m`:** $\mathbb{E}[|\phi|] = 0.0901$ ($19.02\%, \rho(x,\phi) = +0.573$ — collinear suppressor counterbalance to `dist_agri_m` under $\text{VIF} > 40$).
   - **#3 `elevation_m`:** $\mathbb{E}[|\phi|] = 0.0622$ ($13.12\%, \rho = -0.524$); **#4 `slope_deg`:** $0.0400$ ($8.44\%$, non-linear).
   - **#5 `soil_moist_mean` (#1 Dynamic Weather Driver):** $\mathbb{E}[|\phi|] = 0.0366$ ($7.73\%, \rho = -0.753$; suppresses monsoon Cluster 3 by $-0.041$).
   - **#6–#12:** `days_since_rain` ($0.0333, 7.03\%$), `vpd_72h_max_kpa` ($0.0209, 4.41\%$), `ndmi` ($0.0201, 4.24\%, \rho = -0.274$), `vpd_max_kpa` ($0.0198, 4.18\%, \rho = +0.529$), `rh_2m_min_pct` ($0.0183, 3.85\%, \rho = -0.567$), `temp_2m_max_c` ($0.0176, 3.71\%, \rho = +0.398$), `precip_72h_sum_mm` ($0.0099, 2.10\%$).
   - **Exact 3D PCA MLP SHAP ($2^3 = 8$ coalitions, $\text{VIF} = 1.00$):** Completely eliminates collinear sign-inversion: `PC2` ($0.1111, \rho = -0.919$), `PC1` ($0.0986, \rho = +0.958$), `PC3` ($0.0272, \rho = -0.818$).
3. **Local LIME 4-Case Audit (`LimeTabularExplainer`, instance-centered continuous sampling, `kernel_width = 1.5`, $5,000$ perturbations):**
   - **Case 1 (Rep. TP — `AGS_V14 @ 2023-06-03`, C2, $y=1, \hat{p}=0.9675$):** Top LIME drivers `dist_agri_m` ($+0.163$), `soil_moist_mean` ($+0.070$), `vpd_max_kpa` ($+0.052$), `temp_2m_max_c` ($+0.024$); $R^2 = 0.211$, local $\rho_{\text{SHAP}} = +0.448$.
   - **Case 2 (Rep. TN — `AGS_V16 @ 2024-10-28`, C1 Sierra Fría, $y=0, \hat{p} \approx 0.0000$):** `dist_agri_m` ($-0.113$), `slope_deg` ($-0.038$), `elevation_m` ($-0.031$); `5/5` top-5 overlap, local $\rho_{\text{SHAP}} = +0.893$ ($p = 9.1 \times 10^{-5}$).
   - **Case 3 (Critical FP — `AGS_V19 @ 2023-06-20`, C2, $y=0, \hat{p}=0.9846$):** Extreme unsparked fire weather ($34.3^\circ\text{C}, 9\%$ RH, $3.87\text{ kPa}$ VPD, `dist_agri = 420 m`), proving physically valid flammability alert; local $\rho_{\text{SHAP}} = +0.715$.
   - **Case 4 (Critical FN — `AGS_V14 @ 2023-01-01`, C0 Cured Valley, $y=1, \hat{p}=0.4152 < \tau^*=0.615$):** `dist_agri_m` ($+0.186$), `slope_deg` ($+0.078$), `ndmi = -0.062` ($+0.022$) vs. cool winter `vpd_max_kpa = 1.07 kPa` (SHAP $-0.101$); $R^2 = 0.345$, local $\rho_{\text{SHAP}} = +0.813$.
4. **Cross-Method Consistency & Formal Recommendation (`models/activity10_xai_summary.json`, `Work/activity10_xai_summary.json`, `fig41`–`fig44`):**
   - **Global SHAP vs. Aggregated LIME ($N = 60$):** Spearman **$\rho = 0.9091$ ($p = 4.19 \times 10^{-5}$)**, Kendall **$\tau = 0.7576$ ($p = 2.40 \times 10^{-4}$)**; Matched-Sample $\rho = 0.8671$; SHAP vs. Act. 7 PermImp **$\rho = 0.9091$**; Act. 7 MLP vs. Act. 9 `DeepWildfireDNN` **$\rho = 0.7552$ ($p = 0.0045$)**; Median local signed SHAP–LIME $\rho = +0.7303$; Mean LIME $R^2 = 0.2858$.
   - **Formal Classification:** **`EXPLAINABLE AND READY`** (with 2 governance guardrails: aggregate collinear spatial SHAP $\phi_{\text{dist\_agri}} + \phi_{\text{dist\_roads}}$ in field UIs, and enable Cluster 0 Winter Cured-Biomass Advisory Watch $\hat{p} \ge 0.35$ when `NDMI < 0`).

---

## 💻 7. Quick Execution & Command Reference

### Python Environment Setup
```bash
cd TERRA-FIRE
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run Standalone Analytical, Machine Learning & Deep Learning Engines
```bash
# Activity 3: Full ETL Pipeline & 7-Gate QA Validation
python -m src.pipeline

# Activity 4: Descriptive Statistics & Visual Dashboards (fig01 - fig12)
python src/data_intelligence_analysis.py

# Activity 5: Correlation, OLS Regressions, VIF & Impact Ranking (fig13 - fig20)
python src/variable_impact_analysis.py

# Activity 6: Multivariate PCA (12 -> 3 Dimensions) & Pattern Discovery (fig21 - fig27)
python src/pattern_discovery_challenge.py

# Activity 7: Supervised ML Classification (Naive Bayes, SVM, MLP) & Evaluation (fig28 - fig33)
python src/machine_learning_challenge.py

# Activity 8: Unsupervised K-Means Intelligent Segmentation & Centroid Cartography (fig34 - fig37)
python src/intelligent_segmentation_lab.py

# Activity 9: PyTorch Deep Learning Innovation Lab (DL-1 DNN & DL-2 Temporal 1D-CNN, fig38 - fig40)
python src/deep_learning_innovation_lab.py

# Activity 9: Build & XML-Verify Native OMML Word Report (Work/Activity 9. Deep Learning Innovation Lab.docx)
python src/build_activity9_docx.py

# Activity 10: Explainable AI Workshop (Global & Local SHAP + LIME, Zero Retraining, fig41 - fig44)
python Work/explainable_ai_workshop.py
python src/build_activity10_notebook.py
python src/build_activity10_docx.py

# Integrative Project III — Activity 5: TRL 5 Smart Solution Prototype Demo & Native OMML DOCX
python src/prototype_demo_runner.py
python src/build_activity5_docx.py

# Integrative Project III — Activity 6: TRL 6 Pilot Validation Runner (25 Nodes, N=12 SUS/TAM, fig49 - fig52) & Native OMML DOCX
python src/pilot_validation_runner.py
python src/build_activity6_docx.py

# Disruptive Technologies — Activity 5: Responsible AI Governance Audit (Fairness, PSI Drift, SHA-256, Risk Register, fig53 - fig56) & Native OMML DOCX
python src/governance_audit_runner.py
python src/build_activity5_governance_docx.py
```

### Launch Interactive Notebooks
```bash
jupyter lab notebooks/data_engineering_lab.ipynb
jupyter lab notebooks/data_intelligence_lab.ipynb
jupyter lab notebooks/variable_impact_analysis.ipynb
jupyter lab notebooks/pattern_discovery_challenge.ipynb
jupyter lab notebooks/machine_learning_challenge.ipynb
jupyter lab notebooks/intelligent_segmentation_lab.ipynb
jupyter lab notebooks/deep_learning_innovation_lab.ipynb
jupyter lab Work/explainable_ai_workshop.ipynb
```

---

## 🗺️ 8. Project Roadmap & Upcoming Steps
1. **Activity 3 (Completed):** Data Engineering Lab — ETL pipeline, Parquet Feature Store, and 7-gate validation suite (**READY FOR ANALYSIS**).
2. **Activity 4 (Completed):** Data Intelligence Lab — Central tendency, dispersion, Welch's $t$-tests, and 12 visual dashboards (**READY FOR ADVANCED ANALYSIS**).
3. **Activity 5 (Completed):** Variable Impact Analysis — Pearson/Spearman correlations, 12 OLS regressions, VIF multicollinearity diagnostics, confounding proof, and Variable Impact Ranking (**READY FOR PATTERN DISCOVERY**).
4. **Activity 6 (Completed):** Pattern Discovery Challenge — Unified 12-to-3 Spatiotemporal PCA (`PCA(n_components=3)` retaining $87.87\%$ variance in `['PC1', 'PC2', 'PC3']`), Quadrant IV discovery ($68.61\%$ of fires), seasonal hysteresis loop, and Hotelling's $T^2$ outlier diagnostics (`fig21`–`fig27`, **READY FOR SEGMENTATION**).
5. **Activity 7 (Completed):** Machine Learning Challenge — Leakage-free 80/20 supervised classification (`GaussianNB`, `SVC` RBF, `MLPClassifier` $64 \times 32$) across PCA 3D and Original 12D (`MLP` Test $\text{ROC-AUC} = 0.8205$ in 3D / $0.9049$ in 12D; `SVC` Balanced Recall $= 77.71\%$ in 3D / $79.43\%$ in 12D), serialized models in `models/*.pkl`, and decision boundary cartography (`fig28`–`fig33`, **READY FOR MODEL VALIDATION**).
6. **Activity 8 (Completed):** Intelligent Segmentation Lab — Unsupervised $K$-Means (`K*=4`, `init='k-means++'`) in the 3D Orthogonal PCA Subspace ($\text{WCSS} = 73,645.77, 61.78\%$ variance explained, $\text{Silhouette} = 0.3039 [+21.7\%\text{ vs. 12D}], \text{DBI} = 1.0474$), uncovering 4 pyro-climatic regimes where Cluster 2 ($8.26\%$ hazard) and Cluster 0 ($5.86\%$ hazard) capture $83.22\%$ of all regional wildfires (`models/kmeans_segmentation_model.pkl`, `fig34`–`fig37`, **READY FOR ADVANCED ANALYTICS**).
7. **Activity 9 (Completed):** Deep Learning Innovation Lab — Deterministic PyTorch Deep Residual DNN (`DL-1`, $\text{ROC-AUC} = 0.8871$) & Spatiotemporal 1D-CNN (`DL-2`, causal 7-day × 12D, Test $\text{ROC-AUC} = 0.9296$, $\text{PR-AUC} = 0.3495 [+23.1\%]$, $\text{F1} = 0.4324$, Screening Recall $= 82.29\%$, $97.1\text{ KB}$, $16.17\text{ ms}$ CPU inference), serialized `.pt` checkpoints, dashboards (`fig38`–`fig40`), and native OMML Word document (**`DEEP LEARNING RECOMMENDED`**).
8. **Activity 10 (Completed):** Explainable AI Workshop — Strictly read-only post-hoc SHAP & LIME transparency audit of frozen Activity 7 `MLPClassifier (64×32, 12D)` ($\max|\text{err}| = 2.16 \times 10^{-15}$, Global SHAP vs. LIME Spearman $\rho = 0.9091$, 4-case TP/TN/FP/FN audit, regime-conditioned trust heatmap across Clusters 0–3, dashboards `fig41`–`fig44`, executed notebook, and native OMML Word deliverable in `Work/`, **`EXPLAINABLE AND READY`**).
9. **Integrative Project III — Activity 5 (Completed — TRL 5):** Smart Solution Prototype — Integrated 5-container Docker Compose microservices architecture (`frontend:8501` upgraded to single-screen **PyDeck WebGL Aguascalientes Tactical Geospatial Heatmap UI** with 509-point clipped IDW interpolation + plain-Spanish XAI cards + collapsible technical expander, `backend:8000`, `prediction:8001`, `explainability:8002`, `database:5432` on `terrafire_net`) loading frozen validated artifacts read-only (`:ro`). Verified across 4 real end-to-end scenarios ($L_{\text{pred}} = 1.4\text{–}2.1\text{ ms}$, $L_{\text{xai}} = 11.2\text{–}16.1\text{ ms}$, SHAP additivity error $\le 1.11 \times 10^{-16}$, Cluster 0 winter guardrail rescuing Scenario 3 into `STAGE 1: YELLOW WATCH`, PostgreSQL `init.sql` 25-voxel schema `PASS`, `docker compose config` validated), `docs/` guides, `fig45`–`fig48`, and native OMML Word report (`Work/Activity 5. Smart Solution Prototype.docx`, **`READY FOR TRL 6 PILOT`**, $93.5\%$ TRL 5 readiness).
10. **Integrative Project III — Activity 6 (Completed — TRL 6 Demonstrated):** Pilot Validation Challenge — Deterministic end-to-end pilot evaluation (`src/pilot_validation_runner.py`, `random_state = 42`) operating strictly read-only across all **25 Aguascalientes & Sierra Fría monitoring nodes (`AGS_VOX_01`–`AGS_VOX_25`)** and **5 representative pilot tasks (`T1`–`T5`)** (`79` live API transactions, `100.0%` HTTP 200, mean $L_{\text{pilot}} = 30.70\text{ ms}$ [$95\%\text{ CI}: 19.32\text{–}42.08\text{ ms}$], 509-point IDW heatmap in `2.52–3.56 ms`, max SHAP additivity error `2.22e-16`, `25/25` Monsoon negative-control specificity, verified Cluster 0 winter guardrail, `PASS` PostgreSQL 16 ACID audit) paired with structured $N = 12$ stakeholder usability/TAM/SUS pilot evaluation (`pilot/user_feedback.csv`: **SUS $= 80.42 \pm 10.05$**, Cronbach's $\alpha = 0.9068$; **TCR $= 93.33\%$** [$56/60$]; **PU $= 4.52/5.0$**, **PEOU $= 4.19/5.0$**, **XAI Clarity $= 4.43/5.0$**, **Adoption Intent $= 4.36/5.0$**, TAM $r = 0.98$; **`91.7%` Tactical Heatmap UI preference**). Official `pilot/` documentation (`pilot_plan.md`, `user_feedback.csv`, `pilot_results.md`, `adoption_analysis.md`), 300 DPI figures (`fig49`–`fig52`), Spanish companion guide, and native OMML Word deliverable (`Work/Activity 6. Pilot Validation Challenge.docx`, `261` `<m:oMath>` equations, `0` `$` leaks). **Weighted TRL 6 Readiness Index $= 89.33\% \ge 85.0\%$ gate ➔ `CONDITIONALLY READY`** for TRL 7 field production pending 3 bounded hardening conditions (offline MBTiles/PWA basemaps for Sierra Fría, TLS 1.3 + JWT RBAC, and automated daily ERA5-Land/CONAGUA ingestion + 7-day `TemporalWildfire1DCNN` + Cluster 1 MLP–SVC epistemic divergence flag).
11. **Disruptive Technologies — Activity 5 (Completed — Responsible AI Governance Challenge):** End-to-end Responsible Deployment Assessment (`src/governance_audit_runner.py`, `random_state = 42`, zero model retraining) auditing frozen models on the untouched holdout test set ($N_{\text{test}} = 3,655$, verified MLP $\text{ROC-AUC} = 0.9049$, SVC $0.8432$) and $N = 12$ pilot evidence across **OECD AI (2019/2024)**, **UNESCO (2021)**, **NIST AI RMF 1.0**, **ISO/IEC 23894:2023**, **ISO/IEC 27001:2022**, **LFPDPPP/LGPDPPSO**, **LGDFS**, and **NOM-015-SEMARNAT/AGRICULTURA-2023**. Quantifies Two-Tier subgroup parity across Clusters 0–3 (C2 Recall `83.33%`, C0 Recall `80.30%` with `13` winter guardrail rescues, C1 FPR `0.95%`, Valley EOD `31.33 pp`, Two-Tier $\Delta\text{FPR} = 33.86\text{ pp}$), 25-node spatial concentration ($\text{Gini} = 0.7005$, top-3 nodes = `58.45%` of fires), 2023$\to$2024 climate PSI drift (`soil_moist_mean = 0.498`, `vpd_72h = 0.377`, `days_since_rain = 0.294`), SHA-256 cryptographic artifact manifest, 10-risk ISO 23894 register reducing mean severity by **`-80.3%`** (`17.30` $\to$ `3.40`), and 5-pillar Responsible AI Readiness Scorecard (**$G_{\text{score}} = 85.10\%$** [Ethics `88.0%`, Governance `87.5%`, Compliance `86.0%`, Security `72.0%` conditional, Transparency `93.5%`] $\to$ **`CONDITIONALLY READY`** pending C1 TLS 1.3 + JWT RBAC, C2 SHA-256 + ONNX/`skops`, C3 automated monthly PSI daemon + SPPIF/Tetens Kill-Switch, and C4 offline MBTiles/PWA + anonymous rural NOM-015 mode). Populates `governance/`, `references/`, `models/activity5_governance_summary.json`, `fig53`–`fig56`, native OMML Word report (`Work/Activity 5. Responsible AI Governance Challenge.docx`, `232` `<m:oMath>` equations, `0` `$` leaks), Spanish guide, and full **Obsidian Knowledge Vault (`TerraFire_vault/`) synchronization** (Central Dashboard, Executive Summary, Disruptive Tech note `08`, Glossary/Bibliography, and sequential folders `14`–`18`).
12. **Next Gate (TRL 7 Operational Field Trial — 2027 Dry Season):** Execute pre-deployment hardening conditions C1–C4 (6-week sprint) and conduct live dry-season co-design trials with CONAFOR Aguascalientes and ejido *comisariados*.
