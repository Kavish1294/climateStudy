# Climate-Change Archetypes 🌍
### Clustering the land surface by its *warming fingerprint*, not its temperature

An unsupervised + spatial machine-learning project built directly on **Berkeley Earth's gridded
monthly NetCDF** release. Instead of asking *"which places are hot?"* (a question whose answer is just
*latitude*), it asks **"which places have *changed* in the same way?"** — clustering **every 1° × 1° land
grid cell** (~17,400 of them) — and then tests whether the resulting climate-change "archetypes" form
coherent regions on the map.

---

## The idea

If you cluster cities on their **average temperature**, you rediscover the equator-to-pole gradient.
That's a known result, not a finding. This project instead engineers, for every city, a compact
**fingerprint of how its climate has shifted**, clusters on *that*, and asks a real question: **are the
archetypes geographically structured, or just latitude in disguise?**

| Feature | What it captures |
|---|---|
| `warming_rate` | °C per decade trend in annual mean temperature |
| `warming_accel` | Is warming speeding up? (post-1960 slope − pre-1960 slope) |
| `seasonality_amp` | Size of the summer↔winter swing |
| `seasonality_trend` | Are seasons widening or narrowing over time? |
| `volatility` | Year-to-year instability (on the deseasonalized series) |
| `volatility_trend` | Is the climate becoming more erratic? |

These describe **change**, not **level** — which is what keeps the result from collapsing back to latitude.

---

## Getting the data

The project uses one file: **`Complete_TAVG_LatLong1.nc`** (~200 MB) — Berkeley Earth's
quality-controlled, homogenized, land-only monthly product.

Get it from **<https://berkeleyearth.org/data/>**:
*Global Temperature Data* → **Global Monthly Land** → *Average Temperature (TAVG; 1753 – Recent)* →
**1º × 1º Latitude-Longitude Grid**.

Berkeley Earth froze the 1° products in Q2 2025 in favour of a 0.25° high-resolution product (also on that
page; the 1° × 1° high-res field is a direct ~400 MB download, the full 0.25° set is by request). The 1°
`Complete` file remains the cleanest drop-in here because it is **land-only** — ocean cells would be
discarded by this analysis anyway.

### File structure (what the loader relies on)

- `temperature` — monthly **anomalies** in °C (vs. the 1951–1980 mean), on a latitude × longitude × time grid.
- `climatology` — 12 monthly normals, used to recover absolute temperature:
  `absolute = anomaly + climatology[calendar month]`. This is what makes the **seasonality** features possible.
- `time` — a **decimal year** (`1990.042` = Jan 1990), not a calendar axis, so the file is opened with
  `decode_times=False` and converted manually.
- Missing values are `NaN` — a cell is empty if it is under 5 % land or poorly constrained by nearby stations.

---

## Method

```
load NetCDF → every land grid cell → engineer fingerprints (vectorized) → standardize → PCA
   → GMM (area-weighted fit, k at the BIC knee) → spatial validation (eta^2 vs latitude + Moran's I)
   → archetype profiles → grid maps → log to MLflow
```

1. **Loading the grid.** The whole file is read as one *(months × cells)* array of absolute temperature.
   Every cell with ≥ `MIN_YEARS` (60) of record since `START_YEAR` is kept — i.e. the land cells; ocean cells
   are `NaN` and drop out. Antarctica (`LAT_MIN = -60`) is excluded because its early record is almost all
   statistical infill. The 50 `CITIES` are no longer sampled; they are readable labels (see step 6).
2. **Feature engineering** — OLS trends, seasonal amplitude, and deseasonalized volatility for all cells at
   once, using a *(year × month × cell)* cube and closed-form NaN-aware slopes (~3 s for 17k cells). A check
   cell re-computes 25 random cells with the original per-city pandas code and asserts they match.
3. **PCA** — standardize the six features, keep the components covering ~90 % of variance.
4. **Clustering — Gaussian Mixture Model**, chosen over K-Means because it fits elliptical clusters and
   gives each cell a **probability** of belonging to each archetype. It is fitted on an **area-weighted
   sample** of 8,000 cells (probability ∝ cos latitude, so small high-latitude cells don't dominate) and then
   assigns every cell. With this many points BIC keeps falling as components are added, so K is the **knee**
   of the BIC curve, capped at 8 (the size of the map palette). **DBSCAN** is kept as an independent
   density-based cross-check; low-confidence cells are flagged as **transition cells**.
5. **Spatial validation (the core contribution).**
   - **η² ("is it just latitude?")** — variance in latitude vs. in the warming features explained by the
     cluster labels. If latitude isn't dominant, the archetypes carry real signal.
   - **Moran's I (from scratch)** — great-circle KNN spatial weights (sparse, via a haversine BallTree)
     + a 999-run permutation test on `warming_rate`. Positive, significant I ⇒ warming is spatially
     clustered, not random.
6. **Archetype profiles** — z-scored fingerprint heatmap, each archetype's share of land area, and which
   label cities' grid cells fall in it.

> **Why GMM and not spatially-constrained clustering?** Methods like SKATER/max-p force clusters to be
> geographically contiguous — but then Moran's I can't serve as *independent* evidence of spatial structure
> (you'd have assumed the answer). GMM keeps the validation honest.

---

## Visualizations

- **PCA scatter** — archetypes in feature space, one point per grid cell.
- **Archetype map** — every 1° land cell drawn in its archetype's color, with no interpolation: the map *is*
  the data. Archetypes use a fixed categorical palette ordered by average warming rate (the legend lists each
  one's °C/decade); faded cells are transition cells. Renders on a Cartopy basemap, with a graceful fallback
  if Cartopy isn't installed.
- **Warming-rate map** — each cell's own warming trend (°C/decade) on a sequential red scale.

---

## Running it

```bash
pip install numpy pandas matplotlib scikit-learn xarray netcdf4 cartopy mlflow
# download Complete_TAVG_LatLong1.nc from https://berkeleyearth.org/data/ into this folder
jupyter lab climate_change_archetypes.ipynb
```
Then run top-to-bottom.

> **`netcdf4` is required, not optional.** xarray needs a NetCDF *engine* to open the file; without one you
> get `ValueError: found the following matches ... but their dependencies may not be installed`. On Anaconda,
> prefer `conda install -c conda-forge netcdf4` (conda's HDF5 libraries and pip's wheels can conflict), and
> **restart the kernel afterwards** — xarray only registers the engine on a fresh start.

### Experiment tracking (MLflow)

Each run logs its parameters, validation metrics (silhouette, Moran's I, latitude η², …), figures, and the
fitted GMM — so you can tweak the fingerprint and compare runs on the metrics that matter:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://localhost:5000
```
Logging goes to a local SQLite DB because recent MLflow deprecates the old `./mlruns` file store for the UI
server. MLflow suits this project better than W&B: it's small, local, and unsupervised rather than a large
supervised sweep. (Reach for W&B if you later want hosted dashboards or team collaboration.)

---

## Caveats

- **Neighbouring cells are not independent.** Berkeley Earth builds the grid by kriging station data, so
  nearby cells share information by construction and Moran's I comes out close to 1. Read the size of the
  regions on the map, not just the p-value.
- **Latitude is still a strong signal.** η² for latitude is about the same as for warming rate, so the
  archetypes are partly latitudinal. The interesting structure is where they break from latitude bands
  (e.g. the Sahara/Arabia desert archetype, the North American interior).
- **K is a judgement call.** The knee rule plus the 8-color cap is a defensible default; override `best_n`
  in the notebook to explore other values.
- **GMM covariance:** `covariance_type="full"` is fine at this scale; drop to `"diag"` if a component's
  covariance becomes unstable.

## Possible extensions

1. **Sensitivity to the window** — re-run with `START_YEAR = 1950` and compare the MLflow runs. If the
   archetypes reorganize, the fingerprint is period-dependent, and that is worth reporting.
2. **Go finer still** — Berkeley Earth's 0.25° high-resolution product has ~16× more cells; the vectorized
   pipeline carries over unchanged.
3. Swap PCA → UMAP for the 2-D embedding.
4. Add a spatial smoothness term (e.g. a Markov random field over the grid) and compare against the plain GMM.
5. Predict a cell's archetype from geography alone (lat, lon, elevation, coastal distance) — how much of the
   pattern is geographically determined?
6. **TMAX vs TMIN** — Berkeley Earth ships both, and nights have warmed faster than days in many regions, so
   fingerprinting them separately is a genuinely open question.

## Data & license

Data © **Berkeley Earth**, licensed **CC BY-NC 4.0** (non-commercial; attribute Berkeley Earth and
<https://www.berkeleyearth.org>). Source: <https://berkeleyearth.org/data/>.
