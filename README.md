# Climate-Change Archetypes 🌍
### Clustering cities by their *warming fingerprint*, not their temperature

An unsupervised + spatial machine-learning project built directly on **Berkeley Earth's gridded
monthly NetCDF** release. Instead of asking *"which cities are hot?"* (a question whose answer is just
*latitude*), it asks **"which cities have *changed* in the same way?"** — and then tests whether the
resulting climate-change "archetypes" form coherent regions on the map.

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
load NetCDF → sample cities from the grid → engineer fingerprints → standardize → PCA
   → GMM (pick k via BIC) → spatial validation (eta^2 vs latitude + Moran's I)
   → archetype profiles → heat map → log to MLflow
```

1. **Sampling.** The gridded product has no notion of "cities", so `CITIES` (50 global locations, edit
   freely) defines what to sample. Each city takes its **nearest grid cell**; if that cell is ocean/empty,
   the loader searches neighbouring cells for the nearest one with real data and reports which cities moved.
2. **Feature engineering** — per-city OLS trends, seasonal amplitude, and deseasonalized volatility,
   computed only for cities with ≥ `MIN_YEARS` (60) of record so the slopes are meaningful.
3. **PCA** — standardize the six features, keep the components covering ~90 % of variance.
4. **Clustering — Gaussian Mixture Model**, chosen over K-Means because it fits elliptical clusters and
   gives each city a **probability** of belonging to each archetype. Component count selected by minimizing
   **BIC**; **DBSCAN** kept as an independent density-based cross-check; low-confidence cities are flagged
   as **transition cities**.
5. **Spatial validation (the core contribution).**
   - **η² ("is it just latitude?")** — variance in latitude vs. in the warming features explained by the
     cluster labels. If latitude isn't dominant, the archetypes carry real signal.
   - **Moran's I (from scratch)** — great-circle KNN spatial weights + a 999-run permutation test on
     `warming_rate`. Positive, significant I ⇒ warming is spatially clustered, not random.
6. **Archetype profiles** — z-scored fingerprint heatmap + highest-confidence representative cities.

> **Why GMM and not spatially-constrained clustering?** Methods like SKATER/max-p force clusters to be
> geographically contiguous — but then Moran's I can't serve as *independent* evidence of spatial structure
> (you'd have assumed the answer). GMM keeps the validation honest.

---

## Visualizations

- **PCA scatter** — archetypes in feature space; point size = GMM assignment confidence.
- **Interpolated heat map** — rather than one dot per city, the map paints a continuous field: at each point
  it inverse-distance-weights the GMM archetype probabilities of nearby cities and blends the archetype
  colors. Each archetype is tinted by its **average warming rate** on the `coolwarm` scale (blue = slower,
  red = faster), so the legend doubles as a warming scale. The field fades out far from any station, so it
  never invents a fingerprint over empty ocean. Renders on a Cartopy basemap, with a graceful fallback if
  Cartopy isn't installed.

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

- **The heat map is interpolated** from sparse, unevenly spaced sample points — read it as *"where each
  archetype dominates,"* not a physical reanalysis.
- **Heat-map colors are relative** (min–max across archetypes), which is why each legend entry also prints
  the actual °C/decade. For an absolute scale (white pinned at 0), swap `plt.Normalize` for
  `matplotlib.colors.TwoSlopeNorm(vcenter=0, ...)`.
- **Coastal cities may be sampled from an inland cell** when their own cell is under 5 % land; the loader
  prints exactly which ones and stores the coordinates it actually used.
- **GMM covariance:** `covariance_type="full"` is fine at this scale; drop to `"diag"` if a component's
  covariance becomes unstable on a small city list.

## Possible extensions

1. **Sensitivity to the window** — re-run with `START_YEAR = 1950` and compare the MLflow runs. If the
   archetypes reorganize, the fingerprint is period-dependent, and that is worth reporting.
2. **Sample the grid directly** (e.g. every land cell at 5° spacing) to cluster the whole land surface rather
   than a chosen city list.
3. Swap PCA → UMAP for the 2-D embedding.
4. Shade the map by GMM `confidence` to expose climate transition zones.
5. Predict a city's archetype from geography alone (lat, lon, elevation, coastal distance) — how much of the
   pattern is geographically determined?
6. **TMAX vs TMIN** — Berkeley Earth ships both, and nights have warmed faster than days in many regions, so
   fingerprinting them separately is a genuinely open question.

## Data & license

Data © **Berkeley Earth**, licensed **CC BY-NC 4.0** (non-commercial; attribute Berkeley Earth and
<https://www.berkeleyearth.org>). Source: <https://berkeleyearth.org/data/>.
