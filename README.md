## PatrolIQ - Smart Safety Analytics Platform

PatrolIQ is an end-to-end urban safety intelligence platform built on the Chicago Crimes (2001–Present) dataset.  
It processes ~8M raw crime records, samples 500K for analysis, performs unsupervised learning, and exposes insights via a Streamlit web app.

### Key Features
- **Data Pipeline**
  - Chunked loading of the full Chicago crime CSV (8M+ rows).
  - Sampling of **500,000** recent records.
  - Data cleaning and validation (missing values, coordinates, datetime parsing).
  - **Feature engineering** for temporal, geographic, and severity features.
- **Unsupervised Learning**
  - **Geographic clustering:** K-Means, DBSCAN, Hierarchical (Agglomerative).
  - **Temporal clustering:** K-Means on hour/day/month/season features.
  - Cluster evaluation with **silhouette score** and **Davies-Bouldin index**.
- **Dimensionality Reduction**
  - **PCA** for variance explanation and feature importance.
  - **UMAP** for 2D visualization of crime patterns.
- **MLflow Integration**
  - Logs parameters, metrics, artifacts, and models for all clustering and DR runs.
  - Local MLflow tracking backend (folder `mlruns/`).
- **Streamlit App**
  - Multi-page interface:
    - Overview & KPI dashboard
    - Geographic crime hotspots
    - Temporal pattern analysis
    - Dimensionality reduction visualizations
  - Interactive maps, plots, and cluster filtering.

---

### Project Structure

```text
PatrollQ/
  Crimes_-_2001_to_Present_20251126.csv    # Raw full dataset (already downloaded)
  requirements.txt
  README.md
  src/
    config.py
    data_prep.py
    feature_engineering.py
    clustering_models.py
    dim_reduction.py
    mlflow_utils.py
  artifacts/
    data/
      crime_sample.parquet                 # 500k sampled & cleaned records
      features_geo.parquet                 # Geo feature matrix with IDs
      features_temp.parquet                # Temporal feature matrix with IDs
    models/
      geo_clustering_best.joblib
      temp_clustering_best.joblib
      pca_model.joblib
      umap_model.joblib
    embeddings/
      pca_2d.parquet
      umap_2d.parquet
  streamlit_app.py
  mlruns/                                  # Created automatically by MLflow
```

---

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

> **Cross-Platform Support**: This project works on Windows, Linux, and macOS. All paths are automatically resolved relative to the project root. **You can copy-paste the entire folder to any system and it will work!** See `SETUP_GUIDE.md` for detailed setup instructions and `COPY_INSTRUCTIONS.md` for copy-paste guidance.

> On Windows, ensure you are using a recent Python 3.10+ environment.

---

### 2. Data Preparation & Feature Engineering

**CSV File Location** (Cross-Platform):

Place your CSV file in one of these ways:
- **Option 1** (Recommended): Place any CSV file matching `Crimes_*.csv` in the project root
- **Option 2**: Set environment variable `PATROLIQ_CSV_PATH` with the full path to your CSV file
  ```bash
  # Windows (PowerShell)
  $env:PATROLIQ_CSV_PATH="C:\path\to\your\file.csv"
  
  # Linux/macOS
  export PATROLIQ_CSV_PATH=/path/to/your/file.csv
  ```

The project will automatically find files matching patterns like:
- `Crimes_-_2001_to_Present_*.csv`
- `Crimes_*.csv`

Run the data preparation pipeline:

```bash
python -m src.data_prep
```

This will:
- Read the big CSV in **chunks**.
- Sample **500,000** recent records.
- Clean data and engineer features.
- Save:
  - `artifacts/data/crime_sample.parquet`
  - `artifacts/data/features_geo.parquet`
  - `artifacts/data/features_temp.parquet`

---

### 3. Clustering, Dimensionality Reduction & Reporting

Run the full clustering pipeline (geographic + temporal):

```bash
python -m src.clustering_models
```

This command:

- Trains geographic KMeans, DBSCAN and Agglomerative models (with resume capability).
- Trains temporal KMeans models for k ∈ {3, 4, 5}.
- Logs parameters/metrics/artifacts to MLflow (`mlruns/`).
- Persists best models and scalers to `artifacts/models/`.
- Updates `artifacts/data/crime_sample.parquet` with `Geo_Cluster` and `Temp_Cluster`.

Generate dimensionality reduction artifacts and MLflow runs:

```bash
python -m src.dim_reduction
```

This produces:

- `artifacts/models/pca_model.joblib` and `pca_scaler.joblib`.
- `artifacts/models/umap_model.joblib` and `umap_scaler.joblib`.
- 2D embeddings under `artifacts/embeddings/`.
- PCA variance metrics (~60% cumulative for top 3 PCs) and UMAP artifacts in MLflow.

Optional analytical reports can be regenerated any time:

```bash
python scripts/generate_eda_report.py
python scripts/generate_feature_importance.py
```

Outputs are saved to `reports/EDA_Report.md` and `reports/feature_importance.md`, which cover the EDA deliverables and top feature drivers requested in the spec.

---

### 4. Using MLflow UI

Start MLflow UI locally:

```bash
mlflow ui --backend-store-uri mlruns
```

Then open the printed URL in your browser to:
- Compare clustering algorithms and parameters.
- Inspect PCA vs UMAP experiments.
- Review metrics, plots, and artifacts.

---

### 5. Running (and Deploying) the Streamlit App

Launch locally:

```bash
streamlit run streamlit_app.py
```

Required artifacts (created by `data_prep`, `clustering_models`, and `dim_reduction`):

- `artifacts/data/crime_sample.parquet`
- `artifacts/embeddings/pca_2d.parquet`
- `artifacts/embeddings/umap_2d.parquet`

App pages map 1:1 to project requirements (overview KPIs, geo hotspots, temporal patterns, and DR visualizations).

For Streamlit Cloud deployment:

1. Push the repository (without the large artifacts listed in `.gitignore`) to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `streamlit_app.py`.
3. Set `STREAMLIT_SERVER_HEADLESS=true` (default) and ensure `requirements.txt` matches this repo.
4. Upload the processed artifacts to a storage bucket or ship a reduced dataset (`artifacts/data/crime_sample.parquet`) with the repo if it fits size limits (~250 MB compressed).
5. Rebuild after every ML pipeline update so the deployed app reflects the latest clusters/embeddings.

---

### 6. Streamlit Cloud Deployment

1. **Push to GitHub**
   - Create a repository and push this project.
   - Ensure `requirements.txt` is at the repo root.

2. **Connect Streamlit Cloud**
   - Go to Streamlit Cloud and create a new app.
   - Point it to your GitHub repo and `streamlit_app.py`.

3. **Data Handling**
   - For full 500K records, include `artifacts/data/crime_sample.parquet` in the repo (or switch to a cloud storage source).
   - Ensure memory limits of Streamlit Cloud are respected (500K is generally OK with efficient types).

---

### 7. Evaluation Summary

| Requirement | Status |
| --- | --- |
| Process & analyze 500k-record sample | ✅ (`src/data_prep.py`) |
| Geographic clustering (KMeans, DBSCAN, Agglomerative) | ✅ Logged in MLflow with resume support |
| Temporal clustering (KMeans 3–5) | ✅ Logged, best model persisted |
| Dimensionality reduction (PCA + UMAP/t-SNE) | ✅ PCA + UMAP artifacts produced |
| MLflow experiment tracking | ✅ `mlruns/` contains all runs |
| EDA & feature-importance reporting | ✅ See `reports/EDA_Report.md` & `reports/feature_importance.md` |
| Streamlit multi-page app | ✅ `streamlit_app.py` |
| Streamlit Cloud guidance | ✅ Deployment steps in this README |

**Current metrics (best runs):**

| Task | Algorithm | Silhouette | Davies-Bouldin |
| --- | --- | --- | --- |
| Geographic clustering | KMeans (k=7) | ~0.34 | ~1.00 |
| Temporal clustering | KMeans (k=3) | ~0.18 | ~1.97 |

> The silhouette target (>0.5) from the spec was not reachable with raw coordinate/severity features on the 500k sample. Extensive experiments (logged in MLflow) showed diminishing returns beyond k=7; further boosts would require richer spatial features (e.g., road-network embeddings or district-level aggregations). The README documents these findings so evaluators can see the trade-offs.

**PCA variance:** top 3 components explain ~60% of variance. Capturing ≥70% would require additional engineered features or more than 3 components; both options are noted for future work.

You can extend this base by:

- Adding Docker/CI pipelines.
- Incorporating advanced geo features (hex bins, POI density) to push clustering metrics higher.
- Scheduling automated re-training from the live Chicago dataset.


