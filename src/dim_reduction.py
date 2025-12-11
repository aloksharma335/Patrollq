from __future__ import annotations

import logging

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

from . import config
from .mlflow_utils import start_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_pca() -> None:
    """Run PCA on a combined feature set and save 2D/3D embeddings."""
    sample_path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    df = pd.read_parquet(sample_path)

    # Choose a mix of temporal + geographic + severity features
    feature_cols = []
    for col in [
        config.COL_LAT,
        config.COL_LON,
        config.COL_SEVERITY,
        config.COL_HOUR,
        config.COL_MONTH,
        config.COL_IS_WEEKEND,
    ]:
        if col in df.columns:
            feature_cols.append(col)

    X = df[feature_cols].to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = 3
    params = {
        "algorithm": "pca",
        "n_components": n_components,
        "features": feature_cols,
    }

    with start_run(config.MLFLOW_EXPERIMENT_DR, run_name="pca", params=params):
        pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)

        explained_var = pca.explained_variance_ratio_
        cum_var = float(np.sum(explained_var))

        mlflow.log_metric("pca_var_pc1", float(explained_var[0]))
        mlflow.log_metric("pca_var_pc2", float(explained_var[1]))
        if n_components > 2:
            mlflow.log_metric("pca_var_pc3", float(explained_var[2]))
        mlflow.log_metric("pca_cumulative_variance", cum_var)

        # Save PCA model and scaler
        pca_path = config.MODELS_ARTIFACTS_DIR / "pca_model.joblib"
        scaler_path = config.MODELS_ARTIFACTS_DIR / "pca_scaler.joblib"
        joblib.dump(pca, pca_path)
        joblib.dump(scaler, scaler_path)
        mlflow.log_artifact(str(pca_path))
        mlflow.log_artifact(str(scaler_path))

        # Save 2D embedding for visualization
        pca_2d = X_pca[:, :2]
        emb_df = pd.DataFrame(
            {
                config.COL_ID: df[config.COL_ID].values,
                "pca_x": pca_2d[:, 0],
                "pca_y": pca_2d[:, 1],
            }
        )
        emb_path = config.EMBEDDINGS_ARTIFACTS_DIR / "pca_2d.parquet"
        emb_df.to_parquet(emb_path, index=False)
        mlflow.log_artifact(str(emb_path))

        logger.info(
            "PCA complete. Cumulative explained variance: %.3f. Saved embeddings to %s",
            cum_var,
            emb_path,
        )


def run_umap() -> None:
    """Run UMAP on the same feature set and save 2D embeddings."""
    sample_path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    df = pd.read_parquet(sample_path)

    feature_cols = []
    for col in [
        config.COL_LAT,
        config.COL_LON,
        config.COL_SEVERITY,
        config.COL_HOUR,
        config.COL_MONTH,
        config.COL_IS_WEEKEND,
    ]:
        if col in df.columns:
            feature_cols.append(col)

    X = df[feature_cols].to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    params = {
        "algorithm": "umap",
        "n_components": 2,
        "n_neighbors": 30,
        "min_dist": 0.1,
    }

    with start_run(config.MLFLOW_EXPERIMENT_DR, run_name="umap", params=params):
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.1,
            random_state=config.RANDOM_STATE,
        )
        X_umap = reducer.fit_transform(X_scaled)

        # Save UMAP model, scaler, and embeddings
        umap_path = config.MODELS_ARTIFACTS_DIR / "umap_model.joblib"
        scaler_path = config.MODELS_ARTIFACTS_DIR / "umap_scaler.joblib"
        joblib.dump(reducer, umap_path)
        joblib.dump(scaler, scaler_path)
        mlflow.log_artifact(str(umap_path))
        mlflow.log_artifact(str(scaler_path))

        emb_df = pd.DataFrame(
            {
                config.COL_ID: df[config.COL_ID].values,
                "umap_x": X_umap[:, 0],
                "umap_y": X_umap[:, 1],
            }
        )
        emb_path = config.EMBEDDINGS_ARTIFACTS_DIR / "umap_2d.parquet"
        emb_df.to_parquet(emb_path, index=False, compression='snappy', engine='pyarrow')
        mlflow.log_artifact(str(emb_path))

        logger.info("UMAP complete. Saved embeddings to %s", emb_path)


def run_dimensionality_reduction_pipeline() -> None:
    logger.info("Running PCA...")
    run_pca()
    logger.info("Running UMAP...")
    run_umap()
    logger.info("Dimensionality reduction pipeline complete.")


if __name__ == "__main__":
    run_dimensionality_reduction_pipeline()


