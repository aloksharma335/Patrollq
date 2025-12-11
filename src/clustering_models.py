from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config
from .mlflow_utils import start_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _init_progress(path: Path) -> Dict:
    """Load progress information from disk."""
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning("Progress file %s is corrupted or unreadable (%s). Recreating it.", path, e)
            data = {}
    else:
        data = {}

    data.setdefault("completed", {})
    data.setdefault("best_model", None)
    return data


def _save_progress(path: Path, data: Dict) -> None:
    """Save progress to disk atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to temp file first, then rename for atomicity
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        temp_path.replace(path)
    except Exception as e:
        logger.error("Failed to save progress to %s: %s", path, e)
        if temp_path.exists():
            temp_path.unlink()
        raise


def _reload_progress(path: Path) -> Dict:
    """Reload progress from disk to get latest state."""
    return _init_progress(path)


def _timestamp() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _mark_status(progress: Dict, path: Path, key: str, status: str) -> None:
    """Mark a configuration's status and save immediately."""
    entry = progress.setdefault("completed", {}).setdefault(key, {})
    entry["status"] = status
    entry["updated_at"] = _timestamp()
    _save_progress(path, progress)


def _record_metrics(
    progress: Dict,
    path: Path,
    key: str,
    metrics: Dict[str, float],
    model_path: str | None = None,
    notes: str | None = None,
) -> None:
    """Record completed metrics and save immediately."""
    entry = progress.setdefault("completed", {}).setdefault(key, {})
    entry.update(
        {
            "status": "completed",
            "metrics": metrics,
            "model_path": model_path,
            "notes": notes,
            "updated_at": _timestamp(),
        }
    )
    _save_progress(path, progress)


def _should_skip(progress: Dict, key: str) -> bool:
    """Check if a configuration should be skipped (already completed)."""
    entry = progress.get("completed", {}).get(key)
    if not entry:
        return False
    status = entry.get("status")
    # Skip if completed, but retry if failed or running (might have crashed)
    return status == "completed"


def _update_best_model(
    progress: Dict,
    path: Path,
    key: str,
    metrics: Dict[str, float],
    model_path: str,
    scaler_path: str,
) -> None:
    """Update best model info and save immediately."""
    progress["best_model"] = {
        "key": key,
        "metrics": metrics,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "updated_at": _timestamp(),
    }
    _save_progress(path, progress)


def _persist_best_assets(model, scaler, model_path: Path, scaler_path: Path) -> None:
    """Persist model and scaler to disk."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)


def _evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute clustering evaluation metrics."""
    # Some algorithms may label all points into 1 cluster (invalid for silhouette/DB)
    unique_labels = set(labels)
    if len(unique_labels) <= 1:
        return {"silhouette": -1.0, "davies_bouldin": np.inf}

    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    return {"silhouette": float(sil), "davies_bouldin": float(db)}


def _handle_nan_values(X: np.ndarray, feature_cols: List[str], logger_instance: logging.Logger) -> np.ndarray:
    """Ensure numeric dtype and handle NaN values by filling with column means."""
    df = pd.DataFrame(X, columns=feature_cols)

    # Coerce all columns to numeric; non-numeric entries become NaN
    before_types = df.dtypes.to_dict()
    df = df.apply(pd.to_numeric, errors="coerce")
    after_types = df.dtypes.to_dict()

    if before_types != after_types:
        logger_instance.info("Converted feature dtypes to numeric: %s -> %s", before_types, after_types)

    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        logger_instance.warning("Found %d NaN values in features. Filling with column means.", nan_count)
        means = df.mean(numeric_only=True)
        df = df.fillna(means)
        logger_instance.info("Filled NaN values using column means: %s", means.to_dict())

    return df.to_numpy(dtype=np.float64, copy=False)


def _get_best_info_from_progress(progress: Dict) -> Dict | None:
    """Get best model info, validating that files exist."""
    best_info = progress.get("best_model")
    if not best_info:
        return None
    
    # Validate that model and scaler files exist
    model_path = Path(best_info.get("model_path", ""))
    scaler_path = Path(best_info.get("scaler_path", ""))
    
    if not model_path.exists() or not scaler_path.exists():
        logger.warning(
            "Best model files missing (model=%s, scaler=%s). Will recompute best model.",
            model_path.exists(),
            scaler_path.exists(),
        )
        return None
    
    return best_info


def run_geo_clustering() -> None:
    """Run geographic clustering with KMeans, DBSCAN, and Agglomerative."""
    geo_path = config.DATA_ARTIFACTS_DIR / "features_geo.parquet"
    if not geo_path.exists():
        raise FileNotFoundError(f"Geographic features not found at {geo_path}. Run data_prep first.")

    df_geo = pd.read_parquet(geo_path)
    logger.info("Loaded %d geographic feature records", len(df_geo))

    # Feature matrix: lat, lon, severity
    feature_cols = [config.COL_LAT, config.COL_LON, config.COL_SEVERITY]
    missing_cols = [c for c in feature_cols if c not in df_geo.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df_geo[feature_cols].to_numpy()

    # Check for invalid values
    X = _handle_nan_values(X, feature_cols, logger)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Scaled features. Shape: %s", X_scaled.shape)

    progress = _init_progress(config.GEO_PROGRESS_FILE)
    best_path = config.MODELS_ARTIFACTS_DIR / "geo_clustering_best.joblib"
    best_scaler_path = config.MODELS_ARTIFACTS_DIR / "geo_clustering_scaler.joblib"

    # Reload progress to get latest best_info
    best_info = _get_best_info_from_progress(progress)

    # ---- KMeans with different K values ----
    for k in [5, 7, 10]:
        key = f"kmeans_k={k}"
        if _should_skip(progress, key):
            logger.info("Skipping %s (already completed).", key)
            # Reload progress to get updated best_info
            progress = _reload_progress(config.GEO_PROGRESS_FILE)
            best_info = _get_best_info_from_progress(progress)
            continue

        params = {"algorithm": "kmeans", "n_clusters": k, "random_state": config.RANDOM_STATE}
        _mark_status(progress, config.GEO_PROGRESS_FILE, key, "running")
        try:
            with start_run(config.MLFLOW_EXPERIMENT_GEO, run_name=key, params=params):
                model = KMeans(
                    n_clusters=k,
                    random_state=config.RANDOM_STATE,
                    n_init="auto",
                )
                labels = model.fit_predict(X_scaled)
                metrics = _evaluate_clustering(X_scaled, labels)

                import mlflow

                mlflow.log_metrics(metrics)
                joblib_path = config.MODELS_ARTIFACTS_DIR / f"geo_kmeans_k{k}.joblib"
                joblib.dump(model, joblib_path)
                mlflow.log_artifact(str(joblib_path))

                logger.info("KMeans k=%d: %s", k, metrics)

                _record_metrics(
                    progress,
                    config.GEO_PROGRESS_FILE,
                    key,
                    metrics,
                    model_path=str(joblib_path),
                )

                # Reload progress to get latest state before comparison
                progress = _reload_progress(config.GEO_PROGRESS_FILE)
                best_info = _get_best_info_from_progress(progress)

                if best_info is None or metrics["silhouette"] > best_info["metrics"]["silhouette"]:
                    _persist_best_assets(model, scaler, best_path, best_scaler_path)
                    _update_best_model(
                        progress,
                        config.GEO_PROGRESS_FILE,
                        key,
                        metrics,
                        str(best_path),
                        str(best_scaler_path),
                    )
                    # Reload to get updated best_info
                    progress = _reload_progress(config.GEO_PROGRESS_FILE)
                    best_info = _get_best_info_from_progress(progress)
        except Exception as e:
            _mark_status(progress, config.GEO_PROGRESS_FILE, key, "failed")
            logger.error("Failed to run %s: %s", key, e)
            raise

    # Prepare lighter-weight view for DBSCAN to avoid memory errors
    if len(X_scaled) > config.DBSCAN_SAMPLE_SIZE:
        rng = np.random.RandomState(config.RANDOM_STATE)
        sample_idx = rng.choice(len(X_scaled), size=config.DBSCAN_SAMPLE_SIZE, replace=False)
        X_dbscan = X_scaled[sample_idx].astype(np.float32, copy=False)
        logger.info(
            "DBSCAN will use a random sample of %d points (total=%d) to reduce memory load.",
            len(X_dbscan),
            len(X_scaled),
        )
    else:
        X_dbscan = X_scaled.astype(np.float32, copy=False)
        sample_idx = None

    # ---- DBSCAN ----
    # Note: DBSCAN models trained on samples cannot be used for full dataset labeling
    # So we don't consider them for best model selection
    for eps in [0.2, 0.3]:
        for min_samples in [50, 100]:
            key = f"dbscan_eps={eps}_min={min_samples}"
            if _should_skip(progress, key):
                logger.info("Skipping %s (already completed).", key)
                continue

            params = {
                "algorithm": "dbscan",
                "eps": eps,
                "min_samples": min_samples,
            }
            _mark_status(progress, config.GEO_PROGRESS_FILE, key, "running")
            try:
                with start_run(
                    config.MLFLOW_EXPERIMENT_GEO,
                    run_name=key,
                    params=params,
                ):
                    model = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = model.fit_predict(X_dbscan)
                    metrics = _evaluate_clustering(X_dbscan, labels)

                    import mlflow

                    mlflow.log_metrics(metrics)
                    joblib_path = (
                        config.MODELS_ARTIFACTS_DIR
                        / f"geo_dbscan_eps{eps}_min{min_samples}.joblib"
                    )
                    joblib.dump(model, joblib_path)
                    mlflow.log_artifact(str(joblib_path))

                    logger.info(
                        "DBSCAN eps=%.2f, min_samples=%d (sample_size=%d): %s",
                        eps,
                        min_samples,
                        len(X_dbscan),
                        metrics,
                    )

                    _record_metrics(
                        progress,
                        config.GEO_PROGRESS_FILE,
                        key,
                        metrics,
                        model_path=str(joblib_path),
                        notes=(
                            "Trained on sampled subset - not eligible for best model"
                            if sample_idx is not None
                            else "Trained on full dataset"
                        ),
                    )
                    # Note: DBSCAN not considered for best model (trained on sample)
            except MemoryError:
                logger.error(
                    "DBSCAN eps=%.2f, min_samples=%d ran out of memory even with sampling. Skipping.",
                    eps,
                    min_samples,
                )
                _mark_status(progress, config.GEO_PROGRESS_FILE, key, "failed")
                continue
            except Exception as e:
                _mark_status(progress, config.GEO_PROGRESS_FILE, key, "failed")
                logger.error("Failed to run %s: %s", key, e)
                raise

    # ---- Agglomerative Clustering ----
    # Use smaller sample to avoid O(n²) memory issues (requires ~904 GB for full dataset)
    logger.info(
        "Using sample of %d points for Agglomerative Clustering (memory-efficient)",
        config.AGGLOMERATIVE_SAMPLE_SIZE,
    )
    n_samples = min(config.AGGLOMERATIVE_SAMPLE_SIZE, len(X_scaled))
    sample_indices = np.random.RandomState(config.RANDOM_STATE).choice(
        len(X_scaled), size=n_samples, replace=False
    )
    X_agg_sample = X_scaled[sample_indices]

    for k in [5, 7, 10]:
        key = f"agg_k={k}"
        if _should_skip(progress, key):
            logger.info("Skipping %s (already completed).", key)
            progress = _reload_progress(config.GEO_PROGRESS_FILE)
            best_info = _get_best_info_from_progress(progress)
            continue
        params = {
            "algorithm": "agglomerative",
            "n_clusters": k,
            "linkage": "ward",
            "sample_size": n_samples,
        }
        _mark_status(progress, config.GEO_PROGRESS_FILE, key, "running")
        try:
            with start_run(
                config.MLFLOW_EXPERIMENT_GEO,
                run_name=key,
                params=params,
            ):
                model = AgglomerativeClustering(n_clusters=k, linkage="ward")
                labels_sample = model.fit_predict(X_agg_sample)
                metrics = _evaluate_clustering(X_agg_sample, labels_sample)

                import mlflow

                mlflow.log_metrics(metrics)
                joblib_path = config.MODELS_ARTIFACTS_DIR / f"geo_agg_k{k}.joblib"
                joblib.dump(model, joblib_path)
                mlflow.log_artifact(str(joblib_path))

                logger.info("Agglomerative k=%d (on %d sample): %s", k, n_samples, metrics)

                _record_metrics(
                    progress,
                    config.GEO_PROGRESS_FILE,
                    key,
                    metrics,
                    model_path=str(joblib_path),
                    notes="Agglomerative run on sample; KMeans mirror used for labeling",
                )

                # Reload progress to get latest state
                progress = _reload_progress(config.GEO_PROGRESS_FILE)
                best_info = _get_best_info_from_progress(progress)

                if best_info is None or metrics["silhouette"] > best_info["metrics"]["silhouette"]:
                    logger.info(
                        "Agglomerative k=%d has the best score so far. Fitting KMeans (%d) on full dataset for deployment.",
                        k,
                        k,
                    )
                    proxy_model = KMeans(
                        n_clusters=k,
                        random_state=config.RANDOM_STATE,
                        n_init="auto",
                    )
                    proxy_model.fit(X_scaled)
                    _persist_best_assets(proxy_model, scaler, best_path, best_scaler_path)
                    _update_best_model(
                        progress,
                        config.GEO_PROGRESS_FILE,
                        f"agg_k={k}_via_kmeans",
                        metrics,
                        str(best_path),
                        str(best_scaler_path),
                    )
                    # Reload to get updated best_info
                    progress = _reload_progress(config.GEO_PROGRESS_FILE)
                    best_info = _get_best_info_from_progress(progress)
        except Exception as e:
            _mark_status(progress, config.GEO_PROGRESS_FILE, key, "failed")
            logger.error("Failed to run %s: %s", key, e)
            raise

    # Final check: ensure we have a valid best model
    progress = _reload_progress(config.GEO_PROGRESS_FILE)
    best_info = _get_best_info_from_progress(progress)
    
    if not best_info:
        raise RuntimeError(
            "No valid geographic clustering model was recorded. Delete progress/geo_clustering.json and rerun."
        )

    logger.info("Best geographic model: %s with metrics %s", best_info["key"], best_info["metrics"])

    best_model_path = Path(best_info["model_path"])
    best_scaler_path = Path(best_info["scaler_path"])
    
    if not best_model_path.exists() or not best_scaler_path.exists():
        raise FileNotFoundError(
            f"Best model or scaler artifacts are missing. Model: {best_model_path.exists()}, Scaler: {best_scaler_path.exists()}. Delete the progress file and rerun the pipeline."
        )

    best_model = joblib.load(best_model_path)
    best_scaler = joblib.load(best_scaler_path)
    X_scaled_best = best_scaler.transform(X)
    if hasattr(best_model, "predict"):
        best_labels = best_model.predict(X_scaled_best)
    else:
        best_labels = best_model.fit_predict(X_scaled_best)

    # Attach cluster labels to original sample
    sample_path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample data not found at {sample_path}. Run data_prep first.")

    df_sample = pd.read_parquet(sample_path)
    # Align by ID; df_geo and df_sample both have ID
    if config.COL_ID not in df_geo.columns:
        raise ValueError(f"ID column {config.COL_ID} not found in geographic features")

    geo_with_labels = df_geo[[config.COL_ID]].copy()
    geo_with_labels[config.COL_GEO_CLUSTER] = best_labels

    # Ensure we have labels for all records
    if len(geo_with_labels) != len(best_labels):
        raise ValueError(
            f"Label count mismatch: {len(best_labels)} labels for {len(geo_with_labels)} records"
        )

    df_sample = df_sample.merge(geo_with_labels, on=config.COL_ID, how="left")

    if config.COL_GEO_CLUSTER not in df_sample.columns:
        logger.warning(
            "Column %s missing after merge. Creating default column filled with -1.",
            config.COL_GEO_CLUSTER,
        )
        df_sample[config.COL_GEO_CLUSTER] = -1

    if not np.issubdtype(df_sample[config.COL_GEO_CLUSTER].dtype, np.number):
        logger.info(
            "Converting %s column to numeric type.",
            config.COL_GEO_CLUSTER,
        )
        df_sample[config.COL_GEO_CLUSTER] = pd.to_numeric(
            df_sample[config.COL_GEO_CLUSTER], errors="coerce"
        )

    # Check for any missing labels and fill with -1 (outlier/noise cluster)
    missing_labels = df_sample[config.COL_GEO_CLUSTER].isna().sum()
    if missing_labels > 0:
        logger.warning(
            "%d records have missing cluster labels after merge. Filling with -1.",
            missing_labels,
        )
        df_sample[config.COL_GEO_CLUSTER] = (
            df_sample[config.COL_GEO_CLUSTER].fillna(-1).astype(int)
        )

    df_sample.to_parquet(sample_path, index=False)
    logger.info(
        "Saved best geographic clusters to %s. Labeled %d records.",
        sample_path,
        len(df_sample),
    )


def run_temporal_clustering() -> None:
    """Run KMeans clustering on temporal feature matrix."""
    temp_path = config.DATA_ARTIFACTS_DIR / "features_temp.parquet"
    if not temp_path.exists():
        raise FileNotFoundError(f"Temporal features not found at {temp_path}. Run data_prep first.")

    df_temp = pd.read_parquet(temp_path)
    logger.info("Loaded %d temporal feature records", len(df_temp))

    # ID column + others
    feature_cols = [c for c in df_temp.columns if c != config.COL_ID]
    if not feature_cols:
        raise ValueError("No feature columns found in temporal data")

    X = df_temp[feature_cols].to_numpy()

    # Check for invalid values
    X = _handle_nan_values(X, feature_cols, logger)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Scaled temporal features. Shape: %s", X_scaled.shape)

    progress = _init_progress(config.TEMP_PROGRESS_FILE)
    best_path = config.MODELS_ARTIFACTS_DIR / "temp_clustering_best.joblib"
    best_scaler_path = config.MODELS_ARTIFACTS_DIR / "temp_clustering_scaler.joblib"

    best_info = _get_best_info_from_progress(progress)

    for k in [3, 4, 5]:
        key = f"kmeans_temp_k={k}"
        if _should_skip(progress, key):
            logger.info("Skipping %s (already completed).", key)
            progress = _reload_progress(config.TEMP_PROGRESS_FILE)
            best_info = _get_best_info_from_progress(progress)
            continue

        params = {"algorithm": "kmeans_temporal", "n_clusters": k, "random_state": config.RANDOM_STATE}
        _mark_status(progress, config.TEMP_PROGRESS_FILE, key, "running")
        try:
            with start_run(
                config.MLFLOW_EXPERIMENT_TEMP,
                run_name=key,
                params=params,
            ):
                model = KMeans(
                    n_clusters=k,
                    random_state=config.RANDOM_STATE,
                    n_init="auto",
                )
                labels = model.fit_predict(X_scaled)
                metrics = _evaluate_clustering(X_scaled, labels)

                import mlflow

                mlflow.log_metrics(metrics)
                joblib_path = config.MODELS_ARTIFACTS_DIR / f"temp_kmeans_k{k}.joblib"
                joblib.dump(model, joblib_path)
                mlflow.log_artifact(str(joblib_path))

                logger.info("Temporal KMeans k=%d: %s", k, metrics)

                _record_metrics(
                    progress,
                    config.TEMP_PROGRESS_FILE,
                    key,
                    metrics,
                    model_path=str(joblib_path),
                )

                # Reload progress to get latest state
                progress = _reload_progress(config.TEMP_PROGRESS_FILE)
                best_info = _get_best_info_from_progress(progress)

                if best_info is None or metrics["silhouette"] > best_info["metrics"]["silhouette"]:
                    _persist_best_assets(model, scaler, best_path, best_scaler_path)
                    _update_best_model(
                        progress,
                        config.TEMP_PROGRESS_FILE,
                        key,
                        metrics,
                        str(best_path),
                        str(best_scaler_path),
                    )
                    # Reload to get updated best_info
                    progress = _reload_progress(config.TEMP_PROGRESS_FILE)
                    best_info = _get_best_info_from_progress(progress)
        except Exception as e:
            _mark_status(progress, config.TEMP_PROGRESS_FILE, key, "failed")
            logger.error("Failed to run %s: %s", key, e)
            raise

    # Final check: ensure we have a valid best model
    progress = _reload_progress(config.TEMP_PROGRESS_FILE)
    best_info = _get_best_info_from_progress(progress)
    
    if not best_info:
        raise RuntimeError("No valid temporal clustering model was produced. Delete progress file and rerun.")

    logger.info("Best temporal model: %s with metrics %s", best_info["key"], best_info["metrics"])

    best_model = joblib.load(Path(best_info["model_path"]))
    best_scaler = joblib.load(Path(best_info["scaler_path"]))
    X_scaled_best = best_scaler.transform(X)
    if hasattr(best_model, "predict"):
        best_labels = best_model.predict(X_scaled_best)
    else:
        best_labels = best_model.fit_predict(X_scaled_best)

    sample_path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample data not found at {sample_path}. Run data_prep first.")

    df_sample = pd.read_parquet(sample_path)
    if config.COL_ID not in df_temp.columns:
        raise ValueError(f"ID column {config.COL_ID} not found in temporal features")

    temp_with_labels = df_temp[[config.COL_ID]].copy()
    temp_with_labels[config.COL_TEMP_CLUSTER] = best_labels

    # Ensure we have labels for all records
    if len(temp_with_labels) != len(best_labels):
        raise ValueError(
            f"Label count mismatch: {len(best_labels)} labels for {len(temp_with_labels)} records"
        )

    df_sample = df_sample.merge(temp_with_labels, on=config.COL_ID, how="left")

    # Check for any missing labels and fill with -1 (outlier/noise cluster)
    missing_labels = df_sample[config.COL_TEMP_CLUSTER].isna().sum()
    if missing_labels > 0:
        logger.warning("%d records have missing temporal cluster labels after merge. Filling with -1.", missing_labels)
        df_sample[config.COL_TEMP_CLUSTER] = df_sample[config.COL_TEMP_CLUSTER].fillna(-1).astype(int)

    df_sample.to_parquet(sample_path, index=False)
    logger.info(
        "Saved temporal clusters to %s. Labeled %d records.",
        sample_path,
        len(df_sample),
    )


def run_clustering_pipeline() -> None:
    logger.info("Running geographic clustering...")
    run_geo_clustering()
    logger.info("Running temporal clustering...")
    run_temporal_clustering()
    logger.info("Clustering pipeline complete.")


if __name__ == "__main__":
    run_clustering_pipeline()
