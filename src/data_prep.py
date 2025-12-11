from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config
from .feature_engineering import (
    add_crime_severity,
    add_temporal_features,
    build_geographic_feature_matrix,
    build_temporal_feature_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_and_sample_raw_data(
    csv_path: str | None = None,
    n_samples: int | None = None,
    chunksize: int | None = None,
) -> pd.DataFrame:
    """
    Load the big CSV in chunks and sample n_samples rows (biased to latest records).
    
    Args:
        csv_path: Optional path to CSV file. If None, uses config.DATA_RAW_PATH.
                  Can be absolute or relative to project root.
        n_samples: Number of records to sample (default: config.N_SAMPLE_RECORDS)
        chunksize: Chunk size for reading CSV (default: config.CHUNKSIZE)
    
    Returns:
        DataFrame with sampled and sorted records
    """
    # Handle CSV path: support both string and Path objects, resolve relative paths
    if csv_path is None:
        csv_path_obj = config.DATA_RAW_PATH
    else:
        csv_path_obj = Path(csv_path)
        if not csv_path_obj.is_absolute():
            csv_path_obj = config.PROJECT_ROOT / csv_path_obj
    
    csv_path = str(csv_path_obj.resolve())
    n_samples = n_samples or config.N_SAMPLE_RECORDS
    chunksize = chunksize or config.CHUNKSIZE

    if not Path(csv_path).exists():
        raise FileNotFoundError(
            f"CSV file not found at {csv_path}. "
            f"Please ensure the file exists in the project root, or set PATROLIQ_CSV_PATH environment variable. "
            f"Expected location: {config.PROJECT_ROOT}"
        )

    logger.info("Loading and sampling data from %s", csv_path)

    reader = pd.read_csv(
        csv_path,
        chunksize=chunksize,
        low_memory=False,
    )

    sampled_chunks = []
    total_processed = 0
    for i, chunk in enumerate(reader):
        # Keep only necessary columns early to save memory
        # (we keep all documented columns if present)
        total_processed += len(chunk)
        logger.info("Processing chunk %d with %d rows (total: %d)", i + 1, len(chunk), total_processed)

        # Sort by Date to bias towards latest records when sampling
        if config.COL_DATE in chunk.columns:
            # Suppress format inference warning for better performance
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, message='.*Could not infer format.*')
                chunk[config.COL_DATE] = pd.to_datetime(chunk[config.COL_DATE], errors="coerce")
            chunk = chunk.sort_values(config.COL_DATE)

        # Fraction to sample from each chunk (approximate, then final trim)
        # More efficient: sample only if we need more records
        if len(sampled_chunks) == 0 or sum(len(c) for c in sampled_chunks) < n_samples:
            frac = min(1.0, n_samples / max(1, total_processed))
            sampled = chunk.sample(frac=frac, random_state=config.RANDOM_STATE)
            sampled_chunks.append(sampled)
        else:
            # If we already have enough samples, just take a small fraction
            frac = min(0.1, n_samples / max(1, total_processed))
            sampled = chunk.sample(frac=frac, random_state=config.RANDOM_STATE)
            sampled_chunks.append(sampled)

    df = pd.concat(sampled_chunks, ignore_index=True)

    # Keep the most recent n_samples (if Date exists)
    if config.COL_DATE in df.columns:
        df = df.sort_values(config.COL_DATE).tail(n_samples)
    else:
        df = df.sample(n=n_samples, random_state=config.RANDOM_STATE)

    logger.info("Final sampled dataframe shape: %s", df.shape)
    return df.reset_index(drop=True)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: remove rows with missing lat/lon, parse booleans, drop clearly invalid data."""
    logger.info("Cleaning data")

    # Drop rows with invalid lat/lon
    for col in [config.COL_LAT, config.COL_LON]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {config.COL_LAT, config.COL_LON}.issubset(df.columns):
        df = df.dropna(subset=[config.COL_LAT, config.COL_LON])
        # Keep only rows with coordinates inside Chicago bounding box (rough)
        df = df[
            (df[config.COL_LAT].between(41.60, 42.10))
            & (df[config.COL_LON].between(-87.95, -87.45))
        ]

    # Coerce Arrest/Domestic to booleans (more efficient conversion)
    for col in [config.COL_ARREST, config.COL_DOMESTIC]:
        if col in df.columns:
            if df[col].dtype != bool:
                # More efficient: convert to string first, then to bool
                df[col] = df[col].astype(str).str.upper().isin(['TRUE', '1', 'YES', 'Y']).astype(bool)

    # Drop completely duplicate rows
    df = df.drop_duplicates()

    logger.info("Data cleaned. Shape after cleaning: %s", df.shape)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all feature engineering steps and return enriched dataframe."""
    logger.info("Engineering features")

    df = add_temporal_features(df)
    df = add_crime_severity(df)

    logger.info("Feature engineering complete. Columns: %s", list(df.columns))
    return df


def build_and_save_feature_matrices(df: pd.DataFrame) -> None:
    """Build geographic and temporal feature matrices and persist them."""
    logger.info("Building feature matrices for clustering")

    geo = build_geographic_feature_matrix(df)
    temp = build_temporal_feature_matrix(df)

    geo_path = config.DATA_ARTIFACTS_DIR / "features_geo.parquet"
    temp_path = config.DATA_ARTIFACTS_DIR / "features_temp.parquet"

    # Use compression for better storage efficiency
    geo.to_parquet(geo_path, index=False, compression='snappy', engine='pyarrow')
    temp.to_parquet(temp_path, index=False, compression='snappy', engine='pyarrow')

    logger.info("Saved geographic features to %s (shape: %s)", geo_path, geo.shape)
    logger.info("Saved temporal features to %s (shape: %s)", temp_path, temp.shape)


def run_data_prep_pipeline(
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    """End-to-end data preparation: load, sample, clean, engineer, and save."""
    df = load_and_sample_raw_data(csv_path=csv_path)
    df = clean_data(df)
    df = engineer_features(df)

    # Persist enriched sample with compression
    sample_path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    df.to_parquet(sample_path, index=False, compression='snappy', engine='pyarrow')
    logger.info("Saved sampled, cleaned, and engineered data to %s (shape: %s)", sample_path, df.shape)

    # Build and save feature matrices
    build_and_save_feature_matrices(df)

    return df


if __name__ == "__main__":
    run_data_prep_pipeline()


