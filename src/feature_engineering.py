from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _infer_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Fall"


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day of week, month, season, and weekend flags."""
    if config.COL_DATE not in df.columns:
        raise KeyError(f"Expected column {config.COL_DATE!r} in dataframe.")

    dt = pd.to_datetime(df[config.COL_DATE], errors="coerce")
    df[config.COL_HOUR] = dt.dt.hour
    df[config.COL_DAY_OF_WEEK] = dt.dt.day_name()
    df[config.COL_MONTH] = dt.dt.month
    df[config.COL_SEASON] = df[config.COL_MONTH].apply(_infer_season)
    df[config.COL_IS_WEEKEND] = df[config.COL_DAY_OF_WEEK].isin(["Saturday", "Sunday"])

    return df


def add_crime_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Add a numeric severity score based on Primary Type."""
    severity_map = {
        # Very high severity
        "HOMICIDE": 10,
        "CRIM SEXUAL ASSAULT": 9,
        "SEX OFFENSE": 8,
        "KIDNAPPING": 8,
        "ARSON": 8,
        "ROBBERY": 8,
        "WEAPONS VIOLATION": 7,
        "ASSAULT": 7,
        "BATTERY": 7,
        "OFFENSE INVOLVING CHILDREN": 7,
        "INTIMIDATION": 7,
        "STALKING": 7,
        # Medium severity
        "BURGLARY": 6,
        "MOTOR VEHICLE THEFT": 6,
        "CRIMINAL DAMAGE": 5,
        "CRIMINAL TRESPASS": 5,
        "NARCOTICS": 5,
        "DECEPTIVE PRACTICE": 5,
        "PUBLIC PEACE VIOLATION": 4,
        "INTERFERENCE WITH PUBLIC OFFICER": 4,
        # Lower severity / quality of life
        "THEFT": 4,
        "GAMBLING": 3,
        "LIQUOR LAW VIOLATION": 3,
        "OBSCENITY": 3,
    }

    primary_type = df.get(config.COL_PRIMARY_TYPE, pd.Series(index=df.index, dtype=object))
    df[config.COL_SEVERITY] = primary_type.map(severity_map).fillna(4).astype(float)
    return df


def build_geographic_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe of features for geographic clustering."""
    cols = [config.COL_ID, config.COL_LAT, config.COL_LON, config.COL_SEVERITY]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns for geographic features: {missing}")

    features = df[cols].dropna(subset=[config.COL_LAT, config.COL_LON])
    return features


def build_temporal_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe of encoded temporal features for clustering."""
    # Ensure temporal features exist
    required = [
        config.COL_ID,
        config.COL_HOUR,
        config.COL_DAY_OF_WEEK,
        config.COL_MONTH,
        config.COL_SEASON,
        config.COL_IS_WEEKEND,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns for temporal features: {missing}")

    temp_df = df[required].copy()

    # Cyclical encoding for hour and month
    temp_df["hour_sin"] = np.sin(2 * np.pi * temp_df[config.COL_HOUR] / 24)
    temp_df["hour_cos"] = np.cos(2 * np.pi * temp_df[config.COL_HOUR] / 24)
    temp_df["month_sin"] = np.sin(2 * np.pi * temp_df[config.COL_MONTH] / 12)
    temp_df["month_cos"] = np.cos(2 * np.pi * temp_df[config.COL_MONTH] / 12)

    # One-hot encode day of week and season
    temp_df = pd.get_dummies(
        temp_df,
        columns=[config.COL_DAY_OF_WEEK, config.COL_SEASON],
        drop_first=True,
        dtype=float,
    )

    return temp_df


