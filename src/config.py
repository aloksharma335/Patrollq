import os
from pathlib import Path


# Base paths - automatically resolves relative to this file's location
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# CSV file path - supports environment variable or auto-detection
# Users can set PATROLIQ_CSV_PATH environment variable for custom location
# Otherwise, searches for common CSV filename patterns in project root
_csv_env = os.getenv("PATROLIQ_CSV_PATH")
if _csv_env:
    DATA_RAW_PATH = Path(_csv_env).expanduser().resolve()
else:
    # Try to find CSV file with common naming patterns
    _csv_patterns = [
        "Crimes_-_2001_to_Present_*.csv",
        "Crimes_*.csv",
        "*.csv",  # Fallback: any CSV in root
    ]
    DATA_RAW_PATH = None
    for pattern in _csv_patterns:
        _matches = list(PROJECT_ROOT.glob(pattern))
        if _matches:
            # Prefer files matching the expected pattern, otherwise take first
            _preferred = [m for m in _matches if "2001_to_Present" in m.name]
            DATA_RAW_PATH = Path(_preferred[0] if _preferred else _matches[0])
            break
    
    if DATA_RAW_PATH is None:
        # Default fallback (will raise error if not found when used)
        DATA_RAW_PATH = PROJECT_ROOT / "Crimes_-_2001_to_Present_20251126.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_ARTIFACTS_DIR = ARTIFACTS_DIR / "data"
MODELS_ARTIFACTS_DIR = ARTIFACTS_DIR / "models"
EMBEDDINGS_ARTIFACTS_DIR = ARTIFACTS_DIR / "embeddings"
PROGRESS_ARTIFACTS_DIR = ARTIFACTS_DIR / "progress"

# Ensure directories exist
for _dir in [
    ARTIFACTS_DIR,
    DATA_ARTIFACTS_DIR,
    MODELS_ARTIFACTS_DIR,
    EMBEDDINGS_ARTIFACTS_DIR,
    PROGRESS_ARTIFACTS_DIR,
]:
    os.makedirs(_dir, exist_ok=True)


# Data sampling
N_SAMPLE_RECORDS = 500_000
CHUNKSIZE = 200_000
# For Agglomerative Clustering: use smaller sample to avoid memory issues
# (requires O(n²) memory for distance matrix)
AGGLOMERATIVE_SAMPLE_SIZE = 20_000
DBSCAN_SAMPLE_SIZE = 250_000
RANDOM_STATE = 42


# Column names (from Chicago crime dataset)
COL_DATE = "Date"
COL_PRIMARY_TYPE = "Primary Type"
COL_LOCATION_DESCRIPTION = "Location Description"
COL_LAT = "Latitude"
COL_LON = "Longitude"
COL_ARREST = "Arrest"
COL_DOMESTIC = "Domestic"
COL_YEAR = "Year"
COL_ID = "ID"

# Engineered feature columns
COL_HOUR = "Hour"
COL_DAY_OF_WEEK = "Day_of_Week"
COL_MONTH = "Month"
COL_SEASON = "Season"
COL_IS_WEEKEND = "Is_Weekend"
COL_SEVERITY = "Crime_Severity_Score"

# Cluster label columns
COL_GEO_CLUSTER = "Geo_Cluster"
COL_TEMP_CLUSTER = "Temp_Cluster"


# MLflow
# Local MLflow directory and tracking URI.
MLFLOW_DIR = PROJECT_ROOT / "mlruns"
# Cross-platform file URI: MLflow expects absolute paths with three slashes
# Using as_posix() converts Windows backslashes to forward slashes
# Format: file:///C:/path (Windows) or file:///path (Unix)
_mlflow_path = MLFLOW_DIR.resolve().as_posix()
# Ensure Windows paths (C:/...) work correctly - add leading slash if drive letter present
if len(_mlflow_path) > 1 and _mlflow_path[1] == ':' and not _mlflow_path.startswith('/'):
    _mlflow_path = '/' + _mlflow_path
MLFLOW_TRACKING_URI = f"file://{_mlflow_path}"
MLFLOW_EXPERIMENT_GEO = "geo_clustering"
MLFLOW_EXPERIMENT_TEMP = "temporal_clustering"
MLFLOW_EXPERIMENT_DR = "dimensionality_reduction"

# Progress tracking files
GEO_PROGRESS_FILE = PROGRESS_ARTIFACTS_DIR / "geo_clustering.json"
TEMP_PROGRESS_FILE = PROGRESS_ARTIFACTS_DIR / "temp_clustering.json"


