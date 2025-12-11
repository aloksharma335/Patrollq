from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, Generator, Optional

import mlflow

from . import config


def init_mlflow() -> None:
    """Configure MLflow tracking URI and basic settings."""
    # Ensure the underlying directory exists (MLFLOW_DIR is a real filesystem path)
    os.makedirs(config.MLFLOW_DIR, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)


def set_experiment(name: str) -> None:
    init_mlflow()
    mlflow.set_experiment(name)


@contextmanager
def start_run(
    experiment_name: str,
    run_name: Optional[str] = None,
    params: Optional[Dict[str, object]] = None,
) -> Generator[mlflow.ActiveRun, None, None]:
    """Context manager to start an MLflow run with parameters."""
    set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params(params)
        yield mlflow.active_run()


