from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main() -> None:
    data_path = Path("artifacts/data/crime_sample.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {data_path}")

    df = pd.read_parquet(data_path)

    feature_candidates = [
        "Latitude",
        "Longitude",
        "Hour",
        "Month",
        "Is_Weekend",
        "Crime_Severity_Score",
    ]
    numeric_cols = [col for col in feature_candidates if col in df.columns]
    if not numeric_cols:
        raise RuntimeError("No numeric columns available for feature importance report.")

    X = df[numeric_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce").fillna(method="ffill").fillna(method="bfill")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = min(3, X_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_scaled)

    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i+1}" for i in range(n_components)],
        index=numeric_cols,
    )
    # Compute aggregate importance as sum of absolute loadings weighted by explained variance
    weights = pca.explained_variance_ratio_
    importance = (np.abs(loadings) * weights).sum(axis=1).sort_values(ascending=False)

    report_lines: list[str] = ["# Feature Importance Summary", ""]
    report_lines.append("The table below ranks numeric drivers based on PCA loadings:")
    table = pd.DataFrame(
        {
            "importance_score": importance,
            "scaled_std": scaler.scale_,
        },
        index=numeric_cols,
    ).sort_values("importance_score", ascending=False)
    report_lines.append("```")
    report_lines.append(table.to_string(float_format=lambda x: f"{x:.4f}"))
    report_lines.append("```")

    report_path = Path("reports/feature_importance.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote feature importance report to {report_path.resolve()}")


if __name__ == "__main__":
    main()

