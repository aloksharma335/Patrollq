from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    data_path = Path("artifacts/data/crime_sample.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {data_path}")

    df = pd.read_parquet(data_path)

    summary = {
        "total_records": len(df),
        "time_range": f"{df['Date'].min()} to {df['Date'].max()}" if "Date" in df.columns else "N/A",
        "arrest_rate": df["Arrest"].mean() if "Arrest" in df.columns else None,
        "domestic_rate": df["Domestic"].mean() if "Domestic" in df.columns else None,
    }

    lat_range = (
        (df["Latitude"].min(), df["Latitude"].max())
        if "Latitude" in df.columns
        else None
    )
    lon_range = (
        (df["Longitude"].min(), df["Longitude"].max())
        if "Longitude" in df.columns
        else None
    )

    top_types = (
        df["Primary Type"].value_counts().head(10)
        if "Primary Type" in df.columns
        else pd.Series(dtype=int)
    )
    hourly = (
        df["Hour"].value_counts().sort_index()
        if "Hour" in df.columns
        else pd.Series(dtype=int)
    )
    monthly = (
        df["Month"].value_counts().sort_index()
        if "Month" in df.columns
        else pd.Series(dtype=int)
    )
    geo_clusters = (
        df["Geo_Cluster"].value_counts(dropna=False)
        if "Geo_Cluster" in df.columns
        else pd.Series(dtype=int)
    )
    temp_clusters = (
        df["Temp_Cluster"].value_counts(dropna=False)
        if "Temp_Cluster" in df.columns
        else pd.Series(dtype=int)
    )

    lines: list[str] = ["# PatrolIQ Exploratory Analysis", ""]
    lines.append("## Dataset Overview")
    lines.append(f"- Records analyzed: {summary['total_records']:,}")
    if summary["time_range"] != "N/A":
        lines.append(f"- Date coverage: {summary['time_range']}")
    if lat_range:
        lines.append(f"- Latitude range: {lat_range[0]:.3f} to {lat_range[1]:.3f}")
    if lon_range:
        lines.append(f"- Longitude range: {lon_range[0]:.3f} to {lon_range[1]:.3f}")
    if summary["arrest_rate"] is not None:
        lines.append(f"- Arrest rate: {summary['arrest_rate']*100:.1f}%")
    if summary["domestic_rate"] is not None:
        lines.append(f"- Domestic incidents: {summary['domestic_rate']*100:.1f}%")

    def fmt_table(series: pd.Series) -> str:
        return series.to_frame("count").to_string()

    def append_section(title: str, series: pd.Series) -> None:
        lines.extend(["", f"## {title}"])
        if not series.empty:
            lines.append("```")
            lines.append(fmt_table(series))
            lines.append("```")
        else:
            lines.append("_Not available_")

    append_section("Top 10 Crime Types", top_types)
    append_section("Hourly Pattern", hourly)
    append_section("Monthly Pattern", monthly)
    append_section("Geographic Cluster Coverage", geo_clusters)
    append_section("Temporal Cluster Coverage", temp_clusters)

    report_path = Path("reports/EDA_Report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote EDA report to {report_path.resolve()}")


if __name__ == "__main__":
    main()

