from __future__ import annotations

import pathlib

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config


@st.cache_data(show_spinner=True, ttl=3600)
def load_sample_data() -> pd.DataFrame | None:
    """Load sample data with caching and error handling."""
    path = config.DATA_ARTIFACTS_DIR / "crime_sample.parquet"
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path, engine='pyarrow')
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


@st.cache_data(show_spinner=True, ttl=3600)
def load_embeddings(name: str) -> pd.DataFrame | None:
    """Load embeddings with caching and error handling."""
    path = config.EMBEDDINGS_ARTIFACTS_DIR / name
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path, engine='pyarrow')
    except Exception as e:
        st.warning(f"Error loading embeddings {name}: {e}")
        return None


def page_overview(df: pd.DataFrame) -> None:
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Records (sample)", f"{len(df):,}")
    with col2:
        n_types = df[config.COL_PRIMARY_TYPE].nunique() if config.COL_PRIMARY_TYPE in df.columns else 0
        st.metric("Crime Types", n_types)
    with col3:
        years = df[config.COL_YEAR].nunique() if config.COL_YEAR in df.columns else 0
        st.metric("Years Covered", years)

    st.markdown("#### Crime Type Distribution")
    if config.COL_PRIMARY_TYPE in df.columns:
        top_n = st.slider("Show top N crime types", 5, 25, 15)
        type_counts = (
            df[config.COL_PRIMARY_TYPE]
            .value_counts()
            .head(top_n)
            .reset_index()
        )
        type_counts.columns = ["Primary Type", "Count"]
        fig = px.bar(
            type_counts,
            x="Primary Type",
            y="Count",
            title="Top Crime Types",
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Hourly Crime Pattern")
    if config.COL_HOUR in df.columns:
        hourly = df[config.COL_HOUR].value_counts().sort_index()
        fig = px.line(
            x=hourly.index,
            y=hourly.values,
            labels={"x": "Hour of Day", "y": "Number of Crimes"},
            title="Crimes by Hour of Day",
        )
        st.plotly_chart(fig, use_container_width=True)


def page_geographic(df: pd.DataFrame) -> None:
    st.subheader("Geographic Crime Hotspots")

    if not {config.COL_LAT, config.COL_LON}.issubset(df.columns):
        st.warning("Latitude/Longitude columns not found in dataset.")
        return

    cluster_col = config.COL_GEO_CLUSTER if config.COL_GEO_CLUSTER in df.columns else None

    st.markdown("#### Map of Crime Incidents")
    if cluster_col:
        cluster_ids = sorted([c for c in df[cluster_col].dropna().unique() if pd.notna(c)])
        if not cluster_ids:
            st.warning("No valid cluster labels found.")
            return
        selected_clusters = st.multiselect(
            "Select clusters to display",
            options=cluster_ids,
            default=cluster_ids[:min(5, len(cluster_ids))],  # Limit default selection
        )
        if not selected_clusters:
            st.info("Please select at least one cluster to display.")
            return
        plot_df = df[df[cluster_col].isin(selected_clusters)]
    else:
        plot_df = df

    max_points = st.slider("Max points to display (sampling)", 5_000, 50_000, 20_000, step=5_000)
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=config.RANDOM_STATE)

    color = cluster_col if cluster_col else config.COL_PRIMARY_TYPE if config.COL_PRIMARY_TYPE in df.columns else None

    fig = px.scatter_mapbox(
        plot_df,
        lat=config.COL_LAT,
        lon=config.COL_LON,
        color=color,
        height=600,
        zoom=9,
        mapbox_style="carto-positron",
        hover_data=[config.COL_PRIMARY_TYPE] if config.COL_PRIMARY_TYPE in df.columns else None,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_temporal(df: pd.DataFrame) -> None:
    st.subheader("Temporal Crime Patterns")

    if config.COL_TEMP_CLUSTER in df.columns:
        cluster_ids = sorted([c for c in df[config.COL_TEMP_CLUSTER].dropna().unique() if pd.notna(c)])
        if not cluster_ids:
            st.warning("No valid temporal cluster labels found.")
            temp_df = df
        else:
            selected_cluster = st.selectbox("Select temporal cluster", options=cluster_ids)
            temp_df = df[df[config.COL_TEMP_CLUSTER] == selected_cluster]
            if len(temp_df) == 0:
                st.warning(f"No records found for cluster {selected_cluster}.")
                temp_df = df
    else:
        st.info("Temporal clusters not found. Showing overall patterns.")
        temp_df = df

    if config.COL_HOUR in temp_df.columns and config.COL_DAY_OF_WEEK in temp_df.columns:
        st.markdown("#### Hour vs Day-of-Week Heatmap")
        pivot = (
            temp_df.pivot_table(
                index=config.COL_DAY_OF_WEEK,
                columns=config.COL_HOUR,
                values=config.COL_ID,
                aggfunc="count",
            )
            .fillna(0)
        )
        # Sort days in logical order if present
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        pivot = pivot.reindex(day_order, axis=0)

        fig = px.imshow(
            pivot,
            labels=dict(x="Hour of Day", y="Day of Week", color="Crime Count"),
            aspect="auto",
            title="Crime Density by Hour and Day",
        )
        st.plotly_chart(fig, use_container_width=True)

    if config.COL_MONTH in temp_df.columns:
        st.markdown("#### Monthly Trend")
        monthly = (
            temp_df.groupby(config.COL_MONTH)[config.COL_ID]
            .count()
            .reindex(range(1, 13), fill_value=0)
        )
        fig = px.bar(
            x=monthly.index,
            y=monthly.values,
            labels={"x": "Month", "y": "Number of Crimes"},
            title="Crimes per Month",
        )
        st.plotly_chart(fig, use_container_width=True)


def page_dimensionality_reduction(df: pd.DataFrame) -> None:
    st.subheader("Dimensionality Reduction Visualizations")

    pca_df = load_embeddings("pca_2d.parquet")
    umap_df = load_embeddings("umap_2d.parquet")

    if pca_df is None and umap_df is None:
        st.warning("No PCA/UMAP embeddings found. Run the dimensionality reduction pipeline first.")
        return

    color_options = []
    if config.COL_PRIMARY_TYPE in df.columns:
        color_options.append(config.COL_PRIMARY_TYPE)
    if config.COL_GEO_CLUSTER in df.columns:
        color_options.append(config.COL_GEO_CLUSTER)
    if config.COL_TEMP_CLUSTER in df.columns:
        color_options.append(config.COL_TEMP_CLUSTER)

    color_by = st.selectbox(
        "Color points by",
        options=color_options or ["None"],
    )
    color_series = df.set_index(config.COL_ID)[color_by] if color_by in df.columns else None

    if pca_df is not None:
        st.markdown("#### PCA 2D Projection")
        try:
            p_df = pca_df.merge(df[[config.COL_ID]], on=config.COL_ID, how="inner")
            if len(p_df) == 0:
                st.warning("No matching records found between PCA embeddings and main dataset.")
            else:
                if color_series is not None:
                    p_df[color_by] = p_df[config.COL_ID].map(color_series)
                fig = px.scatter(
                    p_df,
                    x="pca_x",
                    y="pca_y",
                    color=color_by if color_by in p_df.columns else None,
                    title="PCA 2D Projection of Crime Patterns",
                    height=600,
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error displaying PCA visualization: {e}")

    if umap_df is not None:
        st.markdown("#### UMAP 2D Projection")
        try:
            u_df = umap_df.merge(df[[config.COL_ID]], on=config.COL_ID, how="inner")
            if len(u_df) == 0:
                st.warning("No matching records found between UMAP embeddings and main dataset.")
            else:
                if color_series is not None:
                    u_df[color_by] = u_df[config.COL_ID].map(color_series)
                fig = px.scatter(
                    u_df,
                    x="umap_x",
                    y="umap_y",
                    color=color_by if color_by in u_df.columns else None,
                    title="UMAP 2D Projection of Crime Patterns",
                    height=600,
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error displaying UMAP visualization: {e}")


def main() -> None:
    st.set_page_config(
        page_title="PatrolIQ - Smart Safety Analytics",
        layout="wide",
    )

    st.title("PatrolIQ - Smart Safety Analytics Platform")
    st.markdown(
        "Analyze Chicago crime patterns using unsupervised learning, clustering, and dimensionality reduction."
    )

    df = load_sample_data()
    if df is None:
        st.error(
            "Processed dataset not found. "
            "Please run the data preparation pipeline first:\n"
            "`python -m src.data_prep`"
        )
        return

    page = st.sidebar.selectbox(
        "Select Page",
        options=[
            "Overview",
            "Geographic Hotspots",
            "Temporal Patterns",
            "Dimensionality Reduction",
        ],
    )

    if page == "Overview":
        page_overview(df)
    elif page == "Geographic Hotspots":
        page_geographic(df)
    elif page == "Temporal Patterns":
        page_temporal(df)
    elif page == "Dimensionality Reduction":
        page_dimensionality_reduction(df)


if __name__ == "__main__":
    main()



# I am a data scientist and I am working on a project to analyze crime patterns in Chicago.
#I am using unsupervised learning, clustering, and dimensionality reduction to analyze the data.
#I am using the Chicago crime dataset to analyze the data.
#I am using the Streamlit library to create a web app to visualize the data.
#I am using the Plotly library to create the visualizations.
#I am using the Pandas library to load the data.
#I am using the Scikit-learn library to perform the clustering and dimensionality reduction.
#I am using the MLflow library to track the experiments.
#I am using the Streamlit library to create a web app to visualize the data.
#I am using the Plotly library to create the visualizations.
