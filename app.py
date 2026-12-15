from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "tourism_cleaned.csv"
METRICS_PATH = ROOT / "data" / "processed" / "model_metrics.json"


st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon=":material/landscape:",
    layout="wide",
)


@st.cache_data(ttl="15m")
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    rating_model = joblib.load(ROOT / "models" / "rating_model.joblib")
    mode_model = joblib.load(ROOT / "models" / "visit_mode_model.joblib")
    return rating_model, mode_model


df = load_data()
rating_model, mode_model = load_models()

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
else:
    metrics = {"audit": {}, "metrics": {}}

st.title("Tourism Experience Analytics")
st.caption("Explore tourism trends, predict visit mode, and discover personalized attractions.")

overview_tab, prediction_tab, recommendation_tab, data_tab = st.tabs(
    ["Overview", "Rating and visit mode", "Recommendations", "Data explorer"]
)

with overview_tab:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{len(df):,}", border=True)
    c2.metric("Users", f"{df['UserId'].nunique():,}", border=True)
    c3.metric("Attractions", f"{df['AttractionId'].nunique():,}", border=True)
    c4.metric("Average rating", f"{df['Rating'].mean():.2f}", border=True)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Most popular attractions")
            popular = (
                df.groupby(["Attraction", "AttractionType"], as_index=False)
                .agg(visits=("TransactionId", "count"), average_rating=("Rating", "mean"))
                .sort_values(["visits", "average_rating"], ascending=False)
                .head(12)
            )
            st.bar_chart(
                popular,
                x="Attraction",
                y="visits",
                horizontal=True,
                alt="Top attractions by number of visits",
            )
    with right:
        with st.container(border=True):
            st.subheader("Visit modes")
            modes = df["VisitMode"].value_counts().rename_axis("Visit mode").reset_index(name="Visits")
            st.bar_chart(modes, x="Visit mode", y="Visits", alt="Transaction count by visit mode")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("User distribution by continent")
            continent_users = (
                df.groupby("Continent")["UserId"].nunique().sort_values(ascending=False).reset_index(name="Users")
            )
            st.bar_chart(continent_users, x="Continent", y="Users", horizontal=True, alt="Unique users by continent")
    with right:
        with st.container(border=True):
            st.subheader("Rating distribution")
            rating_distribution = df["Rating"].value_counts().sort_index().rename_axis("Rating").reset_index(name="Visits")
            st.bar_chart(rating_distribution, x="Rating", y="Visits", alt="Distribution of attraction ratings")

    st.divider()
    model_metrics = metrics.get("metrics", {})
    st.subheader("Model performance")
    reg = model_metrics.get("regression", {})
    cls = model_metrics.get("classification", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rating R2", reg.get("r2", "-"), border=True)
    m2.metric("Rating RMSE", reg.get("rmse", "-"), border=True)
    m3.metric("Visit-mode accuracy", cls.get("accuracy", "-"), border=True)
    m4.metric("Visit-mode classes", df["VisitMode"].nunique(), border=True)

with prediction_tab:
    st.subheader("Predict a visit mode and attraction rating")
    with st.form("prediction_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            continent = st.selectbox("Continent", sorted(df["Continent"].dropna().unique().tolist()))
            region = st.selectbox(
                "Region",
                sorted(df.loc[df["Continent"] == continent, "Region"].dropna().unique().tolist()),
            )
            country = st.selectbox(
                "Country",
                sorted(df.loc[df["Region"] == region, "Country"].dropna().unique().tolist()),
            )
        with f2:
            city = st.selectbox(
                "City",
                sorted(df.loc[df["Country"] == country, "CityName"].dropna().unique().tolist()),
            )
            year = st.number_input("Visit year", min_value=2010, max_value=2035, value=2026, step=1)
            month = st.number_input("Visit month", min_value=1, max_value=12, value=6, step=1)
        with f3:
            attraction_type = st.selectbox("Attraction type", sorted(df["AttractionType"].dropna().unique().tolist()))
            attraction = st.selectbox(
                "Attraction",
                sorted(df.loc[df["AttractionType"] == attraction_type, "Attraction"].dropna().unique().tolist()),
            )
            rating = st.slider("Expected rating", 1.0, 5.0, 4.0, 0.5)
        submitted = st.form_submit_button("Generate prediction", type="primary", width="stretch")

    if submitted:
        attraction_row = df[df["Attraction"] == attraction].iloc[0]
        type_row = pd.DataFrame(
            [{
                "Continent": continent,
                "Region": region,
                "Country": country,
                "CityName": city,
                "VisitYear": int(year),
                "VisitMonth": int(month),
                "AttractionType": attraction_type,
                "Attraction": attraction,
                "attraction_average_rating": float(attraction_row["attraction_average_rating"]),
                "attraction_visit_count": float(attraction_row["attraction_visit_count"]),
            }]
        )
        rating_prediction = float(rating_model.predict(type_row)[0])
        rating_prediction = max(1.0, min(5.0, rating_prediction))

        mode_row = type_row[
            ["Continent", "Region", "Country", "CityName", "VisitYear", "VisitMonth", "AttractionType", "Attraction"]
        ].copy()
        mode_row["Rating"] = rating
        mode_prediction = mode_model.predict(mode_row)[0]
        mode_probability = None
        if hasattr(mode_model.named_steps["model"], "predict_proba"):
            probabilities = mode_model.predict_proba(mode_row)[0]
            mode_probability = max(probabilities)

        p1, p2 = st.columns(2)
        p1.metric("Likely visit mode", str(mode_prediction), border=True)
        if mode_probability is not None:
            p1.caption(f"Model confidence: {mode_probability:.1%}")
        p2.metric("Predicted attraction rating", f"{rating_prediction:.2f} / 5", border=True)

with recommendation_tab:
    st.subheader("Personalized attraction recommendations")

    known_users = sorted(df["UserId"].unique().tolist())
    user_choice = st.selectbox("Choose a user profile", known_users)
    selected_type = st.selectbox(
        "Preferred attraction type",
        ["All types"] + sorted(df["AttractionType"].dropna().unique().tolist()),
    )
    top_n = st.slider("Number of recommendations", 3, 15, 8)

    user_history = df[df["UserId"] == user_choice]
    visited_ids = set(user_history["AttractionId"].dropna().astype(int).tolist())
    preferred_types = set(user_history["AttractionType"].dropna().tolist())

    attraction_summary = (
        df.groupby(["AttractionId", "Attraction", "AttractionType", "AttractionCity"], as_index=False)
        .agg(average_rating=("Rating", "mean"), visit_count=("TransactionId", "count"))
    )
    attraction_summary = attraction_summary[~attraction_summary["AttractionId"].astype(int).isin(visited_ids)].copy()
    if selected_type != "All types":
        attraction_summary = attraction_summary[
            attraction_summary["AttractionType"].astype(str).str.contains(selected_type, case=False, na=False)
        ]

    if not attraction_summary.empty:
        max_visits = attraction_summary["visit_count"].max()
        attraction_summary["Popularity"] = attraction_summary["visit_count"] / max(max_visits, 1)
        attraction_summary["Type match"] = attraction_summary["AttractionType"].isin(preferred_types).astype(float)
        attraction_summary["Rating score"] = attraction_summary["average_rating"] / 5.0
        attraction_summary["Recommendation score"] = (
            0.35 * attraction_summary["Popularity"]
            + 0.35 * attraction_summary["Type match"]
            + 0.30 * attraction_summary["Rating score"]
        )
        recommendations = attraction_summary.sort_values(
            ["Recommendation score", "average_rating", "visit_count"],
            ascending=False,
        ).head(top_n)

        st.dataframe(
            recommendations[
                ["Attraction", "AttractionType", "AttractionCity", "average_rating", "visit_count", "Recommendation score"]
            ].rename(columns={"average_rating": "Average rating", "visit_count": "Visits", "Recommendation score": "Score"}),
            hide_index=True,
            alt="Ranked personalized attraction recommendations",
            column_config={
                "Average rating": st.column_config.NumberColumn(format="%.2f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            },
        )

        chart_data = recommendations.head(10).sort_values("Recommendation score")
        st.bar_chart(
            chart_data,
            x="Attraction",
            y="Recommendation score",
            horizontal=True,
            alt="Top personalized attraction recommendation scores",
        )
    else:
        st.info("No unseen attractions match this profile and filter.")

    with st.expander("Your recent preferences"):
        if not user_history.empty:
            st.dataframe(
                user_history[["Attraction", "AttractionType", "VisitMode", "VisitYear", "VisitMonth", "Rating"]]
                .sort_values(["VisitYear", "VisitMonth"], ascending=False)
                .head(20),
                hide_index=True,
                alt="Selected user's recent tourism history",
            )

with data_tab:
    st.subheader("Explore the cleaned dataset")
    filter_type = st.selectbox(
        "Filter by attraction type",
        ["All"] + sorted(df["AttractionType"].dropna().unique().tolist()),
        key="data_type",
    )
    filtered = df if filter_type == "All" else df[df["AttractionType"] == filter_type]

    shown_columns = [
        "UserId",
        "TransactionId",
        "Continent",
        "Region",
        "Country",
        "CityName",
        "VisitYear",
        "VisitMonth",
        "VisitMode",
        "Attraction",
        "AttractionType",
        "Rating",
    ]
    st.dataframe(
        filtered[shown_columns].head(500),
        hide_index=True,
        alt="Sample of cleaned tourism transactions",
    )
    csv_data = filtered[shown_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        csv_data,
        file_name="tourism_filtered.csv",
        mime="text/csv",
        width="content",
    )
