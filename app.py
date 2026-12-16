from __future__ import annotations

import json
from pathlib import Path

import joblib
import altair as alt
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

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
else:
    metrics = {"audit": {}, "metrics": {}}

st.title("Tourism experience intelligence", icon=":material/explore:")
st.caption("A decision dashboard for destination demand, visitor mix, and attraction performance.")

with st.sidebar:
    st.title("Explore the data", icon=":material/tune:")
    st.caption("Use slicers to update every overview visual.")

    year_values = sorted(df["VisitYear"].dropna().astype(int).unique().tolist())
    selected_years = st.slider(
        "Visit year",
        min_value=min(year_values),
        max_value=max(year_values),
        value=(min(year_values), max(year_values)),
        key="dashboard_years",
    )
    selected_continents = st.multiselect(
        "Visitor continent",
        sorted(df["Continent"].dropna().unique().tolist()),
        key="dashboard_continents",
    )
    selected_countries = st.multiselect(
        "Visitor country",
        sorted(df["Country"].dropna().unique().tolist()),
        key="dashboard_countries",
    )
    selected_modes = st.multiselect(
        "Visit mode",
        sorted(df["VisitMode"].dropna().unique().tolist()),
        key="dashboard_modes",
    )
    selected_types = st.multiselect(
        "Attraction type",
        sorted(df["AttractionType"].dropna().unique().tolist()),
        key="dashboard_types",
    )

    st.caption("Source: tourism transaction and reference tables")

dashboard_df = df[df["VisitYear"].between(selected_years[0], selected_years[1])]
if selected_continents:
    dashboard_df = dashboard_df[dashboard_df["Continent"].isin(selected_continents)]
if selected_countries:
    dashboard_df = dashboard_df[dashboard_df["Country"].isin(selected_countries)]
if selected_modes:
    dashboard_df = dashboard_df[dashboard_df["VisitMode"].isin(selected_modes)]
if selected_types:
    dashboard_df = dashboard_df[dashboard_df["AttractionType"].isin(selected_types)]

if dashboard_df.empty:
    st.warning("No transactions match these filters. Expand the slicers to see the dashboard.")

overview_tab, prediction_tab, recommendation_tab, data_tab = st.tabs(
    ["Executive overview", "Rating and visit mode", "Recommendations", "Data explorer"]
)

with overview_tab:
    if not dashboard_df.empty:
        years_in_view = sorted(dashboard_df["VisitYear"].dropna().astype(int).unique())
        latest_year = years_in_view[-1]
        previous_year = years_in_view[-2] if len(years_in_view) > 1 else None
        latest_data = dashboard_df[dashboard_df["VisitYear"] == latest_year]
        previous_data = (
            dashboard_df[dashboard_df["VisitYear"] == previous_year]
            if previous_year is not None
            else pd.DataFrame()
        )

        def percent_delta(current: float, previous: float) -> str | None:
            if previous == 0:
                return None
            return f"{(current - previous) / previous:+.1%}"

        transaction_delta = (
            percent_delta(len(latest_data), len(previous_data))
            if previous_year is not None
            else None
        )
        rating_delta = (
            percent_delta(latest_data["Rating"].mean(), previous_data["Rating"].mean())
            if previous_year is not None and not previous_data.empty
            else None
        )

        with st.container(horizontal=True):
            st.metric(
                "Visits",
                f"{len(dashboard_df):,}",
                delta=transaction_delta,
                delta_description=f"{latest_year} vs {previous_year}" if previous_year else None,
                border=True,
            )
            st.metric(
                "Unique visitors",
                f"{dashboard_df['UserId'].nunique():,}",
                border=True,
            )
            st.metric(
                "Average experience",
                f"{dashboard_df['Rating'].mean():.2f} / 5",
                delta=rating_delta,
                delta_description=f"{latest_year} vs {previous_year}" if previous_year else None,
                border=True,
            )
            st.metric(
                "Attractions visited",
                f"{dashboard_df['AttractionId'].nunique():,}",
                border=True,
            )

        st.subheader("Demand over time", anchor=False)
        monthly = (
            dashboard_df.groupby(["VisitYear", "VisitMonth"], as_index=False)
            .agg(visits=("TransactionId", "count"), average_rating=("Rating", "mean"))
            .sort_values(["VisitYear", "VisitMonth"])
        )
        monthly["Period"] = pd.to_datetime(
            monthly["VisitYear"].astype(int).astype(str)
            + "-"
            + monthly["VisitMonth"].astype(int).astype(str).str.zfill(2)
            + "-01"
        )
        trend = (
            alt.Chart(monthly)
            .mark_area(
                line={"color": "#087E8B", "strokeWidth": 2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="#087E8B", offset=0),
                        alt.GradientStop(color="#087E8B", offset=1),
                    ],
                    x1=1,
                    x2=1,
                    y1=0,
                    y2=1,
                ),
                opacity=0.16,
            )
            .encode(
                x=alt.X("Period:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=-35)),
                y=alt.Y("visits:Q", title="Visits", axis=alt.Axis(format="~s")),
                tooltip=[
                    alt.Tooltip("Period:T", title="Month", format="%B %Y"),
                    alt.Tooltip("visits:Q", title="Visits", format=","),
                    alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                ],
            )
            .properties(height=270)
        )
        trend_points = (
            alt.Chart(monthly)
            .mark_circle(size=42, color="#087E8B", opacity=0.9)
            .encode(
                x="Period:T",
                y="visits:Q",
                tooltip=[
                    alt.Tooltip("Period:T", title="Month", format="%B %Y"),
                    alt.Tooltip("visits:Q", title="Visits", format=","),
                ],
            )
        )
        st.altair_chart(
            (trend + trend_points).configure_axis(
                gridColor="#E7EDF2",
                domain=False,
                tickColor="#D7E0E7",
                labelColor="#526577",
                titleColor="#526577",
            ).configure_view(stroke=None),
            alt="Monthly tourism visits trend with transaction counts",
        )

        left, right = st.columns([1.15, 0.85])
        with left:
            st.subheader("Seasonality by year", anchor=False)
            heatmap_data = (
                dashboard_df.groupby(["VisitYear", "VisitMonth"], as_index=False)
                .agg(visits=("TransactionId", "count"), rating=("Rating", "mean"))
            )
            heatmap = (
                alt.Chart(heatmap_data)
                .mark_rect(cornerRadius=4)
                .encode(
                    x=alt.X(
                        "VisitMonth:O",
                        title=None,
                        sort=list(range(1, 13)),
                        axis=alt.Axis(labelExpr="['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][datum.value - 1]"),
                    ),
                    y=alt.Y("VisitYear:O", title=None, sort="descending"),
                    color=alt.Color(
                        "visits:Q",
                        title="Visits",
                        scale=alt.Scale(scheme="tealblues"),
                        legend=alt.Legend(orient="bottom", direction="horizontal"),
                    ),
                    tooltip=[
                        alt.Tooltip("VisitYear:O", title="Year"),
                        alt.Tooltip("VisitMonth:O", title="Month"),
                        alt.Tooltip("visits:Q", title="Visits", format=","),
                        alt.Tooltip("rating:Q", title="Avg rating", format=".2f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(
                heatmap.configure_axis(
                    grid=False,
                    domain=False,
                    labelColor="#526577",
                    titleColor="#526577",
                ).configure_view(stroke=None),
                alt="Calendar heatmap showing tourism visit volume by month and year",
            )

        with right:
            st.subheader("Visitor mix by continent", anchor=False)
            segment_data = (
                dashboard_df.groupby(["Continent", "VisitMode"], as_index=False)
                .agg(visits=("TransactionId", "count"))
            )
            segment_data["share"] = segment_data["visits"] / segment_data.groupby("Continent")["visits"].transform("sum")
            segment_chart = (
                alt.Chart(segment_data)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("share:Q", title="Share of visits", axis=alt.Axis(format="%")),
                    y=alt.Y("Continent:N", title=None, sort="-x"),
                    color=alt.Color(
                        "VisitMode:N",
                        title="Visit mode",
                        scale=alt.Scale(
                            domain=["Business", "Couples", "Family", "Friends", "Solo"],
                            range=["#355070", "#087E8B", "#58A6A6", "#F2A65A", "#C8553D"],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("Continent:N", title="Continent"),
                        alt.Tooltip("VisitMode:N", title="Visit mode"),
                        alt.Tooltip("visits:Q", title="Visits", format=","),
                        alt.Tooltip("share:Q", title="Share", format=".1%"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(
                segment_chart.configure_axis(
                    gridColor="#E7EDF2",
                    domain=False,
                    labelColor="#526577",
                    titleColor="#526577",
                ).configure_view(stroke=None),
                alt="Stacked comparison of visit-mode shares across visitor continents",
            )

        st.subheader("Attraction portfolio", anchor=False)
        attraction_data = (
            dashboard_df.groupby(["Attraction", "AttractionType"], as_index=False)
            .agg(
                visits=("TransactionId", "count"),
                average_rating=("Rating", "mean"),
                visitors=("UserId", "nunique"),
            )
        )
        portfolio = (
            alt.Chart(attraction_data)
            .mark_circle(opacity=0.82, stroke="#FFFFFF", strokeWidth=1.2)
            .encode(
                x=alt.X("visits:Q", title="Visit volume", axis=alt.Axis(format="~s")),
                y=alt.Y("average_rating:Q", title="Average rating", scale=alt.Scale(domain=[1, 5])),
                size=alt.Size("visitors:Q", title="Unique visitors", scale=alt.Scale(range=[80, 1100])),
                color=alt.Color(
                    "AttractionType:N",
                    title="Attraction type",
                    scale=alt.Scale(scheme="tableau10"),
                ),
                tooltip=[
                    alt.Tooltip("Attraction:N", title="Attraction"),
                    alt.Tooltip("AttractionType:N", title="Type"),
                    alt.Tooltip("visits:Q", title="Visits", format=","),
                    alt.Tooltip("visitors:Q", title="Unique visitors", format=","),
                    alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                ],
            )
            .properties(height=350)
        )
        avg_rating = float(attraction_data["average_rating"].mean())
        rating_rule = (
            alt.Chart(pd.DataFrame({"average": [avg_rating]}))
            .mark_rule(color="#65758B", strokeDash=[5, 4], opacity=0.8)
            .encode(y="average:Q")
        )
        st.altair_chart(
            (portfolio + rating_rule)
            .configure_axis(
                gridColor="#E7EDF2",
                domain=False,
                labelColor="#526577",
                titleColor="#526577",
            )
            .configure_view(stroke=None)
            .configure_legend(
                labelColor="#526577",
                titleColor="#526577",
                orient="bottom",
                columns=4,
            ),
            alt="Attraction portfolio comparing visit volume, average rating, and unique visitors",
        )

        bottom_left, bottom_right = st.columns(2)
        with bottom_left:
            st.subheader("Top destinations", anchor=False)
            top_attractions = (
                attraction_data.sort_values("visits", ascending=False)
                .head(8)
                .sort_values("visits", ascending=True)
            )
            bars = (
                alt.Chart(top_attractions)
                .mark_bar(cornerRadiusEnd=4, color="#087E8B")
                .encode(
                    x=alt.X("visits:Q", title="Visits", axis=alt.Axis(format="~s")),
                    y=alt.Y("Attraction:N", title=None, sort="-x"),
                    tooltip=[
                        alt.Tooltip("Attraction:N", title="Attraction"),
                        alt.Tooltip("AttractionType:N", title="Type"),
                        alt.Tooltip("visits:Q", title="Visits", format=","),
                        alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                    ],
                )
                .properties(height=270)
            )
            rating_dots = (
                alt.Chart(top_attractions)
                .mark_circle(size=65, color="#F2A65A", stroke="#FFFFFF", strokeWidth=1)
                .encode(
                    x=alt.X("visits:Q"),
                    y=alt.Y("Attraction:N", sort="-x"),
                    tooltip=[
                        alt.Tooltip("Attraction:N", title="Attraction"),
                        alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                    ],
                )
            )
            st.altair_chart(
                (bars + rating_dots)
                .configure_axis(
                    gridColor="#E7EDF2",
                    domain=False,
                    labelColor="#526577",
                    titleColor="#526577",
                )
                .configure_view(stroke=None),
                alt="Leading attractions ranked by visits, with rating detail on hover",
            )

        with bottom_right:
            st.subheader("Experience scorecard", anchor=False)
            model_metrics = metrics.get("metrics", {})
            regression_metrics = model_metrics.get("regression", {})
            classification_metrics = model_metrics.get("classification", {})
            st.metric("Rating model R2", regression_metrics.get("r2", "-"), border=True)
            st.metric("Visit-mode model accuracy", classification_metrics.get("accuracy", "-"), border=True)
            best_attraction = attraction_data.sort_values(
                ["average_rating", "visits"], ascending=False
            ).iloc[0]
            st.metric(
                "Highest-rated attraction",
                str(best_attraction["Attraction"]),
                f"{best_attraction['average_rating']:.2f} average",
                border=True,
            )
            st.caption(
                f"Showing {len(dashboard_df):,} transactions across "
                f"{dashboard_df['Country'].nunique():,} visitor countries."
            )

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
        rating_model, mode_model = load_models()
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
