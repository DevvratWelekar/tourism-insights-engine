from __future__ import annotations

from pathlib import Path

import joblib
import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "tourism_cleaned.csv"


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

        st.subheader("Visits over time", anchor=False)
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
        top_row_left, top_row_right = st.columns([1.4, 0.6])
        with top_row_left:
            st.altair_chart(
                alt.Chart(monthly)
                .mark_line(point=alt.OverlayMarkDef(size=35), color="#087E8B")
                .encode(
                    x=alt.X("Period:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=-35)),
                    y=alt.Y("visits:Q", title="Visits", axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("Period:T", title="Month", format="%B %Y"),
                        alt.Tooltip("visits:Q", title="Visits", format=","),
                        alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                    ],
                )
                .properties(height=280)
                .configure_axis(
                    gridColor="#E7EDF2",
                    domain=False,
                    labelColor="#526577",
                    titleColor="#526577",
                )
                .configure_view(stroke=None),
                alt="Monthly tourism visit trend",
            )

        with top_row_right:
            st.subheader("Visit modes", anchor=False)
            mode_data = dashboard_df.groupby("VisitMode", as_index=False).agg(
                visits=("TransactionId", "count")
            )
            mode_data["share"] = mode_data["visits"] / mode_data["visits"].sum()
            st.altair_chart(
                alt.Chart(mode_data)
                .mark_arc(innerRadius=55, outerRadius=100, stroke="#FFFFFF", strokeWidth=2)
                .encode(
                    theta=alt.Theta("visits:Q"),
                    color=alt.Color("VisitMode:N", title=None, scale=alt.Scale(scheme="tableau10")),
                    tooltip=[
                        alt.Tooltip("VisitMode:N", title="Visit mode"),
                        alt.Tooltip("visits:Q", title="Visits", format=","),
                        alt.Tooltip("share:Q", title="Share", format=".1%"),
                    ],
                )
                .properties(height=260)
                .configure_legend(orient="bottom", columns=2),
                alt="Share of transactions by visit mode",
            )

        st.subheader("Top attractions", anchor=False)
        attraction_data = (
            dashboard_df.groupby(["Attraction", "AttractionType"], as_index=False)
            .agg(
                visits=("TransactionId", "count"),
                average_rating=("Rating", "mean"),
            )
        )
        top_attractions = attraction_data.sort_values("visits", ascending=False).head(8)
        attraction_order = top_attractions["Attraction"].tolist()
        st.altair_chart(
            alt.Chart(top_attractions)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("visits:Q", title="Visits", axis=alt.Axis(format="~s")),
                y=alt.Y("Attraction:N", title=None, sort=attraction_order),
                color=alt.Color(
                    "average_rating:Q",
                    title="Average rating",
                    scale=alt.Scale(scheme="tealblues"),
                ),
                tooltip=[
                    alt.Tooltip("Attraction:N", title="Attraction"),
                    alt.Tooltip("AttractionType:N", title="Type"),
                    alt.Tooltip("visits:Q", title="Visits", format=","),
                    alt.Tooltip("average_rating:Q", title="Avg rating", format=".2f"),
                ],
            )
            .properties(height=300)
            .configure_axis(
                gridColor="#E7EDF2",
                domain=False,
                labelColor="#526577",
                titleColor="#526577",
            )
            .configure_view(stroke=None),
            alt="Top attractions ranked by visits, colored by average rating",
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
