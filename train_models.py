from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"


def load_and_clean() -> tuple[pd.DataFrame, dict]:
    transaction = pd.read_excel(RAW_DIR / "Transaction.xlsx")
    user = pd.read_excel(RAW_DIR / "User.xlsx")
    city = pd.read_excel(RAW_DIR / "City.xlsx")
    types = pd.read_excel(RAW_DIR / "Type.xlsx")
    mode = pd.read_excel(RAW_DIR / "Mode.xlsx")
    continent = pd.read_excel(RAW_DIR / "Continent.xlsx")
    country = pd.read_excel(RAW_DIR / "Country.xlsx")
    region = pd.read_excel(RAW_DIR / "Region.xlsx")
    item = pd.read_excel(RAW_DIR / "Item.xlsx")

    transaction = transaction.rename(columns={"VisitMode": "VisitModeId"})

    for frame in (transaction, user, city, types, mode, continent, country, region, item):
        frame.replace(["-", "", "NA", "NaN"], pd.NA, inplace=True)

    df = transaction.merge(user, on="UserId", how="left", validate="many_to_one")
    df = df.merge(continent, on="ContinentId", how="left", validate="many_to_one")
    df = df.merge(region, on="RegionId", how="left", validate="many_to_one")
    df = df.merge(country, on="CountryId", how="left", validate="many_to_one")
    df = df.merge(city, on="CityId", how="left", validate="many_to_one")
    df = df.merge(mode, on="VisitModeId", how="left", validate="many_to_one")
    df = df.merge(item, on="AttractionId", how="left", validate="many_to_one")
    df = df.merge(types, on="AttractionTypeId", how="left", validate="many_to_one")
    df = df.merge(
        city.rename(columns={"CityId": "AttractionCityId", "CityName": "AttractionCity", "CountryId": "AttractionCountryId"}),
        on="AttractionCityId",
        how="left",
        validate="many_to_one",
    )

    for column in ("Attraction", "AttractionAddress", "AttractionType", "Continent", "Region", "Country", "CityName", "VisitMode"):
        df[column] = df[column].astype("string").str.strip()

    df = df.dropna(subset=["UserId", "AttractionId", "Rating", "VisitMode"])
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce").clip(1, 5)
    df = df.dropna(subset=["Rating"])
    df["VisitYear"] = pd.to_numeric(df["VisitYear"], errors="coerce")
    df["VisitMonth"] = pd.to_numeric(df["VisitMonth"], errors="coerce")
    df = df.drop_duplicates(subset=["TransactionId"])
    df["AttractionType"] = df["AttractionType"].fillna("Unknown")
    df["Continent"] = df["Continent"].fillna("Unknown")
    df["Region"] = df["Region"].fillna("Unknown")
    df["Country"] = df["Country"].fillna("Unknown")
    df["CityName"] = df["CityName"].fillna("Unknown")
    df["Attraction"] = df["Attraction"].fillna("Unknown attraction")

    user_profile = df.groupby("UserId", observed=True).agg(
        user_average_rating=("Rating", "mean"),
        user_visit_count=("TransactionId", "count"),
    )
    attraction_profile = df.groupby("AttractionId", observed=True).agg(
        attraction_average_rating=("Rating", "mean"),
        attraction_visit_count=("TransactionId", "count"),
    )
    df = df.join(user_profile, on="UserId").join(attraction_profile, on="AttractionId")

    cleaned_path = ROOT / "data" / "processed" / "tourism_cleaned.csv"
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cleaned_path, index=False)

    audit = {
        "source_rows": int(pd.read_excel(RAW_DIR / "Transaction.xlsx").shape[0]),
        "cleaned_rows": int(len(df)),
        "unique_users": int(df["UserId"].nunique()),
        "unique_attractions": int(df["AttractionId"].nunique()),
        "ratings": {str(k): int(v) for k, v in df["Rating"].value_counts().sort_index().items()},
        "visit_modes": {str(k): int(v) for k, v in df["VisitMode"].value_counts().items()},
    }
    return df, audit


def categorical_pipeline(model, categorical_features: list[str]):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        ],
        remainder="passthrough",
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train(df: pd.DataFrame) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    rating_features = [
        "Continent",
        "Region",
        "Country",
        "CityName",
        "VisitYear",
        "VisitMonth",
        "AttractionType",
        "Attraction",
        "attraction_average_rating",
        "attraction_visit_count",
    ]
    rating_data = df.dropna(subset=rating_features + ["Rating"])
    X_train, X_test, y_train, y_test = train_test_split(
        rating_data[rating_features],
        rating_data["Rating"],
        test_size=0.2,
        random_state=42,
    )
    rating_model = categorical_pipeline(
        ExtraTreesRegressor(n_estimators=60, random_state=42, n_jobs=-1, min_samples_leaf=3),
        [f for f in rating_features if f not in {"VisitYear", "VisitMonth", "attraction_average_rating", "attraction_visit_count"}],
    )
    rating_model.fit(X_train, y_train)
    rating_predictions = rating_model.predict(X_test)
    rating_metrics = {
        "r2": round(float(r2_score(y_test, rating_predictions)), 4),
        "mae": round(float(mean_absolute_error(y_test, rating_predictions)), 4),
        "rmse": round(float(mean_squared_error(y_test, rating_predictions) ** 0.5), 4),
    }
    joblib.dump(rating_model, MODEL_DIR / "rating_model.joblib")

    mode_features = [
        "Continent",
        "Region",
        "Country",
        "CityName",
        "VisitYear",
        "VisitMonth",
        "AttractionType",
        "Attraction",
        "Rating",
    ]
    mode_data = df.dropna(subset=mode_features + ["VisitMode"])
    X_train, X_test, y_train, y_test = train_test_split(
        mode_data[mode_features],
        mode_data["VisitMode"],
        test_size=0.2,
        random_state=42,
        stratify=mode_data["VisitMode"],
    )
    mode_model = categorical_pipeline(
        ExtraTreesClassifier(n_estimators=80, random_state=42, n_jobs=-1, min_samples_leaf=3, class_weight="balanced"),
        [f for f in mode_features if f not in {"VisitYear", "VisitMonth", "Rating"}],
    )
    mode_model.fit(X_train, y_train)
    mode_predictions = mode_model.predict(X_test)
    mode_metrics = {
        "accuracy": round(float(accuracy_score(y_test, mode_predictions)), 4),
        "report": classification_report(y_test, mode_predictions, zero_division=0),
    }
    joblib.dump(mode_model, MODEL_DIR / "visit_mode_model.joblib")

    return {"regression": rating_metrics, "classification": mode_metrics}


def main() -> None:
    df, audit = load_and_clean()
    metrics = train(df)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    with (ROOT / "data" / "processed" / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"audit": audit, "metrics": metrics}, handle, indent=2)
    print(json.dumps({"audit": audit, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
