# Tourism Experience Analytics

An end-to-end Streamlit application for tourism trend analysis, attraction-rating prediction, visit-mode classification, and personalized attraction recommendations.

## Features

- Cleans and joins transaction, user, geography, attraction, type, and visit-mode tables.
- Interactive executive dashboard with year, continent, country, visit-mode, and attraction-type slicers.
- Distinctive Altair visuals: monthly demand area trend, yearly seasonality heatmap, 100% stacked visitor mix, attraction portfolio bubble chart, and ranked attraction scorecard.
- Explores popularity, ratings, continents, and visit modes.
- Predicts attraction ratings with Extra Trees regression.
- Predicts visit mode with an Extra Trees classifier.
- Recommends unseen attractions using user history, preferred attraction types, popularity, and average rating.
- Provides a searchable data export for cleaned records.

## Setup

```powershell
python -m pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

The app uses source tables under `data/raw/` and generates cleaned data and models under `data/processed/` and `models/`.
