# Tourism Experience Analytics - Project Report

## Approach

The project integrates the transaction, user, geography, attraction, attraction-type, and visit-mode tables. It removes missing core fields, clips ratings to the valid 1-5 range, removes duplicate transactions, creates user and attraction profiles, and exports the cleaned dataset.

## Key results

- 52,930 source transactions were cleaned successfully.
- 33,530 unique users and 30 unique attractions were represented.
- Couples was the largest visit mode, with 21,620 transactions.
- Ratings are concentrated at 4 and 5, with 23,936 five-star and 17,966 four-star records.
- The rating model achieved R2 0.0681, MAE 0.7270, and RMSE 0.9368.
- The visit-mode classifier achieved 34.36% test accuracy.

## Business insights

- Tourism platforms can prioritize attractions with high visit counts and ratings in their marketing surfaces.
- Family, couples, and friends are the dominant visit modes, making them the strongest segments for targeted campaigns.
- The rating model can identify lower-expected-satisfaction attractions for service checks.
- Recommendation results combine visit popularity, historical attraction-type preferences, and average ratings.

## Product features

The Streamlit application includes a trend overview, rating and visit-mode predictions, personalized recommendations, and a filtered cleaned-data export.

## Next improvements

- Add stricter train-only profile features to reduce target leakage.
- Tune the classifier with class imbalance and temporal holdout strategies.
- Expand the attraction catalog to improve recommendation coverage.
- Compare Extra Trees against gradient boosting and collaborative filtering baselines.
