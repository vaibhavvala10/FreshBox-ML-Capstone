from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"

INPUT_FILE = RAW_DIR / "daily_city_orders.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "orders_forecast.csv"


# --------------------------------------------------
# LOAD AND CLEAN RAW DATA
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Raw input file not found: {INPUT_FILE}")

daily_orders_df = pd.read_csv(INPUT_FILE)

daily_orders_df["date"] = pd.to_datetime(
    daily_orders_df["date"]
)

before = len(daily_orders_df)
daily_orders_df = daily_orders_df.drop_duplicates().copy()

print("Raw data loaded:", daily_orders_df.shape)
print("Identical duplicate rows removed:", before - len(daily_orders_df))
print("Date range:", daily_orders_df["date"].min(), "to",
      daily_orders_df["date"].max())
print("Cities:", daily_orders_df["city"].nunique())

if daily_orders_df.duplicated(["date", "city"]).any():
    raise ValueError(
        "Duplicate date-city combinations remain after removing "
        "fully identical rows. Investigate before forecasting."
    )


# --------------------------------------------------
# CREATE LAG AND ROLLING FEATURES
# --------------------------------------------------

lag_df = daily_orders_df.sort_values(
    ["city", "date"]
).copy()

order_lookup = daily_orders_df[
    ["city", "date", "orders"]
].copy()

lag_7_lookup = order_lookup.copy()
lag_7_lookup["date"] += pd.Timedelta(days=7)
lag_7_lookup = lag_7_lookup.rename(
    columns={"orders": "lag_7"}
)

lag_14_lookup = order_lookup.copy()
lag_14_lookup["date"] += pd.Timedelta(days=14)
lag_14_lookup = lag_14_lookup.rename(
    columns={"orders": "lag_14"}
)

lag_df = lag_df.merge(
    lag_7_lookup,
    on=["city", "date"],
    how="left"
)

lag_df = lag_df.merge(
    lag_14_lookup,
    on=["city", "date"],
    how="left"
)

rolling_parts = []

for city, group in daily_orders_df.groupby("city"):
    group = group.sort_values("date").set_index("date")

    rolling = group["orders"].rolling(
        "7D",
        closed="left",
        min_periods=4
    ).mean()

    rolling_parts.append(
        pd.DataFrame({
            "city": city,
            "date": rolling.index,
            "rolling_mean_7": rolling.values
        })
    )

rolling_lookup = pd.concat(
    rolling_parts,
    ignore_index=True
)

lag_df = lag_df.merge(
    rolling_lookup,
    on=["city", "date"],
    how="left"
)

lag_df["day_of_week"] = lag_df["date"].dt.day_of_week
lag_df["month"] = lag_df["date"].dt.month
lag_df["day_of_year"] = lag_df["date"].dt.day_of_year

date_origin = daily_orders_df["date"].min()

lag_df["time_index"] = (
    lag_df["date"] - date_origin
).dt.days

lag_df = lag_df.dropna(
    subset=["lag_7", "lag_14", "rolling_mean_7"]
).copy()

feature_cols = [
    "city",
    "day_of_week",
    "month",
    "day_of_year",
    "time_index",
    "lag_7",
    "lag_14",
    "rolling_mean_7"
]

print("Rows with valid history features:", len(lag_df))
print("Feature columns:", feature_cols)


# --------------------------------------------------
# TRAIN FINAL RANDOM FOREST MODEL
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "city",
            OneHotEncoder(handle_unknown="ignore"),
            ["city"]
        )
    ],
    remainder="passthrough"
)

final_forecast_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

final_forecast_model.fit(
    lag_df[feature_cols],
    lag_df["orders"]
)

print("Final forecasting model trained.")
print("Training rows:", len(lag_df))
print("Last training date:", lag_df["date"].max())


# --------------------------------------------------
# RECURSIVE FORECAST: 1–28 JUNE 2026
# --------------------------------------------------

forecast_start = pd.Timestamp("2026-06-01")
forecast_end = pd.Timestamp("2026-06-28")

order_history_final = {
    (row.city, row.date): row.orders
    for row in daily_orders_df.itertuples(index=False)
}

cities = sorted(daily_orders_df["city"].unique())

june_forecast_rows = []

for forecast_date in pd.date_range(
    forecast_start,
    forecast_end
):
    for city in cities:

        lag_7 = order_history_final.get(
            (city, forecast_date - pd.Timedelta(days=7))
        )

        lag_14 = order_history_final.get(
            (city, forecast_date - pd.Timedelta(days=14))
        )

        previous_7_days = [
            order_history_final[
                (city, forecast_date - pd.Timedelta(days=i))
            ]
            for i in range(1, 8)
            if (
                city,
                forecast_date - pd.Timedelta(days=i)
            ) in order_history_final
        ]

        if (
            lag_7 is None
            or lag_14 is None
            or not previous_7_days
        ):
            raise ValueError(
                f"Insufficient history for {city} on {forecast_date.date()}"
            )

        features = pd.DataFrame([{
            "city": city,
            "day_of_week": forecast_date.day_of_week,
            "month": forecast_date.month,
            "day_of_year": forecast_date.day_of_year,
            "time_index": (forecast_date - date_origin).days,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "rolling_mean_7": np.mean(previous_7_days)
        }])

        predicted_orders = max(
            0,
            final_forecast_model.predict(features)[0]
        )

        june_forecast_rows.append({
            "date": forecast_date,
            "city": city,
            "predicted_orders": predicted_orders
        })

        order_history_final[
            (city, forecast_date)
        ] = predicted_orders


# --------------------------------------------------
# SAVE AND VALIDATE OUTPUT
# --------------------------------------------------

june_forecast = pd.DataFrame(june_forecast_rows)

orders_forecast = june_forecast[
    ["date", "city", "predicted_orders"]
].copy()

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

orders_forecast.to_csv(
    OUTPUT_FILE,
    index=False
)

saved_forecast = pd.read_csv(OUTPUT_FILE)

assert len(saved_forecast) == 336
assert saved_forecast["city"].nunique() == 12
assert saved_forecast["date"].nunique() == 28
assert saved_forecast.isna().sum().sum() == 0
assert (saved_forecast["predicted_orders"] >= 0).all()

print("\nPHASE 4 FORECAST COMPLETE")
print("-------------------------")
print("Saved:", OUTPUT_FILE)
print("Rows:", len(saved_forecast))
print("Cities:", saved_forecast["city"].nunique())
print("Date range:", saved_forecast["date"].min(),
      "to", saved_forecast["date"].max())
print("Total predicted orders:",
      round(saved_forecast["predicted_orders"].sum(), 2))
print("Missing values:", saved_forecast.isna().sum().sum())

print("\nForecast by city:")
print(
    saved_forecast.groupby("city")["predicted_orders"]
    .sum()
    .sort_values(ascending=False)
    .round(2)
)
