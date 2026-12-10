from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "raw_data"
DATA_DIR = PROJECT_DIR / "data"
REPORTS_DIR = PROJECT_DIR / "reports"

RANDOM_STATE = 42

DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("Loading Phase 3 datasets...")

labels_df = pd.read_csv(RAW_DIR / "labels_train.csv")
test_df = pd.read_csv(RAW_DIR / "test_features.csv")

clean_df = pd.read_csv(DATA_DIR / "clean_customers.csv")
monthly_clean_df = pd.read_csv(DATA_DIR / "monthly_clean.csv")

clean_df["signup_date"] = pd.to_datetime(clean_df["signup_date"])
clean_df["signup_month"] = pd.to_datetime(clean_df["signup_month"])
monthly_clean_df["last_login_date"] = pd.to_datetime(
    monthly_clean_df["last_login_date"]
)

print("Labels:", labels_df.shape)
print("Customers:", clean_df.shape)
print("Monthly activity:", monthly_clean_df.shape)
print("Test data:", test_df.shape)


# --------------------------------------------------
# 2. CREATE CHURN TRAINING DATA
# --------------------------------------------------

churn_data = labels_df.merge(
    clean_df,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

churn_data = churn_data.merge(
    monthly_clean_df,
    left_on=["customer_id", "snapshot_month"],
    right_on=["customer_id", "month"],
    how="left",
    validate="one_to_one"
)

churn_data["plan_type"] = churn_data["plan_type"].fillna("Unknown")

churn_data["rating_missing"] = (
    churn_data["avg_rating_clean"].isnull().astype(int)
)

churn_data.drop(columns=["avg_rating", "last_login_date"], inplace=True)

print("Churn training data:", churn_data.shape)


# --------------------------------------------------
# 3. CREATE HISTORICAL TRAINING FEATURES
# --------------------------------------------------

print("Creating historical training features...")

history_source = monthly_clean_df.copy()

history_features = labels_df[
    ["customer_id", "snapshot_month"]
].copy()

# Previous-month features
previous_month = history_source.copy()
previous_month["snapshot_month"] = previous_month["month"] + 1

previous_month = previous_month.rename(columns={
    "orders": "previous_month_orders",
    "app_sessions": "previous_month_app_sessions",
    "support_tickets": "previous_month_support_tickets",
    "skipped_weeks": "previous_month_skipped_weeks",
    "order_value_inr": "previous_month_order_value",
    "delivery_delays": "previous_month_delivery_delays",
    "payment_failures": "previous_month_payment_failures"
})

previous_month = previous_month[[
    "customer_id",
    "snapshot_month",
    "previous_month_orders",
    "previous_month_app_sessions",
    "previous_month_support_tickets",
    "previous_month_skipped_weeks",
    "previous_month_order_value",
    "previous_month_delivery_delays",
    "previous_month_payment_failures"
]]

history_features = history_features.merge(
    previous_month,
    on=["customer_id", "snapshot_month"],
    how="left",
    validate="one_to_one"
)

# Previous three calendar months
for lag in [1, 2, 3]:
    previous_data = history_source[
        ["customer_id", "month", "orders", "app_sessions"]
    ].copy()

    previous_data["snapshot_month"] = previous_data["month"] + lag

    previous_data = previous_data.rename(columns={
        "orders": f"orders_lag_{lag}",
        "app_sessions": f"app_sessions_lag_{lag}"
    })

    history_features = history_features.merge(
        previous_data.drop(columns="month"),
        on=["customer_id", "snapshot_month"],
        how="left",
        validate="one_to_one"
    )

order_cols = ["orders_lag_1", "orders_lag_2", "orders_lag_3"]
session_cols = [
    "app_sessions_lag_1",
    "app_sessions_lag_2",
    "app_sessions_lag_3"
]

history_features["previous_3_month_avg_orders"] = (
    history_features[order_cols].mean(axis=1)
)

history_features["previous_3_month_avg_app_sessions"] = (
    history_features[session_cols].mean(axis=1)
)

# Remove temporary lag columns, as in the original notebook
history_features.drop(
    columns=order_cols + session_cols,
    inplace=True
)

# Correct availability counts: count non-missing values
# across the previous three calendar months.
for feature in ["orders", "app_sessions"]:

    availability = labels_df[
        ["customer_id", "snapshot_month"]
    ].copy()

    for lag in [1, 2, 3]:
        previous_data = monthly_clean_df[
            ["customer_id", "month", feature]
        ].copy()

        previous_data["snapshot_month"] = (
            previous_data["month"] + lag
        )

        previous_data = previous_data.rename(
            columns={feature: f"{feature}_lag_{lag}"}
        )

        availability = availability.merge(
            previous_data[
                ["customer_id", "snapshot_month", f"{feature}_lag_{lag}"]
            ],
            on=["customer_id", "snapshot_month"],
            how="left",
            validate="one_to_one"
        )

    lag_cols = [f"{feature}_lag_{lag}" for lag in [1, 2, 3]]

    availability[f"previous_months_available_{feature}"] = (
        availability[lag_cols].notna().sum(axis=1)
    )

    history_features[
        f"previous_months_available_{feature}"
    ] = availability[
        f"previous_months_available_{feature}"
    ].values

history_features["previous_months_available"] = (
    history_features["previous_months_available_orders"]
)

history_features.drop(
    columns=[
        "previous_months_available_orders",
        "previous_months_available_app_sessions",
        "previous_months_available_sessions"
    ],
    errors="ignore",
    inplace=True
)

churn_data = churn_data.merge(
    history_features,
    on=["customer_id", "snapshot_month"],
    how="left",
    validate="one_to_one"
)

print("Historical features added:", history_features.shape)


# --------------------------------------------------
# 4. SELECT MODEL FEATURES
# --------------------------------------------------

columns_to_exclude = [
    "customer_id",
    "churned_next_month",
    "signup_date",
    "signup_month",
    "month",
    "login_month_mismatch",
    "login_after_activity_period",
    "zero_sessions_with_login"
]

feature_columns = [
    col for col in churn_data.columns
    if col not in columns_to_exclude
]

# Same temporal split as the notebook
train_data = churn_data[
    churn_data["snapshot_month"].between(3, 11)
].copy()

val_data = churn_data[
    churn_data["snapshot_month"].between(12, 14)
].copy()

X_train = train_data[feature_columns]
y_train = train_data["churned_next_month"]

X_val = val_data[feature_columns]
y_val = val_data["churned_next_month"]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Feature count:", len(feature_columns))


# --------------------------------------------------
# 5. BUILD PREPROCESSOR AND FINAL MODEL
# --------------------------------------------------

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X_train.select_dtypes(
    exclude=["object"]
).columns.tolist()

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Final training on all labelled snapshots, months 3–14
final_train_data = churn_data[
    churn_data["snapshot_month"].between(3, 14)
].copy()

X_final_train = final_train_data[feature_columns]
y_final_train = final_train_data["churned_next_month"]

final_gb_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    ))
])

print("Training final Gradient Boosting model...")
final_gb_model.fit(X_final_train, y_final_train)

print("Final model trained.")


# --------------------------------------------------
# 6. PREPARE MONTH 15 TEST DATA
# --------------------------------------------------

print("Preparing Month 15 test data...")

test_model_data = test_df.copy()

# Month 15 anomaly flags: preserve notebook thresholds
test_model_data["negative_order_value"] = (
    test_model_data["order_value_inr"] < 0
)

test_model_data["high_order_value"] = (
    test_model_data["order_value_inr"] > 12300
)

test_model_data["high_discount"] = (
    test_model_data["discount_used_inr"] > 984
)

test_model_data["high_app_sessions"] = (
    test_model_data["app_sessions"] > 20
)

# Customer profile
customer_profile_columns = [
    "customer_id",
    "city",
    "city_tier",
    "age_band",
    "household_size",
    "acquisition_channel",
    "plan_type",
    "diet_preference"
]

test_model_data = test_model_data.merge(
    clean_df[customer_profile_columns],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

test_model_data["plan_type"] = (
    test_model_data["plan_type"].fillna("Unknown")
)

# Month 15 rating features
test_model_data["rating_missing"] = (
    test_model_data["avg_rating"].isna().astype(int)
)

test_model_data["avg_rating_clean"] = np.where(
    test_model_data["avg_rating"] > 5,
    test_model_data["avg_rating"] / 2,
    test_model_data["avg_rating"]
)

test_model_data.drop(columns=["avg_rating"], inplace=True)


# --------------------------------------------------
# 7. MONTH 15 HISTORICAL FEATURES
# --------------------------------------------------

history_months = monthly_clean_df[
    monthly_clean_df["month"].between(12, 14)
].copy()

previous_month = history_months[
    history_months["month"] == 14
][[
    "customer_id",
    "orders",
    "app_sessions",
    "support_tickets",
    "skipped_weeks",
    "order_value_inr",
    "delivery_delays",
    "payment_failures"
]].copy()

previous_month = previous_month.rename(columns={
    "orders": "previous_month_orders",
    "app_sessions": "previous_month_app_sessions",
    "support_tickets": "previous_month_support_tickets",
    "skipped_weeks": "previous_month_skipped_weeks",
    "order_value_inr": "previous_month_order_value",
    "delivery_delays": "previous_month_delivery_delays",
    "payment_failures": "previous_month_payment_failures"
})

history_summary = (
    history_months
    .groupby("customer_id")
    .agg(
        previous_3_month_avg_orders=("orders", "mean"),
        previous_3_month_avg_app_sessions=("app_sessions", "mean"),
        previous_months_available=("orders", "count")
    )
    .reset_index()
)

test_model_data = test_model_data.merge(
    previous_month,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

test_model_data = test_model_data.merge(
    history_summary,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

test_model_data = test_model_data.rename(
    columns={"month": "snapshot_month"}
)


# --------------------------------------------------
# 8. ALIGN FEATURES AND PREDICT
# --------------------------------------------------

missing_features = set(feature_columns) - set(test_model_data.columns)

if missing_features:
    raise ValueError(
        f"Month 15 data is missing model features: {sorted(missing_features)}"
    )

X_test = test_model_data[feature_columns].copy()

print("Test feature shape:", X_test.shape)
print("Generating churn probabilities...")

churn_probabilities = final_gb_model.predict_proba(X_test)[:, 1]

test_predictions = pd.DataFrame({
    "customer_id": test_model_data["customer_id"],
    "churn_probability": churn_probabilities
})


# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

churn_output = DATA_DIR / "churn_test.csv"

test_predictions.to_csv(churn_output, index=False)

# Feature importance
gb_classifier = final_gb_model.named_steps["classifier"]

feature_names = (
    final_gb_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": gb_classifier.feature_importances_
}).sort_values(
    by="importance",
    ascending=False
)

feature_importance.head(15).to_csv(
    REPORTS_DIR / "churn_feature_importance.csv",
    index=False
)

# Churn driver comparison
driver_columns = [
    "app_sessions",
    "avg_rating_clean",
    "delivery_delays",
    "previous_month_delivery_delays",
    "payment_failures",
    "previous_month_payment_failures"
]

driver_summary = (
    churn_data
    .groupby("churned_next_month")[driver_columns]
    .mean()
    .T
)

driver_summary.columns = ["Did not churn", "Churned"]

driver_summary.to_csv(
    REPORTS_DIR / "churn_driver_comparison.csv"
)

# Save trained model
joblib.dump(
    final_gb_model,
    REPORTS_DIR / "freshbox_churn_model.pkl"
)


# --------------------------------------------------
# 10. VALIDATE OUTPUT
# --------------------------------------------------

saved = pd.read_csv(churn_output)

assert len(saved) == len(test_df), "Incorrect prediction row count."
assert saved.columns.tolist() == [
    "customer_id",
    "churn_probability"
]
assert saved["customer_id"].is_unique
assert saved["churn_probability"].notna().all()
assert saved["churn_probability"].between(0, 1).all()

print("\nPHASE 3 REBUILD COMPLETED")
print("Output:", churn_output)
print("Prediction rows:", len(saved))
print("Unique customers:", saved["customer_id"].nunique())
print("Missing values:", saved.isnull().sum().sum())
print("At-risk customers at 0.15:", (
    saved["churn_probability"] >= 0.15
).sum())
print("Feature importance and driver reports saved in reports/.")
print("Trained model saved in reports/.")
