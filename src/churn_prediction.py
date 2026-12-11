from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
DATA_DIR = PROJECT_DIR / "data"

RANDOM_STATE = 42
CHURN_THRESHOLD = 0.60


def build_city_monthly_features(daily_df):
    required = {
        "date",
        "city",
        "orders",
        "active_subscribers",
        "promotion_running",
        "public_holiday"
    }
    missing = required - set(daily_df.columns)
    if missing:
        raise ValueError(
            f"Daily city data is missing columns: {sorted(missing)}"
        )

    daily_features = daily_df.copy()
    daily_features["date"] = pd.to_datetime(daily_features["date"])
    daily_features["snapshot_month"] = (
        (daily_features["date"].dt.year - 2025) * 12
        + daily_features["date"].dt.month
    )

    city_monthly = (
        daily_features
        .groupby(["city", "snapshot_month"])
        .agg(
            city_daily_orders_mean=("orders", "mean"),
            city_active_subscribers_mean=(
                "active_subscribers",
                "mean"
            ),
            city_promotion_days=("promotion_running", "sum"),
            city_public_holiday_days=("public_holiday", "sum"),
            city_daily_records=("date", "count"),
            city_orders_observed_days=("orders", "count")
        )
        .reset_index()
    )
    city_monthly["city_missing_days"] = (
        city_monthly["city_daily_records"]
        - city_monthly["city_orders_observed_days"]
    )
    return city_monthly


def build_history_features(keys, monthly_df):
    required = {
        "customer_id",
        "month",
        "orders",
        "app_sessions",
        "support_tickets",
        "skipped_weeks",
        "order_value_inr",
        "delivery_delays",
        "payment_failures"
    }
    missing = required - set(monthly_df.columns)
    if missing:
        raise ValueError(
            f"Monthly activity is missing columns: {sorted(missing)}"
        )
    if monthly_df.duplicated(["customer_id", "month"]).any():
        raise ValueError("Monthly activity has duplicate customer-month rows.")
    if keys.duplicated(["customer_id", "snapshot_month"]).any():
        raise ValueError("Historical feature keys are not unique.")

    history = keys[["customer_id", "snapshot_month"]].copy()

    previous_month = monthly_df[[
        "customer_id",
        "month",
        "orders",
        "app_sessions",
        "support_tickets",
        "skipped_weeks",
        "order_value_inr",
        "delivery_delays",
        "payment_failures"
    ]].copy()
    previous_month["snapshot_month"] = previous_month["month"] + 1
    previous_month = previous_month.rename(columns={
        "orders": "previous_month_orders",
        "app_sessions": "previous_month_app_sessions",
        "support_tickets": "previous_month_support_tickets",
        "skipped_weeks": "previous_month_skipped_weeks",
        "order_value_inr": "previous_month_order_value",
        "delivery_delays": "previous_month_delivery_delays",
        "payment_failures": "previous_month_payment_failures"
    }).drop(columns="month")

    history = history.merge(
        previous_month,
        on=["customer_id", "snapshot_month"],
        how="left",
        validate="one_to_one"
    )

    for lag in (1, 2, 3):
        lag_data = monthly_df[
            ["customer_id", "month", "orders", "app_sessions"]
        ].copy()
        lag_data["snapshot_month"] = lag_data["month"] + lag
        lag_data = lag_data.rename(columns={
            "orders": f"orders_lag_{lag}",
            "app_sessions": f"app_sessions_lag_{lag}"
        }).drop(columns="month")
        history = history.merge(
            lag_data,
            on=["customer_id", "snapshot_month"],
            how="left",
            validate="one_to_one"
        )

    order_lags = [f"orders_lag_{lag}" for lag in (1, 2, 3)]
    session_lags = [f"app_sessions_lag_{lag}" for lag in (1, 2, 3)]
    history["previous_3_month_avg_orders"] = history[
        order_lags
    ].mean(axis=1)
    history["previous_3_month_avg_app_sessions"] = history[
        session_lags
    ].mean(axis=1)
    history["previous_months_available_orders"] = (
        history[order_lags].notna().sum(axis=1)
    )
    history["previous_months_available_sessions"] = (
        history[session_lags].notna().sum(axis=1)
    )

    return history.drop(columns=order_lags + session_lags)


def prepare_training_data(labels, customers, monthly_df, city_monthly):
    required_labels = {
        "customer_id",
        "snapshot_month",
        "churned_next_month"
    }
    missing = required_labels - set(labels.columns)
    if missing:
        raise ValueError(
            f"Training labels are missing columns: {sorted(missing)}"
        )
    if labels.duplicated(["customer_id", "snapshot_month"]).any():
        raise ValueError("Training labels have duplicate customer-month rows.")
    if customers["customer_id"].duplicated().any():
        raise ValueError("Clean customer profiles contain duplicate IDs.")

    churn_data = labels.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )
    if churn_data["city"].isna().any():
        raise ValueError("Some training labels have no customer profile.")

    churn_data = churn_data.merge(
        monthly_df,
        left_on=["customer_id", "snapshot_month"],
        right_on=["customer_id", "month"],
        how="left",
        validate="one_to_one"
    )
    if churn_data["month"].isna().any():
        raise ValueError("Some training labels have no monthly activity.")

    churn_data["rating_missing"] = (
        churn_data["avg_rating"].isna().astype(int)
    )
    churn_data["plan_type_missing"] = (
        churn_data["plan_type"].isna().astype(int)
    )
    churn_data["last_login_missing"] = (
        churn_data["last_login_date"].isna().astype(int)
    )
    churn_data["plan_type"] = churn_data["plan_type"].fillna("Unknown")
    churn_data = churn_data.drop(columns="avg_rating")

    city_training = city_monthly[
        city_monthly["snapshot_month"].between(3, 14)
    ]
    churn_data = churn_data.merge(
        city_training,
        on=["city", "snapshot_month"],
        how="left",
        validate="many_to_one"
    )

    history = build_history_features(
        labels[["customer_id", "snapshot_month"]],
        monthly_df
    )
    return churn_data.merge(
        history,
        on=["customer_id", "snapshot_month"],
        how="left",
        validate="one_to_one"
    )


def prepare_test_data(test_df, customers, monthly_df, city_monthly):
    if test_df["customer_id"].duplicated().any():
        raise ValueError("Test features contain duplicate customer IDs.")

    test_data = test_df.rename(
        columns={"month": "snapshot_month"}
    ).copy()
    test_data = test_data.merge(
        customers,
        on="customer_id",
        how="left",
        validate="one_to_one"
    )
    if test_data["city"].isna().any():
        raise ValueError("Some test rows have no customer profile.")

    test_data["rating_missing"] = (
        test_data["avg_rating"].isna().astype(int)
    )
    test_data["avg_rating_clean"] = np.where(
        test_data["avg_rating"] > 5,
        test_data["avg_rating"] / 2,
        test_data["avg_rating"]
    )
    test_data["plan_type_missing"] = (
        test_data["plan_type"].isna().astype(int)
    )
    test_data["plan_type"] = test_data["plan_type"].fillna("Unknown")
    test_data = test_data.drop(
        columns=["avg_rating", "last_login_date"],
        errors="ignore"
    )

    test_data["negative_order_value"] = (
        test_data["order_value_inr"] < 0
    )
    test_data["high_order_value"] = (
        test_data["order_value_inr"] > 12300
    )
    test_data["high_discount"] = (
        test_data["discount_used_inr"] > 984
    )
    test_data["high_app_sessions"] = (
        test_data["app_sessions"] > 20
    )

    history = build_history_features(
        test_data[["customer_id", "snapshot_month"]],
        monthly_df
    )
    test_data = test_data.merge(
        history,
        on=["customer_id", "snapshot_month"],
        how="left",
        validate="one_to_one"
    )

    city_test = city_monthly[
        city_monthly["snapshot_month"] == 15
    ]
    return test_data.merge(
        city_test,
        on=["city", "snapshot_month"],
        how="left",
        validate="many_to_one"
    )


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(RAW_DIR / "labels_train.csv")
    customers = pd.read_csv(DATA_DIR / "clean_customers.csv")
    monthly_df = pd.read_csv(DATA_DIR / "monthly_clean.csv")
    daily_df = pd.read_csv(DATA_DIR / "daily_clean.csv")
    test_df = pd.read_csv(RAW_DIR / "test_features.csv")

    customers["signup_date"] = pd.to_datetime(customers["signup_date"])
    customers["signup_month"] = pd.to_datetime(customers["signup_month"])
    monthly_df["last_login_date"] = pd.to_datetime(
        monthly_df["last_login_date"]
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    city_monthly = build_city_monthly_features(daily_df)
    churn_data = prepare_training_data(
        labels,
        customers,
        monthly_df,
        city_monthly
    )

    excluded_columns = {
        "customer_id",
        "churned_next_month",
        "month",
        "signup_month",
        "signup_date",
        "last_login_date",
        "last_login_missing",
        "login_month_mismatch",
        "login_after_activity_period",
        "zero_sessions_with_login"
    }
    feature_columns = [
        column
        for column in churn_data.columns
        if column not in excluded_columns
    ]

    train_mask = churn_data["snapshot_month"].between(3, 11)
    validation_mask = churn_data["snapshot_month"].between(12, 14)
    if not train_mask.any() or not validation_mask.any():
        raise ValueError(
            "Expected training months 3-11 and validation months 12-14."
        )

    X_train = churn_data.loc[train_mask, feature_columns]
    y_train = churn_data.loc[train_mask, "churned_next_month"]
    X_validation = churn_data.loc[validation_mask, feature_columns]
    y_validation = churn_data.loc[
        validation_mask, "churned_next_month"
    ]

    numerical_features = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numerical_features),
        ("cat", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    final_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE
        ))
    ])

    final_X = churn_data[feature_columns]
    final_y = churn_data["churned_next_month"]
    final_model.fit(final_X, final_y)

    test_data = prepare_test_data(
        test_df,
        customers,
        monthly_df,
        city_monthly
    )
    missing_features = set(feature_columns) - set(test_data.columns)
    if missing_features:
        raise ValueError(
            "Month 15 data is missing model features: "
            f"{sorted(missing_features)}"
        )

    probabilities = final_model.predict_proba(
        test_data[feature_columns]
    )[:, 1]
    predictions = pd.DataFrame({
        "customer_id": test_data["customer_id"],
        "churn_probability": probabilities
    })
    predictions["predicted_churn"] = (
        predictions["churn_probability"] >= CHURN_THRESHOLD
    ).astype(int)
    predictions["risk_status"] = np.where(
        predictions["predicted_churn"] == 1,
        "At Risk",
        "Not At Risk"
    )
    predictions = predictions.sort_values(
        "churn_probability",
        ascending=False
    ).reset_index(drop=True)

    full_output = DATA_DIR / "freshbox_month15_churn_predictions.csv"
    submission_output = DATA_DIR / "churn_test.csv"
    predictions.to_csv(full_output, index=False)
    predictions[["customer_id", "churn_probability"]].to_csv(
        submission_output,
        index=False
    )

    saved = pd.read_csv(submission_output)
    if len(saved) != len(test_df):
        raise ValueError("Churn output row count does not match test data.")
    if saved["customer_id"].duplicated().any():
        raise ValueError("Churn output contains duplicate customer IDs.")
    if saved["churn_probability"].isna().any() or not saved[
        "churn_probability"
    ].between(0, 1).all():
        raise ValueError("Churn output contains invalid probabilities.")

    print("Final Logistic Regression model trained.")
    print("Training rows:", len(final_X))
    print("Feature count:", len(feature_columns))
    print("Training split:", len(X_train), "rows")
    print("Validation split:", len(X_validation), "rows")
    print("Validation churn rate:", round(y_validation.mean(), 4))
    print("Month 15 predictions:", len(saved))
    print("Full predictions saved:", full_output)
    print("Submission file saved:", submission_output)


if __name__ == "__main__":
    main()
