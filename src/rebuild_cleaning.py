from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_data"
OUTPUT = ROOT / "data"

OUTPUT.mkdir(exist_ok=True)

# -----------------------------
# 1. Clean customer data
# -----------------------------
df = pd.read_csv(RAW / "customers.csv")

# Match original notebook: remove exact duplicate rows first
df = df.drop_duplicates().copy()

# Convert signup date
df["signup_date"] = pd.to_datetime(df["signup_date"])

clean_df = df.copy()

# Standardise city names
clean_df["city"] = clean_df["city"].str.strip().str.title()

city_mapping = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "New Delhi": "Delhi"
}

clean_df["city"] = clean_df["city"].replace(city_mapping)

# Resolve duplicate customer IDs
duplicate_ids = clean_df[
    clean_df["customer_id"].duplicated(keep=False)
].sort_values("customer_id")

same_details = (
    duplicate_ids
    .drop(columns="plan_type")
    .duplicated(keep=False)
)

clean_df.loc[duplicate_ids.index[same_details], "plan_type"] = pd.NA

clean_df = clean_df.drop_duplicates()

# Create signup month
clean_df["signup_month"] = clean_df["signup_date"].dt.to_period("M")

clean_df.to_csv(OUTPUT / "clean_customers.csv", index=False)

print("Customer cleaning complete:", clean_df.shape)
print("Duplicate customer IDs remaining:",
      clean_df["customer_id"].duplicated().sum())


# -----------------------------
# 2. Clean monthly activity
# -----------------------------
monthly_df = pd.read_csv(RAW / "monthly_activity.csv")

# Original notebook's monthly cleaning logic
monthly_clean_df = monthly_df.copy()

monthly_clean_df["last_login_date"] = pd.to_datetime(
    monthly_clean_df["last_login_date"]
)

monthly_clean_df["negative_order_value"] = (
    monthly_clean_df["order_value_inr"] < 0
)

monthly_clean_df["high_order_value"] = (
    (monthly_clean_df["orders"] > 0)
    & (monthly_clean_df["order_value_inr"] / monthly_clean_df["orders"] > 2460)
)

monthly_clean_df["high_discount"] = (
    monthly_clean_df["discount_used_inr"] > 1000
)

monthly_clean_df["avg_rating_clean"] = monthly_clean_df["avg_rating"].copy()

monthly_clean_df.loc[
    (monthly_clean_df["month"] >= 9)
    & (monthly_clean_df["avg_rating"] > 5),
    "avg_rating_clean"
] /= 2

q1 = monthly_clean_df["app_sessions"].quantile(0.25)
q3 = monthly_clean_df["app_sessions"].quantile(0.75)
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr

monthly_clean_df["high_app_sessions"] = (
    monthly_clean_df["app_sessions"] > upper_bound
)

monthly_clean_df["login_month_mismatch"] = (
    monthly_clean_df["last_login_date"].notna()
    & (monthly_clean_df["last_login_date"].dt.month != monthly_clean_df["month"])
)

monthly_clean_df["login_after_activity_period"] = (
    monthly_clean_df["last_login_date"] > pd.Timestamp("2026-02-28")
)

monthly_clean_df["zero_sessions_with_login"] = (
    (monthly_clean_df["app_sessions"] == 0)
    & monthly_clean_df["last_login_date"].notna()
)

monthly_clean_df.to_csv(OUTPUT / "monthly_clean.csv", index=False)

print("Monthly cleaning complete:", monthly_clean_df.shape)
print("App sessions upper bound:", upper_bound)
