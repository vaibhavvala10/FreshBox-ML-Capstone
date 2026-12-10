from pathlib import Path
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans

# Read the cleaned Phase 1 files
ROOT = Path(__file__).resolve().parents[1]
monthly = pd.read_csv(ROOT / "data" / "monthly_clean.csv")

# Recreate the exact customer-level aggregation from Phase 2
customer_activity = monthly.groupby("customer_id").agg(
    active_months=("month", "nunique"),
    avg_orders=("orders", "mean"),
    median_order_value=("order_value_inr", "median"),
    median_discount=("discount_used_inr", "median"),
    avg_skipped_weeks=("skipped_weeks", "mean"),
    avg_rating=("avg_rating_clean", "mean"),
    avg_support_tickets=("support_tickets", "mean"),
    avg_delivery_delays=("delivery_delays", "mean"),
    avg_payment_failures=("payment_failures", "mean"),
    avg_app_sessions=("app_sessions", "mean"),
    rating_response_rate=(
        "avg_rating_clean",
        lambda x: x.notna().mean()
    )
).reset_index()

# Features used by the original notebook
features = [
    "active_months",
    "avg_orders",
    "median_order_value",
    "median_discount",
    "avg_skipped_weeks",
    "avg_rating",
    "avg_support_tickets",
    "avg_delivery_delays",
    "avg_payment_failures",
    "avg_app_sessions",
    "rating_response_rate"
]

X = customer_activity[features].copy()

# Impute missing ratings
X["avg_rating"] = X["avg_rating"].fillna(
    X["avg_rating"].median()
)

# Cap extreme spending values at the 1st and 99th percentiles
for col in ["median_order_value", "median_discount"]:
    lower = X[col].quantile(0.01)
    upper = X[col].quantile(0.99)
    X[col] = X[col].clip(lower=lower, upper=upper)

# Scale and fit the original four-cluster model
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

customer_activity["cluster"] = model.fit_predict(X_scaled)

# Save the reconstructed customer segments
output_path = ROOT / "data" / "customer_segments.csv"
customer_activity.to_csv(output_path, index=False)

# Validation
print("\nCustomer segments saved:", output_path)
print("Shape:", customer_activity.shape)
print("Unique customers:", customer_activity["customer_id"].nunique())

print("\nCluster distribution:")
print(customer_activity["cluster"].value_counts().sort_index())

print("\nFirst five rows:")
print(customer_activity.head())
