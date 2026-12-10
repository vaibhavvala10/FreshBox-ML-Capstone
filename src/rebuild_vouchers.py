from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"

CHURN_FILE = PROJECT_DIR / "data" / "churn_test.csv"
TEST_FILE = RAW_DIR / "test_features.csv"

VOUCHER_FILE = PROJECT_DIR / "data" / "voucher_list.csv"
SENSITIVITY_FILE = (
    PROJECT_DIR / "data" / "phase5_sensitivity_analysis.csv"
)


# --------------------------------------------------
# BUSINESS SETTINGS
# --------------------------------------------------

BUDGET = 200000
VOUCHER_VALUE = 200
VOUCHER_EFFECTIVENESS = 0.30
EXTRA_MONTHS = 6
PROFIT_MARGIN = 0.25

MAX_VOUCHERS = BUDGET // VOUCHER_VALUE


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

churn_df = pd.read_csv(CHURN_FILE)
test_df = pd.read_csv(TEST_FILE)

required_churn = {"customer_id", "churn_probability"}
required_test = {"customer_id", "order_value_inr"}

if not required_churn.issubset(churn_df.columns):
    raise ValueError("Required columns missing from churn_test.csv")

if not required_test.issubset(test_df.columns):
    raise ValueError("Required columns missing from test_features.csv")

if churn_df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs in churn data")

if test_df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs in test data")

if churn_df["churn_probability"].isna().any():
    raise ValueError("Missing churn probabilities")

if not churn_df["churn_probability"].between(0, 1).all():
    raise ValueError("Churn probabilities must be between 0 and 1")

if test_df["order_value_inr"].isna().any():
    raise ValueError("Missing order values")

if (test_df["order_value_inr"] < 0).any():
    raise ValueError("Negative order values found")


# --------------------------------------------------
# MERGE CHURN AND CUSTOMER SPENDING
# --------------------------------------------------

voucher_df = churn_df.merge(
    test_df[["customer_id", "order_value_inr"]],
    on="customer_id",
    how="inner",
    validate="one_to_one"
)

if len(voucher_df) != len(churn_df):
    raise ValueError(
        "Not all churn customers matched with test customer data"
    )

if voucher_df["customer_id"].nunique() != len(churn_df):
    raise ValueError("Customer matching is not one-to-one")


# --------------------------------------------------
# CALCULATE EXPECTED NET VALUE
# --------------------------------------------------

voucher_df["expected_retention_profit"] = (
    voucher_df["churn_probability"]
    * VOUCHER_EFFECTIVENESS
    * EXTRA_MONTHS
    * voucher_df["order_value_inr"]
    * PROFIT_MARGIN
)

voucher_df["expected_net_value"] = (
    voucher_df["expected_retention_profit"]
    - VOUCHER_VALUE
)

eligible_df = voucher_df[
    voucher_df["expected_net_value"] > 0
].copy()

eligible_df = eligible_df.sort_values(
    "expected_net_value",
    ascending=False
)

selected_df = eligible_df.head(MAX_VOUCHERS).copy()

selected_df[["customer_id"]].to_csv(
    VOUCHER_FILE,
    index=False
)


# --------------------------------------------------
# SENSITIVITY ANALYSIS
# --------------------------------------------------

scenarios = [
    ("Conservative (20%)", 0.20),
    ("Expected (30%)", 0.30),
    ("Optimistic (40%)", 0.40)
]

sensitivity_rows = []

for scenario_name, effectiveness in scenarios:

    scenario_df = voucher_df.copy()

    scenario_df["expected_retention_profit"] = (
        scenario_df["churn_probability"]
        * effectiveness
        * EXTRA_MONTHS
        * scenario_df["order_value_inr"]
        * PROFIT_MARGIN
    )

    scenario_df["expected_net_value"] = (
        scenario_df["expected_retention_profit"]
        - VOUCHER_VALUE
    )

    scenario_eligible = scenario_df[
        scenario_df["expected_net_value"] > 0
    ].sort_values(
        "expected_net_value",
        ascending=False
    )

    scenario_selected = scenario_eligible.head(
        MAX_VOUCHERS
    )

    selected_count = len(scenario_selected)
    voucher_cost = selected_count * VOUCHER_VALUE

    sensitivity_rows.append({
        "Scenario": scenario_name,
        "Eligible Customers": len(scenario_eligible),
        "Selected Customers": selected_count,
        "Voucher Cost": voucher_cost,
        "Remaining Budget": BUDGET - voucher_cost,
        "Expected Net Value": round(
            scenario_selected["expected_net_value"].sum(), 2
        )
    })


sensitivity_df = pd.DataFrame(sensitivity_rows)

sensitivity_df.to_csv(
    SENSITIVITY_FILE,
    index=False
)


# --------------------------------------------------
# VALIDATE OUTPUTS
# --------------------------------------------------

saved_vouchers = pd.read_csv(VOUCHER_FILE)

assert list(saved_vouchers.columns) == ["customer_id"]
assert len(saved_vouchers) <= MAX_VOUCHERS
assert saved_vouchers["customer_id"].notna().all()
assert saved_vouchers["customer_id"].is_unique
assert len(saved_vouchers) * VOUCHER_VALUE <= BUDGET

print("\nPHASE 5 COMPLETE")
print("----------------")
print("Customers evaluated:", len(voucher_df))
print("Eligible customers:", len(eligible_df))
print("Selected customers:", len(saved_vouchers))
print("Voucher cost: Rs.", len(saved_vouchers) * VOUCHER_VALUE)
print("Remaining budget: Rs.",
      BUDGET - len(saved_vouchers) * VOUCHER_VALUE)
print("Expected net value: Rs.",
      round(selected_df["expected_net_value"].sum(), 2))

print("\nSensitivity analysis:")
print(sensitivity_df.to_string(index=False))

print("\nSaved files:")
print(VOUCHER_FILE)
print(SENSITIVITY_FILE)
