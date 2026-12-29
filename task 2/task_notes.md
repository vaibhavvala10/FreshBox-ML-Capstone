
# FreshBox Capstone Follow-up Task

## Task 1: Score April 2026 Customers

### 1. Dataset

- Dataset: April 2026 customer data
- Snapshot month: Month 16
- Total customers: 7,960
- Duplicate customer IDs: 0

Each customer was scored once.

### 2. Churn Prediction

The existing trained Gradient Boosting model was reused.

The April dataset was prepared using the same 32 model features
and feature order used during model training.

The model generated a churn probability for every customer.

### 3. At-Risk Customer Identification

The existing project threshold of 0.15 (15%) was retained.

Customers with a predicted churn probability greater than
or equal to 0.15 were classified as At Risk.

Results:

- Total customers: 7,960
- At Risk: 1,029 (12.93%)
- Not At Risk: 6,931 (87.07%)
- Average predicted churn probability: approximately 8.23%
- Estimated expected churn customers: approximately 655

The estimated expected churn count is calculated by adding
the individual predicted churn probabilities. It is not
the confirmed number of customers who will churn.

### 4. Comparison with March 2026

March results:

- Total customers: 8,763
- At Risk: 1,306
- At-Risk percentage: approximately 14.90%

April results:

- Total customers: 7,960
- At Risk: 1,029
- At-Risk percentage: approximately 12.93%

April has a lower at-risk percentage than March.
This indicates that fewer April customers crossed the
15% risk threshold.

The difference may be related to changes in customer
activity and behaviour. It does not prove that actual
churn has decreased because April's real future outcomes
are not yet available.

### 5. Voucher Selection

The original business assumptions were used:

- Voucher cost: Rs. 200
- Total budget: Rs. 2,00,000
- Voucher effectiveness: 30%
- Additional retention period: 6 months
- Profit margin: 25%

Calculation:

Monthly Profit = Monthly Order Value x Profit Margin

Expected Retained Profit =
Churn Probability x Voucher Effectiveness
x Retention Months x Monthly Profit

Expected Net Value =
Expected Retained Profit - Voucher Cost

Customers with positive expected net value were selected.
Candidates were ranked from highest to lowest expected
net value, subject to the available budget.

Results:

- Eligible and selected customers: 825
- Voucher cost per customer: Rs. 200
- Total voucher spending: Rs. 1,65,000
- Remaining budget: Rs. 35,000

The entire budget was not spent because only customers
with positive expected net value were selected.

Expected net value is an estimate based on the model
and business assumptions. It is not guaranteed profit.

### 6. Output Files

1. viva_predictions.csv
   - 7,960 rows
   - customer_id
   - churn_probability

2. viva_voucher_list.csv
   - 825 rows
   - Includes customer IDs, churn probabilities,
     order values and voucher business calculations.

Both files were generated successfully.

### 7. Validation

- All 7,960 April customers received predictions.
- No missing prediction probabilities.
- No duplicate customer IDs in the voucher list.
- No missing voucher customer IDs.
- All voucher customers belong to the April dataset.
- All selected voucher customers have positive expected net value.

---

Tasks 2 and 3 will be documented after their completion.


## Task 2: Updated Business Assumptions

The business assumptions were updated as instructed.

| Business assumption | Task 1 | Task 2 |
|---|---:|---:|
| Profit margin | 25% | 20% |
| Voucher effectiveness | 30% | 20% |
| Extra retention period | 6 months | 3 months |
| Monthly voucher budget | ₹2,00,000 | ₹1,00,000 |
| Voucher cost | ₹200 | ₹200 |

### Updated Voucher Calculation

Monthly profit = Order value × 20%

Expected retained profit =
Churn probability × 20% × 3 months × Monthly profit

Expected net value =
Expected retained profit − ₹200 voucher cost

Only customers with positive expected net value were eligible.

### Task 2 Results

- Total April customers: 7,960
- Task 1 eligible customers: 825
- Task 2 eligible customers: 45
- Customers eligible in both tasks: 45
- Customers eligible in Task 1 but not Task 2: 780
- Maximum voucher capacity: 500
- Actual vouchers selected: 45
- Total voucher spending: ₹9,000
- Remaining budget: ₹91,000

### Explanation of Changes

The number of eligible customers decreased from 825 to 45 because the profit margin, voucher effectiveness, and extra retention period were reduced.

These changes reduced the expected retained profit. Consequently, only 45 customers had positive expected net value after deducting the ₹200 voucher cost.

Although the budget allows up to 500 vouchers, we selected only 45 because the remaining customers did not meet the positive expected net value condition. The unused budget was not spent on customers with negative or zero expected net value.

### Output File

- viva_voucher_list_task2.csv

The original Task 1 voucher list was preserved separately.
