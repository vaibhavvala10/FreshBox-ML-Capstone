# FreshBox ML Capstone

## Project Overview

FreshBox uses machine learning and customer analytics to support customer retention and business planning.

The project includes:
- Customer segmentation and persona analysis.
- Customer churn prediction.
- City-wise order forecasting.
- Voucher selection and retention value estimation.
- A Streamlit dashboard for customer insights and order forecasts.

## Project Structure

- app.py: Streamlit dashboard
- requirements.txt: Python dependencies
- data/: Input datasets and model outputs
- reports/: Project reports
- src/: Project scripts

## Installation

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

## Run the Dashboard

    streamlit run app.py

Open the local URL displayed in the terminal.

## Dashboard Pages

1. Customer Insights: Displays customer persona, churn risk, voucher selection and behavioural indicators.
2. City Order Forecast: Displays predicted orders by city.

## Author

Name: Vaibhav Vala

## Rebuild All Project Outputs

Place these source files in `raw_data/`:

- `customers.csv`
- `monthly_activity.csv`
- `daily_city_orders.csv`
- `labels_train.csv`
- `test_features.csv`

Activate the virtual environment, then run:

    python3 run_pipeline.py

The pipeline runs the current notebook workflow in sequence:

1. Customer, monthly activity and daily city data preparation.
2. Customer segmentation and persona summary.
3. Month 15 churn probability prediction.
4. June 1-28, 2026 city order forecast.
5. Budget-constrained voucher selection and sensitivity analysis.

Generated datasets are written to `data/`. The churn stage also writes
the detailed `freshbox_month15_churn_predictions.csv` table; the
dashboard-facing `churn_test.csv` retains the `customer_id` and
`churn_probability` columns.

## Notebooks

The `notebooks/` folder contains the notebooks for the project phases.

- `phase_1_2_data_audit_and_segmentation.ipynb`: Customer, monthly and
  daily data audit, cleaning, segmentation and persona analysis.
- `phase_3_freshbox-churn-prediction.ipynb`: Churn feature engineering,
  model selection and Month 15 predictions.
- `phase4_5_forecast_and_retention.ipynb`: City order forecasting,
  voucher selection, retention value calculation and sensitivity analysis.
  
  
  
