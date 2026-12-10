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

Place the original raw datasets in the configured raw data directory.

Activate the virtual environment, then run:

    python run_pipeline.py

This runs the cleaning, segmentation, churn prediction,
order forecasting and voucher selection scripts in sequence.

## Notebooks

The `notebooks/` folder contains the notebooks for the project phases.

- phase1_cleaning.ipynb: Data cleaning and preprocessing.
- phase2_segmentation.ipynb: Customer segmentation and persona analysis.
- phase3_churn.ipynb: Customer churn prediction.
- phase4_5_forecast_and_retention.ipynb: City-wise order forecasting and Phase 5 voucher selection, retention value calculation and sensitivity analysis.
