import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="FreshBox Analytics",
    page_icon="📦",
    layout="wide"
)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    segments = pd.read_csv("data/customer_segments.csv")
    churn = pd.read_csv("data/churn_test.csv")
    vouchers = pd.read_csv("data/voucher_list.csv")
    forecast = pd.read_csv("data/orders_forecast.csv")
    sensitivity = pd.read_csv("data/phase5_sensitivity_analysis.csv")

    forecast["date"] = pd.to_datetime(forecast["date"])

    return segments, churn, vouchers, forecast, sensitivity


segments, churn, vouchers, forecast, sensitivity = load_data()

persona_names = {
    0: "Payment & Support At-Risk",
    1: "Loyal, Highly Engaged",
    2: "Discount-Responsive",
    3: "Low-Engagement, Infrequent"
}

# ---------------- SIDEBAR ----------------

st.sidebar.title("📦 FreshBox Analytics")
page = st.sidebar.radio(
    "Select a page",
    ["Customer Insights", "City Order Forecast"]
)

# ---------------- CUSTOMER INSIGHTS ----------------

if page == "Customer Insights":

    st.title("Customer Insights")
    st.write("Look up a customer to review churn risk and retention decisions.")

    customer_id = st.text_input(
        "Enter Customer ID",
        placeholder="Example: FB113536"
    ).strip().upper()

    if st.button("Search Customer"):
        if not customer_id:
            st.warning("Please enter a customer ID.")

        else:
            churn_row = churn[
                churn["customer_id"] == customer_id
            ]

            segment_row = segments[
                segments["customer_id"] == customer_id
            ]

            voucher_selected = customer_id in set(
                vouchers["customer_id"]
            )

            if churn_row.empty:
                st.error("No churn prediction found for this customer.")

            else:
                probability = float(
                    churn_row.iloc[0]["churn_probability"]
                )

                if probability >= 0.60:
                    risk = "High"
                elif probability >= 0.30:
                    risk = "Medium"
                else:
                    risk = "Low"

                col1, col2, col3 = st.columns(3)

                col1.metric("Churn Probability", f"{probability:.1%}")
                col2.metric("Risk Category", risk)
                col3.metric(
                    "Voucher Decision",
                    "Selected" if voucher_selected else "Not Selected"
                )

                st.subheader("Customer Persona")

                if segment_row.empty:
                    st.info(
                        "Persona unavailable: this customer has no "
                        "matching Phase 2 segment."
                    )

                else:
                    customer = segment_row.iloc[0]
                    cluster = int(customer["cluster"])
                    persona = persona_names.get(
                        cluster, "Unknown Persona"
                    )

                    st.success(persona)

                    st.subheader("Customer Behaviour")

                    metrics = st.columns(4)
                    metrics[0].metric(
                        "Active Months",
                        int(customer["active_months"])
                    )
                    metrics[1].metric(
                        "Average Orders",
                        f'{customer["avg_orders"]:.2f}'
                    )
                    metrics[2].metric(
                        "Average App Sessions",
                        f'{customer["avg_app_sessions"]:.2f}'
                    )
                    metrics[3].metric(
                        "Median Order Value",
                        f'₹{customer["median_order_value"]:,.0f}'
                    )

                    st.subheader("Behavioural Indicators")

                    # These are descriptive indicators, not model explanations.
                    indicators = []

                    if customer["avg_skipped_weeks"] > segments["avg_skipped_weeks"].median():
                        indicators.append("Higher-than-median skipped weeks")

                    if customer["avg_orders"] < segments["avg_orders"].median():
                        indicators.append("Lower-than-median average orders")

                    if customer["avg_app_sessions"] < segments["avg_app_sessions"].median():
                        indicators.append("Lower-than-median app sessions")

                    if customer["avg_payment_failures"] > 0:
                        indicators.append("Payment failures recorded")

                    if customer["avg_support_tickets"] > 0:
                        indicators.append("Support tickets recorded")

                    if customer["avg_delivery_delays"] > 0:
                        indicators.append("Delivery delays recorded")

                    if indicators:
                        for item in indicators:
                            st.write("•", item)
                    else:
                        st.write("No notable indicators from these checks.")

                    st.caption(
                        "Behavioural indicators are simple comparisons "
                        "with the overall customer median. They are not "
                        "individual churn-model feature explanations."
                    )

                st.subheader("Retention Recommendation")

                if voucher_selected:
                    st.success(
                        "This customer is included in the Phase 5 "
                        "voucher selection list."
                    )
                else:
                    st.info(
                        "This customer is not included in the selected "
                        "1,000-customer voucher list."
                    )

# ---------------- CITY FORECAST ----------------

elif page == "City Order Forecast":

    st.title("City Order Forecast")
    st.write("Explore predicted daily orders across FreshBox cities.")

    cities = sorted(forecast["city"].dropna().unique())

    selected_cities = st.multiselect(
        "Choose cities",
        cities,
        default=cities
    )

    filtered = forecast[
        forecast["city"].isin(selected_cities)
    ]

    if not filtered.empty:

        total_orders = filtered["predicted_orders"].sum()
        average_orders = filtered["predicted_orders"].mean()

        col1, col2 = st.columns(2)
        col1.metric("Total Predicted Orders", f"{total_orders:,.0f}")
        col2.metric("Average Daily City Orders", f"{average_orders:,.1f}")

        fig = px.line(
            filtered,
            x="date",
            y="predicted_orders",
            color="city",
            markers=True,
            title="Predicted Orders Over Time"
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Predicted Orders",
            legend_title="City"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Forecast Data")
        st.dataframe(
            filtered.sort_values(["date", "city"]),
            use_container_width=True
        )

    else:
        st.warning("Select at least one city.")

    st.subheader("Phase 5 Sensitivity Analysis")
    st.dataframe(sensitivity, use_container_width=True)
