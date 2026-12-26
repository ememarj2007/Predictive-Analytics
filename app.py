
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Predictive Analytics Dashboard")

st.markdown(
    "### Historical Sales Analysis and Future Forecasting"
)

st.write(
    "This dashboard uses Machine Learning "
    "to analyse historical sales and predict future trends."
)

# --------------------------------
# 2. LOAD DATA
# --------------------------------

df = pd.read_csv("dataset/cleaned_sales.csv")

df["Date"] = pd.to_datetime(df["Date"])

future_df = pd.read_csv(
    "dataset/future_sales_predictions.csv"
)

future_df["Date"] = pd.to_datetime(
    future_df["Date"]
)

model = joblib.load("model/sales_model.pkl")

# --------------------------------
# 3. MODEL PREDICTIONS
# --------------------------------

df["Month_Number"] = range(1, len(df) + 1)

df["Predicted_Sales"] = model.predict(
    df[["Month_Number"]]
)

# --------------------------------
# 4. KPI METRICS
# --------------------------------

st.subheader("Sales Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sales",
        f"₹{df['Sales'].sum():,.0f}"
    )

with col2:
    st.metric(
        "Average Sales",
        f"₹{df['Sales'].mean():,.0f}"
    )

with col3:
    st.metric(
        "Highest Sales",
        f"₹{df['Sales'].max():,.0f}"
    )

with col4:
    st.metric(
        "Next Month Forecast",
        f"₹{future_df['Predicted_Sales'].iloc[0]:,.0f}"
    )

st.divider()

# --------------------------------
# 5. HISTORICAL SALES CHART
# --------------------------------

st.subheader("Historical Sales Trend")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Actual Sales"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Monthly Historical Sales")

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 6. ACTUAL VS PREDICTED
# --------------------------------

st.subheader("Actual vs Predicted Sales")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["Date"],
    df["Sales"],
    label="Actual Sales",
    marker="o"
)

ax.plot(
    df["Date"],
    df["Predicted_Sales"],
    label="Predicted Sales",
    linestyle="--"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Actual vs Predicted Sales")

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 7. FUTURE SALES FORECAST
# --------------------------------

st.subheader("Future Sales Forecast")

st.dataframe(
    future_df,
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    future_df["Date"],
    future_df["Predicted_Sales"],
    marker="o",
    linestyle="--",
    label="Future Forecast"
)

ax.set_title("Next Six Months Sales Prediction")
ax.set_xlabel("Date")
ax.set_ylabel("Predicted Sales")

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 8. MODEL EVALUATION
# --------------------------------


# --------------------------------
# 8. MODEL EVALUATION - IMPROVED
# --------------------------------

from sklearn.linear_model import LinearRegression

st.subheader("Model Performance Evaluation")

# Split data chronologically
split_index = int(len(df) * 0.8)

X = df[["Month_Number"]]
y = df["Sales"]

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train a separate evaluation model
evaluation_model = LinearRegression()

evaluation_model.fit(X_train, y_train)

# Predict unseen test data
test_predictions = evaluation_model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, test_predictions)

rmse = mean_squared_error(
    y_test,
    test_predictions
) ** 0.5

r2 = r2_score(y_test, test_predictions)

# Display metrics
col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:,.2f}")
col2.metric("RMSE", f"{rmse:,.2f}")
col3.metric("R² Score", f"{r2:.4f}")

# Actual vs Test Predictions
st.subheader("Test Data: Actual vs Predicted")

comparison_df = pd.DataFrame({
    "Date": df["Date"].iloc[split_index:].values,
    "Actual Sales": y_test.values,
    "Predicted Sales": test_predictions
})

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    comparison_df["Date"],
    comparison_df["Actual Sales"],
    marker="o",
    label="Actual Sales"
)

ax.plot(
    comparison_df["Date"],
    comparison_df["Predicted Sales"],
    marker="s",
    linestyle="--",
    label="Predicted Sales"
)

ax.set_title("Test Data: Actual vs Predicted Sales")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.dataframe(
    comparison_df,
    use_container_width=True
)

# --------------------------------
# 9. DOWNLOAD FORECAST
# --------------------------------

st.subheader("Download Forecast Data")

csv_data = future_df.to_csv(index=False)

st.download_button(
    label="Download Sales Predictions",
    data=csv_data,
    file_name="future_sales_predictions.csv",
    mime="text/csv"
)

st.success(
    "Predictive Analytics Dashboard Loaded Successfully!"
)

st.caption(
    "Developed using Python, Pandas, "
    "Matplotlib, Scikit-learn and Streamlit."
)
