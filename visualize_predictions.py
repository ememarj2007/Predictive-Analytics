
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# 1. Load historical dataset
df = pd.read_csv("dataset/cleaned_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])

# 2. Create month number
df["Month_Number"] = range(1, len(df) + 1)

# 3. Load trained model
model = joblib.load("model/sales_model.pkl")

# 4. Predict historical sales
df["Predicted_Sales"] = model.predict(
    df[["Month_Number"]]
)

# 5. Load future predictions
future_df = pd.read_csv(
    "dataset/future_sales_predictions.csv"
)

future_df["Date"] = pd.to_datetime(future_df["Date"])

# 6. Display comparison
print("ACTUAL VS PREDICTED SALES")

print(df[["Date", "Sales", "Predicted_Sales"]].tail(10))

# 7. Plot actual and predicted sales
plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    df["Date"],
    df["Predicted_Sales"],
    linestyle="--",
    label="Predicted Sales"
)

# 8. Plot future predictions
plt.plot(
    future_df["Date"],
    future_df["Predicted_Sales"],
    marker="s",
    linestyle=":",
    label="Future Forecast"
)

plt.title("Historical Sales and Future Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

print("\nVisualization completed successfully!")
