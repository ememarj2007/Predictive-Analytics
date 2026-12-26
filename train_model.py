
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_sales.csv")

df["Date"] = pd.to_datetime(df["Date"])

# 2. Create month number
df["Month_Number"] = range(1, len(df) + 1)

# 3. Define input and output
X = df[["Month_Number"]]
y = df["Sales"]

# 4. Split data chronologically (80% training, 20% testing)
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Create Linear Regression model
model = LinearRegression()

# 6. Train the model
model.fit(X_train, y_train)

print("Model training completed!")

# 7. Predict sales for test data
y_pred = model.predict(X_test)

# 8. Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(y_test, y_pred) ** 0.5

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 9. Train final model using all historical data
model.fit(X, y)

# 10. Predict next 6 months
future_months = pd.DataFrame({
    "Month_Number": range(len(df) + 1, len(df) + 7)
})

future_predictions = model.predict(future_months)

# 11. Generate future dates
future_dates = pd.date_range(
    start=df["Date"].max() + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

# 12. Create forecast DataFrame
forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Sales": future_predictions.round(2)
})

print("\nFUTURE SALES PREDICTIONS")
print(forecast_df)

# 13. Save forecast
forecast_df.to_csv(
    "dataset/future_sales_predictions.csv",
    index=False
)

# 14. Save trained model
import os
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/sales_model.pkl")

print("\nModel saved successfully!")
print("Future predictions saved successfully!")
