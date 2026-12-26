
import pandas as pd
import random

# Make the results reproducible
random.seed(42)

# Create monthly dates
dates = pd.date_range(
    start="2023-01-01",
    periods=36,
    freq="MS"
)

# Generate sample sales data
sales = []

for i in range(36):
    trend = 12000 + (i * 350)
    seasonal = [0, 500, 1000, 1500, 2000, 1000,
                500, 1500, 2000, 2500, 3000, 4000][i % 12]

    random_value = random.randint(-1000, 1000)

    monthly_sales = trend + seasonal + random_value
    sales.append(monthly_sales)

# Create DataFrame
df = pd.DataFrame({
    "Date": dates,
    "Sales": sales
})

# Save dataset
df.to_csv("dataset/monthly_sales.csv", index=False)

print("Dataset created successfully!")
print(df.head(10))
print("\nTotal records:", len(df))
