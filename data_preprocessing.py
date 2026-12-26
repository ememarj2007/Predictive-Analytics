
import pandas as pd

# 1. Load historical dataset
df = pd.read_csv("dataset/monthly_sales.csv")

print("Original Dataset:")
print(df.head())

# 2. Check dataset information
print("\nDataset Information:")
print(df.info())

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# 6. Handle missing sales values
df["Sales"] = df["Sales"].fillna(df["Sales"].median())

# 7. Remove invalid negative sales values
df = df[df["Sales"] >= 0]

# 8. Sort records by date
df = df.sort_values(by="Date")

# 9. Reset index
df = df.reset_index(drop=True)

# 10. Save cleaned dataset
df.to_csv("dataset/cleaned_sales.csv", index=False)

print("\nCleaned Dataset:")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nTotal Records:", len(df))

print("\nData preprocessing completed successfully!")
