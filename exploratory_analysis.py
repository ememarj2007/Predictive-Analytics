
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_sales.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# 2. Display basic statistics
print("SALES DATA ANALYSIS")

print("\nTotal Sales:", df["Sales"].sum())

print("Average Sales:", df["Sales"].mean())

print("Maximum Sales:", df["Sales"].max())

print("Minimum Sales:", df["Sales"].min())

# 3. Display statistical summary
print("\nStatistical Summary:")
print(df["Sales"].describe())

# 4. Plot historical sales trend
plt.figure(figsize=(12, 5))

plt.plot(df["Date"], df["Sales"], marker="o")

plt.title("Historical Monthly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.show()

# 5. Plot monthly sales distribution
plt.figure(figsize=(10, 5))

plt.hist(df["Sales"], bins=10)

plt.title("Monthly Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.grid(True)
plt.tight_layout()

plt.show()

# 6. Find highest sales month
highest_sales = df.loc[df["Sales"].idxmax()]

print("\nHighest Sales Month:")
print(highest_sales)

print("\nExploratory Data Analysis Completed!")
