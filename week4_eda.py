import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Practice-only synthetic data. Replace with your approved internship dataset.
np.random.seed(42)
n = 120
df = pd.DataFrame({
    "customer_id": np.arange(1, n + 1),
    "age": np.random.randint(18, 61, n),
    "product_category": np.random.choice(
        ["Skincare", "Haircare", "Wellness"], n, p=[0.45, 0.30, 0.25]
    ),
    "order_amount": np.round(np.random.uniform(200, 3000, n), 2),
    "rating": np.random.randint(1, 6, n),
    "orders_count": np.random.randint(1, 13, n)
})

# Introduce a few missing values for demonstration of data checks.
df.loc[[4, 19], "rating"] = np.nan

os.makedirs("outputs", exist_ok=True)

print("First five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumn information:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nNumerical summary:")
print(df.describe())

# Simple feature engineering examples.
df["age_group"] = pd.cut(
    df["age"], bins=[17, 25, 35, 45, 60],
    labels=["18-25", "26-35", "36-45", "46-60"]
)
df["estimated_total_spending"] = df["order_amount"] * df["orders_count"]

# Visualization 1: product category counts.
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="product_category")
plt.title("Customers by Product Category (Synthetic Sample)")
plt.xlabel("Product category")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig("outputs/category_counts.png")
plt.close()

# Visualization 2: order amount distribution.
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="order_amount", bins=15, kde=True)
plt.title("Order Amount Distribution (Synthetic Sample)")
plt.xlabel("Order amount")
plt.tight_layout()
plt.savefig("outputs/order_amount_distribution.png")
plt.close()

# Visualization 3: correlation heatmap.
numeric = df[["age", "order_amount", "rating", "orders_count",
              "estimated_total_spending"]]
plt.figure(figsize=(7, 5))
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Synthetic Sample)")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nFeature engineering completed.")
print(df[["customer_id", "age_group", "estimated_total_spending"]].head())
print("\nCharts saved in the outputs folder.")
