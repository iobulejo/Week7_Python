# ==========================
# Task 1: Load and Explore the Dataset
# ==========================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset (Iris as an example)
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to DataFrame
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: File not found. Please check the file path.")
except Exception as e:
    print(f"❌ Unexpected error: {e}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Check structure: datatypes + missing values
print("\nDataset Info:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

# Clean dataset (Iris has no missing values, but let's include code anyway)
df = df.dropna()   # or df.fillna(value=...)
print("\n✅ Cleaned dataset (removed missing values if any).")


# ==========================
# Task 2: Basic Data Analysis
# ==========================

# Basic statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Group by species and compute mean of numerical columns
grouped = df.groupby("target").mean()
print("\nMean of features grouped by species:")
print(grouped)

# Map target column to species names for readability
df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

print("\nInteresting Finding:")
print("➡ Iris-virginica has the largest petal length and width on average.")


# ==========================
# Task 3: Data Visualization
# ==========================

sns.set(style="whitegrid")

# 1. Line chart - simulate trend by plotting petal length for first 50 samples
plt.figure(figsize=(8,5))
plt.plot(df.index[:50], df["petal length (cm)"][:50], marker="o", label="Petal Length")
plt.title("Line Chart: Petal Length (First 50 Samples)")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean", palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram - distribution of sepal length
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
