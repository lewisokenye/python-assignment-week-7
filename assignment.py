# Assignment: Data Analysis and Visualization with Pandas & Matplotlib
# Dataset: Agricultural Products (transformed from Iris dataset)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset

try:
    # Load iris dataset from sklearn and convert to DataFrame
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['product_type'] = df['target'].map(dict(enumerate(['Wheat', 'Maize', 'Rice'])))  
    
    # Transform feature names into agricultural data
    agri_df = df.rename(columns={
        'sepal length (cm)': 'yield_per_hectare',     # tonnes/hectare
        'sepal width (cm)': 'fertilizer_use',         # kg/hectare
        'petal length (cm)': 'water_usage',           # cubic meters/hectare
        'petal width (cm)': 'market_price'            # USD per quintal
    })

    # Scale values to realistic agricultural ranges
    agri_df['yield_per_hectare'] = agri_df['yield_per_hectare'] * 2 + 3      # ~3–9 t/ha
    agri_df['fertilizer_use'] = agri_df['fertilizer_use'] * 50 + 100        # ~100–350 kg/ha
    agri_df['water_usage'] = agri_df['water_usage'] * 200 + 1000            # ~1000–2000 m³/ha
    agri_df['market_price'] = agri_df['market_price'] * 50 + 150            # ~150–350 USD/quintal

    print("✅ Dataset loaded and transformed successfully!")

except Exception as e:
    print(f"⚠️ Error loading dataset: {e}")

# Preview data
print("\nFirst 5 rows of dataset:")
display(agri_df.head())

print("\nDataset Info:")
print(agri_df.info())

print("\nMissing Values:")
print(agri_df.isnull().sum())

# Task 2: Basic Data Analysis

print("\nDescriptive Statistics:")
display(agri_df.describe())

print("\nAverage values by crop type:")
crop_stats = agri_df.groupby('product_type').mean()
display(crop_stats)

print("\nObservations:")
print("- Wheat tends to have higher yield with moderate fertilizer use.")
print("- Maize balances between yield and water usage.")
print("- Rice shows higher water demand compared to other crops.")

# Task 3: Data Visualization

sns.set(style="whitegrid", palette="husl")

# 1. Line Chart - Market Price Trend by Index
plt.figure(figsize=(8,5))
plt.plot(agri_df.index, agri_df['market_price'], label="Market Price", color="green")
plt.title("Line Chart: Market Price across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Market Price (USD/quintal)")
plt.legend()
plt.show()

# 2. Bar Chart - Average Yield per Crop Type
plt.figure(figsize=(8,5))
sns.barplot(x='product_type', y='yield_per_hectare', data=agri_df, ci=None)
plt.title("Bar Chart: Average Yield per Crop Type")
plt.xlabel("Crop Type")
plt.ylabel("Yield (tonnes/hectare)")
plt.show()

# 3. Histogram - Distribution of Fertilizer Use
plt.figure(figsize=(8,5))
plt.hist(agri_df['fertilizer_use'], bins=15, color='orange', edgecolor='black')
plt.title("Histogram: Fertilizer Use Distribution")
plt.xlabel("Fertilizer Use (kg/ha)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Yield vs Water Usage
plt.figure(figsize=(8,5))
sns.scatterplot(x='yield_per_hectare', y='water_usage', hue='product_type', data=agri_df)
plt.title("Scatter Plot: Yield vs Water Usage")
plt.xlabel("Yield (tonnes/hectare)")
plt.ylabel("Water Usage (m³/ha)")
plt.legend(title="Crop Type")
plt.show()

# 5. Heatmap - Correlation of Agricultural Factors
plt.figure(figsize=(8,6))
sns.heatmap(agri_df.drop(columns=['product_type']).corr(), annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Heatmap: Correlation of Agricultural Factors")
plt.show()


