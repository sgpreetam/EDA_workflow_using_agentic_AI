import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load data from csv file and set column dtypes
df = pd.read_csv('input_dataset.csv', dtype={'index': 'int64', 'Volume': 'int64'})

# Inspect column datatypes
print(df.dtypes)

# Create a dataframe with only numerical columns for correlation analysis
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Summary statistics
analysis_summary = df.describe()

# Save summary statistics as text file
analysis_summary.to_csv('outputs/analysis_summary.txt', index=False)

# Missing value visualization
missing_values = (df.isnull().sum())
missing_values = missing_values[missing_values > 0]
print("\nMissing Values:\n", missing_values)

# Correlation heatmap for numerical columns
plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.savefig('outputs/correlation_heatmap.png')

# Histograms for all numeric columns
for column in numeric_df.columns:
    plt.figure(figsize=(10,5))
    sns.histplot(data=numeric_df, x=column)
    plt.title(f'Histogram of {column}')
    plt.xlabel(column)
    plt.savefig(f'outputs/hist_{column}.png')

# Frequency plots for categorical columns (assuming 'Index' is categorical)
plt.figure(figsize=(12,8))
sns.countplot(x='Index', data=df)
plt.savefig('outputs/frequency_plot.png')
