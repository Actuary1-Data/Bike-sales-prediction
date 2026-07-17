import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned data from step 1
df = pd.read_csv('cleaned_bike_data.csv')

# Set a nice style for graphs
sns.set_style("whitegrid")

# --- Figure 1: Income vs Bike Purchase ---
plt.figure(figsize=(10, 6))
sns.boxplot(x='Purchased_Bike', y='Income', data=df)
plt.title('Income Distribution for Bike Buyers vs Non-Buyers')
plt.xticks([0, 1], ['Did Not Buy', 'Bought Bike'])
plt.savefig('income_vs_purchase.png')  # Saves the graph as an image
print("Saved income_vs_purchase.png")

# --- Figure 2: Commute Distance vs Bike Purchase ---
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Commute_Distance_Miles', hue='Purchased_Bike', multiple='stack', bins=4)
plt.title('Do Shorter Commutes Mean More Bike Purchases?')
plt.savefig('commute_vs_purchase.png')
print("Saved commute_vs_purchase.png")

# --- Figure 3: Correlation Heatmap (shows which factors matter most) ---
plt.figure(figsize=(12, 8))
# Select only numeric columns for correlation
numeric_df = df.select_dtypes(include=['float64', 'int64'])
correlation = numeric_df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Between All Numeric Features and Bike Purchase')
plt.savefig('correlation_heatmap.png')
print("Saved correlation_heatmap.png")

print("✅ Visualization complete! Check your folder for PNG images.")