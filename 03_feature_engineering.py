import pandas as pd

# Load the cleaned data from Step 1
df = pd.read_csv('cleaned_bike_data.csv')

# 🚨 FIX: Drop the useless 'ID' column so the model doesn't cheat!
if 'ID' in df.columns:
    df = df.drop('ID', axis=1)
    print("✅ Dropped the 'ID' column - it has no real meaning!")

# List of columns that are still text (categorical)
categorical_cols = [
    'Marital Status', 
    'Gender', 
    'Education', 
    'Occupation', 
    'Home Owner', 
    'Region', 
    'Age Brackets'
]

# Only keep columns that actually exist
categorical_cols = [col for col in categorical_cols if col in df.columns]

print(f"📋 Encoding these columns: {categorical_cols}")

# One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("✅ Encoding complete!")
print("New shape (rows, columns):", df_encoded.shape)

# Save this final numeric data for the machine learning model
df_encoded.to_csv('final_ml_data.csv', index=False)
print("\n✅ Saved as 'final_ml_data.csv'. Ready for Machine Learning!")