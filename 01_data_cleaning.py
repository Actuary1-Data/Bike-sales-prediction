import pandas as pd

# 1. Load the Excel file
df = pd.read_excel('Excel Project Dataset.xlsx')

# 2. Clean the 'Income' column (remove $ and commas)
df['Income'] = df['Income'].replace('[\$,]', '', regex=True).astype(float)

# 3. Convert 'Commute Distance' from text to numeric miles (max distance)
commute_map = {
    '0-1 Miles': 1,
    '1-2 Miles': 2,
    '2-5 Miles': 5,
    '5-10 Miles': 10
}
df['Commute_Distance_Miles'] = df['Commute Distance'].map(commute_map)

# 4. Drop the original text column (we replaced it)
df = df.drop('Commute Distance', axis=1)

# 5. Convert 'Purchased Bike' to 1 (Yes) and 0 (No) - THIS IS OUR TARGET
df['Purchased_Bike'] = df['Purchased Bike'].apply(lambda x: 1 if x == 'Yes' else 0)
df = df.drop('Purchased Bike', axis=1)  # Drop old text column

# 6. Check for missing values (should be none)
print("Missing values per column:")
print(df.isnull().sum())

# 7. Save cleaned data
df.to_csv('cleaned_bike_data.csv', index=False)
print("Data cleaning complete! Shape:", df.shape)
print(df.head())