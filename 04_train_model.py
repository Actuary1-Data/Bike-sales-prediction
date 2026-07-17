import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib  # To save the trained model

# 1. Load the final numeric data
df = pd.read_csv('final_ml_data.csv')

# 2. Separate Features (X) and Target (y)
#    X = All the customer details (income, commute, etc.)
#    y = The answer we want to predict (Did they buy a bike? 1=Yes, 0=No)
X = df.drop('Purchased_Bike', axis=1)
y = df['Purchased_Bike']

print("📊 Data loaded for Machine Learning!")
print(f"   Features (X): {X.shape[1]} columns")
print(f"   Total customers: {X.shape[0]} rows")
print("-" * 40)

# 3. Split the data into Training (80%) and Testing (20%)
#    We train the model on 80% of the data, and test it on the remaining 20% to see how well it learned.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"👨‍🏫 Training set: {len(X_train)} customers")
print(f"🧪 Testing set: {len(X_test)} customers")
print("-" * 40)

# 4. Create and Train the Decision Tree Model
#    max_depth=5 means the tree can only ask 5 questions before making a decision. 
#    This prevents the model from memorizing the data (overfitting).
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

print("✅ Model training complete!")
print("-" * 40)

# 5. Evaluate the Model on the Test Data
y_pred = model.predict(X_test)

# Calculate accuracy (how many did it get right?)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Model Accuracy: {accuracy:.2f} (meaning {accuracy*100:.0f}% correct predictions on the test set)")

# Show a detailed breakdown of performance
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Bike', 'Bought Bike']))

# 6. Save the trained model so you can use it later without retraining
joblib.dump(model, 'bike_purchase_model.pkl')
print("\n💾 Model saved as 'bike_purchase_model.pkl'")

# 7. BONUS: Find out the most important factors for buying a bike!
#    The Decision Tree can tell us which features were most useful for making predictions.
feature_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n📊 Top 5 Most Important Factors for Predicting Bike Purchases:")
print(feature_importances.head(5).to_string(index=False))
print("-" * 40)

print("🎉 Step 4 Complete! You have successfully built a Machine Learning model!")