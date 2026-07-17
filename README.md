# Bike Sales Prediction Project
![Bike Banner](https://images.unsplash.com/photo-1485965120184-e220f721d03e?w=800)

## Project Overview

This project analyzes customer data to predict whether an individual will purchase a bicycle. The goal is to help businesses target the right customers with effective marketing campaigns.

**Key Achievements:** The final machine learning model achieves **67% accuracy** and identifies `Age`,`Cars Owned`, and `Commute Distance` as the top three factors influencing bike purchases.


## About the Dataset

The dataset contains **1,026 customer records** with the following features:
- Marital Status, Gender, Income, Children, Education
- Occupation, Home Owner, Cars, Commute Distance, Region
- Age, Age Brackets
- **Target:** Purchased Bike (Yes/No)

## Data Cleaning Steps
Raw data often has inconsistencies. I performed the following cleaning steps:
1. **Income:** Removed the `$` and commas, converted to a number.
2. **Commute Distance:** Converted text ranges like "0-1 Miles" into numeric mile values (1,2,5,10)
3. **Target Variable:** Converted "Yes/No" to binary (1=Yes,0=No) 
4. **Removed ID column:** Initially, the model used the random `ID` number to " cheat," making accuracy only 58%. I removed this column to force the model to learn real patterns which improved accuracy to **67%**

## Data Visualization (EDA)
I created three charts to understand the data:
### 1. Income vs Bike Purchase
Higher-income customers tend to buy bikes more often.
![Income vs Bike Purchase](income_vs_purchase.png)

### 2. Commute Distance vs Bike Purchase
People with commutes under 2 miles are the primary bike buyers.
![Commute Distance vs Purchase](commute_vs_purchase.png)

### 3. Correlation Heatmap
This shows which numeric factors are most strongly connected to bike purchases.
![Correlation Heatmap](correlation_heatmap.png)


## Machine Learning Approach
- **Algorithm:** Decision Tree classifier (max depth = 5) because it is easy to understand and prevents overfitting.
- **Train/Test Split:** 80% training, 20% testing.
- **Feature Engineering:** Used One-Hot Encoding to convert all text columns(Marital Status,Gender,Education,etc.) into numbers.

## Model Performance
| Metric | Score |
| :--- | :--- |
| **Accuracy** | **67%** |
| **Precision (Bought Bike)** | **70%** |
| **Recall (Bought Bike)** | **59%** |

### Top 5 Most Important Factors
| Rank | Feature | Importance |
| :--- | :--- | :--- |
| 1 | **Age**| 0.32 |
| 2 | **Cars Owned** | 0.26 |
| 3 | **Commute Distance** | 0.12 |
| 4 | **Income** | 0.10 |
| 5 | **Region (pacific)** | 0.09 |

## Business Recommendations
Based on the model's findings:
- **Target Middle-aged Customers:** Age is the #1 factor. Focus marketing on customers aged 35-55.
- **Highlight Short Commutes:** Customers living within 2 miles of work are highly likely to buy. Promote bikes for commuting.
- **Focus on High Income:** Higher-income households are more likely to purchase premium bikes.

## How to Run this Project
1. install the required libraries:
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
2. Run the scripts in order:
- python 01_data_cleaning.py
- python 02_data_visualization.py
- python 03_feature_engineering.py
- python 04_train_model.py

## Conclusion
This project demonstrates a complete data science workflow—from cleaning raw data to building a predictive machine learning model. The model successfully identifies key factors influencing bike purchases and provides actionable business insights.

## Technologies Used
- python 3.12
- Pandas, Numpy
- Matplotlib, Seaborn
- Scikit-learn
- GitHub Codespaces


