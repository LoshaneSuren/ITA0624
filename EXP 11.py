import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Sample dataset
data = {
    'Income': [30000, 40000, 50000, 60000, 70000, 80000],
    'LoanAmount': [10000, 15000, 20000, 25000, 30000, 35000],
    'CreditHistory': [0, 1, 1, 1, 0, 1],
    'CreditScore': [0, 0, 1, 1, 0, 1]   # 0 = Bad, 1 = Good
}

df = pd.DataFrame(data)

# Input and output
X = df[['Income', 'LoanAmount', 'CreditHistory']]
y = df['CreditScore']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
prediction = model.predict([[55000, 22000, 1]])

# Output
print("Predicted Credit Score:", "Good" if prediction[0] == 1 else "Bad")
