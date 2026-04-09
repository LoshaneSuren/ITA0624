import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Sample bank loan dataset
data = {
    'Income': [25000, 40000, 60000, 80000, 30000, 70000],
    'CreditScore': [600, 650, 700, 750, 620, 720],
    'LoanAmount': [200000, 300000, 400000, 500000, 250000, 450000],
    'LoanStatus': [0, 0, 1, 1, 0, 1]   # 0 = Rejected, 1 = Approved
}

df = pd.DataFrame(data)

# Input and output
X = df[['Income', 'CreditScore', 'LoanAmount']]
y = df['LoanStatus']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Prediction for a new customer
prediction = model.predict([[65000, 710, 380000]])

# Output
print("Loan Prediction:", "Approved" if prediction[0] == 1 else "Rejected")
