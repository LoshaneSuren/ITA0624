import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 6, 8, 10])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
prediction = model.predict([[6]])

# Output
print("Predicted value for x=6:", prediction[0])
