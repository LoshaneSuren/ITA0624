from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import numpy as np

# Input data
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 9, 16, 25])

# Linear Regression
lr = LinearRegression()
lr.fit(X, y)
print("Linear Prediction:", lr.predict([[6]])[0])

# Polynomial Regression
poly = PolynomialFeatures(2)
X_poly = poly.fit_transform(X)
pr = LinearRegression()
pr.fit(X_poly, y)
print("Polynomial Prediction:", pr.predict(poly.transform([[6]]))[0])
