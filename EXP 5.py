# Import libraries
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Input data
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 9, 16, 25])

# -------- Linear Regression --------
linear_model = LinearRegression()
linear_model.fit(X, y)
linear_prediction = linear_model.predict([[6]])

# -------- Polynomial Regression --------
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)
poly_prediction = poly_model.predict(poly.transform([[6]]))

# Output
print("Linear Regression Prediction for x=6:", linear_prediction[0])
print("Polynomial Regression Prediction for x=6:", poly_prediction[0])
