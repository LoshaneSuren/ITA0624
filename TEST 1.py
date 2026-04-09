import numpy as np
from sklearn.linear_model import LinearRegression

# Historical sales data
# Month number
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
# Sales values
y = np.array([120, 150, 180, 210, 250])

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Predict future sales for month 6
future_sales = model.predict([[6]])

# Output
print("Predicted Sales for Month 6:", int(future_sales[0]))
