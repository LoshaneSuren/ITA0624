import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample car dataset
data = {
    'Year': [2015, 2016, 2017, 2018, 2019, 2020],
    'Mileage': [60000, 50000, 45000, 30000, 20000, 10000],
    'Price': [500000, 550000, 600000, 650000, 700000, 750000]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Year', 'Mileage']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predicted_price = model.predict([[2019, 25000]])

# Output
print("Predicted Car Price:", int(predicted_price[0]))
