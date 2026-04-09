import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample house dataset
data = {
    'Area': [800, 1000, 1200, 1500, 1800, 2000],
    'Bedrooms': [1, 2, 2, 3, 3, 4],
    'Price': [300000, 400000, 500000, 650000, 750000, 850000]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Area', 'Bedrooms']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predicted_price = model.predict([[1600, 3]])

# Output
print("Predicted House Price:", int(predicted_price[0]))
