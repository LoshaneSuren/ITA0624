import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample mobile dataset
data = {
    'RAM': [2, 3, 4, 6, 8, 12],          # in GB
    'Storage': [32, 64, 64, 128, 128, 256],  # in GB
    'Battery': [3000, 3500, 4000, 4500, 5000, 6000],  # in mAh
    'Price': [8000, 12000, 15000, 20000, 25000, 35000]  # in INR
}

df = pd.DataFrame(data)

# Input and output
X = df[['RAM', 'Storage', 'Battery']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predicted_price = model.predict([[6, 128, 4500]])

# Output
print("Predicted Mobile Price:", int(predicted_price[0]))
