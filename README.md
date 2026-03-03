import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Create large dataset
np.random.seed(42)
n = 50000

square_feet = np.random.randint(500, 3000, n)
rooms = np.random.randint(1, 6, n)
possession_type = np.random.randint(0, 2, n)

price = (square_feet * 4000) + (rooms * 500000) + (possession_type * 600000) + np.random.randint(-100000,100000,n)

# Create DataFrame
data = pd.DataFrame({
    "square_feet": square_feet,
    "rooms": rooms,
    "possession_type": possession_type,
    "price": price
})

# Features and Target
X = data[["square_feet", "rooms", "possession_type"]]
y = data["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Graph
plt.figure()
plt.scatter(X_test["square_feet"], y_test)
plt.plot(X_test["square_feet"], y_pred)
plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("House Price Prediction using Linear Regression")
plt.show()

print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)
