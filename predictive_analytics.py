import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load historical data
df = pd.read_csv("sales_data.csv")

# Features and target
X = df[['Month']]
y = df['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next 6 months
future_months = pd.DataFrame({
    'Month': [13, 14, 15, 16, 17, 18]
})

predictions = model.predict(future_months)

# Display predictions
future_months['Predicted_Sales'] = predictions

print("Future Sales Forecast:")
print(future_months)

# Visualization
plt.figure(figsize=(8,5))

plt.scatter(df['Month'], df['Sales'], label='Historical Sales')

plt.plot(
    df['Month'],
    model.predict(X),
    label='Regression Line'
)

plt.plot(
    future_months['Month'],
    future_months['Predicted_Sales'],
    marker='o',
    label='Forecast'
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Forecast Using Linear Regression")
plt.legend()
plt.grid(True)

plt.show()