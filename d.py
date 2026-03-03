import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load California Housing dataset
data = fetch_california_housing(as_frame=True)
df = data.frame

# Select more than two features
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms"]
X = df[features]
y = df["MedHouseVal"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create & train model
model = LinearRegression()
model.fit(X_train, y_train)

# Show beta values (coefficients)
beta_0 = model.intercept_
betas = model.coef_

print("Intercept (β0):", beta_0)
print("Coefficients (β1..βn):")
for feature, coef in zip(features, betas):
    print(f"{feature}: {coef}")

# Predict using the model
sample_input = [[5.0, 20, 6.0, 1.0]]  # Exam_
