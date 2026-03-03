import tarfile
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# -----------------------------------------
# 1. Extract the housing.tar file
# -----------------------------------------
tar_path = r"E:\1\housing.tar"
extract_path = r"E:\1\housing"   # folder where files will be extracted

with tarfile.open(tar_path) as tar:
    tar.extractall(path=extract_path)

print("Extraction completed!")

# -----------------------------------------
# 2. Load the CSV inside the extracted folder
# -----------------------------------------
csv_path = extract_path + r"\housing.csv"

df = pd.read_csv(csv_path)

print("Dataset Loaded Successfully!")
print(df.head())

# -----------------------------------------
# 3. Prepare data (Drop missing values)
# -----------------------------------------
df = df.dropna()

X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Convert categorical column 'ocean_proximity' to numbers
X = pd.get_dummies(X, drop_first=True)

# -----------------------------------------
# 4. Split data
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------
# 5. Train ML model (Linear Regression)
# -----------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------------------
# 6. Make predictions
# -----------------------------------------
y_pred = model.predict(X_test)

# -----------------------------------------
# 7. Evaluate
# -----------------------------------------
mse = mean_squared_error(y_test, y_pred)

print("\nModel Trained Successfully!")
print("Mean Squared Error:", mse)
