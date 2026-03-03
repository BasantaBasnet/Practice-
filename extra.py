import pandas as pd

# Load datasets
train_values = pd.read_csv(r"E:\Earthquake Prediction AI\train_values.csv")
train_labels = pd.read_csv(r"E:\Earthquake Prediction AI\train_labels.csv")
test_values = pd.read_csv(r"E:\Earthquake Prediction AI\test_values.csv")
train_preprocessed = pd.read_csv(r"E:\Earthquake Prediction AI\train_preprocessed.csv")

# Display encoded columns
print('=' * 60)
print('--- Data After Label Encoding (First 10 Rows of Encoded Columns) ---')
print('=' * 60)

encoded_cols = [
    'land_surface_condition', 'foundation_type', 'roof_type',
    'ground_floor_type', 'other_floor_type', 'position',
    'plan_configuration', 'legal_ownership_status'
]

print(train_preprocessed[encoded_cols].head(10))

# Data types
print('\n' + '=' * 60)
print('--- Data Types After Encoding ---')
print('=' * 60)
print(train_preprocessed[encoded_cols].dtypes)

# Unique values
print('\n' + '=' * 60)
print('--- Unique Values in Each Encoded Column ---')
print('=' * 60)
for col in encoded_cols:
    print(f'{col}: {sorted(train_preprocessed[col].unique())}')

# Optional: check shapes of all datasets
print('\n' + '=' * 60)
print('--- Dataset Shapes ---')
print('=' * 60)
print(f"train_values: {train_values.shape}")
print(f"train_labels: {train_labels.shape}")
print(f"test_values: {test_values.shape}")
print(f"train_preprocessed: {train_preprocessed.shape}")