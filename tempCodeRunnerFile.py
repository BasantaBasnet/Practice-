# ============================================================================
# RANDOM FOREST CLASSIFIER - ASSIGNMENT SOLUTION
# Question 4: Build and evaluate Random Forest on classification dataset
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score

# 1. LOAD DATASET


# Load heart.csv dataset from local file
file_path = r"C:\Users\LENOVO\Downloads\heart.csv"
data = pd.read_csv(file_path) 

# 2. INSPECT DATASET

print("="*50)
print("DATASET INFORMATION")
print("="*50)
print("First 5 rows:")
print(data.head())
print("\nDataset shape:", data.shape)
print("\nColumns:", data.columns.tolist())
print("\nTarget distribution:")
print(data['target'].value_counts())

# 3. PREPARE FEATURES AND TARGET

X = data.drop('target', axis=1)  # Features
y = data['target']               # Target (0 = No Heart Disease, 1 = Heart Disease)

# 4. SPLIT DATA INTO TRAINING AND TESTING SETS

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Keep same class distribution in train/test
)

print("\n" + "="*50)
print("DATA SPLIT INFORMATION")
print("="*50)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")
print(f"Features:         {X_train.shape[1]}")

# 5. TRAIN RANDOM FOREST CLASSIFIER

model = RandomForestClassifier(
    n_estimators=100,  # Number of trees
    random_state=42,   # For reproducibility
    max_depth=10       # Limit tree depth
)

model.fit(X_train, y_train)
print("\n✓ Random Forest model trained successfully!")


# 6. EVALUATE THE MODEL


y_pred = model.predict(X_test)

print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)

print("\n--- CONFUSION MATRIX ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"\nTrue Negatives (TN): {cm[0,0]}")
print(f"False Positives (FP): {cm[0,1]}")
print(f"False Negatives (FN): {cm[1,0]}")
print(f"True Positives (TP): {cm[1,1]}")

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, target_names=['No Heart Disease', 'Heart Disease']))

print("\n--- PERFORMANCE METRICS ---")
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# 7. ADDITIONAL INFORMATION 

print("\n" + "="*50)
print("ADDITIONAL INFORMATION")
print("="*50)

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 5 Most Important Features:")
print(feature_importance.head(5).to_string(index=False))

# 8. SIMPLE VISUALIZATION (OPTIONAL)


# Create a simple bar chart of performance metrics
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Performance metrics bar chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

bars = ax1.bar(metrics, values, color=colors, edgecolor='black')
ax1.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
ax1.set_ylabel('Score', fontsize=12)
ax1.set_ylim(0, 1.1)
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Confusion matrix heatmap
import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'], ax=ax2)
ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax2.set_xlabel('Predicted Label', fontsize=12)
ax2.set_ylabel('Actual Label', fontsize=12)

plt.tight_layout()
plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("SCREENSHOTS FOR YOUR REPORT")
print("="*50)
print("1. Dataset preview (first 5 rows)")
print("2. This Python code")
print("3. Confusion matrix and performance metrics")
print("4. Visualization saved as 'model_results.png'")

print("\n✓ All tasks completed successfully!")