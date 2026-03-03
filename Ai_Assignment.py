
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# SECTION 1: LOAD THE DATA

print("=" * 60)
print("SECTION 1: LOADING THE DATA")
print("=" * 60)

# Load the files
train_values = pd.read_csv(r"E:\Earthquake Prediction AI\train_values.csv")
train_labels = pd.read_csv(r"E:\Earthquake Prediction AI\train_labels.csv")
test_values = pd.read_csv(r"E:\Earthquake Prediction AI\test_values.csv")


print(f"\n Training features shape: {train_values.shape}")
print(f" Training labels shape: {train_labels.shape}")
print(f" Test features shape: {test_values.shape}")

# SECTION 2: EXPLORE THE DATA

print("\n" + "=" * 60)
print("SECTION 2: DATA EXPLORATION")
print("=" * 60)

# Check for missing values
print(f"\n Missing values in train_values: {train_values.isnull().sum().sum()}")
print(f" Missing values in train_labels: {train_labels.isnull().sum().sum()}")
print(f" Missing values in test_values: {test_values.isnull().sum().sum()}")

# Check data types
print("\n Data types in training set:")
print(train_values.dtypes.value_counts())

# Identify categorical columns
categorical_cols = train_values.select_dtypes(include=['object']).columns.tolist()
print(f"\n Categorical columns ({len(categorical_cols)}):")
for col in categorical_cols:
    print(f"  - {col}: {train_values[col].nunique()} unique values")

# Check target distribution
print("\n Target variable distribution:")
merged = pd.merge(train_values, train_labels, on='building_id')
print(merged['damage_grade'].value_counts().sort_index())

# Visualize target distribution
plt.figure(figsize=(8, 5))
sns.countplot(x='damage_grade', data=merged)
plt.title('Distribution of Damage Grades')
plt.xlabel('Damage Grade (1=Low, 2=Medium, 3=Complete)')
plt.ylabel('Count')
plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# SECTION 3: PREPROCESSING

print("\n" + "=" * 60)
print("SECTION 3: PREPROCESSING")
print("=" * 60)

# Create a copy to work with
train_df = merged.copy()
test_df = test_values.copy()

# Encode categorical features
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    # Fit on combined data to handle any new categories in test
    combined = pd.concat([train_df[col], test_df[col]], axis=0)
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col] = le.transform(test_df[col])
    label_encoders[col] = le
    print(f" Encoded: {col} -> {len(le.classes_)} categories")

# Separate features and target
X = train_df.drop(['building_id', 'damage_grade'], axis=1)
y = train_df['damage_grade']
X_test_final = test_df.drop('building_id', axis=1)

print(f"\n Features shape: {X.shape}")
print(f" Target shape: {y.shape}")
print(f" Test features shape: {X_test_final.shape}")

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n Training set: {X_train.shape}")
print(f" Validation set: {X_val.shape}")

# Visualize class distribution after split
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.countplot(x=y_train)
plt.title('Training Set Distribution')
plt.xlabel('Damage Grade')

plt.subplot(1, 3, 2)
sns.countplot(x=y_val)
plt.title('Validation Set Distribution')
plt.xlabel('Damage Grade')

plt.subplot(1, 3, 3)
sns.countplot(x=y)
plt.title('Full Training Set Distribution')
plt.xlabel('Damage Grade')

plt.tight_layout()
plt.savefig('data_splits.png', dpi=300, bbox_inches='tight')
plt.show()

# SECTION 4: TRAIN MODELS

print("\n" + "=" * 60)
print("SECTION 4: TRAINING MODELS")
print("=" * 60)

# 4.1 Decision Tree (for comparison)
print("\n Training Decision Tree...")
dt_model = DecisionTreeClassifier(random_state=42, max_depth=10)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_val)
dt_accuracy = accuracy_score(y_val, dt_pred)
print(f" Decision Tree Validation Accuracy: {dt_accuracy:.4f}")

# 4.2 Random Forest (default parameters)
print("\n Training Random Forest (default)...")
rf_default = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_default.fit(X_train, y_train)
rf_default_pred = rf_default.predict(X_val)
rf_default_accuracy = accuracy_score(y_val, rf_default_pred)
print(f" Random Forest (default) Validation Accuracy: {rf_default_accuracy:.4f}")

# 4.3 Random Forest (tuned parameters)
print("\n Training Random Forest (tuned)...")
rf_tuned = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_tuned.fit(X_train, y_train)
rf_tuned_pred = rf_tuned.predict(X_val)
rf_tuned_accuracy = accuracy_score(y_val, rf_tuned_pred)

# Calculate additional metrics
rf_tuned_precision = precision_score(y_val, rf_tuned_pred, average='weighted')
rf_tuned_recall = recall_score(y_val, rf_tuned_pred, average='weighted')
rf_tuned_f1 = f1_score(y_val, rf_tuned_pred, average='weighted')

print(f" Random Forest (tuned) Validation Accuracy: {rf_tuned_accuracy:.4f}")
print(f" Precision (weighted): {rf_tuned_precision:.4f}")
print(f" Recall (weighted): {rf_tuned_recall:.4f}")
print(f" F1-Score (weighted): {rf_tuned_f1:.4f}")


# SECTION 5: EVALUATION - CONFUSION MATRIX

print("\n" + "=" * 60)
print("SECTION 5: CONFUSION MATRIX")
print("=" * 60)

# Generate confusion matrix
cm = confusion_matrix(y_val, rf_tuned_pred)
print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3])
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix - Random Forest (Tuned)')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Detailed classification report
print("\n Classification Report:")
print(classification_report(y_val, rf_tuned_pred, target_names=['Grade 1', 'Grade 2', 'Grade 3']))

# SECTION 6: FEATURE IMPORTANCE

print("\n" + "=" * 60)
print("SECTION 6: FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

# Get feature importances
importances = rf_tuned.feature_importances_
feature_names = X.columns

# Create DataFrame for feature importance
feature_imp_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_imp_df.head(10).to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 8))
top_features = feature_imp_df.head(15)
sns.barplot(x='importance', y='feature', data=top_features, palette='viridis')
plt.title('Top 15 Feature Importances - Random Forest')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()



# Get probability predictions
y_score = rf_tuned.predict_proba(X_val)

# Binarize the labels for multi-class ROC
y_val_bin = label_binarize(y_val, classes=[1, 2, 3])
n_classes = 3

# Calculate ROC curve and AUC for each class
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_val_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
plt.figure(figsize=(8, 6))
colors = ['blue', 'green', 'red']
class_names = ['Grade 1', 'Grade 2', 'Grade 3']

for i, color, name in zip(range(n_classes), colors, class_names):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'{name} (AUC = {roc_auc[i]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Random Forest (One-vs-Rest)')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# Print AUC scores
print("\n AUC Scores:")
for i, name in enumerate(class_names):
    print(f"  {name}: {roc_auc[i]:.3f}")

# SECTION 8: MODEL COMPARISON

print("\n" + "=" * 60)
print("SECTION 8: MODEL COMPARISON")
print("=" * 60)

# Collect results
models = ['Decision Tree', 'Random Forest (Default)', 'Random Forest (Tuned)']
accuracies = [dt_accuracy, rf_default_accuracy, rf_tuned_accuracy]

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Model': models,
    'Validation Accuracy': accuracies
})

print("\n Model Comparison:")
print(comparison_df.to_string(index=False))

# Plot comparison
plt.figure(figsize=(8, 5))
bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'coral'])
plt.ylim(0.6, 0.8)
plt.title('Model Accuracy Comparison')
plt.ylabel('Validation Accuracy')
plt.xlabel('Model')

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f'{acc:.4f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# SECTION 9: PER-CLASS PERFORMANCE

print("\n" + "=" * 60)
print("SECTION 9: PER-CLASS PERFORMANCE")
print("=" * 60)

# Calculate per-class metrics
from sklearn.metrics import precision_recall_fscore_support

precision_per_class, recall_per_class, f1_per_class, support_per_class = \
    precision_recall_fscore_support(y_val, rf_tuned_pred)

print("\nPer-Class Performance (Grade 1, 2, 3):")
for i, grade in enumerate([1, 2, 3]):
    print(f"\nGrade {grade}:")
    print(f"  Precision: {precision_per_class[i]:.4f}")
    print(f"  Recall: {recall_per_class[i]:.4f}")
    print(f"  F1-Score: {f1_per_class[i]:.4f}")
    print(f"  Support: {support_per_class[i]}")

# Visualize per-class metrics
metrics_df = pd.DataFrame({
    'Grade': ['1', '2', '3'] * 3,
    'Metric': ['Precision']*3 + ['Recall']*3 + ['F1-Score']*3,
    'Score': list(precision_per_class) + list(recall_per_class) + list(f1_per_class)
})

plt.figure(figsize=(10, 6))
sns.barplot(x='Grade', y='Score', hue='Metric', data=metrics_df, palette='Set2')
plt.title('Per-Class Performance Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('per_class_metrics.png', dpi=300, bbox_inches='tight')
plt.show()

# SECTION 10: SAVE RESULTS FOR DOCUMENTATION

print("\n" + "=" * 60)
print("SECTION 10: SAVING RESULTS")
print("=" * 60)

# Save preprocessed data
train_df.to_csv('train_preprocessed.csv', index=False)
test_df.to_csv('test_preprocessed.csv', index=False)
print(" Preprocessed data saved")

# Save feature importance
feature_imp_df.to_csv('feature_importance.csv', index=False)
print(" Feature importance saved")

# Save model comparison
comparison_df.to_csv('model_comparison.csv', index=False)
print(" Model comparison saved")

# Save per-class metrics
per_class_df = pd.DataFrame({
    'Grade': [1, 2, 3],
    'Precision': precision_per_class,
    'Recall': recall_per_class,
    'F1-Score': f1_per_class,
    'Support': support_per_class
})
per_class_df.to_csv('per_class_metrics.csv', index=False)
print(" Per-class metrics saved")

# SECTION 11: MAKE PREDICTIONS ON TEST SET

print("\n" + "=" * 60)
print("SECTION 11: MAKING TEST PREDICTIONS")
print("=" * 60)

# Predict on test set
test_predictions = rf_tuned.predict(X_test_final)

# Create submission file
submission = pd.DataFrame({
    'building_id': test_values['building_id'],
    'damage_grade': test_predictions
})

# Save submission
submission.to_csv('submission.csv', index=False)
print(f" Submission file created with shape: {submission.shape}")
print(f"\nSample predictions:")
print(submission.head(10).to_string(index=False))

print("\n" + "=" * 60)
print(" ALL DONE! ")
print("=" * 60)
print("\nFiles generated:")
print("  - train_preprocessed.csv")
print("  - test_preprocessed.csv")
print("  - feature_importance.csv")
print("  - model_comparison.csv")
print("  - per_class_metrics.csv")
print("  - submission.csv")
print("\nImages saved:")
print("  - target_distribution.png")
print("  - data_splits.png")
print("  - confusion_matrix.png")
print("  - feature_importance.png")
print("  - model_comparison.png")
print("  - per_class_metrics.png")
print("  - roc_curves.png")