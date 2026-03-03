import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_curve, auc, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Load the dataset using your specific path
file_path = r"E:\Python\practice\heart_disease_uci.csv"
df = pd.read_csv(file_path)

print("="*80)
print("HEART DISEASE MULTICLASS CLASSIFICATION ANALYSIS")
print("="*80)
print(f"\nDataset shape: {df.shape}")
print(f"File: {file_path}")

# VISUALIZATION 1: Dataset Overview
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Target variable distribution
ax1 = axes[0]
class_counts = df['num'].value_counts().sort_index()
bars = ax1.bar(class_counts.index.astype(str), class_counts.values, 
              color=plt.cm.viridis(np.linspace(0, 1, len(class_counts))))
ax1.set_title('Distribution of Heart Disease Severity (Target Variable)', fontsize=14, fontweight='bold')
ax1.set_xlabel('Class (Heart Disease Severity)', fontsize=12)
ax1.set_ylabel('Number of Samples', fontsize=12)
ax1.set_xticks(range(len(class_counts)))
ax1.set_xticklabels([f'Class {i}' for i in class_counts.index])

# Add count labels on bars
for bar, count in zip(bars, class_counts.values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 3,
            f'{count}\n({count/len(df)*100:.1f}%)',
            ha='center', va='bottom', fontsize=10)

# Plot 2: Missing values heatmap
ax2 = axes[1]
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing_data, 'Percentage': missing_percent})
missing_df = missing_df[missing_df['Missing Count'] > 0]

if len(missing_df) > 0:
    bars2 = ax2.barh(range(len(missing_df)), missing_df['Percentage'], 
                    color=plt.cm.plasma(np.linspace(0, 1, len(missing_df))))
    ax2.set_yticks(range(len(missing_df)))
    ax2.set_yticklabels(missing_df.index)
    ax2.set_title('Missing Values by Feature (%)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Percentage Missing', fontsize=12)
    
    # Add percentage labels
    for i, (bar, perc) in enumerate(zip(bars2, missing_df['Percentage'])):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{perc:.1f}%', va='center', fontsize=10)
else:
    ax2.text(0.5, 0.5, 'No Missing Values Found', 
            ha='center', va='center', fontsize=14, fontweight='bold')
    ax2.set_title('Missing Values Analysis', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(r"E:\Python\practice\dataset_overview.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nFirst few rows of the dataset:")
print(df.head())
print("\nTarget variable 'num' distribution:")
print(df['num'].value_counts().sort_index())

# 2. Data Preparation
print("\n" + "="*80)
print("DATA PREPROCESSING")
print("="*80)

# Handle missing values
df = df.replace('', np.nan)
df = df.replace('?', np.nan)

# Separate features and target
X = df.drop('num', axis=1)
y = df['num']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"\nCategorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

# Handle categorical variables
print("\nProcessing categorical variables...")
for col in categorical_cols:
    mode_val = X[col].mode()[0] if not X[col].mode().empty else 'missing'
    X[col] = X[col].fillna(mode_val)
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Handle numerical variables
print("Processing numerical variables...")
for col in numerical_cols:
    median_val = X[col].median()
    X[col] = X[col].fillna(median_val)

# Standardize numerical features
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# VISUALIZATION 2: Feature correlation heatmap
print("\nGenerating correlation heatmap...")
plt.figure(figsize=(12, 10))

# Select only numerical columns for correlation
corr_cols = numerical_cols + ['num'] if 'num' not in numerical_cols else numerical_cols
corr_data = pd.concat([X[corr_cols], y], axis=1) if 'num' in corr_cols else pd.concat([X[corr_cols], y.rename('num')], axis=1)

correlation_matrix = corr_data.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
           center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\correlation_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()

# 3. Model Building
print("\n" + "="*80)
print("MODEL TRAINING - MULTINOMIAL LOGISTIC REGRESSION")
print("="*80)

# Create and train logistic regression model
log_reg = LogisticRegression(
    multi_class='multinomial',
    solver='lbfgs',
    max_iter=1000,
    random_state=42,
    class_weight='balanced'  # Handle class imbalance
)

print("Training the model...")
log_reg.fit(X_train, y_train)
print("Model training completed!")

# 4. Evaluation
y_pred = log_reg.predict(X_test)
y_pred_proba = log_reg.predict_proba(X_test)

print("\n" + "="*80)
print("MODEL EVALUATION METRICS")
print("="*80)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
precision_micro = precision_score(y_test, y_pred, average='micro', zero_division=0)
recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
recall_micro = recall_score(y_test, y_pred, average='micro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)

# Display overall metrics
print(f"\nOVERALL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("\n--- MACRO AVERAGES (treats all classes equally) ---")
print(f"  Precision: {precision_macro:.4f}")
print(f"  Recall:    {recall_macro:.4f}")
print(f"  F1-Score:  {f1_macro:.4f}")

print("\n--- MICRO AVERAGES (weighted by class size) ---")
print(f"  Precision: {precision_micro:.4f}")
print(f"  Recall:    {recall_micro:.4f}")
print(f"  F1-Score:  {f1_micro:.4f}")

# Detailed classification report
print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORT")
print("="*80)
report = classification_report(y_test, y_pred, target_names=[f'Class {i}' for i in range(5)], 
                               zero_division=0, output_dict=True)
print(classification_report(y_test, y_pred, target_names=[f'Class {i}' for i in range(5)], 
                           zero_division=0))

# VISUALIZATION 3: Confusion Matrix
print("\nGenerating confusion matrix...")
conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
           xticklabels=[f'Predicted {i}' for i in range(5)],
           yticklabels=[f'Actual {i}' for i in range(5)])
plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()

# VISUALIZATION 4: Metrics Comparison
print("\nGenerating metrics comparison chart...")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Per-class metrics
ax1 = axes[0, 0]
classes = [f'Class {i}' for i in range(5)]
metrics = ['precision', 'recall', 'f1-score']
x = np.arange(len(classes))
width = 0.25

for i, metric in enumerate(metrics):
    values = [report[str(cls_idx)][metric] for cls_idx in range(5)]
    ax1.bar(x + i*width, values, width, label=metric.capitalize())

ax1.set_xlabel('Classes', fontsize=12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
ax1.set_xticks(x + width)
ax1.set_xticklabels(classes)
ax1.legend()
ax1.set_ylim([0, 1.1])
ax1.grid(True, alpha=0.3)

# Plot 2: Class distribution comparison
ax2 = axes[0, 1]
train_dist = y_train.value_counts().sort_index()
test_dist = y_test.value_counts().sort_index()
x = np.arange(len(train_dist))
width = 0.35

ax2.bar(x - width/2, train_dist.values, width, label='Training', alpha=0.8)
ax2.bar(x + width/2, test_dist.values, width, label='Testing', alpha=0.8)

ax2.set_xlabel('Classes', fontsize=12)
ax2.set_ylabel('Number of Samples', fontsize=12)
ax2.set_title('Class Distribution: Training vs Testing', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels([f'Class {i}' for i in train_dist.index])
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Confusion matrix as percentage
ax3 = axes[1, 0]
conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
sns.heatmap(conf_matrix_percent, annot=True, fmt='.2%', cmap='YlOrRd', ax=ax3,
           xticklabels=[f'Pred {i}' for i in range(5)],
           yticklabels=[f'Actual {i}' for i in range(5)])
ax3.set_title('Confusion Matrix (Percentage)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Predicted Label', fontsize=12)
ax3.set_ylabel('True Label', fontsize=12)

# Plot 4: Model comparison
ax4 = axes[1, 1]
metrics_names = ['Accuracy', 'Precision\n(Macro)', 'Recall\n(Macro)', 'F1-Score\n(Macro)']
metrics_values = [accuracy, precision_macro, recall_macro, f1_macro]
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

bars = ax4.bar(metrics_names, metrics_values, color=colors, alpha=0.8)
ax4.set_title('Overall Model Performance', fontsize=14, fontweight='bold')
ax4.set_ylabel('Score', fontsize=12)
ax4.set_ylim([0, 1.1])
ax4.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, value in zip(bars, metrics_values):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{value:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.suptitle('Model Performance Analysis', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\performance_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# VISUALIZATION 5: ROC Curves for Multiclass
print("\nGenerating ROC curves...")
plt.figure(figsize=(10, 8))

# Binarize the output for ROC curve (one-vs-rest)
y_test_bin = pd.get_dummies(y_test).values

fpr = {}
tpr = {}
roc_auc = {}
n_classes = 5

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
            label=f'Class {i} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves for Multiclass Classification', fontsize=16, fontweight='bold', pad=20)
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\roc_curves.png", dpi=300, bbox_inches='tight')
plt.show()

# VISUALIZATION 6: Feature Importance
print("\nGenerating feature importance plot...")
if hasattr(log_reg, 'coef_'):
    feature_names = X.columns.tolist()
    
    # Calculate average absolute coefficient across all classes
    avg_importance = np.mean(np.abs(log_reg.coef_), axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': avg_importance
    }).sort_values('Importance', ascending=False).head(15)
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(importance_df)), importance_df['Importance'], 
                   color=plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df))))
    plt.yticks(range(len(importance_df)), importance_df['Feature'])
    plt.xlabel('Average Absolute Coefficient', fontsize=12)
    plt.title('Top 15 Most Important Features', fontsize=16, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, importance_df['Importance'])):
        plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{value:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(r"E:\Python\practice\feature_importance.png", dpi=300, bbox_inches='tight')
    plt.show()

# 5. Analysis
print("\n" + "="*80)
print("PERFORMANCE ANALYSIS")
print("="*80)

# Calculate per-class accuracy
class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

print("\nPER-CLASS ACCURACY:")
for i, acc in enumerate(class_accuracy):
    print(f"  Class {i}: {acc:.4f} ({acc*100:.1f}%)")

# Find misclassifications
print("\nTOP 5 MOST COMMON MISCLASSIFICATIONS:")
misclassifications = []
for i in range(5):
    for j in range(5):
        if i != j and conf_matrix[i, j] > 0:
            misclassifications.append((i, j, conf_matrix[i, j]))

misclassifications.sort(key=lambda x: x[2], reverse=True)

for i, j, count in misclassifications[:5]:
    percentage = (count / conf_matrix[i].sum()) * 100
    print(f"  Class {i} → Class {j}: {count} instances ({percentage:.1f}%)")

# Check overfitting
y_train_pred = log_reg.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"\nTRAINING ACCURACY: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"TESTING ACCURACY:  {accuracy:.4f} ({accuracy*100:.2f}%)")

if train_accuracy - accuracy > 0.1:
    print("⚠️  WARNING: Potential overfitting detected!")
else:
    print("✓ No significant overfitting detected")

# Prediction confidence
avg_confidence = np.max(y_pred_proba, axis=1).mean()
print(f"\nAVERAGE PREDICTION CONFIDENCE: {avg_confidence:.4f} ({avg_confidence*100:.1f}%)")

# Class-wise confidence
print("\nCLASS-WISE PREDICTION CONFIDENCE:")
for i in range(5):
    class_mask = y_test == i
    if class_mask.any():
        class_confidence = np.max(y_pred_proba[class_mask], axis=1).mean()
        print(f"  Class {i}: {class_confidence:.4f}")

print("\n" + "="*80)
print("FINAL SUMMARY")
print("="*80)
print(f"Dataset: {file_path}")
print(f"Total samples: {df.shape[0]}")
print(f"Features: {df.shape[1] - 1}")
print(f"Classes: {len(np.unique(y))}")
print(f"\nModel: Logistic Regression (Multinomial)")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"\n✅ FINAL TEST ACCURACY: {accuracy*100:.2f}%")

print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)
print("1. Check confusion matrix for specific misclassification patterns")
print("2. Consider handling class imbalance if present")
print("3. Feature engineering could improve performance")
print("4. Try ensemble methods (Random Forest, XGBoost) for comparison")
print("5. Hyperparameter tuning might yield better results")
print("6. Cross-validation for more reliable performance estimate")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save predictions
results_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Prediction_Correct': y_test.values == y_pred
})

for i in range(5):
    results_df[f'Prob_Class_{i}'] = y_pred_proba[:, i]

results_file = r"E:\Python\practice\logistic_regression_predictions.csv"
results_df.to_csv(results_file, index=False)
print(f"✓ Predictions saved to: {results_file}")

# Save metrics
metrics_dict = {
    'Accuracy': accuracy,
    'Precision_Macro': precision_macro,
    'Recall_Macro': recall_macro,
    'F1_Score_Macro': f1_macro,
    'Precision_Micro': precision_micro,
    'Recall_Micro': recall_micro,
    'F1_Score_Micro': f1_micro
}

metrics_df = pd.DataFrame([metrics_dict])
metrics_file = r"E:\Python\practice\model_metrics.csv"
metrics_df.to_csv(metrics_file, index=False)
print(f"✓ Metrics saved to: {metrics_file}")

print("\n" + "="*80)
print("VISUALIZATIONS SAVED")
print("="*80)
print("✓ dataset_overview.png - Dataset distribution and missing values")
print("✓ correlation_heatmap.png - Feature correlations")
print("✓ confusion_matrix.png - Confusion matrix")
print("✓ performance_analysis.png - Comprehensive performance metrics")
print("✓ roc_curves.png - ROC curves for all classes")
print("✓ feature_importance.png - Top 15 important features")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print("All visualizations have been saved to your practice folder.")
print("Check the saved images for detailed analysis.")