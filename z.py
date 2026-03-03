"""
MULTICLASS LOGISTIC REGRESSION PROJECT
========================================
Task Requirements Implementation:
1. Dataset Selection: Heart Disease UCI dataset (5 classes, 920 samples, 14+ features)
2. Data Preparation: Loading, preprocessing, train-test split (70-30)
3. Model Building: Multiclass Logistic Regression
4. Evaluation: All required metrics
5. Analysis: Performance interpretation
"""

# ============================================================================
# IMPORT LIBRARIES
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("MULTICLASS LOGISTIC REGRESSION - COMPLETE IMPLEMENTATION")
print("="*80)

# ============================================================================
# 1. DATASET SELECTION
# ============================================================================
print("\n" + "="*80)
print("1. DATASET SELECTION")
print("="*80)

# Load the Heart Disease UCI dataset
file_path = r"E:\Python\practice\heart_disease_uci.csv"
print(f"Dataset: Heart Disease UCI Dataset")
print(f"Source: UCI Machine Learning Repository")
print(f"Location: {file_path}")

df = pd.read_csv(file_path)
print(f"✓ Dataset loaded successfully")

# Dataset information
print(f"\nDataset Information:")
print(f"  • Total samples: {df.shape[0]}")
print(f"  • Number of features: {df.shape[1] - 1}")  # Excluding target
print(f"  • Target variable: 'num' (heart disease severity)")
print(f"  • Number of classes: {len(df['num'].unique())}")
print(f"  • Classes: {sorted(df['num'].unique())}")

# Show first few rows
print(f"\nFirst 5 rows of the dataset:")
print(df.head())

# ============================================================================
# 2. DATA PREPARATION
# ============================================================================
print("\n" + "="*80)
print("2. DATA PREPARATION")
print("="*80)

print("Step 1: Handling missing values...")
df = df.replace('', np.nan)
df = df.replace('?', np.nan)
print(f"  Missing values identified and converted to NaN")

print("\nStep 2: Separating features and target...")
X = df.drop('num', axis=1)
y = df['num']
print(f"  Features (X): {X.shape}")
print(f"  Target (y): {y.shape}")

print("\nStep 3: Identifying column types...")
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(f"  Categorical columns: {categorical_cols}")
print(f"  Numerical columns: {numerical_cols}")

print("\nStep 4: Processing categorical variables...")
for col in categorical_cols:
    # Fill missing values with mode
    mode_val = X[col].mode()[0] if not X[col].mode().empty else 'missing'
    X[col] = X[col].fillna(mode_val)
    
    # Encode categorical variables
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
print(f"  ✓ {len(categorical_cols)} categorical columns encoded")

print("\nStep 5: Processing numerical variables...")
for col in numerical_cols:
    # Fill missing values with median
    median_val = X[col].median()
    X[col] = X[col].fillna(median_val)
print(f"  ✓ {len(numerical_cols)} numerical columns processed")

print("\nStep 6: Standardizing numerical features...")
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
print(f"  ✓ Numerical features standardized")

print("\nStep 7: Train-Test Split (70% training, 30% testing)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"  Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  Testing set:  {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")

# Visualize class distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Overall class distribution
ax1 = axes[0]
class_counts = y.value_counts().sort_index()
bars1 = ax1.bar(range(len(class_counts)), class_counts.values, 
                color=plt.cm.Set3(np.linspace(0, 1, len(class_counts))))
ax1.set_title('Overall Class Distribution', fontsize=14, fontweight='bold')
ax1.set_xlabel('Class', fontsize=12)
ax1.set_ylabel('Number of Samples', fontsize=12)
ax1.set_xticks(range(len(class_counts)))
ax1.set_xticklabels([f'Class {i}' for i in class_counts.index])

# Add count labels
for bar, count in zip(bars1, class_counts.values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{count}', ha='center', va='bottom', fontsize=10)

# Plot 2: Train-Test split comparison
ax2 = axes[1]
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()
x = np.arange(len(class_counts))
width = 0.35

bars_train = ax2.bar(x - width/2, train_counts.values, width, 
                     label='Training', alpha=0.8, color='steelblue')
bars_test = ax2.bar(x + width/2, test_counts.values, width, 
                    label='Testing', alpha=0.8, color='lightcoral')

ax2.set_title('Train-Test Split Distribution', fontsize=14, fontweight='bold')
ax2.set_xlabel('Class', fontsize=12)
ax2.set_ylabel('Number of Samples', fontsize=12)
ax2.set_xticks(x)
ax2.set_xticklabels([f'Class {i}' for i in class_counts.index])
ax2.legend()

plt.tight_layout()
plt.savefig(r"E:\Python\practice\data_preparation.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Data preparation visualization saved")

# ============================================================================
# 3. MODEL BUILDING
# ============================================================================
print("\n" + "="*80)
print("3. MODEL BUILDING")
print("="*80)

print("Creating Multiclass Logistic Regression Model...")
print("  • Algorithm: Logistic Regression")
print("  • Multiclass strategy: multinomial")
print("  • Solver: lbfgs (Limited-memory Broyden-Fletcher-Goldfarb-Shanno)")
print("  • Max iterations: 1000")
print("  • Random state: 42")

log_reg = LogisticRegression(
    multi_class='multinomial',
    solver='lbfgs',
    max_iter=1000,
    random_state=42,
    class_weight='balanced'  # Handle class imbalance
)

print("\nTraining the model...")
log_reg.fit(X_train, y_train)
print("✓ Model training completed!")

print(f"\nModel Information:")
print(f"  • Number of coefficients: {len(log_reg.coef_[0])}")
print(f"  • Number of classes learned: {len(log_reg.classes_)}")
print(f"  • Classes: {log_reg.classes_}")

# ============================================================================
# 4. EVALUATION
# ============================================================================
print("\n" + "="*80)
print("4. EVALUATION")
print("="*80)

# Make predictions
y_pred = log_reg.predict(X_test)
print("Predictions generated on test set")

print("\n" + "-"*40)
print("EVALUATION METRICS")
print("-"*40)

# Calculate all required metrics
accuracy = accuracy_score(y_test, y_pred)
precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
precision_micro = precision_score(y_test, y_pred, average='micro', zero_division=0)
recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
recall_micro = recall_score(y_test, y_pred, average='micro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)

# 4.1 ACCURACY
print(f"\n4.1 ACCURACY:")
print(f"  Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# 4.2 PRECISION
print(f"\n4.2 PRECISION:")
print(f"  • Macro Average Precision: {precision_macro:.4f}")
print(f"  • Micro Average Precision: {precision_micro:.4f}")

# 4.3 RECALL
print(f"\n4.3 RECALL:")
print(f"  • Macro Average Recall: {recall_macro:.4f}")
print(f"  • Micro Average Recall: {recall_micro:.4f}")

# 4.4 F1-SCORE
print(f"\n4.4 F1-SCORE:")
print(f"  • Macro Average F1-Score: {f1_macro:.4f}")
print(f"  • Micro Average F1-Score: {f1_micro:.4f}")

# 4.5 CONFUSION MATRIX
print(f"\n4.5 CONFUSION MATRIX:")
conf_matrix = confusion_matrix(y_test, y_pred)

# Display confusion matrix
conf_matrix_df = pd.DataFrame(
    conf_matrix,
    index=[f'Actual Class {i}' for i in range(5)],
    columns=[f'Predicted Class {i}' for i in range(5)]
)
print("\n" + str(conf_matrix_df))

# Visualize confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
           xticklabels=[f'Class {i}' for i in range(5)],
           yticklabels=[f'Class {i}' for i in range(5)])
plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\confusion_matrix_detailed.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Confusion matrix visualization saved")

# 4.6 DETAILED CLASSIFICATION REPORT
print(f"\n4.6 DETAILED CLASSIFICATION REPORT (Per Class):")
print("-"*60)
report = classification_report(y_test, y_pred, target_names=[f'Class {i}' for i in range(5)], 
                               zero_division=0, output_dict=True)
print(classification_report(y_test, y_pred, target_names=[f'Class {i}' for i in range(5)], 
                           zero_division=0))

# Create comprehensive metrics visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Plot 1: Accuracy
axes[0, 0].bar(['Accuracy'], [accuracy], color='skyblue')
axes[0, 0].set_ylim([0, 1])
axes[0, 0].set_title('Overall Accuracy', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Score', fontsize=12)
axes[0, 0].text(0, accuracy + 0.02, f'{accuracy:.3f}', 
               ha='center', va='bottom', fontsize=12, fontweight='bold')

# Plot 2: Macro Averages
metrics_macro = ['Precision', 'Recall', 'F1-Score']
values_macro = [precision_macro, recall_macro, f1_macro]
bars_macro = axes[0, 1].bar(metrics_macro, values_macro, color=['lightcoral', 'lightgreen', 'lightblue'])
axes[0, 1].set_ylim([0, 1])
axes[0, 1].set_title('Macro Averages', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Score', fontsize=12)
for bar, value in zip(bars_macro, values_macro):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., value + 0.02, 
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10)

# Plot 3: Micro Averages
metrics_micro = ['Precision', 'Recall', 'F1-Score']
values_micro = [precision_micro, recall_micro, f1_micro]
bars_micro = axes[0, 2].bar(metrics_micro, values_micro, color=['salmon', 'mediumseagreen', 'cornflowerblue'])
axes[0, 2].set_ylim([0, 1])
axes[0, 2].set_title('Micro Averages', fontsize=14, fontweight='bold')
axes[0, 2].set_ylabel('Score', fontsize=12)
for bar, value in zip(bars_micro, values_micro):
    axes[0, 2].text(bar.get_x() + bar.get_width()/2., value + 0.02, 
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10)

# Plot 4: Per-Class Precision
axes[1, 0].bar(range(5), [report[str(i)]['precision'] for i in range(5)], 
               color=plt.cm.Set3(np.linspace(0, 1, 5)))
axes[1, 0].set_xticks(range(5))
axes[1, 0].set_xticklabels([f'Class {i}' for i in range(5)])
axes[1, 0].set_ylim([0, 1])
axes[1, 0].set_title('Per-Class Precision', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Precision', fontsize=12)
for i in range(5):
    axes[1, 0].text(i, report[str(i)]['precision'] + 0.02, 
                   f"{report[str(i)]['precision']:.2f}", ha='center', fontsize=10)

# Plot 5: Per-Class Recall
axes[1, 1].bar(range(5), [report[str(i)]['recall'] for i in range(5)], 
               color=plt.cm.Set2(np.linspace(0, 1, 5)))
axes[1, 1].set_xticks(range(5))
axes[1, 1].set_xticklabels([f'Class {i}' for i in range(5)])
axes[1, 1].set_ylim([0, 1])
axes[1, 1].set_title('Per-Class Recall', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Recall', fontsize=12)
for i in range(5):
    axes[1, 1].text(i, report[str(i)]['recall'] + 0.02, 
                   f"{report[str(i)]['recall']:.2f}", ha='center', fontsize=10)

# Plot 6: Per-Class F1-Score
axes[1, 2].bar(range(5), [report[str(i)]['f1-score'] for i in range(5)], 
               color=plt.cm.Pastel1(np.linspace(0, 1, 5)))
axes[1, 2].set_xticks(range(5))
axes[1, 2].set_xticklabels([f'Class {i}' for i in range(5)])
axes[1, 2].set_ylim([0, 1])
axes[1, 2].set_title('Per-Class F1-Score', fontsize=14, fontweight='bold')
axes[1, 2].set_ylabel('F1-Score', fontsize=12)
for i in range(5):
    axes[1, 2].text(i, report[str(i)]['f1-score'] + 0.02, 
                   f"{report[str(i)]['f1-score']:.2f}", ha='center', fontsize=10)

plt.suptitle('COMPREHENSIVE MODEL EVALUATION METRICS', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r"E:\Python\practice\evaluation_metrics.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Evaluation metrics visualization saved")

# ============================================================================
# 5. ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("5. ANALYSIS")
print("="*80)

print("\n5.1 PERFORMANCE SUMMARY:")
print("-"*40)
print(f"Model achieved an overall accuracy of {accuracy*100:.2f}%.")
print(f"This means {accuracy*100:.1f}% of predictions were correct.")

print("\n5.2 CLASS-WISE PERFORMANCE ANALYSIS:")
print("-"*40)

# Calculate per-class accuracy
class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

for i in range(5):
    precision = report[str(i)]['precision']
    recall = report[str(i)]['recall']
    f1 = report[str(i)]['f1-score']
    support = report[str(i)]['support']
    
    print(f"\nClass {i} (Support: {support} samples):")
    print(f"  • Accuracy: {class_accuracy[i]:.3f} ({class_accuracy[i]*100:.1f}%)")
    print(f"  • Precision: {precision:.3f}")
    print(f"  • Recall: {recall:.3f}")
    print(f"  • F1-Score: {f1:.3f}")
    
    # Performance rating
    if f1 > 0.8:
        rating = "Excellent"
    elif f1 > 0.6:
        rating = "Good"
    elif f1 > 0.4:
        rating = "Moderate"
    else:
        rating = "Poor"
    print(f"  • Performance: {rating}")

print("\n5.3 MISCLASSIFICATION ANALYSIS:")
print("-"*40)

# Find most common misclassifications
print("\nTop 5 most frequent misclassifications:")
misclassifications = []
for i in range(5):
    for j in range(5):
        if i != j and conf_matrix[i, j] > 0:
            percentage = (conf_matrix[i, j] / conf_matrix[i].sum()) * 100
            misclassifications.append((i, j, conf_matrix[i, j], percentage))

# Sort by frequency
misclassifications.sort(key=lambda x: x[2], reverse=True)

for i, j, count, percentage in misclassifications[:5]:
    print(f"  • Class {i} → Class {j}: {count} instances ({percentage:.1f}%)")

# Analyze confusion patterns
print("\n5.4 CONFUSION PATTERN ANALYSIS:")
print("-"*40)

# Check if misclassifications are between adjacent classes
adjacent_misclass = 0
non_adjacent_misclass = 0

for i, j, count, _ in misclassifications:
    if abs(i - j) == 1:  # Adjacent classes
        adjacent_misclass += count
    else:
        non_adjacent_misclass += count

print(f"  • Misclassifications between adjacent classes: {adjacent_misclass}")
print(f"  • Misclassifications between non-adjacent classes: {non_adjacent_misclass}")
print(f"  • {adjacent_misclass/(adjacent_misclass+non_adjacent_misclass)*100:.1f}% of errors are between adjacent severity levels")

print("\n5.5 MODEL STRENGTHS AND WEAKNESSES:")
print("-"*40)

# Find best and worst performing classes
f1_scores = [report[str(i)]['f1-score'] for i in range(5)]
best_class = np.argmax(f1_scores)
worst_class = np.argmin(f1_scores)

print(f"\nSTRENGTHS:")
print(f"  • Best performing class: Class {best_class} (F1-Score: {f1_scores[best_class]:.3f})")
print(f"  • Overall accuracy: {accuracy*100:.2f}% is reasonable for multiclass")
print(f"  • Model handles class imbalance with 'balanced' class weights")

print(f"\nWEAKNESSES:")
print(f"  • Worst performing class: Class {worst_class} (F1-Score: {f1_scores[worst_class]:.3f})")
print(f"  • Potential confusion between similar severity levels")
if accuracy < 0.7:
    print(f"  • Accuracy below 70% suggests room for improvement")

print("\n5.6 RECOMMENDATIONS FOR IMPROVEMENT:")
print("-"*40)
print("1. For classes with low performance:")
print("   - Collect more training samples for those classes")
print("   - Consider feature engineering specific to those classes")
print("   - Try different classification algorithms")

print("\n2. To reduce misclassifications:")
print("   - Implement class weights adjustment")
print("   - Use ensemble methods (Random Forest, Gradient Boosting)")
print("   - Apply feature selection to remove noisy features")

print("\n3. General improvements:")
print("   - Perform hyperparameter tuning (GridSearchCV)")
print("   - Use cross-validation for more reliable evaluation")
print("   - Consider dimensionality reduction if many features")

print("\n4. For medical applications:")
print("   - Consult domain experts for feature interpretation")
print("   - Validate with additional medical datasets")
print("   - Consider clinical relevance of predictions")

# Final summary visualization
fig, ax = plt.subplots(figsize=(12, 8))

# Create radar chart for class performance
angles = np.linspace(0, 2 * np.pi, 5, endpoint=False).tolist()
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Support\n(Norm)']

# Normalize support for visualization
supports = np.array([report[str(i)]['support'] for i in range(5)])
norm_supports = supports / supports.max()

values = np.array([
    class_accuracy,
    [report[str(i)]['precision'] for i in range(5)],
    [report[str(i)]['recall'] for i in range(5)],
    [report[str(i)]['f1-score'] for i in range(5)],
    norm_supports
])

# Plot each class
for i in range(5):
    class_values = values[:, i].tolist()
    class_values += class_values[:1]  # Close the polygon
    class_angles = angles + angles[:1]
    
    ax.plot(class_angles, class_values, 'o-', linewidth=2, 
            label=f'Class {i}', markersize=8)

# Add metric labels
ax.set_xticks(angles)
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylim([0, 1])
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.grid(True)
ax.set_title('Class Performance Comparison (Radar Chart)', 
            fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

plt.tight_layout()
plt.savefig(r"E:\Python\practice\performance_radar_chart.png", dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# FINAL OUTPUT SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PROJECT COMPLETION SUMMARY")
print("="*80)

print("\n✅ TASK 1: DATASET SELECTION - COMPLETED")
print("   • Selected: Heart Disease UCI Dataset")
print("   • Classes: 5 (0-4 for heart disease severity)")
print("   • Samples: 920, Features: 14")

print("\n✅ TASK 2: DATA PREPARATION - COMPLETED")
print("   • Missing values handled")
print("   • Categorical variables encoded")
print("   • Numerical features standardized")
print("   • Train-Test split: 70%-30%")

print("\n✅ TASK 3: MODEL BUILDING - COMPLETED")
print("   • Algorithm: Multinomial Logistic Regression")
print("   • Solver: lbfgs")
print("   • Training completed successfully")

print("\n✅ TASK 4: EVALUATION - COMPLETED")
print("   • Accuracy: Calculated and displayed")
print("   • Precision: Per class, macro, and micro averages")
print("   • Recall: Per class, macro, and micro averages")
print("   • F1-Score: Per class, macro, and micro averages")
print("   • Confusion Matrix: Generated and visualized")

print("\n✅ TASK 5: ANALYSIS - COMPLETED")
print("   • Performance metrics clearly displayed")
print("   • Model performance interpreted")
print("   • Well-predicted classes identified")
print("   • Frequently misclassified classes identified")
print("   • Recommendations provided")

print("\n" + "="*80)
print("FILES GENERATED:")
print("="*80)
print("1. data_preparation.png - Data distribution visualization")
print("2. confusion_matrix_detailed.png - Confusion matrix")
print("3. evaluation_metrics.png - All metrics visualization")
print("4. performance_radar_chart.png - Class comparison radar chart")

print("\n" + "="*80)
print("FINAL MODEL PERFORMANCE")
print("="*80)
print(f"Overall Accuracy: {accuracy*100:.2f}%")
print(f"Macro F1-Score: {f1_macro:.3f}")
print(f"Model can correctly predict heart disease severity in {accuracy*100:.1f}% of cases")

print("\n" + "="*80)
print("PROJECT SUCCESSFULLY COMPLETED!")
print("="*80)