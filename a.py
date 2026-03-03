import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch

# Sample dataset: 5 data points, 2 features
X = np.array([
    [1, 2],
    [2, 1],
    [3, 4],
    [4, 3],
    [5, 5]
])

y = np.array([3, 4, 6, 7, 10])  # Target values

# Add intercept (bias) term: column of 1s
X_b = np.c_[np.ones((X.shape[0], 1)), X]  # shape: (5, 3)

# Normal equation: beta = (X^T X)^(-1) X^T y
beta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

# Predicted values
y_pred = X_b.dot(beta)

print("Beta Coefficients:", beta)
print(f"Intercept (b0): {beta[0]:.4f}")
print(f"Coefficient for Feature 1 (b1): {beta[1]:.4f}")
print(f"Coefficient for Feature 2 (b2): {beta[2]:.4f}")

# Calculate R-squared
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r_squared = 1 - (ss_res / ss_tot)
print(f"R-squared: {r_squared:.4f}")

# 3D Plotting
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot original data points
scatter = ax.scatter(X[:, 0], X[:, 1], y, color='blue', s=80, alpha=0.8, label='Actual data')

# Create a mesh grid for the regression plane
x_surf, y_surf = np.meshgrid(
    np.linspace(X[:, 0].min()-0.5, X[:, 0].max()+0.5, 20),
    np.linspace(X[:, 1].min()-0.5, X[:, 1].max()+0.5, 20)
)

# Calculate corresponding z values using the regression coefficients
z_surf = beta[0] + beta[1] * x_surf + beta[2] * y_surf

# Plot the regression plane (without label parameter)
surface = ax.plot_surface(x_surf, y_surf, z_surf, alpha=0.6, color='red', 
                         rstride=1, cstride=1, linewidth=0, antialiased=True)

# Create custom legend handles
legend_elements = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
               markersize=8, label='Actual Data'),
    Patch(facecolor='red', alpha=0.6, label='Regression Plane')
]

# Labels and title
ax.set_xlabel('Feature 1', fontsize=12, labelpad=10)
ax.set_ylabel('Feature 2', fontsize=12, labelpad=10)
ax.set_zlabel('Target', fontsize=12, labelpad=10)
ax.set_title('Multiple Linear Regression with Two Features', fontsize=14, pad=20)

# Add legend with custom handles
ax.legend(handles=legend_elements, loc='upper left')

# Add grid for better readability
ax.grid(True, alpha=0.3)

# Adjust viewing angle for better perspective
ax.view_init(elev=20, azim=45)

plt.tight_layout()
plt.show()

# Print the regression equation
print(f"\nRegression Equation: y = {beta[0]:.4f} + {beta[1]:.4f}*x1 + {beta[2]:.4f}*x2")