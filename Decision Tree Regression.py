
# ==========================================
# 1. Import Libraries
# ==========================================
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 2. Create Dataset
# ==========================================
X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]
])

y = np.array([
    150, 200, 250, 300, 350,
    400, 450, 500, 550, 600
])

# ==========================================
# 3. Split Dataset
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 
# 
# 
# 
# 
#==========================================
# 4. Create and Train Model
# ==========================================
model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# 5. Make Predictions
# ==========================================
y_pred = model.predict(X_test)

# ==========================================
# 6. Evaluate Model
# ==========================================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Decision Tree Regression Results")
print("---------------------------------")
print("Actual values:", y_test)
print("Predicted values:", y_pred)
print("MSE:", mse)
print("R2 Score:", r2)

# ==========================================
# 7. Visualization
# ==========================================
X_plot = np.linspace(1, 10, 100).reshape(-1, 1)

y_plot = model.predict(X_plot)

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_plot, y_plot, color='red', label='Decision Tree Prediction')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Decision Tree Regression')
plt.legend()
plt.show()

# ==========================================
# 8. Visualize Decision Tree
# ==========================================
plt.figure(figsize=(12, 7))

plot_tree(
    model,
    feature_names=['X'],
    filled=True,
    rounded=True
)

plt.title('Decision Tree Structure')
plt.show()
