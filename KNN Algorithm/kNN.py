import numpy as np
from numpy import linalg as la
import matplotlib.pyplot as plt

def knn_regression(X, y, x, k, d):
    return np.mean(y[np.argpartition(d(x, X), k-1)[:k]])

def euclidean_dist(x, X):
    return la.norm(X-x, axis = 1)

if __name__ == "__main__":
   X = np.array([[-1, 1], [-2, 2], [0, 2], [2, 3], [4, 5]]) # training data
   y = np.array([1, 2, 3, 4, 5]) # data label
   x = np.array([0, 0]) # test example
   prediction = knn_regression(X, y, x, 1, euclidean_dist)
   print(f"Prediction: {prediction}")
   
   
# Visualization

plt.figure(figsize=(8, 6))

scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', label='Training Points')
plt.colorbar(scatter, label='Target Value')

# Plot test point
plt.scatter(x[0], x[1], c='red', marker='x', s=100, label='Test Point')


plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('k-NN Regression Visualization (k=3)')
plt.legend()


plt.grid(True)
plt.show()