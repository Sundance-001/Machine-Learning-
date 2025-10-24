# using sci-kit learn

import numpy as np
from sklearn.neighbors import KNeighborsRegressor


X_train = np.array([[-1, 1], [-2, 2], [0, 2], [2, 3], [4, 5]])
y_train = np.array([1, 2, 3, 4, 5])

X_test = np.array([[0, 0]])

knn = KNeighborsRegressor(n_neighbors=3)
knn.fit(X_train, y_train)

prediction = knn.predict(X_test)
print(f"Prediction is {prediction[0]}")

