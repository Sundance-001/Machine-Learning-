import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

iris_data = pd.read_csv(r"C:\Users\gh\Desktop\ML demo\iris.csv")
iris_data.head()
x = iris_data.drop(columns = ['Id', 'Species'])
y = iris_data['Species']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


model = LogisticRegression()
model.fit(x_train_scaled, y_train)

# predictions = model.predict([[4.6, 3.5, 1.5, 0.2]])
# print(predictions)

y_pred = model.predict(x_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy is {accuracy}")

# sample new data
new_data = np.array([[5.1, 3.5, 1.4, 0.2],
                     [6.3, 2.9, 5.6, 1.8],
                     [4.9, 3.8, 1.4, 0.2]])
new_data_scaled = scaler.transform(new_data)
predictions =  model.predict(new_data_scaled)
print(f"predictions for the new set {predictions}")










