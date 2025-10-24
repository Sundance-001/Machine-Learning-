import pandas as pd
from sklearn.linear_model import LogisticRegression

iris_data = pd.read_csv(r"C:\Users\gh\Desktop\ML demo\iris.csv")
iris_data.head()
x = iris_data.drop(columns = ['Id', 'Species'])
y = iris_data['Species']


model = LogisticRegression()
model.fit(x.values, y)

predictions = model.predict([[4.6, 3.5, 1.5, 0.2]])
print(predictions)