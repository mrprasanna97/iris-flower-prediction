import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix

iris=load_iris()

X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=42)
scalar=StandardScaler()
X_train=scalar.fit_transform(X_train)
X_test=scalar.transform(X_test)

model=KNeighborsClassifier(n_neighbors=3)
model.fit(X_train,y_train)

prediction=model.predict(X_test)
accuracy=accuracy_score(y_test,prediction)
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
new_flower=scalar.transform(new_flower)
new_test=model.predict(new_flower)
print(iris.target_names[new_test[0]])
print("ACUTAL :",y_test)
print("PREDICTION :",prediction)
print("ACCUARACY :",accuracy)
print("CONFUSION MATRIX :",confusion_matrix(y_test,prediction))




