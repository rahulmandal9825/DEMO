import mlflow
import pandas as pd
import matplotlib.pyplot as plt 
import numpy as np 
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

mlflow.set_experiment('Iris Classification1')

x,y = load_iris(return_X_y=True)

x_train, x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42)

print('Traing Samples:',len(x_test))
print('Test sample:', len(x_test))

params = {
    'solver':'lbfgs',
    'max_iter':50,
    'C':1,
    'random_state': 42
}

with mlflow.start_run(run_name="logisic reg_1"):
    mlflow.log_params(params)

    logistic_reg_model_1 = LogisticRegression(**params)
    logistic_reg_model_1.fit(x_train,y_train)

    y_pred = logistic_reg_model_1.predict(x_test)

    accuracy = accuracy_score(y_test,y_pred)


    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(logistic_reg_model_1, name="logistic_reg_model_1", registered_model_name="Logistic_iris_class_1")

    print("BAseline modle accuracy ", accuracy)
    print("run ID:", mlflow.active_run().info.run_id)