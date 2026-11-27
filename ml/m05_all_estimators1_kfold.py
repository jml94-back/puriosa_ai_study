import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, KFold, cross_val_score,cross_val_predict
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators
import sklearn as sk

import warnings
warnings.filterwarnings("ignore")

#1. 데이터
x, y = load_iris(return_X_y = True)
# print(x, y)
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=10,stratify=y)

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

n_split = 5
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
all = all_estimators(type_filter="classifier")

# print("all models:",all)
# print("sk ver:", sk.__version__)
# print(len(all))
# sk ver: 1.9.1
# 44
# exit()

for name,model in all:
    try:
        model = model()
        #3,4 훈련(컴파일 없음), 평가
        cross_val_score(model, x_train, y_train, cv = kfold)

        #4. 평가
        y_pred = cross_val_predict(model,x_test,y_test,cv=kfold)

        print(accuracy_score(y_test,y_pred))
    except:
        print("모델오류:",name)