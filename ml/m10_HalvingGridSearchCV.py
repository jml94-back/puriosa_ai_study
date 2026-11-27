import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV
import time
import warnings
warnings.filterwarnings("ignore")

#1. 데이터

x,y = load_digits(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=10,stratify=y)

print(x_train.shape)

n_split = 5
kfold = StratifiedKFold(n_splits = n_split, shuffle = True, random_state = 333)

parameters=[
    {"n_estimaters":[100,500], "max_depth":[6,10,12],
     "learning_rate":[0.1, 0.01, 0.001]},
    {"max_depth":[6,8,10,12],"learning_rate":[0.1, 0.01, 0.001]},
    {"min_child_weight":[2,3,5,10],"learning_rate":[0.1, 0.01, 0.001]}
]

#2. 모델
xgb =XGBClassifier()
model = HalvingGridSearchCV(xgb, parameters,cv=kfold,
             verbose=1,
             n_jobs=4,
             min_resources=50,
             factor=2,
             )
# min_resources_ = 2*5*10 = 2(상수)*cv*클래스 갯수

#3. 훈련
s = time.perf_counter()

model.fit(x_train,y_train)

e = time.perf_counter()

print("매개변수: ", model.best_estimator_)
print("파라미터: ", model.best_params_)

print("score:",model.score(x_test,y_test))