from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_predict, train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.utils import all_estimators



# 1.데이터

datasets = fetch_california_housing()
x = datasets.data
y = datasets.target
(x_train, x_test, y_train, y_test) = train_test_split(x, y, train_size=0.7, random_state=10)
print(x_train.shape, y_train.shape)  # (14447,8) (14447,)


n_split = 5
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
all = all_estimators(type_filter="regressor")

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

        print(r2_score(y_test,y_pred))
    except:
        print("모델오류:",name)