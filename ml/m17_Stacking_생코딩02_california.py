# Pseudo Labeling 기법: 모델을 돌려서 나온 결과로 결측치 찾음
# 스태킹  : 모델을 돌려 나온 값을 컬럼으로 구성해서 새로운 데이터셋을 만듦
#        : 한 데이터로 여러 모델을 돌려서 돌리는 족족 칼럼을 만듦

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score,accuracy_score

from sklearn.ensemble import StackingRegressor,VotingRegressor,RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# 1. 데이터
x, y = fetch_california_housing(return_X_y=True)

x_train,x_test,y_train,y_test = train_test_split(
    x,y, train_size=0.8, random_state=444,
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2-1. 모델 
# model = DecisionTreeRegressor()
xgb = XGBRegressor()
lg = LGBMRegressor(verbosity=-1)
cat = CatBoostRegressor(verbose=0)
rf = RandomForestRegressor()

models = [xgb,lg,cat,rf,]
train_list = []
test_list = []

# 3-1. 훈련
for model in models:
    model.fit(x_train,y_train)

    y_pred = model.predict(x_train)
    train_list.append(y_pred)

    y_pred = model.predict(x_test)
    test_list.append(y_pred)
    
    result = model.score(x_test, y_test)
    class_name = model.__class__.__name__
    print(class_name," 모델 점수:" , result)

x_train_new = np.array(train_list).T
x_test_new = np.array(test_list).T

# 2-2 모델
model = CatBoostRegressor(verbose=0)

# 3. 훈련
model.fit(x_train_new,y_train)

#4.
# result = model.score(x_test_new, y_test)
# print("최종 점수:" , result)

y_pred = model.predict(x_test_new)
r2 = r2_score(y_test,y_pred)
print(r2)

# voting 0.8419431584457353

# XGBRegressor  모델 점수: 0.834303313332774
# LGBMRegressor  모델 점수: 0.8313207818029781
# CatBoostRegressor  모델 점수: 0.8504087915521906
# RandomForestRegressor  모델 점수: 0.8006198270119621
# 0.7844013546852592