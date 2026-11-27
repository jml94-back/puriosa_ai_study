# 맹그러봐!!!


from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_predict, train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators



# 1.데이터

datasets = fetch_california_housing()
x = datasets.data
y = datasets.target
(x_train, x_test, y_train, y_test) = train_test_split(x, y, train_size=0.7, random_state=10)
print(x_train.shape, y_train.shape)  # (14447,8) (14447,)

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

n_split = 5
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
all = all_estimators(type_filter="regressor")


#3,4 훈련(컴파일 없음), 평가
for name,model in all:
    try:
        model = model()
        #3,4 훈련(컴파일 없음), 평가
        model.fit(x_train,y_train)

        #4. 평가
        acc = model.score(x_test,y_test)

        print(name," : ", acc)
    except:
        print("모델오류:",name)

# DecisionTreeRegressor
# acc :  [0.59432531 0.6148772  0.58737676 0.61106694 0.62434018] 
# 평균 acc : 0.61

# RandomForestRegressor
# acc :  [0.80292859 0.80580906 0.79528604 0.81891941 0.82221029] 
# 평균 acc : 0.81

# GradientBoostingRegressor
# acc :  [0.7985882  0.80773472 0.79696532 0.81836523 0.82404709] 
# 평균 acc : 0.81

# XGBRegressor
# acc :  [0.82742129 0.84140555 0.82123327 0.84284717 0.8478747 ] 
# 평균 acc : 0.84