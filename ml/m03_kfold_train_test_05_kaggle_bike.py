# https://www.kaggle.com/competitions/bike-sharing-demand/data
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, r2_score, root_mean_squared_log_error
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler, MaxAbsScaler

from xgboost import XGBRegressor

#1. 데이터
path = "./_data/bike-sharing-demand"
train_csv = pd.read_csv(path+"/train.csv")

test_csv = pd.read_csv(path+"/test.csv", index_col = 0)
submit_csv = pd.read_csv(path+"/sampleSubmission.csv", index_col = 0)

train_seasons = pd.get_dummies(train_csv["season"], dtype=int)
train_csv = pd.concat([train_csv,train_seasons], axis=1).rename(str,axis="columns") 

test_seasons = pd.get_dummies(test_csv["season"], dtype=int)
test_csv = pd.concat([test_csv,test_seasons], axis=1).rename(str,axis="columns") 

train_csv["year"] = pd.to_datetime(train_csv.index).year
train_csv["hour"] = pd.to_datetime(train_csv.index).hour

test_csv["year"] = pd.to_datetime(test_csv.index).year
test_csv["hour"] = pd.to_datetime(test_csv.index).hour

x = train_csv.drop(["datetime","casual","registered","count","season"], axis=1)
y = train_csv["count"]

# x_submit = test_csv.drop(["season"], axis=1)

rand_num = 2875438
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=rand_num)

# scaler = MinMaxScaler()
scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)


n_split = 8
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

# print(x_train.shape, x_submit.shape)
# exit()
#2. 모델
model = XGBRegressor()

#3. 컴파일 훈련, 평가 예측
scores= cross_val_score(model, x_train, y_train, cv = kfold)  # cross_val_score가 model.fit까지 시킴
print('acc : ', scores, '\n평균 acc :', round(np.mean(scores),2))

y_pred = cross_val_predict(model,x_test,y_test,cv=kfold)
print(r2_score(y_test,y_pred))