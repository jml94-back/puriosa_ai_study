# https://www.kaggle.com/competitions/santander-customer-transaction-prediction/data
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler, MaxAbsScaler
from xgboost import XGBClassifier


#1. 데이터
path = "./_data/santander-ct"
train_csv = pd.read_csv(path+"/train.csv", index_col = 0)

test_csv = pd.read_csv(path+"/test.csv", index_col = 0)
submit_csv = pd.read_csv(path+"/sample_submission.csv", index_col = 0)

# print(train_csv)
# print(test_csv.shape)
# print(submit_csv.shape)
# exit()

x = train_csv.drop(["target"], axis=1)
y= train_csv["target"]

# 판다스 데이터를 가져왔을 때, reshape가 안 되면 실행
# y = y.to_numpy() # == np.array(y)
# y = y.reshape(-1,1)

# print(y, y.shape)
# exit()

y = pd.get_dummies(y)

# print(np.unique(y, return_counts=True))

rand_num = 90
train_ration = 0.8
x_train, x_test, y_train, y_test = train_test_split(x,y,train_size=train_ration,random_state=rand_num,stratify=y)

# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

n_split = 5
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
model = XGBClassifier()

#3. 컴파일 훈련
scores= cross_val_score(model, x_train, y_train, cv = kfold)  # cross_val_score가 model.fit까지 시킴
print('acc : ', scores, '\n평균 acc :', round(np.mean(scores),2))

y_pred = cross_val_predict(model,x_test,y_test,cv=kfold)
print(accuracy_score(y_test,y_pred))