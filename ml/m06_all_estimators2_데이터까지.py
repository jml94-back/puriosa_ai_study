import time

import numpy as np
from sklearn.datasets import fetch_california_housing,load_diabetes
from sklearn.model_selection import train_test_split, KFold, cross_val_score,cross_val_predict,StratifiedKFold
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators
import sklearn as sk

import warnings
warnings.filterwarnings("ignore")

#1. 데이터
california = fetch_california_housing()
diabet = load_diabetes()
# print(x, y)

datasets=[california, diabet, ]
data_name = ["캘리포니아", "디아뱃"]


n_split = 5
kfold = KFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
all = all_estimators(type_filter="regressor")

start = time.time()
for index,value in enumerate(datasets):
    x = value.data
    y = value.target

    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=10)

    scaler = StandardScaler()

    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    print("======================",data_name[index],"=========================")
    model_name = []
    model_r2 = []

    for name,model in all:
        try:
            model = model()
            #3 훈련(컴파일 없음)
            socres = cross_val_score(model, x_train, y_train, cv = kfold)

            #4. 평가
            y_pred = cross_val_predict(model,x_test,y_test,cv=kfold)


            r2 = np.round(r2_score(y_test,y_pred),4)
            model_name.append(name)
            model_r2.append(r2)

            # print(name,": ",r2)
        except:
            # print("모델오류:",name)
            continue
    model_name = np.array(model_name)
    model_r2 = np.array(model_r2)
    max_index = np.argmax(r2)
    print("최고 모델: ", model_name[max_index], " r2: ",model_r2[max_index])

end = time.time()
print("시간:",end - start)
