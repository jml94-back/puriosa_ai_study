import time

import numpy as np
from sklearn.datasets import load_iris,load_breast_cancer,load_wine,load_digits
from sklearn.model_selection import train_test_split, KFold, cross_val_score,cross_val_predict,StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators
import sklearn as sk

import warnings
warnings.filterwarnings("ignore")

#1. 데이터
iris = load_iris(return_X_y = True)
cancer = load_breast_cancer(return_X_y = True)
wine = load_wine(return_X_y = True)
digit = load_digits(return_X_y = True)
# print(x, y)

datasets=[iris, cancer, wine, digit]
data_name = ["아이리스", "캔서", "와인", "디지트"]


n_split = 5
kfold = StratifiedKFold(n_splits = n_split, shuffle = True, random_state = 333)

#2. 모델
all = all_estimators(type_filter="classifier")

start = time.time()
for index,value in enumerate(datasets):
    x, y = value

    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=10,stratify=y)

    scaler = StandardScaler()

    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    print("======================",data_name[index],"=========================")
    model_name = []
    model_acc = []

    for name,model in all:
        try:
            model = model()
            #3,4 훈련(컴파일 없음), 평가
            socres = cross_val_score(model, x_train, y_train, cv = kfold)

            #4. 평가
            y_pred = cross_val_predict(model,x_test,y_test,cv=kfold)


            acc = np.round(accuracy_score(y_test,y_pred),4)
            model_name.append(name)
            model_acc.append(acc)
            
        except:
            # print("모델오류:",name)
            continue
    model_name = np.array(model_name)
    model_acc = np.array(model_acc)
    max_index = np.argmax(acc)
    print("최고 모델: ", model_name[max_index], " ACC: ",model_acc[max_index])

end = time.time()
print("시간:",end - start)
