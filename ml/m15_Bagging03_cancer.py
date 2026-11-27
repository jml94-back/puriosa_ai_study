import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score,accuracy_score
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import BaggingClassifier,RandomForestClassifier

# 1. 데이터
datasets = load_breast_cancer()

x = datasets.data
y = datasets.target

x_train,x_test,y_train,y_test = train_test_split(
    x,y, train_size=0.8, random_state=444,
    stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델 
# model = DecisionTreeClassifier()
# model = BaggingClassifier(
#     DecisionTreeClassifier(),
#     n_estimators=10, random_state=444,
#     n_jobs=4, max_samples=0.8,
#     # bootstrap=True, # 데이터 중복 허용
#     bootstrap=False # 데이터 중복 X
# )
# Random forest = Bagging + w
model = RandomForestClassifier()


# 3. 훈련
model.fit(x_train,y_train)

#4.
result = model.score(x_test, y_test)
print("최종 점수:" , result)

y_pred = model.predict(x_test)
r2 = accuracy_score(y_test,y_pred)
print(r2)

# 디시전 트리 0.9298245614035088
# 배깅 True  0.9385964912280702
# 배깅 False 0.9473684210526315
# 랜포 0.956140350877193