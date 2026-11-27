from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

x, y = load_iris(return_X_y=True)

print(x.shape, y.shape) # (150, 4) (150,)

random_state = 123

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, train_size=0.8, random_state=random_state, stratify=y)


# 2. 모델구성
model = XGBClassifier(random_state=random_state)


#3. 컴파일 훈련
model.fit(x_train,y_train)

# 4.평가 예측
score = model.score(x_test,y_test)

print(model.__class__.__name__," acc: ",score)
print("f score",model.feature_importances_,)

# F SCORE 빈도수
# Gain score 손실함수 개선 점수. 높으면 개선이 많이 됐다.
gain_scores = model.get_booster().get_score(importance_type= "gain")
gain_list=[gain_scores.get(f"f{i}",0) for i in range(x_train.shape[1])]
print("gain feature importaces",gain_list)
print("\n")

import matplotlib.pyplot as plt
from xgboost import plot_importance,plot_tree

#F score 그래프
# plot_importance(model, importance_type="weight")
# plt.title("F-Score")
# plt.show()

#gain score 그래프
plot_importance(model, importance_type="gain")
plt.title("Gain-Score")
plt.show()