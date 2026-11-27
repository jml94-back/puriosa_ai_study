import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from keras.models import Sequential
from keras.layers import Dense, Dropout
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler,StandardScaler,MaxAbsScaler,RobustScaler


tf.random.set_seed(3333)
np.random.seed(1234)

#1. 데이터
x_data = np.array([[0,0],[1,1],[0,1],[1,0],])
y_data = np.array([0,0,1,1,])

scaler = RobustScaler()

x_train = scaler.fit_transform(x_data)

#2. 모델
# model = Perceptron()
# model = LinearSVC()
model = Sequential()
model.add(Dense(79, input_dim=2, ))
model.add(Dropout(0.02))
model.add(Dense(19, activation="sigmoid"))
model.add(Dense(13, activation="sigmoid"))
model.add(Dropout(0.1))
# model.add(Dense(7, ))
model.add(Dense(1,  activation="sigmoid"))


#3. 훈련
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["acc"])
model.fit(x_data,y_data,epochs=100)

#4. 평가
loss = model.evaluate(x_data,y_data)

y_pred = model.predict(x_data)
y_pred = np.round(y_pred)

acc = accuracy_score(y_data,y_pred)
print(acc)