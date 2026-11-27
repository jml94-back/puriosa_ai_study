import numpy as np
from tensorflow.keras.models import Sequential,Model
from tensorflow.keras.layers import Dense, Input, Dropout

from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.datasets import load_diabetes

import time
import my_util

#1.데이터
datasets = load_diabetes()

x = datasets.data
y = datasets.target

random_num = 273
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.7,random_state=random_num)

#2.모델
def build_model(drop = 0.5, optimizer='adam', activation = "relu", 
                node1 = 128, node2= 64, node3 = 32, node4 = 16, node5 = 8, lr = 0.001):
    inputs = Input(shape = (10,), name="inputs")
    x = Dense(node1, activation=activation, name="h1")(inputs)
    x = Dropout(drop)(x)
    x = Dense(node2, activation=activation, name="h2")(x)
    x = Dropout(drop)(x)
    x = Dense(node3, activation=activation, name="h3")(x)
    x = Dropout(drop)(x)
    x = Dense(node4, activation=activation, name="h4")(x)
    x = Dense(node5, activation=activation, name="h5")(x)
    outputs = Dense(1, name="outputs")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=optimizer, metrics=["mse",], loss="mse")
    return model

def create_hyperparameter():
    batchs = [32,16,8,1,64]
    optimizers = ["adam", "rmsprop", "adadelta"]
    dropouts = [0.2, 0.3, 0.4, 0.5]
    activations = ["relu", "elu", "selu", "linear"]
    node1 = [128,64,32,16]
    node2 = [128,64,32,16]
    node3 = [128,64,32,16]
    node4 = [128,64,32,16]
    node5 = [128,64,32,16]

    return{
        "batch_size" :batchs,
        "optimizer": optimizers,
        "drop": dropouts,
        "activation": activations,
        "node1": node1,
        "node2": node2,
        "node3": node3,
        "node4": node4,
        "node5": node5,
    }

hyperparameters = create_hyperparameter()

from keras.wrappers.scikit_learn import KerasRegressor

keras_model = KerasRegressor(build_fn=build_model, verbose=1)

model = RandomizedSearchCV(keras_model, hyperparameters,cv=3,
             verbose=1,
             n_jobs=4,
             random_state=333,
             n_iter=15
             )

#3. 훈련
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

es = EarlyStopping(monitor="val_loss",mode="min",patience=10,restore_best_weights=True)
rlr = ReduceLROnPlateau(
    monitor="val_loss",mode="min",
    patience=8, factor=0.8
)

s = time.perf_counter()



model.fit(x_train,y_train,epochs=100,callbacks=[es,rlr], validation_split=0.1)

e = time.perf_counter()

print("매개변수: ", model.best_estimator_)
print("파라미터: ", model.best_params_)

print("score:",model.score(x_test,y_test))