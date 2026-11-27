import pandas as pd
import numpy as np

data = pd.DataFrame([
    [2,np.nan,6,8,10],
    [2,4,np.nan,8,np.nan],
    [2,4,6,8,10],
    [np.nan,4,np.nan,8,np.nan],
]).T

data.columns=["x1","x2","x3","x4",]
print(data)

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer,KNNImputer, IterativeImputer
imputer1 = SimpleImputer()
data1 = imputer1.fit_transform(data) #디폴트 평균값
print(data1)

imputer2 = SimpleImputer(strategy="mean")
data2 = imputer2.fit_transform(data) #평균값
print(data2)

imputer2 = SimpleImputer(strategy="median")
data2 = imputer2.fit_transform(data) #중위값
print(data2)