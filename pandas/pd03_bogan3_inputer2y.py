import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer,KNNImputer, IterativeImputer

data = pd.DataFrame([
    [2,np.nan,6,8,10, 8],
    [2,4,np.nan,8,np.nan ,4],
    [2,4,6,8,10 ,12],
    [np.nan,4,np.nan,8,np.nan, 8],
]).T

data.columns=["x1","x2","x3","x4",]
print(data)

#      x1   x2    x3   x4
# 0   2.0  2.0   2.0  NaN
# 1   NaN  4.0   4.0  4.0
# 2   6.0  NaN   6.0  NaN
# 3   8.0  8.0   8.0  8.0
# 4  10.0  NaN  10.0  NaN
# 5   8.0  4.0  12.0  8.0

imputer1 = SimpleImputer(strategy="most_frequent")
data1 = imputer1.fit_transform(data) #최빈값
print(data1)

imputer1 = SimpleImputer(strategy="constant", fill_value=777)
data1 = imputer1.fit_transform(data) #특정값
print(data1)

imputer1 = SimpleImputer(strategy=
                        lambda x : np.max(x)
                        )
data1 = imputer1.fit_transform(data) #특정값
print(data1)