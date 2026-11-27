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

# k-Nearest Neighbors
imputer = KNNImputer(n_neighbors=2) #디폴트 5
data1 = imputer.fit_transform(data)
print(data1)