import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer


aaa = np.array([[-10,2,3,4,5,6,7,8,9,10,11,12,50],[100,200,-30,400,500,600,-70000,800,900,1000,210,420,350]]).T

def outlier(data):
    quartile_1,q2, quartile_3 = np.percentile(data,[25,50,75])
    print("1사분위:", quartile_1)
    print("2사분위:", q2)
    print("3사분위:", quartile_3)
    iqr = quartile_3 - quartile_1
    print("IQR:", iqr)
    lower_bound = quartile_1 - (iqr*1.5)
    upper_bound = quartile_3 + (iqr*1.5)
    return np.where((data>upper_bound)|(data<lower_bound)), iqr,lower_bound,upper_bound

outlier_loc, iqr,low,up = outlier(aaa[:,0])
outlier_loc2, iqr2,low2,up2 = outlier(aaa[:,1])

print("이상치 위치: ", outlier_loc)
print("low: ", low)
print("up: ", up)
print("이상치 위치: ", outlier_loc2)
print("low: ", low2)
print("up: ", up2)
# IQR: 6.0
# 이상치 위치:  (array([ 0, 12]),)
# low:  -5.0
# up:  19.0

# import matplotlib.pyplot as plt
# plt.boxplot(aaa)
# plt.axhline(up,color="pink",label="upper bound")
# plt.axhline(low,color="pink",label="lower bound")
# plt.axhline(up2,color="pink",label="upper bound")
# plt.axhline(low2,color="pink",label="lower bound")
# plt.legend()
# plt.show()

aaa[:,0] = np.clip(aaa[:,0],low,up)
aaa[:,1] = np.clip(aaa[:,1],low2,up2)
print(aaa)

# df = pd.DataFrame(aaa)

# for i in outlier_loc[0]:
#     df.iloc[i,0] = np.nan
# for i in outlier_loc2[0]:
#     df.iloc[i,1] = np.nan
# print(df)

# from xgboost import XGBRegressor
# xgb = XGBRegressor(
#     max_depth=5,
#     learning_rate=0.1,
#     random_state=50,
# )

# imputer = IterativeImputer(
#     estimator=xgb,
#     max_iter=10,
#     # tol=0.001,#디폴트
# )
# df = imputer.fit_transform(df)
# print(df)