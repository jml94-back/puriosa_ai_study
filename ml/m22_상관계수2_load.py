import numpy as np
import pandas as pd
import joblib
import pickle

path = "./_save/joblib/"
df_j = joblib.load(path+"m22_corr_save.joblib")
print("df_j: ",df_j)

# path = "./_save/pickle/"
# df_p = pickle.load(open(path+"m22_corr_save.pickle","rb"))
# print("df_p: ",df_p)

print("상관 관계 히트맵")
print(df_j.corr())

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(data=df_j.corr(), square=True,annot=True,cbar=True)

plt.show()