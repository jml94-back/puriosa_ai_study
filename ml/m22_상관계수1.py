import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

#1. 데이터
datasets = load_iris()
# print(datasets.feature_names)

x = datasets["data"]
y = datasets.target

df=pd.DataFrame(x,columns=datasets.feature_names,)
print(df)

df["Target"]=y

path = "./_save/joblib/"
import joblib
joblib.dump(df,path+"m22_corr_save.joblib")
# df_j = joblib.load(path+"m22_corr_save.joblib")
# print("df_j: ",df_j)

path = "./_save/pickle/"
import pickle
pickle.dump(df,open(path+"m22_corr_save.pickle","wb"))
# df_p = pickle.load(open(path+"m22_corr_save.pickle","rb"))
# print("df_p: ",df_p)
