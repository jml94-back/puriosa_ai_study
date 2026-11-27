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

#0.결측치 확인
print(data.isnull())
print(data.isnull().sum())
print(data.info())

#1.결측치 삭제
print(data.dropna()) #디폴트 행기준 삭제
print(data.dropna(axis=1)) #열 기준 삭제

# 2-1. 특정 값 - 평균
means = data.mean()
data_mean = data.fillna(means)
print(data_mean)

#2-2 특정값 - 중위값
medians = data.median()
data_median = data.fillna(medians)
print(data_median)

#2-3 특정값 - 0
data_0 = data.fillna(0)
print(data_0)

#2-3-2 특정값 - 777
data_0 = data.fillna(777)
print(data_0)

#2-4 특정값 - ffill (통상 마지막),시계열
data_f = data.ffill()
print(data_f)

#2-5 특정값 - bfill (통상 마지막),시계열
data_b = data.bfill()
print(data_b)

##### 특정 칼럼만 #####

print("=====================")
means = data["x1"].mean()
median = data["x4"].median()
print(means,median)

data["x1"] = data["x1"].fillna(means)
data["x2"] = data["x2"].ffill()
data["x4"] = data["x4"].fillna(median)
print(data)