import pandas as pd
import numpy as np
print(pd.__version__) #3.0.6

data = [
    ["삼성","1000","2000"],
    ["현대","1100","3000"],
    ["LG","2000","500"],
    ["아모레","3500","6000"],
    ["네이버","100","1500"],
]

index = ["031","059","033","045","023"]
columns = ["종목명","시가","종가"]

df = pd.DataFrame(data=data,index=index,columns=columns)

print(df)
#      종목명    시가    종가
# 031   삼성  1000  2000
# 059   현대  1100  3000
# 033   LG  2000   500
# 045  아모레  3500  6000
# 023  네이버   100  1500

# print(df[0]) #keyError
# print(df["031"])
print(df["종목명"]) # ★★★ "판다스 열행" 컬럼이 기준

# print(df["시가","045"]) 에러
print(df["시가"]["045"])

###################################
# loc: 인덱스 기준으로 행데이터 추출
# iloc: 행번호 기준으로 행데이터 추출
        #int loc
##################################
print(df.loc["045","종가"])
print(df.loc["045"]["종가"])
print(df.iloc[1]["시가"])
print(df.iloc[3,2])

print("===============")
print(df.iloc[3].iloc[2])
print(df.iloc[3].loc["종가"])

print(df.loc["045"].loc["종가"])
print(df.loc["045"].iloc[2])