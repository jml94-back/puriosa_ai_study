# 2017 구글 swish 발표
# x에 sigmoid 곱한 함수\
# Sigmoid Linear Unit

import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-10, 10, 0.1)
# print(x)
# print(len(x)) #100

# def silu(x):
#     return x * (1 / (1 + np.exp(-x)))
silu = lambda x : x * (1 / (1 + np.exp(-x)))

y = silu(x)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()