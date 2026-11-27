import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-10, 10, 0.1)
# print(x)
# print(len(x)) #100

# def mish(x):
#     return x * np.tanh(np.log( 1 + np.exp(x)))
mish = lambda x : x * np.tanh(np.log( 1 + np.exp(x)))

y = mish(x)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()