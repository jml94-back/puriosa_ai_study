import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-10, 10, 0.1)
# print(x)
# print(len(x)) #100

# def relu(x):
#     return np.maximum(0,x)
relu = lambda x : np.maximum(0,x)

y = relu(x)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()