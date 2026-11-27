import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-5, 5, 0.1)
# print(x)
# print(len(x)) #100

alpha = 0.01
def leaky_relu(x, alpha):
    return np.maximum(alpha*x, x)
    return np.where(x>0, x, alpha*x)
# leaky_relu = lambda x , alpha : np.maximum(alpha*x, x)

y = leaky_relu(x, alpha)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()