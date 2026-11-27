import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-5, 5, 0.1)
# print(x)
# print(len(x)) #100

alpha = 1.67326324
lmbda = 1.05070098
def selu(x, alpha, lmbda):
    return lmbda * ( (x>0) *x + (x<=0)*(alpha*(np.exp(x)-1)))
selu = lambda x , alpha, lmbda : lmbda * ( (x>0) *x + (x<=0)*(alpha*(np.exp(x)-1)))

y = selu(x, alpha, lmbda)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()