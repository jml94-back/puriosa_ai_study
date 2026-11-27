import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-5, 5, 0.1)
# print(x)
# print(len(x)) #100

alpha = 1
# def elu(x, alpha):
#     return (x>0) *x + (x<0)*(alpha*(np.exp(x)-1))
elu = lambda x , alpha : (x>0) *x + (x<0)*(alpha*(np.exp(x)-1))

y = elu(x,alpha)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()