import numpy as np
import matplotlib.pyplot as plt

x = np.arange(-10, 10, 0.1)
# print(x)
# print(len(x)) #100

y = np.tanh(x)

# print(y)

plt.plot(x,y)
plt.grid()
plt.show()