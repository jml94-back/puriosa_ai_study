import numpy as np
import pandas as pd

df = pd.DataFrame({
    "X1":[1,2,3,4,5],
    "X2":[5,4,3,2,1],
    "X3":[-100,50,7,100,-1100],
    "Y":[2,3,4,5,6],
})

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(data=df.corr(), square=True,annot=True,cbar=True)

plt.show()