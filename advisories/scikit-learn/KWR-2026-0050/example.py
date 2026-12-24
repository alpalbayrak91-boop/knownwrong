import numpy as np
from sklearn.tree import DecisionTreeRegressor

X = np.array([[np.nan, np.nan], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0.0, 0.0, 1.0])
tree = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y)
print(round(float(tree.score(X, y)), 4))
