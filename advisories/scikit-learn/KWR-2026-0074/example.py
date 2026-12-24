import numpy as np
from sklearn.linear_model import RidgeClassifier

X = np.array([[-3.0], [-2.0], [2.0], [3.0]])
y = np.array([0, 0, 1, 1], dtype=np.uint8)
clf = RidgeClassifier().fit(X, y)
print(clf.predict(X).tolist())
