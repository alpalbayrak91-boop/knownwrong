import numpy as np
from sklearn.tree import DecisionTreeClassifier

X = np.array([[0.0], [np.nan], [np.nan], [2.0], [3.0]])
y = np.array([0, 0, 0, 1, 1])
clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
print(clf.decision_path(X).toarray().astype(int).tolist())
