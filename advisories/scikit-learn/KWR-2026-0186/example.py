import numpy as np
from sklearn.linear_model import BayesianRidge

X_train = np.array([[98.0], [99.0], [100.0], [101.0], [102.0]])
y_train = np.array([197.0, 198.5, 202.0, 202.5, 205.0])
model = BayesianRidge().fit(X_train, y_train)
_, std = model.predict(np.array([[0.0], [100.0]]), return_std=True)
print([round(float(s), 3) for s in std])
