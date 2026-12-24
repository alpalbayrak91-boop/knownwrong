import numpy as np
from sklearn.linear_model import LinearRegression

t = np.linspace(0.0, 100.0, 4000, dtype=np.float32)
x1 = np.sin(t)
x2 = x1 + np.float32(3e-4) * np.cos(t)
X = np.column_stack([x1, x2])
y = np.float32(1.0) * x1 + np.float32(2.0) * x2
reg = LinearRegression().fit(X, y)
print([round(float(c), 2) for c in reg.coef_])
