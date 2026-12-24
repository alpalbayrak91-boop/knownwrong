import numpy as np
from scipy.signal import zpk2tf

zeros = np.array([[1.0, 2.0], [0.0, -1.0]])
poles = np.array([3.0, 4.0])
b, a = zpk2tf(zeros, poles, 2.5)
print(b)
