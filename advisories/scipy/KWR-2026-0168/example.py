import numpy as np
from scipy.spatial.transform import Rotation

# A 90-degree z-rotation scaled by 0.5 (from the Rotation.from_matrix docstring).
m = np.array([[0.0, -0.5, 0.0],
              [0.5,  0.0, 0.0],
              [0.0,  0.0, 0.5]])
r = Rotation.from_matrix(m)
print(np.round(r.as_matrix(), 4))
