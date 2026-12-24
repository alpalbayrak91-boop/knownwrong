import numpy as np
from scipy.spatial.transform import Rotation

scaled_rz90 = [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]
r = Rotation.from_matrix(scaled_rz90)
print(np.round(r.as_matrix(), 4).tolist())
