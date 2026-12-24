import numpy as np

# Updating a slice view with a negative index silently leaves the target unchanged
# (and writes before the slice start in affected releases).
series = np.array([0.0, 0.0, 10.0, 20.0, 30.0])
recent = series[2:]
np.add.at(recent, np.array([-1, 0]), 5.0)
print(recent)
