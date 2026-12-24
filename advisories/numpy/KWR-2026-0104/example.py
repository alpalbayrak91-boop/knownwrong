import numpy as np

rows = ["100 1 2 3 4", "200 5 6 7 8"]
dt = np.dtype([("code", "int"), ("points", [("x", "float"), ("y", "float")], (2,))])
arr = np.loadtxt(rows, dtype=dt)
print(arr)
