from scipy.optimize import least_squares

res = least_squares(lambda x: x - 3.0, [0.0], loss="soft_l1", f_scale=1e9)
print(res.success, res.x, res.cost)
