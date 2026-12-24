import numpy as np
from scipy.integrate import solve_ivp

sol = solve_ivp(lambda t, y: [-y[0]], (0.0, 3.0), [1.0], method="LSODA", dense_output=True, rtol=1e-3, atol=1e-6)
just_after_knots = np.nextafter(sol.t[:-1], sol.t[-1])
jump = np.max(np.abs(sol.sol(just_after_knots) - sol.y[:, :-1]))
print(round(float(jump), 6))
