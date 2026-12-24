import numpy as np
from scipy.fft import dct

x = np.array([4.0, 1.0, -2.0, 3.0, 0.5])
as_real = dct(x, type=2, norm="ortho", orthogonalize=False)
as_complex = dct(x + 0j, type=2, norm="ortho", orthogonalize=False)
print(as_real[:2].round(4), as_complex[:2].real.round(4))       # the same numbers, written two ways
