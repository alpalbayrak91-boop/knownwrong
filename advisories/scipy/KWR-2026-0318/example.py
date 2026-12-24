import numpy as np
from scipy.fft import dct

signal = np.array([1.0 + 0.5j, -2.0 + 1.0j, 0.5 - 0.25j, 3.0 + 0.0j])
got = dct(signal, type=2, norm="ortho", orthogonalize=False)
ref = dct(signal.real, type=2, norm="ortho", orthogonalize=False) + 1j * dct(
    signal.imag, type=2, norm="ortho", orthogonalize=False
)
print(np.round(np.abs(got - ref), 6))
