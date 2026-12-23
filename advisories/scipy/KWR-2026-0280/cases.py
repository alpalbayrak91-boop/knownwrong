"""Large integer time spans overflow scipy.signal.resample's returned time grid."""


def cases():
    e18 = 10 ** 18
    return [
        # The time values themselves fit in int64, but the old intermediate
        # arange(num) * (t[1] - t[0]) * len(t) does not.
        ("int64, resample to the same number of samples", True,
         {"t": [0, e18, 2 * e18, 3 * e18], "num": 4}),
        ("int64, nonzero start and downsampling", True,
         {"t": [e18, 3 * e18, 5 * e18, 7 * e18], "num": 3}),
        ("int64, five samples upsampled to seven", True,
         {"t": [0, e18 // 2, e18, 3 * e18 // 2, 2 * e18], "num": 7}),

        # Changing only the dtype to float64 prevents integer overflow.
        ("float64 with the same large span", False,
         {"t": [0.0, 1e18, 2e18, 3e18], "num": 4}),
        ("float64 with the same nonzero start", False,
         {"t": [1e18, 3e18, 5e18, 7e18], "num": 3}),
        # Keep the integer dtype, length, and num, but use a span whose
        # intermediates do not overflow.
        ("int64 with a small, non-overflowing span", False,
         {"t": [0, 10, 20, 30, 40], "num": 7}),
    ]


def observed(p):
    import numpy as np
    from scipy.signal import resample

    t = np.array(p["t"])
    x = np.arange(len(t), dtype=float)
    _, t_new = resample(x, p["num"], t=t)
    return [float(value) for value in t_new]


def expected(p):
    # The documentation defines t as "the equally spaced sample positions
    # associated with the signal data in x". Thus the input spacing is
    # d = (t[-1] - t[0]) / (N - 1). Resampling preserves the sampled duration
    # N*d and uses spacing N*d/num, with the far endpoint excluded:
    # t_new[k] = t[0] + k * (t[-1] - t[0]) * N / (num * (N - 1)).
    # Python integers keep this computation free from fixed-width overflow.
    t = p["t"]
    n = len(t)
    num = p["num"]
    return [
        float(t[0] + k * (t[-1] - t[0]) * n / (num * (n - 1)))
        for k in range(num)
    ]
