"""pandas rolling() with a time window on a non-nanosecond datetime index uses the wrong window."""


def cases():
    return [
        ("us index, 1s window", True, {"unit": "us", "window": "1s"}),
        ("ms index, 1s window", True, {"unit": "ms", "window": "1s"}),
        ("s index, 2s window", True, {"unit": "s", "window": "2s"}),
        ("ns index, 1s window", False, {"unit": "ns", "window": "1s"}),
        ("ns index, 2s window", False, {"unit": "ns", "window": "2s"}),
        ("ns index, 3s window", False, {"unit": "ns", "window": "3s"}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.to_datetime(
        [
            "2013-01-01 09:00:00",
            "2013-01-01 09:00:02",
            "2013-01-01 09:00:03",
            "2013-01-01 09:00:06",
            "2013-01-01 09:00:07",
            "2013-01-01 09:00:08",
        ]
    ).as_unit(p["unit"])
    df = pd.DataFrame({"B": [0, 1, 2, 4, 5, 6]}, index=idx)
    return [float(v) for v in df.rolling(p["window"]).sum()["B"].tolist()]


def expected(p):
    # Rolling window semantics (pandas docs): the window is closed on the right, so for each
    # timestamp t the window covers (t - window, t].  The index is fixed and the values are
    # [0, 1, 2, 4, 5, 6] at offsets [0, 2, 3, 6, 7, 8] seconds; the index unit must not matter.
    offsets = [0, 2, 3, 6, 7, 8]
    values = [0, 1, 2, 4, 5, 6]
    width = int(p["window"].rstrip("s"))
    out = []
    for i, t in enumerate(offsets):
        total = 0
        for j in range(i + 1):
            if offsets[j] > t - width:
                total += values[j]
        out.append(float(total))
    return out
