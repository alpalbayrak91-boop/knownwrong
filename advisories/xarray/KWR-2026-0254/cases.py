"""groupby_bins must keep explicit labels aligned with bins, not alphabetize them."""


def cases():
    return [
        ("labels out of alphabetical order", True,
         {"values": [0.5, 1.5, 2.5, 3.5, 4.5],
          "bins": [0, 1, 2, 3, 4, 5],
          "labels": ["one", "two", "three", "four", "five"],
          "label": "four"}),
        ("labels reversed alphabetically", True,
         {"values": [0.5, 1.5, 2.5, 3.5, 4.5],
          "bins": [0, 1, 2, 3, 4, 5],
          "labels": ["e", "d", "c", "b", "a"],
          "label": "a"}),
        ("labels sorted differently from bins", True,
         {"values": [10.0, 20.0, 30.0, 40.0],
          "bins": [0, 15, 25, 35, 50],
          "labels": ["z", "m", "a", "q"],
          "label": "q"}),
        ("labels already in alphabetical order", False,
         {"values": [0.5, 1.5, 2.5, 3.5, 4.5],
          "bins": [0, 1, 2, 3, 4, 5],
          "labels": ["a", "b", "c", "d", "e"],
          "label": "d"}),
        ("numeric labels are not string-sorted", False,
         {"values": [0.5, 1.5, 2.5, 3.5, 4.5],
          "bins": [0, 1, 2, 3, 4, 5],
          "labels": [10, 20, 30, 40, 50],
          "label": 40}),
        ("default interval labels", False,
         {"values": [0.5, 1.5, 2.5, 3.5, 4.5],
          "bins": [0, 1, 2, 3, 4, 5],
          "labels": None,
          "label": "(3, 4]"}),
    ]


def observed(p):
    import xarray as xr

    # Use the values as the coordinate too, so groupby_bins bins these values
    # rather than an implicitly created dimension coordinate.
    da = xr.DataArray(
        p["values"], coords={"x": p["values"]}, dims=["x"]
    )
    groups = da.groupby_bins(
        "x", p["bins"], labels=p["labels"]
    ).groups
    if p["labels"] is None:
        # Default bin keys are pandas Interval objects on some releases and
        # their string representations on others.
        key = next(k for k in groups if str(k) == p["label"])
    else:
        key = p["label"]
    return [float(v) for v in da.isel(x=groups[key]).values]


def expected(p):
    # The documented default is right=True: bin i is
    # "(bins[i], bins[i+1]]" and labels[i] names that bin.  Thus the correct
    # group is determined by the label's supplied position, not by sorting the
    # labels.  With labels=None, the default labels describe these intervals.
    bins = p["bins"]
    labels = p["labels"]
    if labels is None:
        labels = [
            "({}, {}]".format(bins[i], bins[i + 1])
            for i in range(len(bins) - 1)
        ]
    i = labels.index(p["label"])
    lo, hi = bins[i], bins[i + 1]
    return [float(v) for v in p["values"] if lo < v <= hi]
