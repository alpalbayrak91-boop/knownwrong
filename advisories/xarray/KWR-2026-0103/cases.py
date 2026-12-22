"""xr.merge(compat="minimal") reports dropped conflicting scalar coordinates as present."""


def cases():
    return [
        ("one conflicting scalar coordinate", True,
         {"coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 5},
          "compat": "minimal"}),
        ("one conflict plus an equal scalar coordinate", True,
         {"coords1": {"x": [0, 1], "offset": 10, "scale": 2},
          "coords2": {"x": [0, 1], "offset": 11, "scale": 2},
          "compat": "minimal"}),
        ("two conflicting scalar coordinates", True,
         {"coords1": {"foo": [1, 2, 3, 4], "bar": 4, "baz": -1},
          "coords2": {"foo": [1, 2, 3, 4], "bar": 5, "baz": 1},
          "compat": "minimal"}),
        ("equal scalar coordinate is kept", False,
         {"coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 4},
          "compat": "minimal"}),
        ("override keeps the conflicting coordinate", False,
         {"coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 5},
          "compat": "override"}),
        ("coordinate present in only one input is kept", False,
         {"coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3]},
          "compat": "minimal"}),
    ]


def observed(p):
    import xarray as xr

    ds1 = xr.Dataset(coords=p["coords1"])
    ds2 = xr.Dataset(coords=p["coords2"])
    merged = xr.merge([ds1, ds2], compat=p["compat"], join="outer")
    names = sorted(set(p["coords1"]) | set(p["coords2"]))
    return {name: name in merged.coords for name in names}


def expected(p):
    # xarray documents compat="minimal" as "drop conflicting variables" and
    # compat="override" as "skip comparing and pick variable from first dataset".
    # Membership in result.coords must therefore be false for a dropped variable
    # and true for every coordinate variable that survived the merge.
    c1, c2 = p["coords1"], p["coords2"]
    result = {}
    for name in sorted(set(c1) | set(c2)):
        if name not in c1 or name not in c2:
            survives = True  # there is no second value to conflict with
        elif c1[name] == c2[name]:
            survives = True  # equal variables survive a minimal merge
        else:
            survives = p["compat"] == "override"
        result[name] = survives
    return result
