"""MultiIndex multiplication with the deeper-indexed frame on the left can make a later .loc date slice return out-of-range rows."""


def _payload(first, common, cutoff, base, weight, deep_first=True, sort=False):
    return {
        "first": first,
        "common": common,
        "cutoff": cutoff,
        "base": base,
        "weight": weight,
        "deep_first": deep_first,
        "sort": sort,
    }


def cases():
    return [
        ("deeper frame on the left, 2019 dates", True,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75)),
        ("deeper frame on the left, 2020 dates", True,
         _payload("2020-03-31", "2020-04-01", "2020-03-31", 50.0, 0.5)),
        ("deeper frame on the left, 2021 dates", True,
         _payload("2021-06-30", "2021-07-01", "2021-06-30", 8.0, 0.25)),
        ("shallower frame on the left", False,
         _payload("2019-01-31", "2019-02-01", "2019-01-31", 100.0, 0.75,
                  deep_first=False)),
        ("slice includes the common date", False,
         _payload("2020-03-31", "2020-04-01", "2020-04-01", 50.0, 0.5)),
        ("product explicitly sorted before slicing", False,
         _payload("2021-06-30", "2021-07-01", "2021-06-30", 8.0, 0.25,
                  sort=True)),
    ]


def observed(p):
    import pandas as pd

    shallow = pd.DataFrame({
        "ref": ["ref", "ref"],
        "date": pd.to_datetime([p["first"], p["common"]]),
        "value": [p["base"], p["base"]],
    }).set_index(["ref", "date"])
    deep = pd.DataFrame({
        "ref": ["ref", "ref"],
        "date": pd.to_datetime([p["common"], p["common"]]),
        "code": ["A", "B"],
        "value": [p["weight"], 1.0 - p["weight"]],
    }).set_index(["ref", "date", "code"])

    left, right = (deep, shallow) if p["deep_first"] else (shallow, deep)
    joined = left.mul(right)
    if p["sort"]:
        joined = joined.sort_index()

    codes = ["A"]
    result = (joined.query("code in @codes")
                    .reset_index("ref", drop=True)
                    .get("value")
                    .loc[:p["cutoff"]])
    return [float(value) for value in result.tolist()]


def expected(p):
    # Alignment on the shared (ref, date) levels leaves one code-A product,
    # base * weight, at the common date. Label slices include the stop
    # ("both the start and the stop are included"), so that row survives iff
    # common <= cutoff. ISO-formatted dates compare chronologically as strings.
    product = p["base"] * p["weight"]
    return [product] if p["common"] <= p["cutoff"] else []
