"""pandas DataFrame.max(axis=1) on a one-column datetime64[ns] frame with NaT rounds timestamps to float64 precision."""
import datetime


def cases():
    # 2024-04-16 09:20:00.123456789 -> 1713259200123456789 ns, not representable as float64
    return [
        ("one column, NaT + ns timestamp", True,
         {"rows": [["NaT"], ["2024-04-16 09:20:00.123456789"]]}),
        ("one column, two NaT rows + ns timestamp", True,
         {"rows": [["NaT"], ["2024-04-16 09:20:00.123456789"], ["NaT"]]}),
        ("one column, NaT + ns timestamp, later date", True,
         {"rows": [["NaT"], ["2025-01-01 00:00:00.000000001"]]}),
        ("two columns, NaT + ns timestamp", False,
         {"rows": [["NaT", "2024-04-16 09:20:00.123456789"],
                   ["2024-04-16 09:20:00.123456789", "NaT"]]}),
        ("one column, no NaT, ns timestamp", False,
         {"rows": [["2024-04-16 09:20:00.123456789"],
                   ["2024-04-16 09:20:00.000000001"]]}),
        # near miss: whole-second value 1713259200*10**9 ns is not exactly representable
        # as float64 (spacing 256 ns at that magnitude), yet pandas returns it exactly,
        # so the condition is not sufficient on its own for this value.
        ("one column, NaT + whole-second timestamp", False,
         {"rows": [["NaT"], ["2024-04-16 09:20:00"]]}),
        # near miss: whole-second value small enough to be exactly representable as float64
        ("one column, NaT + small whole-second timestamp", False,
         {"rows": [["NaT"], ["1970-01-01 00:00:01"]]}),
    ]


def _ns(cell):
    """Nanoseconds since the Unix epoch for a 'YYYY-MM-DD HH:MM:SS[.fffffffff]' string."""
    date_part, _, frac = cell.partition(".")
    t = datetime.datetime.strptime(date_part, "%Y-%m-%d %H:%M:%S")
    seconds = int((t - datetime.datetime(1970, 1, 1)).total_seconds())
    return seconds * 10 ** 9 + int(frac.ljust(9, "0")[:9])


def expected(p):
    # Row-wise max of datetime64[ns] values: the largest non-NaT timestamp in the row,
    # or NaT if the whole row is NaT.  Computed here in integer nanoseconds since the
    # Unix epoch, exactly as pandas stores datetime64[ns].
    out = []
    for row in p["rows"]:
        best = None
        for cell in row:
            if cell == "NaT":
                continue
            ns = _ns(cell)
            if best is None or ns > best:
                best = ns
        out.append(best)
    return out


def observed(p):
    import pandas as pd
    df = pd.DataFrame(p["rows"], dtype="datetime64[ns]")
    s = df.max(axis=1)
    # return integer nanoseconds since epoch, NaT as None
    return [None if pd.isna(v) else int(v.value) for v in s]
