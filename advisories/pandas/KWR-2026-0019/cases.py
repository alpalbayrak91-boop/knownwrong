"""pandas: df.loc[(level0, indexer), :] = values ignores the order of the indexer list."""


def cases():
    return [
        ("reversed indexer, 2 rows", True,
         {"index": [["a", 0], ["a", 1], ["b", 0], ["b", 1]], "level0": "a",
          "indexer": [1, 0], "values": [[9, 10], [11, 12]]}),
        ("reversed indexer, 3 rows", True,
         {"index": [["a", 0], ["a", 1], ["a", 2], ["b", 0]], "level0": "a",
          "indexer": [2, 0, 1], "values": [[1, 1], [2, 2], [3, 3]]}),
        ("rotated indexer, 3 rows", True,
         {"index": [["a", 0], ["a", 1], ["a", 2], ["b", 0]], "level0": "a",
          "indexer": [1, 2, 0], "values": [[4, 5], [6, 7], [8, 9]]}),
        ("indexer already in frame order", False,
         {"index": [["a", 0], ["a", 1], ["b", 0], ["b", 1]], "level0": "a",
          "indexer": [0, 1], "values": [[9, 10], [11, 12]]}),
        ("single label indexer", False,
         {"index": [["a", 0], ["a", 1], ["b", 0], ["b", 1]], "level0": "a",
          "indexer": [1], "values": [[9, 10]]}),
        ("plain (non-Multi) index, reversed indexer", False,
         {"index": [[0], [1], [2], [3]], "level0": None,
          "indexer": [3, 1], "values": [[9, 10], [11, 12]]}),
    ]


def observed(p):
    import pandas as pd
    if p["level0"] is None:
        idx = pd.Index([row[0] for row in p["index"]])
        df = pd.DataFrame([[0, 0] for _ in p["index"]], index=idx)
        df.loc[p["indexer"], :] = p["values"]
    else:
        idx = pd.MultiIndex.from_tuples([tuple(row) for row in p["index"]])
        df = pd.DataFrame([[0, 0] for _ in p["index"]], index=idx)
        df.loc[(p["level0"], p["indexer"]), :] = p["values"]
    return df.values.tolist()


def expected(p):
    # .loc with a list of labels selects the rows in the order the labels are given,
    # and the right-hand side is assigned positionally to that selection.
    # So row (level0, indexer[k]) receives values[k]; all other rows keep their old value.
    rows = [[0, 0] for _ in p["index"]]
    if p["level0"] is None:
        positions = [p["indexer"][k] for k in range(len(p["indexer"]))]
    else:
        positions = []
        for label in p["indexer"]:
            for i, row in enumerate(p["index"]):
                if row[0] == p["level0"] and row[1] == label:
                    positions.append(i)
                    break
    for k, pos in enumerate(positions):
        rows[pos] = list(p["values"][k])
    return rows
