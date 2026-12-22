"""pandas.MultiIndex.drop deletes an extra survivor when a dropped tuple occurs twice apart."""


def cases():
    return [
        ("unsorted, dropped tuple twice apart, original issue", True,
         {"index": [[4, 5, 6], [5, 4, 6], [4, 5, 6], [3, 7, 5], [5, 9, 0], [1, 2, 3]],
          "drop": [[1, 2, 3], [4, 5, 6]]}),
        ("unsorted, dropped tuple twice apart, two levels", True,
         {"index": [[2, 1], [1, 2], [2, 1], [3, 0], [1, 2]],
          "drop": [[1, 2], [3, 0]]}),
        ("unsorted, dropped tuple twice apart, three levels", True,
         {"index": [[3, 1, 0], [1, 3, 0], [2, 2, 1], [3, 1, 0], [1, 3, 0]],
          "drop": [[1, 3, 0], [2, 2, 1]]}),
        ("lexsorted, dropped tuple twice and contiguous", False,
         {"index": [[1, 2, 3], [3, 7, 5], [4, 5, 6], [4, 5, 6], [5, 4, 6], [5, 9, 0]],
          "drop": [[1, 2, 3], [4, 5, 6]]}),
        ("lexsorted, dropped tuple twice and contiguous, two levels", False,
         {"index": [[1, 2], [1, 2], [2, 1], [2, 1], [3, 0]],
          "drop": [[1, 2], [3, 0]]}),
        ("unsorted, dropped tuple twice but contiguous", False,
         {"index": [[2, 1], [1, 2], [1, 2], [3, 0], [2, 1]],
          "drop": [[1, 2], [3, 0]]}),
        ("unsorted, dropped tuple three times at irregular positions", False,
         {"index": [[2, 1], [1, 2], [2, 1], [3, 0], [1, 2], [1, 2]],
          "drop": [[1, 2], [3, 0]]}),
    ]


def observed(p):
    import pandas as pd
    mi = pd.MultiIndex.from_tuples([tuple(t) for t in p["index"]])
    labels = [tuple(t) for t in p["drop"]]
    return [list(t) for t in mi.drop(labels).tolist()]


def expected(p):
    # Documented behavior: "Make new Index with passed list of labels deleted".
    # Thus every occurrence of each listed tuple is removed, while all other
    # entries survive in their original order.
    drop = set(tuple(t) for t in p["drop"])
    return [list(t) for t in p["index"] if tuple(t) not in drop]
