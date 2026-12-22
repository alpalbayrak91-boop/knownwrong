"""DecisionTreeClassifier.decision_path misroutes NaN samples (sklearn issue #32284)."""
import math


def cases():
    return [
        ("NaNs at split, learned missing child is left", True,
         {"X": [[0.0], [float("nan")], [float("nan")], [2.0], [3.0]],
          "y": [0, 0, 0, 1, 1]}),
        ("one NaN at split, learned missing child is left", True,
         {"X": [[0.0], [float("nan")], [2.0], [3.0]],
          "y": [0, 0, 1, 1]}),
        ("NaN in second feature, learned missing child is left", True,
         {"X": [[7.0, 0.0], [7.0, float("nan")], [7.0, float("nan")],
                [7.0, 2.0], [7.0, 3.0]],
          "y": [0, 0, 0, 1, 1]}),
        ("no NaN at the split", False,
         {"X": [[0.0], [1.0], [2.0], [3.0]],
          "y": [0, 0, 1, 1]}),
        ("NaN at split, learned missing child is right", False,
         {"X": [[0.0], [1.0], [2.0], [3.0], [float("nan")], [float("nan")]],
          "y": [0, 0, 1, 1, 1, 1]}),
        ("NaNs only in an unused feature", False,
         {"X": [[0.0, float("nan")], [1.0, 6.0],
                [2.0, float("nan")], [3.0, 7.0]],
          "y": [0, 0, 1, 1]}),
    ]


def observed(p):
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier

    X = np.array(p["X"], dtype=float)
    y = np.array(p["y"])
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    return tree.decision_path(X).toarray().astype(int).tolist()


def expected(p):
    # The tree guide states: "For each potential threshold on the non-missing
    # data, the splitter will evaluate the split with all the missing values
    # going to the left node or the right node." Prediction follows the learned
    # child. Reproduce that search using weighted Gini impurity. Every case has
    # a unique best stump, so the result does not depend on tie-breaking.
    X, y = p["X"], p["y"]
    n = len(y)

    def gini(rows):
        counts = {}
        for i in rows:
            counts[y[i]] = counts.get(y[i], 0) + 1
        return 1.0 - sum((count / len(rows)) ** 2 for count in counts.values())

    best = None
    for feature in range(len(X[0])):
        present = [i for i in range(n) if not math.isnan(X[i][feature])]
        missing = [i for i in range(n) if math.isnan(X[i][feature])]
        values = sorted({X[i][feature] for i in present})
        for a, b in zip(values, values[1:]):
            threshold = (a + b) / 2.0
            base_left = [i for i in present if X[i][feature] <= threshold]
            base_right = [i for i in present if X[i][feature] > threshold]
            for missing_left in (True, False):
                left = base_left + (missing if missing_left else [])
                right = base_right + ([] if missing_left else missing)
                score = (len(left) * gini(left) + len(right) * gini(right)) / n
                if best is None or score < best[0]:
                    best = (score, feature, threshold, missing_left)

    _, feature, threshold, missing_left = best
    # A stump is numbered in preorder: root 0, left child 1, right child 2.
    result = []
    for row in X:
        value = row[feature]
        go_left = missing_left if math.isnan(value) else value <= threshold
        result.append([1, 1, 0] if go_left else [1, 0, 1])
    return result
