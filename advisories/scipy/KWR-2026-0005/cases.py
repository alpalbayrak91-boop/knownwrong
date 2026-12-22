"""scipy.spatial.distance.sokalmichener drops the weights on the mismatched positions.

Sokal-Michener distance is 2*(ntf + nft) / (ntt + nff + 2*(ntf + nft)), where the
counts are weighted sums over the positions.  Before the fix, ntf and nft were
computed without the weights, so the value is wrong whenever the weights change
the mismatch total while some weighted match remains.
"""


def cases():
    return [
        ("issue example", True, {"u": [1, 0], "v": [1, 1], "w": [1.0, 0.2]}),
        ("three positions, one heavy mismatch", True,
         {"u": [1, 1, 0], "v": [1, 0, 0], "w": [1.0, 5.0, 1.0]}),
        ("mixed matches and mismatches, unequal weights", True,
         {"u": [1, 0, 1, 0], "v": [1, 1, 0, 0], "w": [1.0, 2.0, 4.0, 3.0]}),
        ("uniform weights of 2 still change the mismatch total", True,
         {"u": [1, 0, 1], "v": [1, 1, 0], "w": [2.0, 2.0, 2.0]}),
        ("uniform weights of 1", False, {"u": [1, 0], "v": [1, 1], "w": [1.0, 1.0]}),
        ("no weights given", False, {"u": [1, 0, 1], "v": [1, 1, 0], "w": None}),
        ("identical vectors, weights irrelevant", False,
         {"u": [1, 0, 1], "v": [1, 0, 1], "w": [1.0, 3.0, 7.0]}),
        ("no weighted match, both formulas saturate at 1", False,
         {"u": [0, 0], "v": [1, 0], "w": [1.0, 0.2]}),
    ]


def expected(p):
    # Sokal-Michener: 2*(ntf + nft) / (ntt + nff + 2*(ntf + nft)) with weighted counts
    # ntt = sum(u*v*w), nff = sum((1-u)*(1-v)*w), ntf = sum((1-u)*v*w), nft = sum(u*(1-v)*w).
    u, v = p["u"], p["v"]
    w = p["w"] if p["w"] is not None else [1.0] * len(u)
    ntt = nff = ntf = nft = 0.0
    for ui, vi, wi in zip(u, v, w):
        if ui and vi:
            ntt += wi
        elif ui and not vi:
            nft += wi
        elif not ui and vi:
            ntf += wi
        else:
            nff += wi
    mism = ntf + nft
    return 2.0 * mism / (ntt + nff + 2.0 * mism)


def observed(p):
    from scipy.spatial.distance import sokalmichener
    return float(sokalmichener(p["u"], p["v"], w=p["w"]))
