"""AffinityPropagation with a float32 precomputed affinity merges tied clusters."""


def cases():
    # 4x4 block matrix: points 1 and 2 are identical (tied), points 0 and 3 are singletons.
    # With preference=1 the correct answer is 3 clusters: {0}, {1,2}, {3}.
    k = [[1, 0, 0, 0],
         [0, 1, 1, 0],
         [0, 1, 1, 0],
         [0, 0, 0, 1]]
    # 3x3: points 0 and 1 tied, point 2 singleton -> 2 clusters.
    k3 = [[1, 1, 0],
          [1, 1, 0],
          [0, 0, 1]]
    # float32 identity: every point is its own cluster; the lost perturbation does not
    # change the result here, so this is a near miss for the dtype condition.
    ident = [[1, 0, 0, 0],
             [0, 1, 0, 0],
             [0, 0, 1, 0],
             [0, 0, 0, 1]]
    return [
        ("float32 4x4 tied pair", True, {"k": k, "dtype": "float32", "pref": 1}),
        ("float32 3x3 tied pair", True, {"k": k3, "dtype": "float32", "pref": 1}),
        ("float32 4x4 tied pair, pref 0.5", True, {"k": k, "dtype": "float32", "pref": 0.5}),
        ("float64 4x4 tied pair", False, {"k": k, "dtype": "float64", "pref": 1}),
        ("float64 3x3 tied pair", False, {"k": k3, "dtype": "float64", "pref": 1}),
        ("float32 identity, no degeneracy to resolve", False, {"k": ident, "dtype": "float32", "pref": 1}),
    ]


def observed(p):
    import numpy as np
    from sklearn.cluster import AffinityPropagation
    k = np.array(p["k"], dtype=p["dtype"])
    # random_state is not accepted by AffinityPropagation on older releases (0.22),
    # so it is not passed; the default seed is fixed and the result is deterministic.
    afp = AffinityPropagation(preference=p["pref"], affinity="precomputed").fit(k)
    return [int(x) for x in afp.labels_]


def expected(p):
    # Affinity propagation with a precomputed similarity matrix and a uniform preference
    # assigns each point to the exemplar that maximizes the net similarity. For these
    # block matrices the similarity between distinct blocks is 0 and within a block is 1,
    # so the optimal solution is one exemplar per block: identical rows (points 1 and 2
    # in the 4x4 case, points 0 and 1 in the 3x3 case) must share a cluster, and every
    # other point is its own cluster. The preference only shifts the objective by a
    # constant per exemplar and does not change the optimal partition here.
    k = p["k"]
    n = len(k)
    # Group points by identical rows; each group is one cluster.
    groups = []
    for i in range(n):
        for g in groups:
            if k[i] == k[g[0]]:
                g.append(i)
                break
        else:
            groups.append([i])
    labels = [0] * n
    for cid, g in enumerate(groups):
        for i in g:
            labels[i] = cid
    return labels
