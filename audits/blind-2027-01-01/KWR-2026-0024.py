def applies(p):
    return (
        p.get('init') == 'classical_mds'
        and p.get('n_components') != 2
        and not p.get('fit_init')
    )


def workaround(p):
    import math
    import numpy as np
    from sklearn.manifold import ClassicalMDS, MDS
    from sklearn.metrics import pairwise_distances
    pts = [[math.sin(1.7 * (i + 1) * (j + 1)) + 0.3 * j + 0.1 * i for j in range(p['dim'])] for i in range(p['n'])]
    dt_name = p.get('dtype', 'float64')
    met = p.get('metric', 'euclidean')
    if met == 'precomputed':
        D = pairwise_distances(np.asarray(pts, dtype=np.float64))
        X = D.astype(np.float32) if dt_name == 'float32' else D
        dissimilarities = X
    elif dt_name == 'float32':
        X = np.asarray(pts, dtype=np.float32)
        dissimilarities = pairwise_distances(X, metric=met)
    elif dt_name == 'int64':
        X = np.round(np.asarray(pts, dtype=np.float64) * 20.0).astype(np.int64)
        dissimilarities = pairwise_distances(X, metric=met)
    elif dt_name == 'list':
        X = pts
        dissimilarities = pairwise_distances(np.asarray(pts, dtype=np.float64), metric=met)
    else:
        X = np.asarray(pts, dtype=np.float64)
        dissimilarities = pairwise_distances(X, metric=met)
    init_arr = ClassicalMDS(n_components=p['n_components'], metric='precomputed').fit_transform(dissimilarities)
    model = MDS(n_components=p['n_components'], n_init=p['n_init'], random_state=0)
    model.set_params(init=p['init'], metric_mds=p.get('metric_mds', True), metric=met)
    if p.get('fn', 'fit_transform') == 'fit':
        model.fit(X, init=init_arr)
        emb = model.embedding_
    else:
        emb = model.fit_transform(X, init=init_arr)
    return [int(emb.shape[0]), int(emb.shape[1])]
