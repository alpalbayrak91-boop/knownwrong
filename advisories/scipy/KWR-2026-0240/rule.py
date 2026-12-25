import random


def sample(rng: random.Random):
    nrows = rng.randint(2, 4)
    ncols = rng.randint(2, 4)
    fmt = rng.choice(["csc_matrix", "csr_matrix", "csc_array", "csr_array"])
    op = rng.choice(["argmin", "argmax"])
    full = rng.random() < 0.5
    rows, cols, data = [], [], []
    if full:
        vals = [rng.choice([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]) for _ in range(nrows * ncols)]
        if rng.random() < 0.5:
            vals = [abs(v) if op == "argmin" else -abs(v) for v in vals]
        idx = 0
        for r in range(nrows):
            for c in range(ncols):
                rows.append(r)
                cols.append(c)
                data.append(vals[idx])
                idx += 1
    else:
        coords = [(r, c) for r in range(nrows) for c in range(ncols)]
        k = rng.randint(1, len(coords) - 1)
        chosen = rng.sample(coords, k)
        for r, c in chosen:
            rows.append(r)
            cols.append(c)
            data.append(rng.choice([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]))
    return {"fmt": fmt, "rows": rows, "cols": cols, "data": data, "shape": [nrows, ncols], "op": op}


def applies(p):
    nrows, ncols = p["shape"]
    op = p["op"]
    dense = [0.0] * (nrows * ncols)
    stored = {}
    for r, c, v in zip(p["rows"], p["cols"], p["data"]):
        dense[r * ncols + c] = v
        stored[(r, c)] = v

    best_rm = 0
    for i in range(1, len(dense)):
        if (dense[i] < dense[best_rm]) if op == "argmin" else (dense[i] > dense[best_rm]):
            best_rm = i

    # In SciPy <= 1.10.1, _arg_min_or_max converts to COO and calls sum_duplicates(),
    # which sorts entries in column-major (col, row) order for both CSC and CSR.
    order = sorted(stored.keys(), key=lambda rc: (rc[1], rc[0]))
    data_vals = [stored[rc] for rc in order]
    ext_idx = 0
    for i in range(1, len(data_vals)):
        if (data_vals[i] < data_vals[ext_idx]) if op == "argmin" else (data_vals[i] > data_vals[ext_idx]):
            ext_idx = i
    ext_val = data_vals[ext_idx]

    if (op == "argmin" and ext_val < 0) or (op == "argmax" and ext_val > 0):
        r, c = order[ext_idx]
        buggy = r * ncols + c
        return buggy != best_rm

    if len(stored) == nrows * ncols:
        return ext_idx != best_rm

    # Implicit zero is the extremum: _find_missing_index scans column-major ind
    # and returns the first k where ind[k] != k.
    ind = [r * ncols + c for r, c in order]
    zero_ind = len(ind)
    for k, a in enumerate(ind):
        if k != a:
            zero_ind = k
            break
    return zero_ind != best_rm


def workaround(p):
    import scipy.sparse as sp
    coo = sp.coo_matrix((p["data"], (p["rows"], p["cols"])), shape=tuple(p["shape"]))
    return int(getattr(coo.toarray(), p["op"])())
