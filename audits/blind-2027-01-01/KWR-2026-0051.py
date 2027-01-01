_INT_BOUNDS = {
    'int8': (-128, 127),
    'uint8': (0, 255),
    'int16': (-32768, 32767),
    'uint16': (0, 65535),
    'int32': (-2147483648, 2147483647),
    'uint32': (0, 4294967295),
    'int64': (-9223372036854775808, 9223372036854775807),
    'uint64': (0, 18446744073709551615),
}


def _groups(p):
    return p['groups'] if 'groups' in p else [p['values']]


def applies(p):
    mode = p.get('index_mode', 'list' if p.get('use_labels', True) else 'none')
    if mode not in ('list', 'tuple', 'range', 'ndarray'):
        return False
    dtype = p['dtype']
    if dtype != 'bool' and dtype not in _INT_BOUNDS:
        return False
    for g in _groups(p):
        if not g:
            continue
        s = sorted(g)
        n = len(s)
        if n % 2 == 1:
            a = b = s[n // 2]
        else:
            a, b = s[n // 2 - 1], s[n // 2]
        if dtype == 'bool':
            if bool(a) and bool(b):
                return True
        else:
            lo, hi = _INT_BOUNDS[dtype]
            total = int(a) + int(b)
            if total < lo or total > hi:
                return True
    return False


def workaround(p):
    import numpy as np
    import scipy.ndimage as ndi

    groups = p['groups'] if 'groups' in p else [p['values']]
    flat = [v for g in groups for v in g]
    arr = np.asarray(flat, dtype=np.float64)
    mode = p.get('index_mode', 'list' if p.get('use_labels', True) else 'none')
    if mode == 'none':
        return [float(ndi.median(arr))]
    if mode == 'labels_none':
        return [float(ndi.median(arr, labels=None, index=[1]))]
    labels = np.asarray([idx for idx, g in enumerate(groups, 1) for _ in g], dtype=int)
    if mode == 'scalar':
        return [float(ndi.median(arr, labels=labels, index=1))]
    ids = list(range(1, len(groups) + 1))
    index = (
        tuple(ids)
        if mode == 'tuple'
        else np.asarray(ids, dtype=int)
        if mode == 'ndarray'
        else range(1, len(groups) + 1)
        if mode == 'range'
        else ids
    )
    res = ndi.median(arr, labels=labels, index=index)
    return [float(v) for v in np.atleast_1d(res).tolist()]
