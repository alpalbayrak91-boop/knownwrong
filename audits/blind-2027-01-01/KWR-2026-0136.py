def applies(p):
    if p['dtype'] not in ('int64', 'intp', 'int_'):
        return False
    if p['layout'] not in ('2d1', '2d1_F', '3d11', '3d21', 'noncontig'):
        return False
    if p['n'] <= 8193:
        return False
    pos = p['pos']
    return pos >= 8192 and (pos % 8192 != 0)


def workaround(p):
    import numpy as np

    dt, n, pos, layout = getattr(np, p['dtype']), p['n'], p['pos'], p['layout']
    indices = (
        np.arange(n, dtype=dt)[:, None].copy()
        if layout == '2d1'
        else np.arange(n, dtype=dt)[:, None].copy(order='F')
        if layout == '2d1_F'
        else np.arange(n, dtype=dt)[:, None, None].copy()
        if layout == '3d11'
        else np.arange(n, dtype=dt).reshape(-1, 2, 1).copy()
        if layout == '3d21'
        else np.arange(n * 2, dtype=dt)[::2, None]
        if layout == 'noncontig'
        else np.arange(n, dtype=dt)[None, :].copy()
        if layout == '1dN'
        else np.arange(n, dtype=dt).reshape(-1, 2).copy()
        if layout == '2d2'
        else np.arange(n, dtype=dt)
    )
    coords = np.unravel_index(indices.ravel(), tuple(p['shape']), order=p['order'])
    coords = tuple(c.reshape(indices.shape) for c in coords)
    return [int(c.ravel()[pos]) for c in coords]
