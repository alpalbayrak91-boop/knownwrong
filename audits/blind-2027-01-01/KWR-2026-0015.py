import struct

_OPS = (
    'add', 'subtract', 'multiply', 'divide', 'true_divide',
    'floor_divide', 'maximum', 'minimum', 'fmax', 'fmin',
)


def _f32(val):
    return struct.unpack('f', struct.pack('f', float(val)))[0]


def _step(op, a, b, is_int, is_f32):
    if op == 'add':
        r = a + b
    elif op == 'subtract':
        r = a - b
    elif op == 'multiply':
        r = a * b
    elif op in ('divide', 'true_divide'):
        r = a / b
    elif op == 'floor_divide':
        r = a // b
    elif op in ('maximum', 'fmax'):
        r = a if a >= b else b
    else:
        r = a if a <= b else b
    if is_int:
        return int(r)
    return _f32(r) if is_f32 else float(r)


def applies(p):
    op = p['op']
    if op not in _OPS:
        return False
    if p['dtype'] != p['b_dtype']:
        return False
    if p['x'] and isinstance(p['x'][0], list):
        return False
    if p['idx_kind'] == 'scalar':
        return False
    raw_idx = list(p['idx'])
    if not any(i < 0 for i in raw_idx):
        return False
    is_int = 'int' in p['dtype']
    is_f32 = p['dtype'] == 'float32'
    conv = int if is_int else (_f32 if is_f32 else float)
    full = [conv(c) for c in p['x']]
    pos_only = list(full)
    n = len(full)
    vs = [conv(val) for val in p['v']] if isinstance(p['v'], list) else [conv(p['v'])] * len(raw_idx)
    for ri, bv in zip(raw_idx, vs):
        if -n <= ri < 0:
            j = ri + n
        elif 0 <= ri < n:
            j = ri
        else:
            return False
        full[j] = _step(op, full[j], bv, is_int, is_f32)
        if ri >= 0:
            pos_only[ri] = _step(op, pos_only[ri], bv, is_int, is_f32)
    return full != pos_only


def workaround(p):
    import numpy as np

    dt, b_dt = getattr(np, p['dtype']), getattr(np, p['b_dtype'])
    x = np.array(p['x'], dtype=dt)
    if p['idx_kind'] == 'scalar':
        idx = int(p['idx'])
        if -len(x) <= idx < 0:
            idx += len(x)
    else:
        idx_arr = np.asarray(p['idx'], dtype=np.intp)
        idx_arr = np.where((idx_arr < 0) & (idx_arr >= -len(x)), idx_arr + len(x), idx_arr)
        if p['idx_kind'] == 'list':
            idx = idx_arr.tolist()
        elif p['idx_kind'] == 'tuple':
            idx = (idx_arr,)
        else:
            idx = idx_arr
    b = np.array(p['v'], dtype=b_dt) if isinstance(p['v'], list) else b_dt(p['v'])
    getattr(np, p['op']).at(x, idx, b)
    return x.tolist()
