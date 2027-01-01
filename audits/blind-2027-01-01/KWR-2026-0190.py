from datetime import date

_DAY_MAP = {'Mon': 0, 'Tue': 1, 'Wed': 2, 'Thu': 3, 'Fri': 4, 'Sat': 5, 'Sun': 6}


def _parse_weekmask(wm):
    if isinstance(wm, str):
        if len(wm) == 7 and all(ch in '01' for ch in wm):
            return [ch == '1' for ch in wm]
        mask = [False] * 7
        for tok in wm.split():
            if tok in _DAY_MAP:
                mask[_DAY_MAP[tok]] = True
        return mask
    return [bool(x) for x in wm]


def _is_busday(d, mask, hols):
    return mask[d.weekday()] and d not in hols


def applies(p):
    mask = _parse_weekmask(p['weekmask'])
    hols = {date.fromisoformat(h) for h in p['holidays']}
    begins = p['begin'] if isinstance(p['begin'], list) else [p['begin']]
    ends = p['end'] if isinstance(p['end'], list) else [p['end']]
    for b_str, e_str in zip(begins, ends):
        b = date.fromisoformat(b_str)
        e = date.fromisoformat(e_str)
        if b > e and _is_busday(b, mask, hols) != _is_busday(e, mask, hols):
            return True
    return False


def workaround(p):
    import numpy as np

    b = np.asarray(p['begin'], dtype='datetime64[D]')
    e = np.asarray(p['end'], dtype='datetime64[D]')
    one = np.timedelta64(1, 'D')
    if p.get('use_busdaycal'):
        cal = np.busdaycalendar(weekmask=p['weekmask'], holidays=p['holidays'])
        res = np.where(
            b > e,
            -np.busday_count(e + one, b + one, busdaycal=cal),
            np.busday_count(b, e, busdaycal=cal),
        )
    else:
        res = np.where(
            b > e,
            -np.busday_count(e + one, b + one, weekmask=p['weekmask'], holidays=p['holidays']),
            np.busday_count(b, e, weekmask=p['weekmask'], holidays=p['holidays']),
        )
    return res.tolist() if isinstance(p['begin'], list) else int(res)
