def applies(p):
    offsets = p.get('day_offsets', [])
    if not offsets:
        return False
    min_off = min(offsets)
    mean_off_days = sum(d - min_off for d in offsets) / len(offsets)
    limit_days = (2**63 - 1) / (86400 * 10**9)
    return mean_off_days > limit_days


def workaround(p):
    import datetime
    import cftime

    cls = getattr(cftime, p['calendar'])
    base = cls(p['year'], 1, 1)
    times = [base + datetime.timedelta(days=d) for d in p['day_offsets']]
    earliest = min(times)
    offsets_sec = [(t - earliest).total_seconds() for t in times]
    mean_offset = sum(offsets_sec) / len(offsets_sec)
    return str(earliest + datetime.timedelta(seconds=mean_offset))
