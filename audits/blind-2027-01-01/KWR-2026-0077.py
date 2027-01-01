def applies(p):
    kind = p.get('kind', '')
    if 'Di' not in kind:
        return False
    edges = p.get('edges', [])
    use_weight = bool(p.get('weight'))
    in_deg = {}
    out_deg = {}
    all_nodes = set()
    for e in edges:
        u, v = e[0], e[1]
        w = float(e[2]) if (use_weight and len(e) > 2) else 1.0
        all_nodes.add(u)
        all_nodes.add(v)
        out_deg[u] = out_deg.get(u, 0.0) + w
        in_deg[v] = in_deg.get(v, 0.0) + w
    if p.get('nodes') is not None:
        chosen = {n for n in p['nodes'] if n in all_nodes}
        check_edges = [e for e in edges if e[0] in chosen and e[1] in chosen]
    else:
        chosen = all_nodes
        check_edges = edges
    total_degs = {in_deg.get(n, 0.0) + out_deg.get(n, 0.0) for n in chosen}
    x_mode = p.get('x', 'out')
    y_mode = p.get('y', 'in')
    for e in check_edges:
        u, v = e[0], e[1]
        dx = in_deg.get(u, 0.0) if x_mode == 'in' else out_deg.get(u, 0.0)
        dy = in_deg.get(v, 0.0) if y_mode == 'in' else out_deg.get(v, 0.0)
        if dx not in total_degs or dy not in total_degs:
            return True
    return False


def workaround(p):
    import networkx as nx

    G = getattr(nx, p['kind'])()
    for u, v, *w in p['edges']:
        G.add_edge(u, v, **({'w': w[0]} if w else {}))
    return float(
        nx.degree_pearson_correlation_coefficient(
            G,
            x=p['x'],
            y=p['y'],
            weight='w' if p['weight'] else None,
            nodes=p['nodes'],
        )
    )
