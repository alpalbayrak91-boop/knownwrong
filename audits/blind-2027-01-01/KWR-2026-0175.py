from itertools import permutations


def _unmatched(fn_kind, g_items, s_items):
    if fn_kind is None:
        return False
    if fn_kind == 'label':
        return bool({x[-1] for x in g_items} - {x[-1] for x in s_items})
    return bool(g_items) and not bool(s_items)


def _has_induced_iso(p):
    directed = 'Di' in p['kind']

    def edge_table(edges):
        both = edges if directed else edges + [[v, u, lbl] for u, v, lbl in edges]
        return {(u, v): (True if p['edge_match'] != 'label' else [lbl]) for u, v, lbl in both}

    g_tbl = edge_table(p['edges'])
    s_tbl = edge_table(p['sub_edges'])
    s_names = [s for s, _ in p['sub_nodes']]
    for chosen in permutations(p['nodes'], len(s_names)):
        if p['node_match'] == 'label' and any(gn[1] != sn[1] for gn, sn in zip(chosen, p['sub_nodes'])):
            continue
        m = {s: gn[0] for s, gn in zip(s_names, chosen)}
        if all(g_tbl.get((m[u], m[v])) == s_tbl.get((u, v)) for u in s_names for v in s_names if u != v):
            return True
    return False


def applies(p):
    if p.get('method') not in ('find_isomorphisms', 'subgraph_isomorphisms_iter', 'subgraph_is_isomorphic'):
        return False
    if not (_unmatched(p.get('node_match'), p['nodes'], p['sub_nodes']) or _unmatched(p.get('edge_match'), p['edges'], p['sub_edges'])):
        return False
    return _has_induced_iso(p)


def workaround(p):
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    kind = p['kind']

    def build(nodes, edges):
        G = getattr(nx, kind)()
        for n, label in nodes:
            G.add_node(n, **({} if label is None else {'label': label}))
        for u, v, label in edges:
            G.add_edge(u, v, **({} if label is None else {'label': label}))
        return G

    G = build(p['nodes'], p['edges'])
    S = build(p['sub_nodes'], p['sub_edges'])
    edge_fn = iso.categorical_multiedge_match if 'Multi' in kind else iso.categorical_edge_match
    known = {
        'node_match': {'label': iso.categorical_node_match('label', None), 'all': lambda a, b: True},
        'edge_match': {'label': edge_fn('label', None), 'all': lambda a, b: True},
    }
    match_kwargs = {name: f[p[name]] for name, f in known.items() if p[name]}
    matcher_cls = getattr(iso, kind + 'Matcher')
    matcher = matcher_cls(G, S, **match_kwargs)
    method = p['method']
    if method == 'is_isomorphic':
        return bool(matcher.is_isomorphic())
    if method == 'subgraph_is_isomorphic':
        return bool(matcher.subgraph_is_isomorphic())
    if method == 'isomorphisms_iter':
        mappings = list(matcher.isomorphisms_iter())
    else:
        mappings = list(matcher.subgraph_isomorphisms_iter())
    if p['symmetry']:
        seen = set()
        unique = []
        for m in mappings:
            key = frozenset(m)
            if key not in seen:
                seen.add(key)
                unique.append(m)
        return sorted(sorted(m) for m in unique)
    return sorted(sorted([a, b] for a, b in m.items()) for m in mappings)
