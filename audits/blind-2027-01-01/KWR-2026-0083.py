def applies(p):
    left_cats = p['left_cats']
    right_cats = p['right_cats']
    if left_cats is None or right_cats is None:
        return False
    if p['ordered']:
        return False
    if left_cats == right_cats or set(left_cats) != set(right_cats) or len(left_cats) != len(right_cats):
        return False
    left = p['left']
    right = p['right']
    if not left or not right or left == right:
        return False
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        return False
    l_pos = {c: i for i, c in enumerate(left_cats)}
    r_pos = {c: i for i, c in enumerate(right_cats)}
    l_codes = [l_pos[x] for x in left]
    r_codes = [r_pos[y] for y in right]
    if any(l_codes[i] > l_codes[i + 1] for i in range(len(l_codes) - 1)):
        return False
    if any(r_codes[i] > r_codes[i + 1] for i in range(len(r_codes) - 1)):
        return False
    label_pairs = {(x, y) for x in left for y in right if x == y}
    code_pairs = {(x, y) for x in left for y in right if l_pos[x] == r_pos[y]}
    if label_pairs != code_pairs:
        return True
    if p['how'] == 'outer':
        l_code_set = set(l_codes)
        for y in right:
            rc = r_pos[y]
            if rc not in l_code_set and left_cats[rc] != y:
                return True
    return False


def workaround(p):
    import pandas as pd
    if p['left_cats'] is None:
        li, ri = pd.Index(p['left']), pd.Index(p['right'])
    else:
        li = pd.CategoricalIndex(p['left'], categories=p['left_cats'], ordered=p['ordered'])
        ri = pd.CategoricalIndex(p['right'], categories=p['right_cats'], ordered=p['ordered'])
        ri = ri.reorder_categories(li.categories)
    fn = p['fn']
    if fn == 'idx.join':
        res, lidx, ridx = li.join(ri, how=p['how'], return_indexers=True)
        out_l = [str(p['left'][i]) if i != -1 else 'nan' for i in (range(len(li)) if lidx is None else lidx)]
        out_r = [str(p['right'][i]) if i != -1 else 'nan' for i in (range(len(ri)) if ridx is None else ridx)]
        return sorted([[str(idx), l_val, r_val] for idx, l_val, r_val in zip(res.tolist(), out_l, out_r)])
    if fn == 's.align':
        s1, s2 = pd.Series([str(v) for v in p['left']], index=li), pd.Series([str(v) for v in p['right']], index=ri)
        a1, a2 = s1.align(s2, join=p['how'])
        return sorted([[str(idx), 'nan' if pd.isna(v1) else str(v1), 'nan' if pd.isna(v2) else str(v2)] for idx, v1, v2 in zip(a1.index.tolist(), a1.tolist(), a2.tolist())])
    df1, df2 = pd.DataFrame({'c1': [str(v) for v in p['left']]}, index=li), pd.DataFrame({'c2': [str(v) for v in p['right']]}, index=ri)
    if fn == 'df.align':
        a1, a2 = df1.align(df2, join=p['how'], axis=0)
        return sorted([[str(idx), 'nan' if pd.isna(v1) else str(v1), 'nan' if pd.isna(v2) else str(v2)] for idx, v1, v2 in zip(a1.index.tolist(), a1['c1'].tolist(), a2['c2'].tolist())])
    if fn == 'merge':
        result = pd.merge(df1, df2, left_index=True, right_index=True, how=p['how'], sort=p['sort'])
    elif fn == 'df.merge':
        result = df1.merge(df2, left_index=True, right_index=True, how=p['how'], sort=p['sort'])
    else:
        result = df1.join(df2, how=p['how'], sort=p['sort'])
    return sorted([[str(idx), 'nan' if pd.isna(row['c1']) else str(row['c1']), 'nan' if pd.isna(row['c2']) else str(row['c2'])] for idx, row in result.iterrows()])
