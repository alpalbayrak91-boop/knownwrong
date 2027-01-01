def applies(p):
    if p.get('dtype') not in ('uint8', 'uint16', 'uint32', 'uint64'):
        return False
    if len(set(p['y'])) < 2:
        return False
    fam = p['family']
    if fam in ('label_binarize', 'label_binarizer'):
        return p.get('neg_label', 0) < 0
    return fam in ('ridge', 'ridge_cv') or 'ridge' in fam


def workaround(p):
    import numpy as np
    from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
    from sklearn.preprocessing import LabelBinarizer, label_binarize
    y_in = np.asarray(p['y'], dtype=np.int64)
    fam = p['family']
    y_eval_raw = p.get('y_eval') or p['y']
    y_eval = np.asarray(y_eval_raw, dtype=np.int64)
    if fam == 'label_binarize':
        out = label_binarize(y_eval, classes=sorted(set(p['y'])), neg_label=p['neg_label'], pos_label=p['pos_label'])
        return [float(v) for v in out.ravel()]
    if fam == 'label_binarizer':
        lb = LabelBinarizer(neg_label=p['neg_label'], pos_label=p['pos_label'])
        out = lb.fit_transform(y_in) if p['fn'] == 'fit_transform' else lb.fit(y_in).transform(y_eval)
        return [float(v) for v in out.ravel()]
    X = np.asarray(p['X'], dtype=np.float64)
    clf = RidgeClassifier(alpha=p['alpha'], fit_intercept=p['fit_intercept']).fit(X, y_in) if fam == 'ridge' else RidgeClassifierCV(alphas=[p['alpha']], fit_intercept=p['fit_intercept']).fit(X, y_in)
    fn = p['fn']
    return [float(v) for v in clf.coef_.ravel()] if fn == 'fit' else [float(v) for v in clf.decision_function(X).ravel()] if fn == 'decision_function' else [float(v) for v in clf.predict(X)] if fn == 'predict' else [float(clf.score(X, y_in))]
