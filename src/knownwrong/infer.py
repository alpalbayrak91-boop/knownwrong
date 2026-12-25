"""Guess the class of the objects in a piece of code, without running it, so that ``df.groupby("a").sum()`` can be told
from any other ``.sum()``. This is deliberately simple: it follows constructors, readers and method chains of the covered
packages. What it does not understand has no type, and the caller must treat that as "unknown", never as "safe".
"""
from __future__ import annotations

import ast
import re

ACCESSORS = {"str", "dt", "cat", "list", "arr", "struct", "bin", "name", "meta", "sparse"}
INDEXERS = {"loc", "iloc", "at", "iat"}
SKIP = {"api", "core"}
OPERATORS = {
    ast.Add: "__add__", ast.Sub: "__sub__", ast.Mult: "__mul__", ast.Div: "__truediv__", ast.FloorDiv: "__floordiv__",
    ast.Mod: "__mod__", ast.Pow: "__pow__", ast.MatMult: "__matmul__", ast.BitAnd: "__and__", ast.BitOr: "__or__",
    ast.BitXor: "__xor__", ast.LShift: "__lshift__", ast.RShift: "__rshift__", ast.Eq: "__eq__", ast.NotEq: "__ne__",
    ast.Lt: "__lt__", ast.LtE: "__le__", ast.Gt: "__gt__", ast.GtE: "__ge__", ast.USub: "__neg__",
    ast.Invert: "__invert__", ast.In: "__contains__", ast.NotIn: "__contains__",
}
REDUCE = {"sum", "mean", "median", "min", "max", "std", "var", "sem", "skew", "kurt", "kurtosis", "prod", "product", "count",
          "nunique", "any", "all", "idxmin", "idxmax", "quantile"}
# (class, method) -> class of the result. "=" keeps the class, None means a scalar or something we do not follow.
RETURNS: dict[str, dict[str, str | None]] = {
    "pandas.DataFrame": {
        "groupby": "pandas.DataFrameGroupBy", "rolling": "pandas.Rolling", "expanding": "pandas.Expanding",
        "ewm": "pandas.ExponentialMovingWindow", "resample": "pandas.Resampler", "to_numpy": "numpy.ndarray",
        "to_records": None, "to_dict": None, "to_csv": None, "to_json": None, "itertuples": None, "iterrows": None,
        "items": None, "equals": None, "duplicated": "pandas.Series", "pop": "pandas.Series", "to_period": "=",
        "value_counts": "pandas.Series", "eval": None, **dict.fromkeys(REDUCE, "pandas.Series"), "*": "="},
    "pandas.Series": {
        "groupby": "pandas.SeriesGroupBy", "rolling": "pandas.Rolling", "expanding": "pandas.Expanding",
        "ewm": "pandas.ExponentialMovingWindow", "resample": "pandas.Resampler", "to_frame": "pandas.DataFrame",
        "to_numpy": "numpy.ndarray", "tolist": None, "to_list": None, "to_dict": None, "item": None, "equals": None,
        "unique": None, "corr": None, "cov": None, "autocorr": None, "unstack": "pandas.DataFrame",
        **dict.fromkeys(REDUCE, None), "*": "="},
    "pandas.DataFrameGroupBy": {"rolling": "pandas.RollingGroupby", "resample": "pandas.Resampler", "size": "pandas.Series",
                                "ngroup": "pandas.Series", "cumcount": "pandas.Series", "*": "pandas.DataFrame"},
    "pandas.SeriesGroupBy": {"rolling": "pandas.RollingGroupby", "resample": "pandas.Resampler", "*": "pandas.Series"},
    "pandas.Index": {"to_series": "pandas.Series", "to_frame": "pandas.DataFrame", "tolist": None, "to_numpy": "numpy.ndarray",
                     "get_indexer": None, "get_loc": None, "*": "="},
    "pandas.DatetimeIndex": {"to_series": "pandas.Series", "to_period": "pandas.PeriodIndex", "tolist": None,
                             "get_indexer": None, "get_loc": None, "to_numpy": "numpy.ndarray", "*": "="},
    "pandas.PeriodIndex": {"to_timestamp": "pandas.DatetimeIndex", "tolist": None, "*": "="},
    "pandas.Timestamp": {"to_period": "pandas.Period", "*": "="},
    "polars.DataFrame": {
        "lazy": "polars.LazyFrame", "group_by": "polars.GroupBy", "groupby": "polars.GroupBy",
        "group_by_dynamic": "polars.DynamicGroupBy", "rolling": "polars.RollingGroupBy", "get_column": "polars.Series",
        "to_series": "polars.Series", "to_pandas": "pandas.DataFrame", "to_numpy": "numpy.ndarray", "to_dict": None,
        "to_dicts": None, "rows": None, "row": None, "item": None, "write_csv": None, "write_json": None,
        "write_ndjson": None, "equals": None, "is_duplicated": "polars.Series", "is_unique": "polars.Series",
        "hash_rows": "polars.Series", "to_struct": "polars.Series", "fold": "polars.Series", "*": "="},
    "polars.LazyFrame": {"collect": "polars.DataFrame", "group_by": "polars.LazyGroupBy", "groupby": "polars.LazyGroupBy",
                         "group_by_dynamic": "polars.LazyGroupBy", "rolling": "polars.LazyGroupBy", "fetch": "polars.DataFrame",
                         "explain": None, "collect_schema": None, "*": "="},
    "polars.Series": {"to_frame": "polars.DataFrame", "to_list": None, "to_numpy": "numpy.ndarray", "to_pandas": "pandas.Series",
                      "item": None, "value_counts": "polars.DataFrame", "to_dummies": "polars.DataFrame",
                      **dict.fromkeys(REDUCE, None), "*": "="},
    "polars.Expr": {"*": "="},
    "polars.GroupBy": {"*": "polars.DataFrame"}, "polars.DynamicGroupBy": {"*": "polars.DataFrame"},
    "polars.RollingGroupBy": {"*": "polars.DataFrame"}, "polars.LazyGroupBy": {"*": "polars.LazyFrame"},
    "xarray.Dataset": {"to_array": "xarray.DataArray", "to_dataarray": "xarray.DataArray", "groupby": "xarray.DatasetGroupBy",
                       "resample": "xarray.DatasetResample", "rolling": "xarray.DatasetRolling",
                       "coarsen": "xarray.DatasetCoarsen", "to_dataframe": "pandas.DataFrame", "*": "="},
    "xarray.DataArray": {"to_dataset": "xarray.Dataset", "groupby": "xarray.DataArrayGroupBy",
                         "resample": "xarray.DataArrayResample", "rolling": "xarray.DataArrayRolling",
                         "coarsen": "xarray.DataArrayCoarsen", "to_series": "pandas.Series", "item": None, "*": "="},
    "xarray.DatasetGroupBy": {"*": "xarray.Dataset"}, "xarray.DataArrayGroupBy": {"*": "xarray.DataArray"},
    "xarray.DatasetResample": {"*": "xarray.Dataset"}, "xarray.DataArrayResample": {"*": "xarray.DataArray"},
    "xarray.DatasetRolling": {"construct": "xarray.Dataset", "*": "xarray.Dataset"},
    "xarray.DataArrayRolling": {"construct": "xarray.DataArray", "*": "xarray.DataArray"},
    "xarray.DataArrayCoarsen": {"*": "xarray.DataArray"}, "xarray.DatasetCoarsen": {"*": "xarray.Dataset"},
    "networkx.Graph": {"copy": "=", "subgraph": "=", "to_directed": "networkx.DiGraph", "*": None},
    "networkx.DiGraph": {"copy": "=", "subgraph": "=", "reverse": "=", "to_undirected": "networkx.Graph", "*": None},
}
# Functions that do not return an instance of what their name says.
FUNCTIONS: dict[str, str | None] = {
    "pandas.concat": "pandas.DataFrame|pandas.Series", "pandas.merge": "pandas.DataFrame", "pandas.merge_asof": "pandas.DataFrame",
    "pandas.merge_ordered": "pandas.DataFrame", "pandas.pivot_table": "pandas.DataFrame", "pandas.pivot": "pandas.DataFrame",
    "pandas.crosstab": "pandas.DataFrame", "pandas.melt": "pandas.DataFrame", "pandas.get_dummies": "pandas.DataFrame",
    "pandas.json_normalize": "pandas.DataFrame", "pandas.date_range": "pandas.DatetimeIndex",
    "pandas.bdate_range": "pandas.DatetimeIndex", "pandas.period_range": "pandas.PeriodIndex",
    "pandas.timedelta_range": "pandas.TimedeltaIndex", "pandas.interval_range": "pandas.IntervalIndex",
    "pandas.to_datetime": "pandas.Series|pandas.DatetimeIndex|pandas.Timestamp", "pandas.to_numeric": "pandas.Series",
    "pandas.to_timedelta": "pandas.Series|pandas.TimedeltaIndex|pandas.Timedelta", "pandas.cut": "pandas.Series|pandas.Categorical",
    "pandas.qcut": "pandas.Series|pandas.Categorical", "pandas.wide_to_long": "pandas.DataFrame",
    "polars.concat": "polars.DataFrame|polars.LazyFrame|polars.Series", "polars.from_dict": "polars.DataFrame",
    "polars.from_dicts": "polars.DataFrame", "polars.from_pandas": "polars.DataFrame|polars.Series",
    "polars.from_arrow": "polars.DataFrame|polars.Series", "polars.from_numpy": "polars.DataFrame",
    "polars.from_records": "polars.DataFrame", "polars.collect_all": None,
    "xarray.concat": "xarray.Dataset|xarray.DataArray", "xarray.merge": "xarray.Dataset", "xarray.where": "xarray.DataArray",
    "xarray.open_dataset": "xarray.Dataset", "xarray.open_mfdataset": "xarray.Dataset",
    "xarray.open_dataarray": "xarray.DataArray", "xarray.cftime_range": "xarray.CFTimeIndex",
    "xarray.date_range": "xarray.CFTimeIndex|pandas.DatetimeIndex", "sympy.symbols": "sympy.Expr",
}
RESULTS = {                                          # statsmodels: model -> classes that fit() returns or inherits from
    "OLS": ("RegressionResults",), "WLS": ("RegressionResults",), "GLS": ("RegressionResults",), "GLSAR": ("RegressionResults",),
    "MNLogit": ("MultinomialResults", "DiscreteResults"), "Logit": ("BinaryResults", "DiscreteResults"),
    "Probit": ("BinaryResults", "DiscreteResults"), "Poisson": ("CountResults", "DiscreteResults"),
    "NegativeBinomial": ("CountResults", "DiscreteResults"), "ExponentialSmoothing": ("HoltWintersResults",),
    "Holt": ("HoltWintersResults",), "SimpleExpSmoothing": ("HoltWintersResults",), "ETSModel": ("ETSResults",),
    "SARIMAX": ("MLEResults",), "ARIMA": ("SARIMAXResults", "MLEResults"), "AutoReg": ("AutoRegResults",), "PHReg": ("PHRegResults",),
}
Types = frozenset[str]
NONE: Types = frozenset()


def short(path: str) -> str:
    """One spelling per class: pandas.core.window.rolling.Rolling.sum and pandas.Rolling.sum are the same method."""
    parts = path.split(".")
    for i, p in enumerate(parts[1:], 1):
        if re.match(r"_*[A-Z][A-Za-z0-9]*[a-z]", p) or p in ("ARIMA", "VAR", "SARIMAX", "OLS", "GLM", "GLS", "WLS", "PCA", "SVC"):
            return ".".join([parts[0], *parts[i:]])
    return ".".join([parts[0], *(p for p in parts[1:] if p not in SKIP and not p.startswith("_") or p.startswith("__"))])


# Modules that have functions of the same name as their parent package: scipy.stats.mstats.pearsonr is not
# scipy.stats.pearsonr, numpy.ma.median is not numpy.median.
APART = {"mstats", "sparse", "ma", "char", "strings", "random", "fftpack", "testing", "ndimage", "polynomial"}


def same_callable(symbol: str, path: str) -> bool:
    """True if the two dotted names can mean the same callable, allowing for re-exports: statsmodels.api.stats.f, ..."""
    a, b = short(symbol).split("."), short(path).split(".")
    if a[0] != b[0] or a[-1] != b[-1] or APART & set(a) != APART & set(b):
        return False
    a, b = sorted((a, b), key=len)
    rest = iter(b)
    return all(x in rest for x in a)


class Inference:
    def __init__(self, tree: ast.AST, names: dict[str, str]):
        self.names, self.vars = names, {}
        self.busy: set[int] = set()
        self.memo: dict[int, Types] = {}
        assigned: dict[str, list[ast.expr]] = {}
        for n in ast.walk(tree):
            targets, value = [], None
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value:
                targets, value = [n.target], n.value
            elif isinstance(n, ast.withitem) and n.optional_vars:
                targets, value = [n.optional_vars], n.context_expr
            for t in targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, []).append(value)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    pairs = zip(t.elts, value.elts, strict=False) if isinstance(value, (ast.Tuple, ast.List)) else (
                        (e, value) for e in t.elts if self.path(value.func if isinstance(value, ast.Call) else value)
                        == "sympy.symbols")
                    for e, v in pairs:
                        if isinstance(e, ast.Name):
                            assigned.setdefault(e.id, []).append(v)
        self.assigned = assigned

    def path(self, e: ast.expr) -> str | None:
        """Dotted path of a name or attribute chain that starts at an import."""
        parts: list[str] = []
        while isinstance(e, ast.Attribute):
            parts.append(e.attr)
            e = e.value
        if isinstance(e, ast.Name) and e.id in self.names:
            return ".".join([self.names[e.id], *reversed(parts)])
        return None

    def types(self, e: ast.expr) -> Types:
        """Possible classes of an expression, in short spelling. Empty: unknown."""
        key = id(e)
        if key in self.memo:
            return self.memo[key]
        if key in self.busy or len(self.busy) > 200:
            return NONE
        self.busy.add(key)
        try:
            out = self._types(e)
        finally:
            self.busy.discard(key)
        self.memo[key] = out
        return out

    def _types(self, e: ast.expr) -> Types:
        if isinstance(e, ast.Name):
            return NONE.union(*(self.types(v) for v in self.assigned.get(e.id, ()))) if e.id not in self.names else (
                self._alias(self.names[e.id]))
        if isinstance(e, ast.Call):
            return self._call(e)
        if isinstance(e, ast.Attribute):
            if path := self.path(e):
                return self._alias(path)
            return NONE.union(*(self._attribute(t, e.attr) for t in self.types(e.value)))
        if isinstance(e, ast.Subscript):
            return NONE.union(*(self._item(t, e.slice) for t in self.types(e.value)))
        if isinstance(e, ast.BinOp):
            return self._frames(e.left) | self._frames(e.right)
        if isinstance(e, ast.Compare):
            return self._frames(e.left)
        if isinstance(e, ast.UnaryOp):
            return self._frames(e.operand)
        if isinstance(e, ast.IfExp):
            return self.types(e.body) | self.types(e.orelse)
        if isinstance(e, (ast.Await, ast.NamedExpr)):
            return self.types(e.value)
        return NONE

    def _frames(self, e: ast.expr) -> Types:
        return frozenset(t for t in self.types(e) if t.split(".")[0] in ("pandas", "polars", "xarray", "sympy", "numpy"))

    @staticmethod
    def _alias(path: str) -> Types:
        """An object that a package exports ready-made, such as scipy.stats.norm or sympy.oo."""
        return frozenset({"sympy.Expr"}) if re.fullmatch(r"sympy(\.abc)?\.(oo|pi|E|I|S|[a-z])", path) else NONE

    def _attribute(self, t: str, attr: str) -> Types:
        base = t.split(".")
        if attr in ACCESSORS and base[-1] in ("Series", "Expr", "Index", "DatetimeIndex", "DataArray"):
            return frozenset({f"{t}.{attr}"})
        if attr in INDEXERS and t in ("pandas.DataFrame", "pandas.Series", "xarray.DataArray", "xarray.Dataset"):
            return frozenset({f"{t}.{attr}"})
        if attr in ("T", "real", "imag"):
            return frozenset({t})
        if t in ("pandas.DataFrame", "pandas.Series") and attr in ("index", "columns"):
            return frozenset({"pandas.Index"})
        if t in ("pandas.DataFrame", "pandas.Series") and attr == "values":
            return frozenset({"numpy.ndarray"})
        if t == "pandas.DataFrameGroupBy":
            return frozenset({"pandas.SeriesGroupBy"})
        return NONE

    def _item(self, t: str, index: ast.expr) -> Types:
        one = isinstance(index, ast.Constant) and isinstance(index.value, str)
        many = isinstance(index, ast.List)
        if t.rsplit(".", 1)[-1] in INDEXERS:
            base = t.rsplit(".", 1)[0]
            return frozenset({base, "pandas.Series"} if base.startswith("pandas.") else {base})
        if t == "pandas.DataFrameGroupBy":
            return frozenset({"pandas.SeriesGroupBy"} if one else {t} if many else {t, "pandas.SeriesGroupBy"})
        if t in ("pandas.DataFrame", "polars.DataFrame"):
            series = t.split(".")[0] + ".Series"
            return frozenset({series} if one else {t} if many or isinstance(index, ast.Compare) else {t, series})
        if t == "xarray.Dataset":
            return frozenset({"xarray.DataArray"} if one else {t} if many else {t, "xarray.DataArray"})
        if t in ("pandas.Rolling", "pandas.RollingGroupby", "pandas.Resampler", "pandas.Expanding", "xarray.DataArray",
                 "pandas.ExponentialMovingWindow"):
            return frozenset({t})
        if t.endswith((".Series", "Index")) and not isinstance(index, ast.Constant):
            return frozenset({t})
        return NONE

    def _call(self, e: ast.Call) -> Types:
        path = self.path(e.func)
        if path:
            return self._function(path)
        if not isinstance(e.func, ast.Attribute):
            return NONE
        out = NONE
        for t in self.types(e.func.value):
            out |= self._method(t, e.func.attr)
        return out

    @staticmethod
    def _function(path: str) -> Types:
        s, name = short(path), path.rsplit(".", 1)[-1]
        if s in FUNCTIONS:
            return frozenset(FUNCTIONS[s].split("|")) if FUNCTIONS[s] else NONE
        top, parts = s.split(".")[0], s.split(".")
        if len(parts) == 2 and re.match(r"[A-Z]", parts[1]) and top != "numpy":
            return frozenset({"sympy.Expr" if top == "sympy" and "Matrix" not in parts[1] else s})
        if len(parts) > 2 and s.count(".") == 2 and parts[1][:1].isupper():        # DataFrame.from_dict, MultiIndex.from_tuples
            return frozenset({f"{top}.{parts[1]}"}) if parts[2].startswith(("from_", "now", "today")) else NONE
        if top == "pandas" and name.startswith("read_"):
            return frozenset({"pandas.DataFrame"})
        if top == "polars":
            if name.startswith("read_"):
                return frozenset({"polars.DataFrame"})
            if name.startswith("scan_"):
                return frozenset({"polars.LazyFrame"})
            return frozenset({"polars.Expr"})
        if top == "sympy":
            return frozenset({"sympy.Expr"})
        if top == "scipy" and (re.fullmatch(r"(bsr|coo|csc|csr|dia|dok|lil)_(matrix|array)", name)      # classes in lower case
                               or len(parts) == 3 and parts[1] == "stats"):                             # frozen distributions
            return frozenset({s})
        if top == "numpy" and len(parts) == 2:
            return frozenset({"numpy.ndarray"})
        if top == "networkx" and name.endswith("_graph"):
            return frozenset({"networkx.Graph"})
        return NONE

    @staticmethod
    def _method(t: str, name: str) -> Types:
        cls = ".".join(t.split(".")[:2])
        if t.count(".") == 2:                                    # accessor: Series.str.upper() is a Series again
            return frozenset({cls})
        table = RETURNS.get(cls)
        if table is None:
            if cls.startswith("sklearn."):
                return frozenset({cls}) if name in ("fit", "set_params", "partial_fit") else NONE
            if cls.startswith("statsmodels.") and name.startswith("fit"):
                model = cls.split(".")[1]
                return frozenset(f"statsmodels.{r}" for r in (model + "Results", model + "ResultsWrapper", *RESULTS.get(model, ())))
            return frozenset({cls}) if cls.startswith("sympy.") else NONE
        r = table.get(name, table.get("*"))
        return NONE if r is None else frozenset({cls}) if r == "=" else frozenset({r})
