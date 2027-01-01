"""Render findings in `knownwrong check` directly from executed code and measurements, never from freehand prose."""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from . import model

_NEGATE_CMP = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}

_BOILERPLATE_CALLS = frozenset({
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "getattr", "hasattr", "int", "isinstance", "len",
    "list", "max", "min", "print", "range", "repr", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    "TemporaryDirectory", "join", "tolist", "to_list", "item", "encode", "decode", "append", "extend", "copy",
    "asarray", "array", "atleast_1d", "ravel", "splitlines", "StringIO", "fromkeys",
})


class _PayloadCleaner(ast.NodeTransformer):
    def __init__(self, param: str) -> None:
        self.param = param

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == self.param
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            return ast.Name(id=node.slice.value, ctx=ast.Load())
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == self.param
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            return ast.Name(id=node.args[0].value, ctx=ast.Load())
        return node


def _negate(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return expr.operand
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and type(expr.ops[0]) in _NEGATE_CMP:
        return ast.Compare(
            left=expr.left,
            ops=[_NEGATE_CMP[type(expr.ops[0])]()],
            comparators=expr.comparators,
        )
    return ast.UnaryOp(op=ast.Not(), operand=expr)


def _clip(text: str, limit: int = 180) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def code_heading(a: model.Advisory) -> str:
    groups: dict[str, list[str]] = defaultdict(list)
    singles: list[str] = []
    for s in a.symbols:
        if "." in s:
            head, tail = s.rsplit(".", 1)
            groups[head].append(tail)
        else:
            singles.append(s)
    parts: list[str] = []
    for head, tails in groups.items():
        if len(tails) == 1:
            parts.append(f"{head}.{tails[0]}")
        else:
            shown = ", ".join(tails[:4]) + (f", +{len(tails) - 4}" if len(tails) > 4 else "")
            parts.append(f"{head}.{{{shown}}}")
    parts.extend(singles)
    sym_text = ", ".join(parts[:3]) + (f", +{len(parts) - 3} more" if len(parts) > 3 else "")
    kw_text = ""
    if a.keywords:
        kw_pairs = ", ".join(
            f"{k}!=None" if v == "*" else f"{k} in {v!r}" if isinstance(v, list) else f"{k}={v!r}"
            for k, v in a.keywords.items()
        )
        kw_text = f" with {kw_pairs}"
    return f"{sym_text}{kw_text}  [{a.kind}]"


@lru_cache(maxsize=1024)
def _parse_rule_cached(path: Path, mtime_ns: int) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _parse_rule(a: model.Advisory) -> dict[str, ast.FunctionDef] | None:
    path = a.path / "rule.py"
    if not path.exists():
        return None
    return _parse_rule_cached(path, path.stat().st_mtime_ns)


def code_applies(a: model.Advisory) -> str:
    parsed = _parse_rule(a)
    expr_text = ""
    if parsed and "applies" in parsed:
        fn = parsed["applies"]
        param = fn.args.args[0].arg if fn.args.args else "p"
        fn = _PayloadCleaner(param).visit(fn)
        body = list(fn.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        guards: list[str] = []
        branches: list[str] = []
        assigns: list[str] = []
        ok = True
        for stmt in body[:-1]:
            if (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Return)
                and stmt.body[0].value is not None
            ):
                rv = stmt.body[0].value
                if isinstance(rv, ast.Constant) and rv.value is False:
                    guards.append(ast.unparse(_negate(stmt.test)))
                elif isinstance(rv, ast.Constant) and rv.value is True:
                    branches.append(ast.unparse(stmt.test))
                else:
                    branches.append(f"({ast.unparse(stmt.test)} -> {ast.unparse(rv)})")
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                assigns.append(ast.unparse(stmt))
            else:
                ok = False
                break
        if ok and body and isinstance(body[-1], ast.Return) and body[-1].value is not None:
            tail = body[-1].value
            if not (isinstance(tail, ast.Constant) and tail.value is False):
                tail_txt = ast.unparse(tail)
                if branches:
                    branches.append(tail_txt)
                else:
                    guards.append(tail_txt)
            core_parts = list(guards)
            if branches:
                core_parts.append(" or ".join(branches))
            expr_text = " and ".join(core_parts)
            if assigns and len(expr_text) < 90:
                expr_text = "; ".join([*assigns[:1], expr_text])
        else:
            stmts = []
            for s in body[:4]:
                lines = [ln.strip() for ln in ast.unparse(s).splitlines() if ln.strip()]
                stmts.append(" ".join(lines[:2]))
            expr_text = "; ".join(stmts)
    expr_text = _clip(expr_text or "see rule.py", 155)

    t = a.tested or {}
    on = t.get("affected", {})
    rule_res = on.get("rule", {})
    cond = rule_res.get("condition", {})
    ins, out = cond.get("applies", {}), cond.get("other", {})
    if ins and out and on.get("version"):
        n_in, n_out = sum(ins.values()), sum(out.values())
        stats = f" [{ins.get('wrong', 0)}/{n_in} wrong on {on['version']}, {out.get('right', 0)}/{n_out} other right]"
        return expr_text + stats
    return expr_text


def code_witness(a: model.Advisory) -> str:
    t = a.tested or {}
    aff = t.get("affected", {})
    fix = t.get("fixed", {})
    if aff.get("example", {}).get("ok") and aff["example"].get("output", "").strip():
        a_out = _clip("; ".join(x.strip() for x in aff["example"]["output"].strip().splitlines()), 65)
        if fix.get("example", {}).get("ok") and fix["example"].get("output", "").strip():
            f_out = _clip("; ".join(x.strip() for x in fix["example"]["output"].strip().splitlines()), 65)
            return f"{aff['version']}: {a_out}  |  {fix['version']}: {f_out}  (example.py)"
        return f"{aff['version']}: {a_out}  (example.py)"
    m = a.measured or {}
    for c in m.get("example", ()):
        if c.get("trigger") and c.get("outcome") == "wrong":
            ver = m.get("example_release") or m.get("last_affected") or ""
            return f"{ver}: observed {_clip(str(c['observed']), 55)} != expected {_clip(str(c.get('expected', '')), 55)}"
    return ""


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    if (
        isinstance(node.func, ast.Call)
        and isinstance(node.func.func, ast.Name)
        and node.func.func.id == "getattr"
    ):
        return "getattr_call"
    return ""


def code_workaround(a: model.Advisory) -> str:
    parsed = _parse_rule(a)
    if not parsed or "workaround" not in parsed:
        return ""
    fn = parsed["workaround"]
    param = fn.args.args[0].arg if fn.args.args else "p"
    fn = _PayloadCleaner(param).visit(fn)
    calls: list[str] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if not name or name in _BOILERPLATE_CALLS or name.startswith("_"):
                continue
            rendered = _clip(ast.unparse(node), 110)
            if rendered not in calls:
                calls.append(rendered)
    chosen = [c for c in calls if not any(c != other and c in other for other in calls)]
    summary = _clip("; ".join((chosen or calls)[:2]) or "see workaround() in rule.py", 145)
    t = a.tested or {}
    on = t.get("affected", {})
    wa = on.get("rule", {}).get("workaround", {})
    if wa and on.get("version"):
        return f"{summary} [{wa.get('right', 0)}/{sum(wa.values())} right on {on['version']}; rule.py]"
    return f"{summary} [rule.py]"


def finding_fields(a: model.Advisory, fixed_text: str) -> list[tuple[str, str]]:
    m = a.measured or {}
    span = ""
    if m.get("first_affected") and m.get("last_affected"):
        n_aff = len(a.affected_versions())
        span = f"  (affected: {m['first_affected']} to {m['last_affected']}, {n_aff} releases)"
    rows = [
        ("rule", code_applies(a)),
        ("witness", code_witness(a)),
        ("fixed", fixed_text + span),
        ("code-fix", code_workaround(a)),
    ]
    return [(k, v) for k, v in rows if v]
