"""Build the static site: one page per advisory, a searchable list, OSV records, a feed and a file for agents.

    uv run python site/build.py OUT
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

from packaging.version import Version

from knownwrong import describe, model, osv
from knownwrong.cli import SITE, fixed_in

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/alpalbayrak91-boop/knownwrong"
TARBALL = f"{REPO}/archive/refs/heads/main.tar.gz"
E = html.escape

CSS = """
:root{--bg:#fff;--ink:#191919;--soft:#666;--line:#e3e3e3;--panel:#f6f6f6;--bad:#dc3c3d;--rest:#c9c9c9;--link:#1a56b0}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;--panel:#222;--rest:#555;--link:#8ab4f8}}
*{box-sizing:border-box}body{margin:0 auto;padding:2rem 1.25rem 4rem;max-width:60rem;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}a{color:var(--link)}h1{font-size:1.6rem;line-height:1.25;margin:.4rem 0 1rem}
h2{font-size:1.1rem;margin:2rem 0 .6rem}code,pre{font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
pre{background:var(--panel);padding:.8rem 1rem;overflow-x:auto;border-radius:6px}nav,.soft{color:var(--soft)}nav a{color:inherit}
table{border-collapse:collapse;width:100%}th,td{text-align:left;vertical-align:top;padding:.45rem .7rem .45rem 0;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--soft);font-size:.85rem}.num{font-variant-numeric:tabular-nums;white-space:nowrap}.scroll{overflow-x:auto}
dl{display:grid;grid-template-columns:max-content 1fr;gap:.4rem 1.2rem}dt{color:var(--soft)}dd{margin:0}
.strip{display:flex;align-items:flex-end;gap:2px;height:28px;margin:.4rem 0 .3rem}.strip i{flex:1 1 0;min-width:1px;height:9px;
background:var(--rest);border-radius:2px 2px 0 0}.strip .w{height:28px;background:var(--bad)}.strip .u{height:3px;background:var(--line)}
.ends{display:flex;justify-content:space-between;font-size:.85rem;color:var(--soft)}.wrong{color:var(--bad);font-weight:600}.out{white-space:pre-wrap}
input,select{font:inherit;padding:.4rem .6rem;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
.bar{display:flex;gap:.6rem;flex-wrap:wrap;margin:1rem 0}.bar input{flex:1 1 16rem}@media (max-width:40rem){dl{grid-template-columns:1fr;gap:.1rem}dd{margin-bottom:.7rem}}
"""


def page(title: str, body: str, description: str, depth: int = 0) -> str:
    up = "../" * depth or "./"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)}</title><meta name="description" content="{E(description)}"><link rel="stylesheet" href="{up}style.css">
<link rel="alternate" type="application/atom+xml" href="{up}feed.xml" title="New advisories"></head><body>
<nav><a href="{up}">knownwrong</a> · <a href="{REPO}">source</a> · <a href="{REPO}/blob/main/CONTRIBUTING.md">rules and corrections</a></nav>
{body}
</body></html>
"""


def span(m: dict) -> str:
    return m["first_affected"] if m["first_affected"] == m["last_affected"] else f"{m['first_affected']} – {m['last_affected']}"


def strip(m: dict) -> str:
    """One bar per release. Tall and red: wrong. Short: right. A hairline: could not be tested."""
    cls = {"affected": "w", "partial": "w", "fixed": "", "raises": ""}
    word = {"affected": "wrong", "partial": "wrong in some cases", "fixed": "right", "raises": "raises an error instead", "missing": "function not available",
            "imprecise": "behaves differently, not covered", "noenv": "does not install", "broken": "could not be tested"}
    cells = "".join(f'<i class="{cls.get(r["verdict"], "u")}" title="{E(v)}: {word[r["verdict"]]}"></i>'
                    for v, r in m["releases"].items())
    n = sum(r["verdict"] in ("affected", "partial") for r in m["releases"].values())
    first, *_, last = m["releases"]
    width = max(16 * len(m["releases"]), 420)
    return (f'<div style="max-width:{width}px"><div class="strip" role="img" aria-label="{n} of {len(m["releases"])} releases return wrong results, '
            f'{E(span(m))}">{cells}</div><div class="ends"><span>{E(first)}</span>'
            f"<span>{n} of {len(m['releases'])} releases are affected (tall bars)</span><span>{E(last)}</span></div></div>")


def tested_block(a: model.Advisory) -> str:
    """What the example prints on both releases, and how the condition did on random inputs."""
    t = a.tested
    if not t or a.open_problems:
        return ('<p class="soft">The condition and the workaround on this page are prose that has not been tested on random inputs yet. '
                "Rely on the upstream report.</p>")
    on, fixed = t["affected"], t.get("fixed")
    out = ""
    if on.get("example"):
        cols = [(on["version"], "wrong", on["example"]["output"])]
        cols += [(fixed["version"], "", fixed["example"]["output"])] if fixed and fixed.get("example") else []
        out += (f"<h2>Example</h2><pre>{E((a.path / 'example.py').read_text().strip())}</pre><div class=\"scroll\"><table><tr>"
                + "".join(f"<th>prints with {E(a.package)} {E(v)}</th>" for v, _, _ in cols) + "</tr><tr>"
                + "".join(f'<td><code class="out {c}">{E(o.strip())}</code></td>' for _, c, o in cols) + "</tr></table></div>")
    c = on["rule"]["condition"]
    inside, outside = c["applies"], c["other"]
    n_in, n_out = sum(inside.values()), sum(outside.values())
    text = (f"{on['rule']['tested']} different random calls on {E(a.package)} {E(on['version'])}: {inside.get('wrong', 0)} of the {n_in} "
            f"that meet the condition returned a wrong value, and {outside.get('right', 0)} of the {n_out} that do not were right.")
    if fixed:
        right = sum(g.get("right", 0) for g in fixed["rule"]["condition"].values())
        text += f" On {E(fixed['version'])}, {right} of {fixed['rule']['tested']} were right."
    if around := on["rule"]["workaround"]:
        text += f" The workaround gave the right value in {around.get('right', 0)} of {sum(around.values())} calls that meet the condition."
    if a.limits:
        text += f" Not covered by this test: {E(a.limits)}"
    if "def same(" in (a.path / "cases.py").read_text():
        text += ' Values are compared with a tolerance of its own, see <code>same()</code> in <a href="cases.py">cases.py</a>.'
    return out + f'<h2>Is the condition exact?</h2><p>{text}</p><p class="soft">The condition as code: <a href="rule.py">rule.py</a>.</p>'


def advisory_page(a: model.Advisory) -> str:
    m = a.measured
    rows = "".join(
        f"<tr><td>{E(c['name'])}</td><td>{'meets the condition' if c['trigger'] else 'near miss'}</td>"
        f"<td><code{' class=wrong' if c['outcome'] == 'wrong' else ''}>{E(c['observed'])}</code></td>"
        f"<td><code>{E(c.get('expected', ''))}</code></td></tr>" for c in m["example"])
    fixed = E(fixed_in(a).removeprefix("in "))
    tier_note = "verified core" if a.verified else "unverified (not yet re-audited)"
    facts = [
        ("Status", tier_note),
        ("Rule (from code)", f"<code>{E(describe.code_applies(a))}</code>"),
        ("When", E(a.condition) + (f" {E(a.right_by_chance)}" if a.right_by_chance else "")),
        ("Effect", E(a.consequence)),
        ("Fixed in", fixed),
    ]
    if code_fix := describe.code_workaround(a):
        facts.append(("Code fix", f"<code>{E(code_fix)}</code>"))
    if a.workaround:
        facts.append(("On an affected release", E(a.workaround)))
    if a.symbols:
        facts.append(("Functions", ", ".join(f"<code>{E(s)}</code>" for s in a.symbols)))
    links = [f'<a href="{E(a.issue)}">report</a>'] + [f'<a href="{E(u)}">fix</a>' for u in a.fixes]
    links += ['<a href="cases.py">cases.py</a>', '<a href="osv.json">OSV record</a>']
    links += [f'<a href="{E(m["run"])}">measurement log</a>'] if m["run"].startswith("http") else []
    gone = f'<p class="wrong">Withdrawn on {E(a.withdrawn[:10])}: {E(a.withdrawn_reason)}</p>' if a.withdrawn else ""
    return page(f"{a.id}: {a.title}", f"""
<h1>{E(a.title)}</h1>{gone}<p class="soft">{a.id} · {E(a.package)} · {tier_note} · reported {a.reported} · fixed {a.fixed}</p>
<dl>{''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in facts)}</dl>
{tested_block(a)}
<h2>Which releases are wrong</h2>{strip(m)}
<h2>Evidence on {E(a.package)} {E(m.get('example_release', m['last_affected']))}</h2>
<div class="scroll"><table><tr><th>Case</th><th></th><th>Returned</th><th>Correct</th></tr>{rows}</table></div>
<p class="soft">The correct values are computed with the Python standard library only.</p>
<p>{' · '.join(links)}</p><pre>uvx --from {TARBALL} knownwrong run {a.id}</pre>""", a.title, 1)


def index_page(items: list[model.Advisory], gone: list[model.Advisory]) -> str:
    has_v = any(a.verified for a in items)
    n_v = sum(a.verified for a in items)
    rows = "".join(
        f'<tr data-p="{E(a.package)}" data-v="{"1" if a.verified or not has_v else "0"}">'
        f'<td class="num"><a href="{a.id}/">{a.id}</a></td><td>{E(a.package)}</td>'
        f'<td>{E(a.title)}{"" if (a.verified or not has_v) else " <span class=soft>(unverified)</span>"}</td>'
        f'<td class="num">{E(span(a.measured))}</td>'
        f'<td class="num">{E(a.measured["first_fixed"] or "unreleased")}</td></tr>'
        for a in reversed(items)
    )
    options = "".join(f"<option>{E(p)}</option>" for p in sorted({a.package for a in items}))
    tier_sel = (
        f'<select id="v" aria-label="Tier"><option value="1">Verified core ({n_v})</option>'
        f'<option value="">All measured ({len(items)})</option></select>'
        if has_v else ""
    )
    withdrawn = ("<h2>Withdrawn</h2><ul>" + "".join(f'<li><a href="{a.id}/">{a.id}</a> {E(a.title)}: {E(a.withdrawn_reason)}</li>' for a in gone)
                 + "</ul>") if gone else ""
    releases = sum(len(a.measured["releases"]) for a in items)
    lead = (f"{n_v} verified core defects (plus {len(items) - n_v} unverified entries)" if has_v else f"{len(items)} defects")
    return page("knownwrong: known wrong results in scientific Python packages", f"""
<h1>Released packages that returned a wrong number without an error</h1>
<p>{lead}, all acknowledged and fixed by the maintainers. For each one: the condition and workaround as tested code,
evidence that runs, and the affected releases as measured, not as remembered. {releases:,} release checks so far, all in public logs.</p>
<pre>uvx --from {TARBALL} knownwrong check .   # which of these does my code call, in the versions I have?</pre>
<div class="bar"><input id="q" type="search" placeholder="Search functions, effects, packages" aria-label="Search">
<select id="p" aria-label="Package"><option value="">All packages</option>{options}</select>{tier_sel}</div>
<div class="scroll"><table id="t"><thead><tr><th>Id</th><th>Package</th><th>What comes out wrong</th><th>Affected</th><th>Fixed in</th></tr></thead>
<tbody>{rows}</tbody></table></div>
{withdrawn}
<p class="soft">Being listed is not a verdict on a package. These are the packages whose maintainers keep a public record and fix what they
find. No entry does not mean that a result is right.</p>
<script>const q=document.getElementById("q"),p=document.getElementById("p"),v=document.getElementById("v"),r=[...document.querySelectorAll("#t tbody tr")];
const f=()=>{{const s=q.value.toLowerCase().split(/\\s+/);r.forEach(x=>x.hidden=(v&&v.value&&x.dataset.v!==v.value)||(p.value&&x.dataset.p!==p.value)||!s.every(w=>x.textContent.toLowerCase().includes(w)))}};
q.oninput=f;p.onchange=f;if(v)v.onchange=f;f();</script>""", "Known wrong results in scientific Python packages, with evidence that runs.")


def feed(items: list[model.Advisory]) -> str:
    core = [a for a in items if a.verified] or items
    entries = "".join(f'<entry><id>{SITE}/{a.id}</id><title>{E(a.id)} {E(a.package)}: {E(a.title)}</title><link href="{SITE}/{a.id}/"/>'
                      f"<updated>{a.fixed}T00:00:00Z</updated><summary>{E(describe.code_applies(a))}</summary></entry>" for a in reversed(core[-50:]))
    newest = max(a.fixed for a in core)
    return (f'<?xml version="1.0" encoding="utf-8"?><feed xmlns="http://www.w3.org/2005/Atom"><id>{SITE}/</id><title>knownwrong</title>'
            f'<updated>{newest}T00:00:00Z</updated><author><name>knownwrong</name></author><link rel="self" href="{SITE}/feed.xml"/>{entries}</feed>')


def main(out: Path) -> None:
    every = [a for a in model.load_all(ROOT / "advisories") if a.affected_versions()]
    items, gone = [a for a in every if not a.withdrawn], [a for a in every if a.withdrawn]
    core = [a for a in items if a.verified] or items
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    records = []
    for a in every:
        d = out / a.id
        d.mkdir()
        (d / "index.html").write_text(advisory_page(a))
        for f in ("cases.py", "rule.py", "example.py"):
            if (a.path / f).exists():
                shutil.copy(a.path / f, d / f)
        records.append(osv.to_osv(a, SITE))
        (d / "osv.json").write_text(json.dumps(records[-1], indent=1))
    (out / "index.html").write_text(index_page(items, gone))
    (out / "style.css").write_text(CSS)
    (out / "feed.xml").write_text(feed(items))
    (out / "osv.json").write_text(json.dumps(records))
    (out / "llms.txt").write_text(
        "# knownwrong\n\nReleased scientific Python packages that returned a wrong value without an error.\n"
        f"All records in OSV format: {SITE}/osv.json\nOne record: {SITE}/KWR-2026-0001/osv.json\n\n"
        + "".join(f"- {a.id} {a.package} {span(a.measured)} ({', '.join(a.symbols) or 'see text'}): {a.title}\n"
                  for a in sorted(core, key=lambda a: (a.package, Version(a.measured["last_affected"])))))
    (out / ".nojekyll").write_text("")
    print(f"{len(items)} advisories in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "site/_build"))
