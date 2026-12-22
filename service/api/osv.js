// A read-only OSV endpoint over the advisories, so that audit tools people already have can use them:
//
//   uv audit --service-url https://<host>
//   pip-audit --vulnerability-service osv --osv-url https://<host>/v1/query
//
// index.json maps package -> version -> advisory ids, for exactly the released versions that were measured
// (or lie between two affected measurements). Nothing about the request is stored.
import index from "../index.json" with { type: "json" };
import records from "../records.json" with { type: "json" };

const byId = new Map(records.map((r) => [r.id, r]));
const canonical = (name) => String(name ?? "").toLowerCase().replace(/[-_.]+/g, "-");

function lookup(q) {
  let name = q?.package?.name, version = q?.version, eco = q?.package?.ecosystem;
  const purl = q?.package?.purl?.match(/^pkg:pypi\/([^@]+)(?:@(.+))?$/i);
  if (purl) [name, version, eco] = [decodeURIComponent(purl[1]), purl[2] ?? version, "PyPI"];
  if (eco && eco !== "PyPI") return [];
  const p = index[canonical(name)];
  return p && Object.hasOwn(p, version) ? p[version].map((id) => byId.get(id)) : [];
}

export default function handler(req, res) {
  const path = new URL(req.url, "http://x").pathname.replace(/\/+$/, "");
  res.setHeader("access-control-allow-origin", "*");
  const vuln = path.match(/\/v1\/vulns\/(KWR-\d{4}-\d{4,})$/);
  if (req.method === "GET" && vuln) {
    const r = byId.get(vuln[1]);
    res.setHeader("cache-control", "public, s-maxage=3600");
    return r ? res.status(200).json(r) : res.status(404).json({ code: 5, message: "unknown advisory" });
  }
  if (req.method === "POST" && path.endsWith("/v1/query")) {
    const vulns = lookup(body(req));
    return res.status(200).json(vulns.length ? { vulns } : {});
  }
  if (req.method === "POST" && path.endsWith("/v1/querybatch")) {
    const queries = body(req)?.queries;
    if (!Array.isArray(queries) || queries.length > 1000) return res.status(400).json({ code: 3, message: "bad queries" });
    return res.status(200).json({
      results: queries.map((q) => {
        const vulns = lookup(q).map(({ id, modified }) => ({ id, modified }));
        return vulns.length ? { vulns } : {};
      }),
    });
  }
  return res.status(404).json({ code: 5, message: "see https://github.com/alpalbayrak91-boop/knownwrong" });
}

function body(req) {                 // pip-audit sends JSON without a content type
  if (req.body && typeof req.body === "object" && !Buffer.isBuffer(req.body)) return req.body;
  try { return JSON.parse(String(req.body ?? "{}")); } catch { return {}; }
}
