// node service/dev.mjs [port] : run the endpoint locally
import http from "node:http";
import handler from "./api/osv.js";
http.createServer((req, res) => {
  const chunks = [];
  req.on("data", (c) => chunks.push(c)).on("end", () => {
    req.body = Buffer.concat(chunks).toString();
    res.status = (c) => ((res.statusCode = c), res);
    res.json = (o) => { res.setHeader("content-type", "application/json"); res.end(JSON.stringify(o)); };
    handler(req, res);
  });
}).listen(Number(process.argv[2] ?? 8787), "127.0.0.1");
