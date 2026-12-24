// Serves the drawing page to the iPad, keeps every stroke it reports, and lets the Mac clear the page.
//   node ipad/server.js [port] [strokes.jsonl]      then on the iPad: http://<this Mac's address>:<port>/
// Only for the home network: no accounts, nothing but the page and its strokes.
//   GET /            the page               GET /state, POST /state    what it shows, e.g. {"clear": 3}
//   POST /ev         {"events": [...]}      GET /events?since=N        all events from number N on
const http = require("http"), fs = require("fs"), path = require("path");
const port = Number(process.argv[2] || 8766);
const file = process.argv[3] || path.join(__dirname, "..", "runs", "ipad", "strokes.jsonl");
fs.mkdirSync(path.dirname(file), { recursive: true });
const log = fs.createWriteStream(file, { flags: "a" });
let state = { clear: 0, width: 1.2, paper: "#c8c8c8" };
const events = [];
const read = (req) => new Promise((done) => {
  let d = "";
  req.on("data", (c) => { d += c; if (d.length > 5e6) req.destroy(); });
  req.on("end", () => { try { done(JSON.parse(d || "{}")); } catch { done({}); } });
});
const send = (res, obj, type = "application/json") => {
  res.writeHead(200, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(Buffer.isBuffer(obj) ? obj : JSON.stringify(obj));
};
http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");
  if (url.pathname === "/" && req.method === "GET") return send(res, fs.readFileSync(path.join(__dirname, "index.html")), "text/html; charset=utf-8");
  if (url.pathname === "/state") {
    if (req.method === "POST") state = { ...state, ...(await read(req)) };
    return send(res, state);
  }
  if (url.pathname === "/ev" && req.method === "POST") {
    for (const e of (await read(req)).events || []) {
      const x = { n: events.length, recv: Date.now(), ...e };
      events.push(x); log.write(JSON.stringify(x) + "\n");
    }
    return send(res, { ok: true });
  }
  if (url.pathname === "/events") return send(res, { next: events.length, events: events.slice(Number(url.searchParams.get("since") || 0)) });
  res.writeHead(404); res.end();
}).listen(port, "0.0.0.0", () => console.log(`drawing page on port ${port}, strokes -> ${file}`));
