// Serves the drawing page to the iPad, keeps every stroke it reports, and lets the Mac clear the page.
//   node ipad/server.js [port] [strokes.jsonl]      then on the iPad: http://<this Mac's address>:<port>/
// Only for the home network: no accounts, nothing but the page and its strokes.
//   GET /            the page               GET /state, POST /state    what it shows, e.g. {"clear": 3}
//   POST /ev         {"page": id, "events": [...]}      GET /events?since=N        all events from number N on
//   GET /pads        the pages that asked for /state?page=id lately, and how many ms ago: is the iPad still there?
const http = require("http"), fs = require("fs"), path = require("path");
const port = Number(process.argv[2] || 8766);
const file = process.argv[3] || path.join(__dirname, "..", "runs", "ipad", "strokes.jsonl");
fs.mkdirSync(path.dirname(file), { recursive: true });
const log = fs.createWriteStream(file, { flags: "a" });
let state = { clear: 0, width: 1.2, paper: "#c8c8c8" };
const events = [], pads = new Map(), last = new Map();   // last: the newest event number of each page, so a repeated post counts once
const read = (req) => new Promise((done) => {
  let d = "";
  req.on("data", (c) => { d += c; if (d.length > 5e7) req.destroy(); });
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
    const page = url.searchParams.get("page");
    if (page) pads.set(page, { at: Date.now(), ready: url.searchParams.get("ready") === "1", visible: url.searchParams.get("visible") === "1", w: Number(url.searchParams.get("w")), h: Number(url.searchParams.get("h")) });
    return send(res, state);
  }
  if (url.pathname === "/ev" && req.method === "POST") {
    const got = await read(req);
    if (!Array.isArray(got.events)) { res.writeHead(400); return res.end(); }
    for (const e of got.events) {
      if (got.page && e.seq !== undefined) {
        if (e.seq <= (last.get(got.page) ?? -1)) continue;
        last.set(got.page, e.seq);
      }
      const x = { n: events.length, recv: Date.now(), ...e };
      events.push(x); log.write(JSON.stringify(x) + "\n");
    }
    return send(res, { ok: true });
  }
  if (url.pathname === "/pads") {
    const now = Date.now();
    for (const [k, v] of pads) if (now - v.at > 60000) pads.delete(k);
    return send(res, [...pads].map(([page, v]) => ({ page, age_ms: now - v.at, ready: v.ready, visible: v.visible, w: v.w, h: v.h })));
  }
  if (url.pathname === "/events") return send(res, { next: events.length, events: events.slice(Number(url.searchParams.get("since") || 0)) });
  res.writeHead(404); res.end();
}).listen(port, "0.0.0.0", () => console.log(`drawing page on port ${port}, strokes -> ${file}`));
