// Serves the drawing page to the iPad, keeps every stroke it reports, and lets the Mac clear the page.
//   node ipad/server.js [port] [strokes.jsonl]      then on the iPad: http://<this Mac's address>:<port>/
// Only for the home network: no accounts, so anyone on it can open the page and the sketches.
//   GET /            the page               GET /state, POST /state    what it shows, e.g. {"clear": 3}
//   POST /ev         {"page": id, "events": [...]}      GET /events?since=N        all events from number N on
//   GET /pads        the pages that asked for /state?page=id lately, and how many ms ago: is the iPad still there?
// Sketches: everything drawn between two clearings is one sketch, saved after every line in sketches/<id>.json and .svg
// beside strokes.jsonl. Erased lines stay in it, so the replay shows them too.
//   GET /gallery     all sketches           GET /sketches, /sketches/<id>.json, /sketches/<id>.svg
//   GET /sheet       the lines on the page now (for a page that was reloaded)
//   POST /erase      empty page, by a person: refused while the arm draws      POST /delete {"id": id}   to sketches/deleted/
// A program that uses the arm says so with POST /state {"clear": n, "name": "circle", "arm": true} and ends with {"arm": false}.
const http = require("http"), fs = require("fs"), path = require("path");
const port = Number(process.argv[2] || 8766);
const file = process.argv[3] || path.join(__dirname, "..", "runs", "ipad", "strokes.jsonl");
const dir = path.join(path.dirname(file), "sketches"), kept = path.join(path.dirname(file), "state.json");
fs.mkdirSync(dir, { recursive: true });
const log = fs.createWriteStream(file, { flags: "a" });
let state = { clear: 0, width: 1.2, paper: "#c8c8c8", name: "" }, armAt = 0;       // armAt: when a program with the arm was last heard, 0 = none
try { state = { ...state, ...JSON.parse(fs.readFileSync(kept)) }; } catch {}
const busy = () => Date.now() - armAt < 30000;
const shown = () => ({ ...state, busy: busy() });
const change = (s) => { state = { ...state, ...s }; fs.writeFileSync(kept, JSON.stringify(state)); };
const events = [], pads = new Map(), last = new Map();   // last: the newest event number of each page, so a repeated post counts once

// -- sketches
const sketches = new Map();                              // id -> { id, clear, by, name, started, changed, columns, items }
for (const f of fs.readdirSync(dir)) if (f.endsWith(".json")) try { const s = JSON.parse(fs.readFileSync(path.join(dir, f))); if (s.items) sketches.set(s.id, s); } catch {}
const sheet = (clear) => [...sketches.values()].filter((s) => s.clear === clear).pop();
const inside = (p) => p[0] >= 0 && p[0] <= 1 && p[1] >= 0 && p[1] <= 1;
function left(s) {                                       // the lines that were not erased
  const off = new Set();
  for (const i of s.items) for (const id of i.ids || []) i.op === "erase" ? off.add(id) : off.delete(id);
  return s.items.filter((i) => i.op === "stroke" && !off.has(i.id));
}
const length = (p) => p.slice(1).reduce((d, b, i) => d + Math.hypot(b[0] - p[i][0], b[1] - p[i][1]) * 120, 0);
function svg(s) {
  const r = (v) => Math.round(v * 12000) / 100, out = [];
  for (const { points: p } of left(s)) {
    if (p.every((q) => q[3] === p[0][3])) out.push(`<path stroke-width="${p[0][3]}" d="M${p.map((q) => r(q[0]) + " " + r(q[1])).join("L")}${p.length < 2 ? "h.01" : ""}"/>`);
    else for (let i = 1; i < p.length; i++) out.push(`<path stroke-width="${p[i][3]}" d="M${r(p[i - 1][0])} ${r(p[i - 1][1])}L${r(p[i][0])} ${r(p[i][1])}"/>`);
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120mm" height="120mm"><g fill="none" stroke="#111" stroke-linecap="round" stroke-linejoin="round">${out.join("")}</g></svg>`;
}
function record(e, page) {
  let s = sheet(e.clear);
  if (e.type === "stroke") {
    if (!e.points?.some(inside)) return;
    if (!s) {
      const t = new Date(), two = (v) => String(v).padStart(2, "0");
      const id = `${t.getFullYear()}${two(t.getMonth() + 1)}${two(t.getDate())}-${two(t.getHours())}${two(t.getMinutes())}${two(t.getSeconds())}-${e.clear}`;
      const name = e.clear === state.clear ? state.name : "";
      s = { id, clear: e.clear, by: name ? "arm" : "hand", name, started: Date.now(), columns: e.columns, items: [] };
      sketches.set(id, s);
    }
    s.items.push({ op: "stroke", id: e.id ?? `${page}-${e.seq}`, t: Date.now(), kind: e.kind, points: e.points });
  } else if (s) s.items.push({ op: e.type, t: Date.now(), ids: e.ids });
  else return;
  s.changed = Date.now();
  fs.writeFileSync(path.join(dir, s.id + ".json"), JSON.stringify(s)); fs.writeFileSync(path.join(dir, s.id + ".svg"), svg(s));
}
const about = (s) => ({ id: s.id, by: s.by, name: s.name, started: s.started, changed: s.changed, lines: left(s).length, now: s.clear === state.clear,
  mm: Math.round(s.items.reduce((d, i) => d + (i.points ? length(i.points) : 0), 0)) });

const read = (req) => new Promise((done) => {
  let d = "";
  req.on("data", (c) => { d += c; if (d.length > 5e7) req.destroy(); });
  req.on("end", () => { try { done(JSON.parse(d || "{}")); } catch { done({}); } });
});
const send = (res, obj, type = "application/json", code = 200) => {
  res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(Buffer.isBuffer(obj) || type !== "application/json" ? obj : JSON.stringify(obj));
};
const html = (res, name) => send(res, fs.readFileSync(path.join(__dirname, name)), "text/html; charset=utf-8");
http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x"), at = url.pathname, posted = req.method === "POST";
  if (at === "/" && !posted) return html(res, "index.html");
  if (at === "/gallery" && !posted) return html(res, "gallery.html");
  if (at === "/state") {
    if (posted) {
      const { arm, busy: _, ...s } = await read(req);
      if (arm !== undefined) armAt = arm ? Date.now() : 0;
      change(s.clear !== undefined && s.name === undefined ? { ...s, name: "" } : s);
    }
    const page = url.searchParams.get("page");
    if (page) pads.set(page, { at: Date.now(), ready: url.searchParams.get("ready") === "1", visible: url.searchParams.get("visible") === "1", w: Number(url.searchParams.get("w")), h: Number(url.searchParams.get("h")) });
    return send(res, shown());
  }
  if (at === "/ev" && posted) {
    const got = await read(req);
    if (!Array.isArray(got.events)) { res.writeHead(400); return res.end(); }
    for (const e of got.events) {
      if (got.page && e.seq !== undefined) {
        if (e.seq <= (last.get(got.page) ?? -1)) continue;
        last.set(got.page, e.seq);
      }
      const x = { n: events.length, recv: Date.now(), ...e };
      events.push(x); log.write(JSON.stringify(x) + "\n");
      if (["stroke", "erase", "restore"].includes(e.type)) try { record(e, got.page); } catch (err) { console.log("sketch not saved:", err.message); }
    }
    return send(res, { ok: true });
  }
  if (at === "/pads") {
    const now = Date.now();
    if (busy()) armAt = now;
    for (const [k, v] of pads) if (now - v.at > 60000) pads.delete(k);
    return send(res, [...pads].map(([page, v]) => ({ page, age_ms: now - v.at, ready: v.ready, visible: v.visible, w: v.w, h: v.h })));
  }
  if (at === "/events") {
    if (busy()) armAt = Date.now();
    return send(res, { next: events.length, events: events.slice(Number(url.searchParams.get("since") || 0)) });
  }
  if (at === "/sheet") { const s = sheet(state.clear); return send(res, { clear: state.clear, strokes: s ? left(s).map(({ id, points }) => ({ id, points })) : [] }); }
  if (at === "/erase" && posted) {
    if (busy()) return send(res, { error: "the arm is drawing" }, undefined, 409);
    change({ clear: state.clear + 1, name: "" });
    return send(res, shown());
  }
  if (at === "/sketches") return send(res, [...sketches.values()].map(about).filter((s) => s.mm >= 3).sort((a, b) => b.started - a.started));      // not the arm's taps
  if (at === "/delete" && posted) {
    const s = sketches.get((await read(req)).id);
    if (!s) return send(res, { error: "no such sketch" }, undefined, 404);
    if (s.clear === state.clear) return send(res, { error: "it is on the page now: erase the page first" }, undefined, 409);
    fs.mkdirSync(path.join(dir, "deleted"), { recursive: true });
    for (const x of [".json", ".svg"]) try { fs.renameSync(path.join(dir, s.id + x), path.join(dir, "deleted", s.id + x)); } catch {}
    sketches.delete(s.id);
    return send(res, { ok: true });
  }
  const m = at.match(/^\/sketches\/([\w-]+)\.(json|svg)$/), s = m && sketches.get(m[1]);
  if (s) return m[2] === "json" ? send(res, s) : send(res, svg(s), "image/svg+xml");
  res.writeHead(404); res.end();
}).listen(port, "0.0.0.0", () => console.log(`drawing page on port ${port}, strokes -> ${file}, sketches -> ${dir}`));
