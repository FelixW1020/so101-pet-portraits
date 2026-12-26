// The page that shows what is going on: the drawing as it grows, the cameras, and updates.
//   node live/server.js [port]          then http://localhost:8770 on this Mac. Nobody else can open it: the cameras show a private room.
//   node live/post.js "Title" "One to three sentences." [docs/img/picture.png]      adds an update; an open page shows it within seconds
// A camera is opened when somebody looks at it and closed 3 s after the last look. It needs ffmpeg.
//   GET /now                  the newest request with its strokes, the iPad's page, whether the arm draws
//   GET /camera/table.jpg?after=N    the first picture newer than number N (its own number is in the header X-Number); also gripper.jpg
//   GET /voice, POST /voice {"do": "warm" | "listen" | "stop" | "another"}      speech/voice.py: the Mac's microphone, one sentence, a drawing
// The drawing comes from ipad/server.js (port 8766) and runs/speech/said/, both only read.
const http = require("http"), fs = require("fs"), path = require("path"), { spawn } = require("child_process");
const port = Number(process.argv[2] || 8770), root = path.join(__dirname, ".."), said = path.join(root, "runs", "speech", "said");
const pad = "http://127.0.0.1:" + (process.env.IPAD_PORT || 8766);

// -- cameras
const NAMES = { table: process.env.TABLE_CAMERA || "Astra Pro HD Camera", gripper: process.env.GRIPPER_CAMERA || "USB2.0_CAM1" }, cams = {};
function camera(which) {
  const c = cams[which] ||= { n: 0, jpg: null, seen: 0, waiting: [], run: null, error: "" };
  c.seen = Date.now();
  if (c.run) return c;
  c.jpg = null; c.error = "";
  const run = c.run = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-framerate", "30", "-video_size", "1280x720", "-i", NAMES[which] + ":none",
    "-an", "-vf", "fps=15", "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "4", "-f", "image2pipe", "-"], { stdio: ["ignore", "pipe", "pipe"] });
  let rest = Buffer.alloc(0);
  run.stdout.on("data", (d) => {
    if (c.run !== run) return;                                                 // closed a moment ago
    rest = Buffer.concat([rest, d]);
    for (let end; (end = rest.indexOf("\xff\xd9", 0, "latin1")) >= 0; rest = rest.subarray(end + 2)) {
      c.jpg = Buffer.from(rest.subarray(0, end + 2)); c.n++;
      for (const go of c.waiting.splice(0)) go();
    }
  });
  run.stderr.on("data", (d) => { c.error = (c.error + d).slice(-400); });
  const over = (why) => { if (c.run === run) { c.run = null; c.jpg = null; c.error ||= why; for (const go of c.waiting.splice(0)) go(); } };
  run.on("error", (e) => over(e.message)); run.on("close", () => over("the camera stopped"));
  return c;
}
setInterval(() => { for (const c of Object.values(cams)) if (c.run && Date.now() - c.seen > 3000) { const run = c.run; c.run = c.jpg = null; run.kill("SIGKILL"); } }, 500);
const stop = () => { for (const c of Object.values(cams)) c.run?.kill("SIGKILL"); ears?.kill(); process.exit(); };
process.on("SIGINT", stop); process.on("SIGTERM", stop);

// -- the voice
let ears = null, voice = { phase: "off" };
function tell(what) {
  if (!ears) {
    const dir = path.join(root, "speech"), run = ears = spawn(path.join(dir, ".venv", "bin", "python"), ["-u", "voice.py"], { cwd: dir, env: { ...process.env, HF_HUB_OFFLINE: "1" } });
    let rest = "", wrong = "";
    run.stdout.on("data", (d) => { const l = (rest + d).split("\n"); rest = l.pop(); for (const x of l) if (x.startsWith("{")) try { const v = JSON.parse(x); if (v.phase !== "ready" || voice.phase === "off") voice = v; } catch {} });
    run.stderr.on("data", (d) => { wrong = (wrong + d).slice(-600); });
    const over = (why) => { if (ears === run) { ears = null; voice = ["opening", "listening", "thinking"].includes(voice.phase) ? { phase: "error", error: why } : { phase: "off" }; } };
    run.on("error", (e) => over(e.message)); run.on("close", () => over(wrong.trim().split("\n").pop() || "it ended")); run.stdin.on("error", () => {});
  }
  if (what === "listen") voice = { phase: "opening" };
  ears.stdin.write(what + "\n");
}

// -- the drawing
const r = (v) => Math.round(v * 12000) / 100;                                  // page fractions -> mm
function curves(file) {                                                        // strokes.npy: float32, strokes x 4 points x (x, y)
  const b = fs.readFileSync(file), at = 10 + b.readUInt16LE(8), head = b.toString("latin1", 10, at);
  if (!head.includes("'<f4'") || !/\(\d+, 4, 2\)/.test(head) || head.includes("'fortran_order': True")) return [];
  const v = new Float32Array(b.buffer.slice(b.byteOffset + at, b.byteOffset + b.length)), out = [];
  for (let i = 0; i + 8 <= v.length; i += 8) { const p = [...v.subarray(i, i + 8)].map(r); out.push(`M${p[0]} ${p[1]}C${p.slice(2).join(" ")}`); }
  return out;
}
let newest = { dir: "", request: null };
function request() {
  let dir = "";
  const age = (d) => { try { return fs.statSync(path.join(said, d, "strokes.npy")).mtimeMs; } catch { return 0; } };
  try { dir = fs.readdirSync(said).filter((d) => /^\d{4}_\d{6}$/.test(d) && age(d)).sort((a, b) => age(a) - age(b)).pop() || ""; } catch {}
  if (!dir) return null;
  const f = path.join(said, dir, "strokes.npy"), at = fs.statSync(f).mtimeMs, key = dir + at;      // "another" replaces the strokes in the same folder
  if (newest.dir !== key) try { newest = { dir: key, request: { id: key, text: JSON.parse(fs.readFileSync(path.join(said, dir, "request.json"))).text, at, lines: curves(f) } }; } catch { return newest.request; }
  return newest.request;
}
const ask = async (at) => { try { return await (await fetch(pad + at, { signal: AbortSignal.timeout(800) })).json(); } catch { return null; } };
async function now() {
  const [state, sheet, list, pads] = await Promise.all(["/state", "/sheet", "/sketches", "/pads"].map(ask)), on = list?.find((s) => s.now);
  const lines = (sheet?.strokes || []).filter((s) => s.points.some((p) => p[0] >= 0 && p[0] <= 1 && p[1] >= 0 && p[1] <= 1));
  return { request: request(), arm: !!state?.busy, ipad: !!pads?.some((p) => p.age_ms < 5000),
    page: lines.length ? { id: on?.id || "page", name: state?.name || on?.name || "", at: on?.started || 0, lines: lines.map((s) => "M" + s.points.map((p) => r(p[0]) + " " + r(p[1])).join("L") + (s.points.length < 2 ? "h.01" : "")) } : null };
}

const TYPES = { ".html": "text/html; charset=utf-8", ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4" };
http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x"), at = url.pathname;
  const send = (code, body, type = "application/json", more = {}) => { res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store", ...more }); res.end(body); };
  // only this page may ask: not another website open in the same browser
  if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(req.headers.host || "") || (req.method !== "GET" && at !== "/voice")) return send(403, "");
  const own = ["same-origin", "none", undefined].includes(req.headers["sec-fetch-site"]);
  if (at === "/") return send(302, "", "text/plain", { Location: "/live/" });
  if (at === "/voice") {
    if (!own) return send(403, "");
    if (req.method === "POST") {                                                // it opens the microphone: only a click on this very page may ask
      if ((req.headers["sec-fetch-site"] || (req.headers.origin === "http://" + req.headers.host ? "same-origin" : "")) !== "same-origin") return send(403, "");
      let d = ""; for await (const x of req) if ((d += x).length > 200) return send(400, "");
      let what = ""; try { what = JSON.parse(d).do; } catch {}
      if (!["warm", "listen", "stop", "another"].includes(what) || (what === "listen" && ["opening", "listening", "thinking"].includes(voice.phase))) return send(409, "");
      if ((what === "listen" || what === "another") && (await ask("/state"))?.busy) return send(409, "");      // the arm is drawing the request on show
      if (what !== "stop" || ears) tell(what);
    }
    return send(200, JSON.stringify(voice));
  }
  if (at === "/now") return own ? send(200, JSON.stringify(await now())) : send(403, "");
  const m = at.match(/^\/camera\/(table|gripper)\.jpg$/);
  if (m) {
    if (!own) return send(403, "");
    const c = camera(m[1]), after = Number(url.searchParams.get("after") || 0);
    if (!c.jpg || c.n <= after) await new Promise((go) => { c.waiting.push(go); setTimeout(go, 6000); });
    return c.jpg && c.n > after ? send(200, c.jpg, "image/jpeg", { "X-Number": String(c.n) }) : send(503, JSON.stringify({ error: c.error || "no picture yet" }));
  }
  // the page itself, the updates and the pictures they show; nothing else of the folder
  const f = at === "/live/" ? "live/index.html" : at === "/live/updates.json" || /^\/docs\/img\/[\w.-]+$/.test(at) ? at.slice(1) : "";
  if (!f || !fs.existsSync(path.join(root, f))) return send(404, "");
  send(200, fs.readFileSync(path.join(root, f)), TYPES[path.extname(f)] || "application/octet-stream");
}).listen(port, "127.0.0.1", () => console.log(`http://localhost:${port}`));
