// The page to ask for a drawing and watch it: say an animal, see the drawing, Send, and the arm draws it.
//   node live/server.js [port]          then http://localhost:8770 on this Mac. Nobody else can open it: the cameras show a private room.
// A camera is opened when somebody looks at it and closed 3 s after the last look. It needs ffmpeg.
//   GET /now                  the newest request with its strokes, the iPad's page, whether the arm draws
//   GET /camera/table.jpg?after=N    the first picture newer than number N (its own number is in the header X-Number); also gripper.jpg
//   GET /voice, POST /voice {"do": "warm" | "listen" | "stop" | "another"}      speech/voice.py: the Mac's microphone, one sentence, a drawing
//   POST /arm {"do": "send", "id": the request on show} | {"do": "stop"} | {"do": "rest"}      MOVES THE ARM (arm/send.py). Only a click on this very page may ask
//   GET /clip.mp4             the newest video: your voice, then the drawing in 20 s
// From the click on "Say an animal" the table camera is filmed. The film is kept only if the drawing is sent: runs/speech/said/<request>/film.mp4, voice.wav, clip.mp4.
// The drawing on the page comes from ipad/server.js (port 8766). Try it all without arm, camera, iPad or microphone: node live/check.js
const http = require("http"), fs = require("fs"), path = require("path"), { spawn } = require("child_process");
const port = Number(process.argv[2] || 8770), root = path.join(__dirname, ".."), said = process.env.SAID || path.join(root, "runs", "speech", "said"), sleep = (ms) => new Promise((go) => setTimeout(go, ms));
const pad = "http://127.0.0.1:" + (process.env.IPAD_PORT || 8766);

// -- cameras
const NAMES = { table: process.env.TABLE_CAMERA || "Astra Pro HD Camera", gripper: process.env.GRIPPER_CAMERA || "USB2.0_CAM1" }, cams = {};
function camera(which) {
  const c = cams[which] ||= { n: 0, jpg: null, seen: 0, waiting: [], run: null, error: "" };
  c.seen = Date.now();
  if (c.run) return c;
  c.jpg = null; c.error = "";
  const from = process.env.TABLE_FILE ? ["-re", "-stream_loop", "-1", "-i", process.env.TABLE_FILE] : ["-f", "avfoundation", "-framerate", "30", "-video_size", "1280x720", "-i", NAMES[which] + ":none"];
  const run = c.run = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", ...from,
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
const stop = () => { for (const c of Object.values(cams)) c.run?.kill("SIGKILL"); ears?.kill(); if (doing()?.on) process.kill(run.pid, "SIGINT"); film?.enc.stdin.end(); process.exit(); };      // nobody could press Stop any more: pencil up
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

// -- the film of a request, and the video made of it
const FPS = 12; let film = null;
function drop(f = film) { if (!f) return; clearInterval(f.timer); f.enc.kill("SIGKILL"); fs.rmSync(f.file, { force: true }); if (film === f) film = null; }
function roll() {
  drop(); fs.mkdirSync(said, { recursive: true });
  const file = path.join(said, `.film_${Date.now()}.mp4`), f = film = { file, at: 0, n: 0, tried: 0, sent: false };
  f.enc = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", String(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", file], { stdio: ["pipe", "ignore", "ignore"] });
  f.over = new Promise((go) => { f.enc.on("close", go); f.enc.on("error", go); }); f.enc.stdin.on("error", () => {});
  f.timer = setInterval(() => {
    if (!cams.table?.run) { if (Date.now() - f.tried < 1500) return; f.tried = Date.now(); }
    const c = camera("table"); if (!c.jpg) return;
    f.at ||= Date.now();
    for (; f.n < (Date.now() - f.at) * FPS / 1000; f.n++) f.enc.stdin.write(c.jpg);                  // real time, whatever the camera's pace
    if (!f.sent && Date.now() - f.at > 300000) drop(f);
  }, 40);
}
async function cut(f, dir) {                                                   // the arm is at rest: end the film, make the video
  clearInterval(f.timer); f.enc.stdin.end(); await f.over; if (film === f) film = null;
  if (!f.n) return fs.rmSync(f.file, { force: true });
  const film_ = path.join(dir, "film.mp4"), out = path.join(dir, "clip.mp4"), wav = path.join(dir, "voice.wav"); fs.renameSync(f.file, film_);
  const q = JSON.parse(fs.readFileSync(path.join(dir, "request.json"))), j = JSON.parse(fs.readFileSync(path.join(dir, "run.json"))), at = (t) => Math.max(0, Math.min(f.n / FPS, t - f.at / 1000));
  if (!j.ended) return;
  const heard = q.voice_at && q.voice_at * 1000 > f.at - 1000 && fs.existsSync(wav), [a, b, c, d] = [q.voice_at || 0, (q.voice_at || 0) + (q.voice_s || 0) + .3, j.began, j.ended].map(at);
  const fast = Math.max(1, (d - c) / 20), long = (heard ? b - a : 0) + (d - c) / fast + 2.5, look = "crop=720:720:260:0,fps=30,scale=out_range=tv,format=yuv420p";
  const draws = `trim=${c}:${d},setpts=(PTS-STARTPTS)/${fast},${look},tpad=stop_mode=clone:stop_duration=2.5`;
  const how = heard ? ["-i", wav, "-filter_complex", `[0:v]split[x][y];[x]trim=${a}:${b},setpts=PTS-STARTPTS,${look}[o];[y]${draws}[t];[o][t]concat=n=2:v=1:a=0[v];[1:a]loudnorm=I=-16:TP=-1.5,aresample=48000,apad=whole_dur=${long}[s]`, "-map", "[v]", "-map", "[s]", "-c:a", "aac", "-b:a", "160k"]
    : ["-filter_complex", `[0:v]${draws}[v]`, "-map", "[v]"];
  const make = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-i", film_, ...how, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out + ".new.mp4"], { stdio: ["ignore", "inherit", "inherit"] });
  if (await new Promise((go) => { make.on("close", go); make.on("error", go); }) === 0) fs.renameSync(out + ".new.mp4", out);
}

// -- the arm. arm/send.py is on its own feet: it outlives this server, and a new one finds it again
const ON = ["ready", "drawing", "resting"]; let run = null, sending = false, halt = false;
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } }, note = (dir) => { try { return JSON.parse(fs.readFileSync(path.join(dir, "run.json"))); } catch { return null; } };
function doing() {
  if (!run) return null;
  const j = note(run.dir) || { phase: "ready" }, live = alive(run.pid);
  if (!live && ON.includes(j.phase)) { j.phase = "failed"; j.why ||= "The arm's program ended by itself. What it said is in run.log"; }
  let log = ""; try { log = fs.readFileSync(path.join(run.dir, "run.log"), "latin1"); } catch {}
  const drawn = [...log.matchAll(/^stroke (\d+)\/(\d+) .*hottest motor/gm)].pop(), of = drawn?.[2] || log.match(/^(\d+) of \d+ strokes planned/m)?.[1];
  return { id: run.id, phase: j.phase, on: live && ON.includes(j.phase), stopping: !!run.stopping && live, why: j.why || "", rest: ["stopped", "failed"].includes(j.phase) && j.rest !== false,
    line: Math.min(Number(drawn?.[1] || 0) + 1, Number(of || 0)), lines: Number(of || 0), clip: fs.existsSync(path.join(run.dir, "clip.mp4")), making: !!run.making };
}
function start(dir, id, rest) {
  if (!rest) for (const x of ["run.json", "run.log", "clip.mp4"]) fs.rmSync(path.join(dir, x), { force: true });
  const child = spawn("bash", ["-c", 'source ~/so101/config.sh && exec "$PY" -u send.py "$@"', "send", dir, ...(rest ? ["--rest"] : []), "--live", String(port), "--i-may-move-the-arm"], { cwd: path.join(root, "arm"), detached: true, stdio: ["ignore", "ignore", "inherit"] });
  const me = run = { dir, id, pid: child.pid || 0, making: false };
  child.on("error", () => {});
  child.on("close", async () => { const f = film; if (!f?.sent || f.dir !== dir) return; me.making = true; try { await cut(f, dir); } catch (e) { console.error("no video:", e.message); } me.making = false; });
}
async function arm(what) {                                                     // -> "" or why not
  const now = doing();
  if (what.do === "stop") { halt = sending; if (now?.on && !run.stopping) { run.stopping = true; process.kill(run.pid, "SIGINT"); } return ""; }
  if (now?.on || sending) return "The arm is already at work.";
  sending = true; halt = false;
  try {
    if (what.do === "rest") { if (!now?.rest) return "The arm isn't waiting for that."; start(run.dir, run.id, true); return ""; }
    if (what.do !== "send") return "What?";
    if (["opening", "listening", "thinking"].includes(voice.phase)) return "Still listening.";
    const r = request(), [state, pads] = await Promise.all(["/state", "/pads"].map(ask));
    if (!r || r.id !== what.id) return "The drawing has changed. Look at it, then press Send again.";
    if (!pads?.some((p) => p.age_ms < 5000 && p.ready && p.visible)) return "The iPad's page isn't open. Open it on the iPad first.";
    if (state?.busy) return "The arm is already at work.";
    if (run?.making) return "The last film is still being saved. A few seconds more.";
    if (halt) return "Stopped before the arm moved.";
    if (!film) roll();
    film.sent = true; film.dir = r.dir; start(r.dir, r.id); return "";
  } finally { sending = false; }
}
(() => {                                                                       // a drawing begun before this server
  let dirs = []; try { dirs = fs.readdirSync(said).filter((d) => /^\d{4}_\d{6}$/.test(d)); } catch {}
  for (const d of dirs) { const dir = path.join(said, d), j = note(dir); if (j && ON.includes(j.phase) && Date.now() / 1000 - j.at < 1200 && alive(j.pid)) run = { dir, id: "", pid: j.pid }; }
})();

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
  if (newest.dir !== key) try { newest = { dir: key, request: { id: key, dir: path.join(said, dir), text: JSON.parse(fs.readFileSync(path.join(said, dir, "request.json"))).text, at, lines: curves(f) } }; } catch { return newest.request; }
  return newest.request;
}
const ask = async (at) => { try { return await (await fetch(pad + at, { signal: AbortSignal.timeout(800) })).json(); } catch { return null; } };
async function now() {
  const [state, sheet, list, pads] = await Promise.all(["/state", "/sheet", "/sketches", "/pads"].map(ask)), on = list?.find((s) => s.now);
  const lines = (state?.name === "touch points" ? [] : sheet?.strokes || []).filter((s) => s.points.some((p) => p[0] >= 0 && p[0] <= 1 && p[1] >= 0 && p[1] <= 1));
  const q = request(), go = doing();
  return { request: q && { ...q, dir: undefined }, run: go, arm: !!state?.busy || !!go?.on, ipad: !!pads?.some((p) => p.age_ms < 5000),
    page: lines.length ? { id: on?.id || "page", name: state?.name || on?.name || "", at: on?.started || 0, lines: lines.map((s) => "M" + s.points.map((p) => r(p[0]) + " " + r(p[1])).join("L") + (s.points.length < 2 ? "h.01" : "")) } : null };
}

http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x"), at = url.pathname;
  const send = (code, body, type = "application/json", more = {}) => { res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store", ...more }); res.end(body); };
  // only this page may ask: not another website open in the same browser
  if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(req.headers.host || "") || (req.method !== "GET" && at !== "/voice" && at !== "/arm")) return send(403, "");
  const own = ["same-origin", "none", undefined].includes(req.headers["sec-fetch-site"]);
  if (at === "/") return send(302, "", "text/plain", { Location: "/live/" });
  if (at === "/voice" || at === "/arm") {
    if (!own) return send(403, "");
    if (req.method === "POST") {                                                // it opens the microphone or moves the arm: only a click on this very page may ask
      if ((req.headers["sec-fetch-site"] || (req.headers.origin === "http://" + req.headers.host ? "same-origin" : "")) !== "same-origin") return send(403, "");
      let d = ""; for await (const x of req) if ((d += x).length > 200) return send(400, "");
      let what = {}; try { what = JSON.parse(d) || {}; } catch {}
      if (at === "/arm") { const why = await arm(what); return send(why ? 409 : 200, JSON.stringify({ why })); }
      what = what.do;
      if (!["warm", "listen", "stop", "another"].includes(what) || (what === "listen" && ["opening", "listening", "thinking"].includes(voice.phase))) return send(409, "");
      if ((what === "listen" || what === "another") && (doing()?.on || (await ask("/state"))?.busy)) return send(409, "");      // the arm is drawing the request on show
      if (what === "listen") {                                                  // first the camera, so that the film has you saying it
        voice = { phase: "opening" }; roll();
        (async () => { for (let i = 0; i < 25 && !cams.table?.jpg; i++) await sleep(100); tell("listen"); })();
      } else if (what !== "stop" || ears) tell(what);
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
  if (at === "/clip.mp4") {
    const f = run && path.join(run.dir, "clip.mp4"); if (!own || !f || !fs.existsSync(f)) return send(404, "");
    const all = fs.readFileSync(f), m = (req.headers.range || "").match(/^bytes=(\d+)-(\d*)$/), a = m ? Number(m[1]) : 0, b = Math.min(all.length - 1, m?.[2] ? Number(m[2]) : Infinity);
    return a > b ? send(416, "") : send(m ? 206 : 200, all.subarray(a, b + 1), "video/mp4", { "Accept-Ranges": "bytes", ...(m && { "Content-Range": `bytes ${a}-${b}/${all.length}` }) });
  }
  at === "/live/" ? send(200, fs.readFileSync(path.join(__dirname, "index.html")), "text/html; charset=utf-8") : send(404, "");      // nothing else of the folder
}).listen(port, "127.0.0.1", () => console.log(`http://localhost:${port}`));
