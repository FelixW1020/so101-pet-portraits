// Tries the live page's server with a pretend arm, iPad, camera and voice. Nothing real moves, films or listens. Needs a Mac (`say`), a film of the table and the calibration in arm/out.
//   node live/check.js path/to/film.mp4 [keep]      keep: leaves it running on port 8793 with a drawing of 12 lines, to try the page by hand
const fs = require("fs"), os = require("os"), path = require("path"), http = require("http"), { spawn, execFileSync } = require("child_process");
const film = path.resolve(process.argv[2] || ""), keep = process.argv[3] === "keep", tmp = fs.mkdtempSync(path.join(os.tmpdir(), "live_")), said = path.join(tmp, "said"), sleep = (ms) => new Promise((go) => setTimeout(go, ms));
const LIVE = keep ? 8793 : 8791, PAD = LIVE + 1, at = `http://localhost:${LIVE}`; let bad = 0, pad = { busy: false, open: true };
const ok = (what, yes, more = "") => { console.log(`${yes ? "pass" : "FAIL"}  ${what} ${more}`); if (!yes) bad++; };
execFileSync("say", ["-o", path.join(tmp, "v.wav"), "--data-format=LEI16@48000", "a white fox please"]); fs.mkdirSync(said);
fs.writeFileSync(path.join(tmp, "rig.py"), `import sys, time, os
open("${tmp}/calls", "a").write(sys.argv[1] + "\\n"); time.sleep(.5); print("hot" if os.path.exists("${tmp}/hot") else "there"); print("\\nSTOPPED: the elbow is at 63 C" if os.path.exists("${tmp}/hot") else "")`);
fs.writeFileSync(path.join(tmp, "draw.py"), `import sys, time
open("${tmp}/calls", "a").write(" ".join(sys.argv[1:]) + "\\n"); n = ${keep ? 12 : 4}; print(f"{n} of {n} strokes planned, 9 s of motion"); i = 0
try:
    for i in range(n): time.sleep(${keep ? 1.2 : .6}); print(f"stroke {i + 1}/{n} S{i}: hottest motor 40 C (elbow_flex); ")
    print("Done. Holding in the photo pose.")
except KeyboardInterrupt: print("\\nSTOPPED: Ctrl+C\\nPen lifted 2 cm. The arm is HOLDING.")`);
http.createServer((q, r) => r.end(JSON.stringify({ "/state": { busy: pad.busy }, "/pads": pad.open ? [{ age_ms: 9, ready: true, visible: true }] : [], "/sheet": { strokes: [] }, "/sketches": [] }[q.url] || {}))).listen(PAD, "127.0.0.1");
const env = { ...process.env, SAID: said, IPAD_PORT: PAD, TABLE_FILE: film, VOICE_FILE: path.join(tmp, "v.wav"), ARM_PROGRAMS: tmp };
let server = spawn("node", [path.join(__dirname, "server.js"), LIVE], { env, stdio: "inherit" });
const post = async (to, body, origin = at) => { const a = await fetch(at + to, { method: "POST", headers: origin ? { origin } : {}, body: JSON.stringify(body) }); return { code: a.status, ...(await a.json().catch(() => ({}))) }; };
const now = async () => (await fetch(at + "/now")).json(), calls = () => { try { return fs.readFileSync(path.join(tmp, "calls"), "utf8").trim().split("\n").map((c) => c.split(" ")[0]).join(" "); } catch { return ""; } }, fresh = () => fs.rmSync(path.join(tmp, "calls"), { force: true });
const send = async (id) => { await until((n) => !n.run?.making); return post("/arm", { do: "send", id: id || (await now()).request.id }); };
const until = async (what, s = 30) => { for (let i = 0; i < s * 10; i++) { const n = await now().catch(() => null); if (n && what(n)) return n; await sleep(100); } return now(); };
(async () => {
  await until(() => true); if (keep) return console.log(at, tmp);
  ok("Send without a drawing is refused", (await post("/arm", { do: "send", id: "" })).why); ok("another website cannot move the arm", (await post("/arm", { do: "send" }, "http://evil.example")).code === 403 && (await post("/arm", { do: "send" }, "")).code === 403);
  await post("/voice", { do: "listen" }); ok("no Send while it listens", (await post("/arm", { do: "send", id: "x" })).why === "Still listening.");
  let n = await until((n) => n.request, 60), dir = path.join(said, fs.readdirSync(said).find((d) => /^\d{4}_/.test(d))), id = n.request.id; ok("the voice became a drawing and was kept", /fox/i.test(n.request.text) && fs.existsSync(path.join(dir, "voice.wav")), n.request.text);
  ok("an old drawing's Send is refused", /changed/.test((await post("/arm", { do: "send", id: "old" })).why));
  pad.open = false; ok("no iPad, no Send", /iPad/.test((await post("/arm", { do: "send", id })).why)); pad.open = true; pad.busy = true; ok("the arm already works, no Send", (await post("/arm", { do: "send", id })).why); pad.busy = false;
  ok("nothing has moved so far", calls() === "");
  const soon = await Promise.all([post("/arm", { do: "send", id }), post("/arm", { do: "stop" })]); await sleep(900); ok("Stop in the same moment as Send wins", soon[0].why || (await now()).run?.phase === "stopped", soon[0].why); await until((n) => !n.run?.on && !n.run?.making); ok("and nothing was drawn", !calls().includes("paper"), calls()); fresh();
  const two = await Promise.all([post("/arm", { do: "send", id }), post("/arm", { do: "send", id })]); ok("Send pressed twice starts it once", two.filter((x) => x.code === 200).length === 1);
  n = await until((n) => n.run?.phase === "drawing" && n.run.line > 1); ok("it says which line it draws", n.arm && n.run.lines === 4, `${n.run.line} of ${n.run.lines}`); ok("no new request meanwhile", (await post("/voice", { do: "another" })).code === 409);
  n = await until((n) => n.run && !n.run.on); ok("photo pose, drawing, rest pose", n.run.phase === "done" && calls() === "photo-pose paper handoff", calls() + (n.run.why && " / " + n.run.why)); ok("with the steady correction, on the iPad", !fs.existsSync(path.join(tmp, "calls")) || /--ipad --steady --no-hold/.test(fs.readFileSync(path.join(tmp, "calls"), "utf8")), `iPad off by ${JSON.parse(fs.readFileSync(path.join(dir, "run.json"))).ipad_off_mm} mm`);
  n = await until((n) => n.run.clip, 60); const probe = n.run.clip ? execFileSync("ffprobe", ["-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", path.join(dir, "clip.mp4")]).toString().trim().replace(/\n/g, " ") : "none"; ok("a video with sound", /video/.test(probe) && /audio/.test(probe), probe);
  ok("the page can play it", (await fetch(at + "/clip.mp4", { headers: { range: "bytes=0-99" } })).status === 206); if (n.run.clip) fs.copyFileSync(path.join(dir, "clip.mp4"), path.join(os.tmpdir(), "live_check_clip.mp4"));
  fresh(); await send(id); await until((n) => n.run.line > 1); const t = Date.now(); await post("/arm", { do: "stop" }); await post("/arm", { do: "stop" }); n = await until((n) => !n.run.on); ok("Stop stops it, and it stays where it is", n.run.phase === "stopped" && n.run.rest && calls() === "photo-pose paper", `after ${Date.now() - t} ms`);
  await sleep(1500); ok("still nothing moves by itself", calls() === "photo-pose paper"); await post("/arm", { do: "rest" }); n = await until((n) => n.run.phase === "rested"); ok("the rest pose when asked", calls() === "photo-pose paper handoff" && !n.run.rest); ok("and only then", (await post("/arm", { do: "rest" })).why);
  fresh(); fs.writeFileSync(path.join(tmp, "hot"), ""); await sleep(300); await send(id); n = await until((n) => !n.run.on); ok("trouble at the first move: no drawing, and it says why", n.run.phase === "failed" && /63 C/.test(n.run.why) && calls() === "photo-pose", n.run.why); fs.rmSync(path.join(tmp, "hot"));
  fresh(); await send(id); await until((n) => n.run.line > 1); server.kill("SIGKILL"); await sleep(300); server = spawn("node", [path.join(__dirname, "server.js"), LIVE], { env, stdio: "inherit" }); n = await until((n) => n.run?.on, 5); ok("a restarted server still has the Stop button", n.run?.on); await post("/arm", { do: "stop" }); n = await until((n) => !n.run?.on); ok("and it works", n.run?.phase === "stopped");
  fresh(); await send(); await until((n) => n.run.line > 1); server.kill("SIGTERM"); await sleep(1500); ok("ending the server lifts the pencil", JSON.parse(fs.readFileSync(path.join(dir, "run.json"))).phase === "stopped" && calls() === "photo-pose paper");
  fs.rmSync(tmp, { recursive: true, force: true }); console.log(bad ? `${bad} FAILED` : "pass"); process.exit(bad ? 1 : 0);
})();
