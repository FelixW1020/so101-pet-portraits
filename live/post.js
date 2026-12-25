// Adds an update to the live page.   node live/post.js "Title" "One to three sentences." [docs/img/picture.png] [2026-12-24T21:42]
const fs = require("fs"), path = require("path"), file = path.join(__dirname, "updates.json");
const [title, text, picture = "", when] = process.argv.slice(2), at = when ? new Date(when) : new Date();
if (!title || !text || isNaN(at)) { console.log('node live/post.js "Title" "One to three sentences." [docs/img/picture.png] [2026-12-24T21:42]'); process.exit(1); }
if (picture && !(/^docs\/img\/[\w.-]+$/.test(picture) && fs.existsSync(path.join(__dirname, "..", picture)))) { console.log(`no picture at ${picture} (it has to be in docs/img)`); process.exit(1); }
const all = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file)) : [];
all.push({ at: at.toISOString(), title, text, ...(picture && { picture }) });
all.sort((a, b) => b.at.localeCompare(a.at));
fs.writeFileSync(file + ".new", JSON.stringify(all, null, 1) + "\n"); fs.renameSync(file + ".new", file);
console.log(`${all.length} updates`);
