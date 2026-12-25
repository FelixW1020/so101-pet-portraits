"""Can a person name the drawings? One web page with 40 of them, 20 by the artist and 20 by a rival, mixed and unlabelled, no animal twice.

    python quiz.py ../runs/speech/aws/artist_test --ours "model, guidance 2, join 6, best of 8" --rival "nearest, same animal" --out quiz.html

Open the page, type what you see, press the button at the end. It works without the internet and sends nothing anywhere.
"""
import argparse
import base64
import json
import random
from pathlib import Path

import numpy as np

import net  # noqa: F401  sets the import path for the next line
from animals import ANIMALS
from data import curve  # noqa: F401  ../artist

PAGE = """<!doctype html><meta charset="utf-8"><title>What is it?</title><meta name="viewport" content="width=device-width">
<style>body{font:17px system-ui;margin:0 auto;max-width:1100px;padding:24px;color:#222;background:#fafafa}h1{font-size:26px;margin:0 0 6px}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:16px;margin:20px 0}.c{background:#fff;border:1px solid #ddd;border-radius:10px;padding:10px}
svg{width:100%;display:block}path{fill:none;stroke:#111;stroke-width:1;stroke-linecap:round}input{font:inherit;width:100%;box-sizing:border-box;padding:7px;border:1px solid #bbb;border-radius:6px}
button{font:inherit;padding:10px 18px;border:0;border-radius:8px;background:#1a5fb4;color:#fff}.y{border-color:#2a9d4a}.n{border-color:#c33}.a{font-size:14px;min-height:20px;margin-top:5px}
#r{white-space:pre-wrap;margin:16px 0 60px}</style>
<h1>What is it?</h1><div>Type the animal you see in each drawing, or leave it empty if you can't tell. One word is enough.</div><div id="g"></div>
<button onclick="done()">Show my score</button><div id="r"></div><script>
const Q=JSON.parse(atob("DATA")),N=JSON.parse(atob("NAMES")),g=document.getElementById("g"),plain=s=>s.toLowerCase().replace(/[^a-z ]/g,"").trim();
Q.forEach((q,i)=>{const d=document.createElement("div");d.className="c";d.innerHTML=`<svg viewBox="0 0 120 120">${q.p.map(p=>`<path d="${p}"/>`).join("")}</svg><input id="i${i}" aria-label="drawing ${i+1}" placeholder="${i+1}" autocomplete="off"><div class="a" id="a${i}"></div>`;g.append(d)});
function hit(a,s){s=plain(s);if(!s)return false;const w=s.split(" ");return N[a].some(x=>s===x||s===x+"s"||(" "+s+" ").includes(" "+x+" ")||(s.length>2&&x.split(" ").pop()===w[w.length-1]))}
function done(){const t={o:[0,0],r:[0,0]},l=[];Q.forEach((q,i)=>{const v=document.getElementById("i"+i),ok=hit(q.a,v.value);t[q.k][0]+=ok;t[q.k][1]++;v.className=ok?"y":"n";
document.getElementById("a"+i).textContent=(ok?"yes, ":"it was ")+q.t+(q.k=="o"?" (artist)":" (rival)");l.push(`${i+1} ${q.k} ${q.a}: ${v.value||"-"}`)});
document.getElementById("r").textContent=`The artist: ${t.o[0]} of ${t.o[1]} named (the goal was 15 of 20)\\nThe rival, looked-up drawings: ${t.r[0]} of ${t.r[1]}\\n\\nCopy this for the notebook:\\n${l.join("; ")}`}
</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--rival", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--each", type=int, default=20)
    a = ap.parse_args()
    d, root = np.load(Path(a.folder) / "drawings.npz"), Path(a.folder)
    each, m = json.loads((root / "scores.json").read_text())["each"], list(d["methods"])
    rng, by = random.Random(25), {}                       # chosen by chance, before anyone looked at the drawings
    for i, it in enumerate(each):
        if it["group"].startswith("seen animal"):
            by.setdefault(it["animal"], []).append(i)
    names = rng.sample(sorted(by), 2 * a.each)
    q = []
    for j, name in enumerate(names):
        i, who = rng.choice(by[name]), "o" if j < a.each else "r"
        k = m.index(a.ours if who == "o" else a.rival)
        c = (d["ctrl"][k, i][:d["n"][k, i]] * 120).round(1)
        q.append(dict(k=who, a=name, t=each[i]["text"], p=["M{} {}C{} {} {} {} {} {}".format(*s.ravel()) for s in c]))
    rng.shuffle(q)
    code = lambda x: base64.b64encode(json.dumps(x).encode()).decode()
    words = {n: sorted({n.lower(), *(w.strip().lower() for w in ANIMALS[n][0].split(",") if w.strip())}) for n in names}
    Path(a.out).write_text(PAGE.replace("DATA", code(q)).replace("NAMES", code(words)))
    print(a.out, f"{len(q)} drawings, {a.each} by the artist")


if __name__ == "__main__":
    main()
