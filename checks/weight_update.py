# step 2: z through the JEPA from photos and commands, against calibrations fitted to the same photos
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, sim, time, numpy as np
from renderer_model import *
from planner import *
from learn_sim import *
import train_wm; from train_wm import offset_error
dev = sys.argv[1]; train_wm.DEV = dev; torch.set_num_threads(5)
if dev == "mps": torch.mps.set_per_process_memory_fraction(1.5e9 / torch.mps.recommended_max_memory())
assert sim.WIDE
CK, A = "runs/wide16/wm.pt", 4
z = sim.sample_arms(8, gen=torch.Generator().manual_seed(4242))[:4]; ex = Extra('ripple', 0.6, A, torch.Generator().manual_seed(4))
want = target_sets(A, 11, 77, file="data/controlsketch/prep_catdog/strokes.npy", start=300)  # per arm 11 different held-out sketches
arm = SimArm(z, ex, 21); B, C, T = [], [], []
for p in range(10):
    ph, cm = draw_portrait(arm, None, want[:, p]); B.append(ph[:, :-1].half()); T.append(ph[:, 1:].half()); C.append(cm)
B, C, T = (torch.cat(x, 1) for x in (B, C, T))
n = 32; ar = torch.arange(A).repeat_interleave(n); ph0, ink0 = [arm.new_page()], []
for t in range(n): ink0.append(arm._ink.clone()); ph0.append(arm.draw(want[:, 10, t]))
pts, w, ink = (torch.stack(x, 1).flatten(0, 1) for x in zip(*arm._true))
before, ph0, c = torch.stack(ink0, 1).flatten(0, 1), torch.stack(ph0[:-1], 1).flatten(0, 1), want[:, 10].flatten(0, 1)
order = torch.randperm(320, generator=torch.Generator().manual_seed(0))  # N strokes from anywhere in the ten portraits
f = lambda x, y: torch.stack([to_line(line(x[i:i+1])[0].reshape(-1, 2), y[i, :-1], y[i, 1:]).mean() for i in range(len(x))])
net = JEPAModel(A, CK, dev).net
# train_wm.offset_error with the 81 shifted pages encoded once: they do not depend on the prediction
ax = torch.linspace(-4, 4, 9)
@torch.no_grad()
def shifted():
    E = []
    for i in range(0, len(c), 16):
        s = slice(i, i + 16)
        E.append(torch.stack([net.encode((0.9 * (1 - 0.85 * torch.maximum(before[s], sim.render(pts[s] + torch.stack([dx, dy]) * sim.MM, w[s], ink[s], 112)))).to(dev)).half().cpu() for dy in ax for dx in ax], 1))
    return torch.cat(E)
@torch.no_grad()
def offset(p, i):
    r = torch.arange(len(p)); cst = (E81[i:i + len(p)].float() - p.cpu()[:, None]).square().mean((2, 3)).view(-1, 9, 9)
    j = cst.flatten(1).argmin(1); iy, ix = j // 9, j % 9
    def refine(l, j):
        j1 = j.clamp(1, 7); a, b, e = (l.gather(1, (j1 + o)[:, None])[:, 0] for o in (-1, 0, 1))
        return ax[j1] + (ax[1] - ax[0]) * (0.5 * (a - e) / (a - 2 * b + e).clamp_min(1e-9)).clamp(-1, 1)
    return torch.stack([refine(cst[r, iy], ix), refine(cst[r, :, ix], iy)], -1).norm(dim=-1)
t0 = time.time(); E81 = shifted(); print(f"shifted pages {time.time()-t0:.0f}s", flush=True)
with torch.no_grad():
    p = net.predict(net.encode(ph0[:16].to(dev)), c[:16].to(dev), z[ar[:16]].to(dev))
    print("cached score equals train_wm's: largest difference", (offset(p, 0) - offset_error(net, p, before[:16].to(dev), pts[:16].to(dev), w[:16].to(dev), ink[:16].to(dev), None).cpu()).abs().max().item(), "mm", flush=True)
@torch.no_grad()
def score(pred):  # pred(slice) -> embedding; median over an arm's 32 strokes
    o = torch.cat([offset(pred(slice(i, i + 16)), i) for i in range(0, len(c), 16)])
    return o.view(A, n).median(1).values
jepa = lambda q: score(lambda s: net.predict(net.encode(ph0[s].to(dev)), c[s].to(dev), q.to(dev)[ar[s].to(dev)]))
page = lambda t: score(lambda s: net.encode(0.9 * (1 - 0.85 * torch.maximum(before[s].to(dev), sim.render(*(x[s] for x in t), 112)))))
def lines(p):  # mm between the expected and the really drawn line
    return ((f(p.cpu(), pts) + f(pts, p.cpu())) / 2).view(A, n).mean(1)
fmt = lambda v: f"{v.median():.2f} ({v.min():.2f}-{v.max():.2f})"
names = [k for k, m, _, _ in sim.SPEC for _ in range(m)]
def rend(m): return tuple(x.detach() for x in m.pen(c.to(dev), m.q, ar.to(dev)))
print("ripple 0.6 mm, 4 arms. offset score | held-out photo loss (last 32 of the strokes, never tuned on)")
def heldout(m, i):
    with torch.no_grad():
        L = []
        for a_ in range(A):
            b, t = B[a_, i].float(), T[a_, i].float(); L.append(m._loss(m.nets[a_].predict, m.net.encode(b), m.net.encode(t), C[a_, i], m.q[a_:a_+1].expand(len(i), -1), m._changed(b, t)).mean().item())
    return sum(L) / A
def js(m):
    o = torch.cat([torch.cat([offset(m.nets[a_].predict(m.net.encode(ph0[s]), c[s], m.q[a_:a_+1].expand(16, -1)).detach(), s.start) for s in (slice(a_*n, a_*n+16), slice(a_*n+16, a_*n+32))]) for a_ in range(A)]).view(A, n).median(1).values
    return fmt(o)
m = JEPAModel(A, CK, dev); m.q = z.clone(); print("JEPA, true z", js(m), "|", round(heldout(m, order[288:]), 4), flush=True)
for N in (32, 288):
    i = order[:N]; b, cc, a = B[:, i].float(), C[:, i], T[:, i].float()
    for nm, M in (("plain", RendererModel), ("play", PlayRenderer)):
        r = M(A, 112, dev); r.update(b, cc, a); print(f"{N} strokes, calibration {nm}", fmt(page(rend(r))), flush=True)
    m = JEPAModel(A, CK, dev); m.update(b, cc, a); q = m.q; print(f"{N} strokes, z only", js(m), "|", round(heldout(m, order[288:]), 4), flush=True)
    for lr in (3e-5, 1e-4, 3e-4, 1e-3):
        m = JEPAModel(A, CK, dev, learn=("z", "weights")); m.q = q; t0 = time.time(); r = m.update(b, cc, a, steps=40, lr=0.002, tune_steps=100, tune_lr=lr)
        print(f"{N} strokes, z + weights lr {lr:.0e}", js(m), "|", round(heldout(m, order[288:]), 4), "| simulated replay loss", [round(x, 3) for x in r["tune_replay"]], f"{time.time()-t0:.0f}s", flush=True)
