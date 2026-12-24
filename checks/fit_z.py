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
CK, A = "runs/wide16/wm.pt", 8
z = sim.sample_arms(A, gen=torch.Generator().manual_seed(4242))
want = target_sets(A, 11, 77, file="data/controlsketch/prep_catdog/strokes.npy", start=300)  # per arm 11 different held-out sketches
arm = SimArm(z, None, 21); B, C, T = [], [], []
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
    return o.view(A, n).quantile(.5, 1)
jepa = lambda q: score(lambda s: net.predict(net.encode(ph0[s].to(dev)), c[s].to(dev), q.to(dev)[ar[s].to(dev)]))
page = lambda t: score(lambda s: net.encode(0.9 * (1 - 0.85 * torch.maximum(before[s].to(dev), sim.render(*(x[s] for x in t), 112)))))
def lines(p):  # mm between the expected and the really drawn line
    return ((f(p.cpu(), pts) + f(pts, p.cpu())) / 2).view(A, n).mean(1)
fmt = lambda v: f"{v.quantile(.5):.2f} ({v.min():.2f}-{v.max():.2f})"
names = [k for k, m, _, _ in sim.SPEC for _ in range(m)]
def rend(m): return tuple(x.detach() for x in m.pen(c.to(dev), m.q, ar.to(dev)))
print("offset score, median over 8 arms (range); same strokes, same score for all")
one = torch.ones(len(c), 40, device=dev); print("as commanded          ", fmt(page((sim.bezier(c.to(dev)), sim.MM * one, one))), " line", fmt(lines(sim.bezier(c))))
print("as commanded, the way train_wm.evaluate scores it (mean shift of the points)", fmt((pts - sim.bezier(c)).mean(1).norm(dim=-1).view(A, n).quantile(.5, 1) * 120))
t = sim.distort(c, z[ar], noise=False); print("true z in simulator   ", fmt(page(tuple(x.to(dev) for x in t))), " line", fmt(lines(t[0])), flush=True)
print("JEPA, true z          ", fmt(jepa(z)), flush=True); print("JEPA, z = 0           ", fmt(jepa(0 * z))); print("JEPA, another arm's z ", fmt(jepa(z.roll(1, 0))))
for k in ("backlash",):
    q = z.clone(); q[:, [i for i in range(18) if names[i] == k]] = 0; print(f"JEPA, true z but {k:9s} average", fmt(jepa(q)), flush=True)
for N in (8, 32, 96, 320):
    i = order[:N]; b, cc, a = B[:, i].float(), C[:, i], T[:, i].float()
    m = JEPAModel(A, CK, dev); t0 = time.time(); r = m.update(b, cc, a); e = (m.q.cpu() - z).square().mean(0).sqrt()
    print(f"JEPA, z from {N:3d} strokes", fmt(jepa(m.q)), f"| rms error of z:", {k: round(float(np.mean([e[j] for j in range(18) if names[j] == k])), 2) for k in dict.fromkeys(names)}, f"{time.time()-t0:.0f}s", flush=True)
    for nm, M in (("plain calibration", RendererModel), ("calibration + play", PlayRenderer)):
        m = M(A, 112, dev); t0 = time.time(); m.update(b, cc, a); t = rend(m)
        print(f"{nm}, {N:3d} strokes", fmt(page(t)), " line", fmt(lines(t[0])), f"{time.time()-t0:.0f}s", flush=True)
