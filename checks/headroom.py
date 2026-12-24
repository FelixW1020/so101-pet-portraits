# headroom on real sketches, geometry only, CPU. ARM_PLAY decides the gear play.
import sys, os, time, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim
from renderer_model import *
from learn_sim import Extra, line, to_line
torch.set_num_threads(4); torch.manual_seed(0)
c0 = torch.from_numpy(np.load("data/controlsketch/prep_catdog/strokes.npy", allow_pickle=False))[::5].reshape(-1, 4, 2)
def dist(p, q):  # mm from each point of p (B,n,2) to the polyline q (B,m,2)
    a, d = q[:, :-1], q[:, 1:] - q[:, :-1]
    r = p[:, :, None] - a[:, None]
    t = ((r * d[:, None]).sum(-1) / (d ** 2).sum(-1).clamp_min(1e-12)[:, None]).clamp(0, 1)
    return (((r - t[..., None] * d[:, None]) ** 2).sum(-1) + 1e-10).sqrt().amin(-1) * sim.PAGE_MM
def even(p, k=3):  # k points per segment and the length each stands for
    f = ((torch.arange(k) + .5) / k)[:, None]; a, b = p[:, :-1, None], p[:, 1:, None]
    return (a + f * (b - a)).flatten(1, 2), (b - a).norm(dim=-1).expand(-1, -1, k).flatten(1, 2) + 1e-9
def err(p, q):
    (x, u), (y, v) = even(p), even(q)
    return ((dist(x, q) * u).sum(1) / u.sum(1) + (dist(y, p) * v).sum(1) / v.sum(1)) / 2
A, N, F_ = 40, 32, 320; g = torch.Generator().manual_seed(8)
z = sim.sample_arms(A, gen=g); arm = torch.arange(A).repeat_interleave(N)
pick = lambda n: c0[torch.randint(len(c0), (A * n,), generator=g)]
c, c2 = pick(N), pick(F_).view(A, F_, 4, 2); T = sim.bezier(c)
def adam(par, loss, it, lr):
    o = torch.optim.Adam([par], lr=lr)
    for i in range(it):
        o.param_groups[0]["lr"] = lr * (1 - i / it) + lr * .02
        l = loss(i / it); o.zero_grad(); l.backward(); o.step()
def plan(pen):  # first match points, then lines
    d = torch.zeros_like(c, requires_grad=True); n = pen(c).shape[1]; t = sim.bezier(c, n)
    adam(d, lambda f: ((pen(c + d * sim.MM) - t) ** 2).sum() * 1e4 / N, 120, .35)
    adam(d, lambda f: err(pen(c + d * sim.MM), t).sum(), 150, .15)
    return (c + d.detach() * sim.MM)
def fit(m, extra):
    q = m.q.clone().requires_grad_(True); gg = torch.Generator().manual_seed(1); ar = torch.arange(A).repeat_interleave(16)
    def loss(f):
        x = c2[torch.arange(A)[:, None], torch.randint(F_, (A, 16), generator=gg)].flatten(0, 1)
        y = sim.distort(x, z[ar], noise=False, extra=extra.rows(ar) if extra else None)[0].detach()
        p = m.pen(x, q, ar)[0]
        l = ((p - y[:, ::3]) ** 2).sum(-1).mean() * 1e4 if f < .4 else err(p, y).mean()
        return A * l + 1e-3 * q.square().sum()
    adam(q, loss, 400, .08); return q.detach()
print("ARM_PLAY", os.environ.get("ARM_PLAY"), "WIDE", sim.WIDE, " play mm (median x, y):", (sim.unpack(z)["backlash"] * 120).median(0).values.tolist(), flush=True)
for kind, amp in (("none", 0), ("ripple", .6)):
    ex = None if kind == "none" else Extra(kind, amp, A, torch.Generator().manual_seed(4)); r1 = ex.rows(arm) if ex else None
    rep = lambda cmd: err(sim.distort(cmd, z[arm], extra=r1, gen=torch.Generator().manual_seed(5))[0], T).view(A, N).mean(1)
    res = {"open": rep(c)}; t0 = time.time()
    for nm, M in (("plain", RendererModel), ("plain+2 play", PlayRenderer), ("stronger", StrongRenderer)):
        m = M(A, 112, "cpu"); q = fit(m, ex); res[nm] = rep(plan(lambda x: m.pen(x, q, arm)[0]))
    res["average arm z=0"] = rep(plan(lambda x: sim.distort(x, 0 * z[arm], noise=False)[0]))
    if ex: res["true z only"] = rep(plan(lambda x: sim.distort(x, z[arm], noise=False)[0]))
    res["ceiling"] = rep(plan(lambda x: sim.distort(x, z[arm], noise=False, extra=r1)[0]))
    print(f"== extra {kind} {amp}  ({time.time()-t0:.0f}s)")
    for k, v in res.items():
        gap = v - res["ceiling"]
        print(f"  {k:16s} {v.median():.3f} ({v.quantile(.1):.3f}-{v.quantile(.9):.3f})   minus ceiling {gap.median():.3f} ({gap.quantile(.1):.3f}-{gap.quantile(.9):.3f})", flush=True)
