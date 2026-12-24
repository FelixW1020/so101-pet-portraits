import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, sim, time, numpy as np
from renderer_model import *
import planner
from planner import *
from learn_sim import *
import train_wm; from train_wm import offset_error; train_wm.DEV = "cpu"
torch.set_num_threads(5)
dev = "cpu"
CK, part = sys.argv[1], sys.argv[2]; A = 8
z = sim.sample_arms(A, gen=torch.Generator().manual_seed(4242))
FILE = "data/controlsketch/prep_catdog/strokes.npy"
want = target_sets(A, 5, 77, file=FILE, start=300)
f = lambda x, y: torch.stack([to_line(line(x[i:i+1])[0].reshape(-1, 2), y[i, :-1], y[i, 1:]).mean() for i in range(len(x))])
if part == "info":
    d = torch.load(CK, map_location="cpu", weights_only=False); print(d["cfg"], d.get("wide_play"), d["args"].get("steps")); m = JEPAModel(A, CK, dev); print("params", sum(p.numel() for p in m.net.parameters())/1e6, "max_rows", m.max_rows)
if part == "fit":
    arm = SimArm(z, None, 21); B, C, T = [], [], []
    for p in range(4):
        ph, cm = draw_portrait(arm, None, want[:, p]); B.append(ph[:, :-1]); T.append(ph[:, 1:]); C.append(cm)
    B, C, T = (torch.cat(x, 1) for x in (B, C, T))
    # test strokes: 24 per arm from sketches not used above, each on a half-drawn page
    te = target_sets(A, 1, 78, file=FILE, start=300)[:, 0]; n = 24; ar = torch.arange(A).repeat_interleave(n)
    tarm = SimArm(z, None, 22); tp = [tarm.new_page()]; ink0 = []
    for t in range(n): ink0.append(tarm._ink.clone()); tp.append(tarm.draw(te[:, t]))
    pts, w, ink = (torch.stack(x, 1).flatten(0, 1) for x in zip(*tarm._true))
    before, ph0 = torch.stack(ink0, 1).flatten(0, 1), torch.stack(tp[:-1], 1).flatten(0, 1); c = te[:, :n].flatten(0, 1)
    def score(m, q):
        off, lat = [], []
        for i in range(0, len(c), 16):
            s = slice(i, i + 16); e0 = m.net.encode(ph0[s].to(dev))
            with torch.no_grad(): p = m.net.predict(e0, c[s].to(dev), q[ar[s].to(dev)])
            off.append(offset_error(m.net, p, before[s].to(dev), pts[s].to(dev), w[s].to(dev), ink[s].to(dev), None).cpu())
        off = torch.cat(off).view(A, n).median(1).values
        g = sim.distort(c, q.cpu()[ar], noise=False)[0]; tr = sim.distort(c, z[ar], noise=False)[0]
        ge = ((f(g, tr) + f(tr, g)) / 2).view(A, n).mean(1)
        return f"offset score {off.median():.2f} mm (arms {off.min():.2f}-{off.max():.2f}) | line that z stands for in the simulator, off by {ge.median():.2f} mm ({ge.min():.2f}-{ge.max():.2f})"
    m = JEPAModel(A, CK, dev)
    miss = (pts - sim.bezier(c)).mean(1).norm(dim=-1).view(A, n).median(1).values * 120
    print(f"as commanded: mean shift {miss.median():.2f} mm ({miss.min():.2f}-{miss.max():.2f})")
    for nm, q in (("true z", z), ("z = 0", 0 * z), ("another arm's z", z.roll(1, 0))): print(f"{nm:22s} {score(m, q.to(dev))}", flush=True)
    R = RendererModel(A, 112, dev); names = [nn for nn, k, _, _ in sim.SPEC for _ in range(k)]
    for N, kw in ([(k, {}) for k in (4, 8, 16, 32, 64, 128)] if len(sys.argv) < 4 else []) + [(32, dict(n_eff=2.)), (32, dict(n_eff=128.)), (128, dict(steps=600))]:
        m = JEPAModel(A, CK, dev); t0 = time.time(); r = m.update(B[:, :N], C[:, :N], T[:, :N], **kw)
        print(f"z fitted, {N:3d} strokes {str(kw) if kw else '':18s} {score(m, m.q)} | mean abs error of z {(m.q.cpu()-z).abs().mean():.2f} (z=0: {z.abs().mean():.2f}) | fit {r['fit_before']:.4f}->{r['fit_after']:.4f} sigma2 {m.sigma2:.4f} {time.time()-t0:.0f}s", flush=True)
        if N == 128 and not kw:
            e = (m.q.cpu() - z).square().mean(0).sqrt(); print("   rms error per number (1 = learned nothing):", {k: round(float(np.mean([e[i] for i in range(18) if names[i] == k])), 2) for k in dict.fromkeys(names)})
    for N in (4, 8, 16, 32, 128):  # the control on the same strokes, in the same units
        R = RendererModel(A, 112, dev); R.update(B[:, :N], C[:, :N], T[:, :N])
        q = R.pen(c.to(dev), R.q, ar.to(dev))[0].cpu(); tr = sim.distort(c, z[ar], noise=False)[0]
        ge = ((f(q, tr) + f(tr, q)) / 2).view(A, n).mean(1); sh = (q.mean(1) - pts.mean(1)).norm(dim=-1).view(A, n).median(1).values * 120
        print(f"plain calibration, {N:3d} strokes: mean shift {sh.median():.2f} mm, line {ge.median():.2f} mm", flush=True)
if part == "plan":
    ctx = []
    for b in range(4):
        arm = SimArm(z, None, 31 + b); arm.new_page(); k = [6, 12, 18, 24][b]
        for t in range(k): ph = arm.draw(want[:, b, t])
        ctx.append((ph.to(dev), want[:, b, k:k + 5].to(dev)))
    ar5 = torch.arange(A).repeat_interleave(5)
    def score(cmd, tgt):
        K = tgt.shape[1]; t = sim.distort(cmd.cpu().reshape(-1, 4, 2), z.repeat_interleave(K, 0), noise=False)
        return drawing_error([t], tgt.cpu().reshape(-1, 1, 4, 2))[1]
    J = JEPAModel(A, CK, dev); J.q = z.to(dev); O = OracleModel(z, None, 112, dev)
    def jc(ph, w, cmd):  # the JEPA's own cost of a command
        with torch.no_grad():
            g = J.goals(ph, w); return torch.cat([J.cost(J.rollout(g[i:i+2, 0], cmd[i:i+2], torch.arange(i, i+2, device=dev)), g[i:i+2]) for i in range(0, A, 2)]).mean(1)
    base = [score(w, w) for _, w in ctx]; r = torch.tensor(sum(base, [])); print(f"targets as commands: median {r.median():.3f} 90% {r.quantile(.9):.3f}   JEPA cost {torch.stack([jc(p, w, w) for p, w in ctx]).median():.3f}")
    op = [planner.plan(O, p, w, steps=40)[0] for p, w in ctx]; r = torch.tensor(sum([score(c, w) for c, (_, w) in zip(op, ctx)], []))
    oc = torch.stack([jc(p, w, c) for c, (p, w) in zip(op, ctx)]); print(f"oracle's plan:       median {r.median():.3f} 90% {r.quantile(.9):.3f}   JEPA cost {oc.median():.3f}", flush=True)
    with torch.no_grad():
        ck = lambda cm: torch.stack([J.cost(J.rollout(g[:, 0], c, torch.arange(A)), g) for (p, w), c in zip(ctx, cm) for g in [J.goals(p, w)]]).flatten(0, 1).median(0).values.tolist()
        print("  JEPA cost by stroke ahead: targets", [round(x, 2) for x in ck([w for _, w in ctx])], " oracle plan", [round(x, 2) for x in ck(op)])
        one = lambda cm: torch.stack([J.cost(J.rollout(J.goals(p, w[:, k:k+1])[:, 0], c[:, k:k+1], torch.arange(A)), J.goals(p, w[:, k:k+1]))[:, 0] for (p, w), c in zip(ctx, cm) for k in range(5)]).flatten()
        a, b = one([w for _, w in ctx]), one(op); print(f"  one stroke at a time: cost of targets {a.median():.3f}, of the oracle's plan {b.median():.3f}; oracle's plan is cheaper for {(b < a).float().mean()*100:.0f}% of {len(a)} strokes", flush=True)
    for nm, K, kw in (("gd 15", 5, dict(steps=15)), ("gd 30", 5, dict(steps=30)), ("gd 30, 1 stroke ahead", 1, dict(steps=30)),
                      ("cem 6x48", 5, dict(method="cem", rounds=6, pop=48)),
                      ("cem 6x48, 1 ahead", 1, dict(method="cem", rounds=6, pop=48))):
        t0, r, jj = time.time(), [], []
        for p, w in ctx:
            cmd = torch.cat([planner.plan(J, p, w[:, k:k + K], **kw)[0] for k in range(0, 5, K)], 1)
            r += score(cmd, w); jj.append(jc(p, w, cmd))
        r = torch.tensor(r); jj = torch.stack(jj)
        print(f"{nm:22s} median {r.median():.3f} 90% {r.quantile(.9):.3f} mm   JEPA cost {jj.median():.3f}; below the oracle plan's cost in {(jj < oc).float().mean()*100:.0f}% of plans   {(time.time()-t0)/4:.0f} s/plan", flush=True)
