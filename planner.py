"""One planner for every world model, and the loop that draws a portrait with it.

A world model needs three functions (B = rows, K = strokes looked ahead):
    goals(photo, strokes)       (B, H, W), (B, K, 4, 2) -> (B, K + 1, ...)  the page now, then with
                                1 .. K target strokes added, in the model's own space
    rollout(now, ctrl, arm)     -> (B, K, ...)   pages it expects after each commanded stroke
    cost(pred, goal, progress)  -> (B, K)        about 1 for a missed stroke, 0 for a match
and may have update(before, cmd, after) to learn from strokes that were drawn.

The planner sees photos, target strokes and commands. The arm's true numbers and the points it really
drew stay inside learn_sim.SimArm.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import sim
from model import CanvasJEPA
from renderer_model import photo_to_ink, wanted_pages

def free(dev):
    """MPS queues work and keeps finished buffers; without this the memory in use grows several times."""
    if torch.device(dev).type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


FAR = 8.0  # a command may be at most this many mm away from its target stroke


class JEPAModel:
    """The canvas JEPA behind the planner's interface. Distances are taken between embeddings."""

    learns = True

    def __init__(self, n_arms, ckpt, device="cpu", learn=("z",)):
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        if d.get("wide_play", False) != sim.WIDE:
            print(f"WARNING: trained with ARM_PLAY {'wide' if d.get('wide_play') else 'unset'}, running with the other")
        self.net = CanvasJEPA(**d["cfg"])
        self.net.load_state_dict(d["model"])
        self.net.to(device).eval().requires_grad_(False)
        self.size, self.dev, self.learn = d["cfg"]["size"], device, learn
        # arms planned at once, to stay under 1.4 GB: 2 at the default size
        self.max_rows = max(1, int(2 * 256 * 5 / (d["cfg"]["pred_dim"] * d["cfg"]["pred_depth"])))
        self.q = torch.zeros(n_arms, sim.ARM_DIM, device=device)  # z: the average arm until it learns
        self.nets = [self.net] * n_arms                            # one set of weights per arm once tuned
        self.sigma2 = None

    def predict(self, emb, ctrl, z, arm):
        if all(n is self.net for n in self.nets):
            return self.net.predict(emb, ctrl, z)
        out = torch.empty_like(emb)
        for a in arm.unique().tolist():
            i = (arm == a).nonzero()[:, 0]
            out = out.index_copy(0, i, self.nets[a].predict(emb[i], ctrl[i], z[i]))
        return out

    @torch.no_grad()
    def goals(self, photo, strokes, shots=4):
        """The wanted page is put through the camera model a few times and the embeddings averaged: the
        network learned on blurred, unevenly lit photos, and a perfectly clean line looks wrong to it."""
        B, K = strokes.shape[:2]
        want = torch.maximum(photo_to_ink(photo)[:, None], wanted_pages(strokes, self.size)).flatten(0, 1)
        gen = torch.Generator(self.dev).manual_seed(0)
        e = sum(self.net.encode(sim.photo(want, gen)) for _ in range(shots)) / shots
        return torch.cat([self.net.encode(photo)[:, None], e.view(B, K, *e.shape[1:])], 1)

    def rollout(self, now, ctrl, arm):
        out, e, z = [], now, self.q[arm]
        for k in range(ctrl.size(1)):
            e = self.predict(e, ctrl[:, k], z, arm)
            out.append(e)
        return torch.stack(out, 1)

    def cost(self, pred, goal, progress=1.0):
        with torch.no_grad():
            step = (goal[:, 1:] - goal[:, :-1]).square().sum((-1, -2)).mean(1, keepdim=True).clamp_min(1e-6)
        return (pred - goal[:, 1:]).square().sum((-1, -2)) / step

    # --- learning ---------------------------------------------------------------------------------
    def _loss(self, net_predict, e0, e1, cmd, z, changed):
        """The training loss of train_wm.py, one value per row."""
        se = (net_predict(e0, cmd, z) - e1).square().mean(-1)
        return 0.5 * se.mean(1) + 0.5 * (se * changed).sum(1) / changed.sum(1).clamp_min(1)

    def _changed(self, before, after):
        return (F.max_pool2d((before - after)[:, None], self.size // 14).flatten(1) > 0.25).float()

    @torch.no_grad()
    def _replay(self, n, gen):
        """Simulated strokes by random arms, as in training."""
        z = sim.sample_arms(n, self.dev, gen)
        _, cmd, pages = sim.sheets(n, 4, self.size, self.dev, z=z, gen=gen)
        t = torch.randint(4, (n,), device=self.dev, generator=gen)
        i = torch.arange(n, device=self.dev)
        b, a = (sim.photo(pages[i, t + j].float() / 255, gen) for j in (0, 1))
        return self.net.encode(b), self.net.encode(a), cmd[i, t], z, self._changed(b, a)

    def update(self, before, cmd, after, steps=200, per_arm=6, lr=0.08, n_eff=16.0, seed=0,
               tune_steps=100, tune_lr=3e-5):
        """1. z only: gradient descent on -log N(photo embedding | prediction) - log N(z | 0, 1). A
        stroke counts as n_eff independent measurements; the noise is measured on simulated strokes
        with known z.  2. If "weights" is in `learn`: the predictor, per arm, half on the arm's own
        strokes and half on simulated replay. The encoder never changes, so goals keep their meaning."""
        A, N = cmd.shape[:2]
        gen, cg = torch.Generator(self.dev).manual_seed(seed), torch.Generator().manual_seed(seed)
        if self.sigma2 is None:
            with torch.no_grad():
                v = []
                for _ in range(8):
                    e0, e1, c, z, ch = self._replay(8, gen)
                    v.append(self._loss(self.net.predict, e0, e1, c, z, ch))
                self.sigma2 = torch.cat(v).median().item()
            free(self.dev)

        # the encoder is fixed, so every photo is encoded once
        with torch.no_grad():
            parts = []
            for b, t in zip(before.flatten(0, 1).split(32), after.flatten(0, 1).split(32)):
                b, t = b.to(self.dev), t.to(self.dev)
                parts.append([x.half().cpu() for x in (self.net.encode(b), self.net.encode(t), self._changed(b, t))])
        E0, E1, CH = (torch.cat(x).unflatten(0, (A, N)) for x in zip(*parts))
        free(self.dev)

        def own(rows, m):
            n = torch.randint(N, (len(rows), m), generator=cg)
            a = torch.as_tensor(rows)[:, None]
            e0, e1, c, ch = (x[a, n].flatten(0, 1).float().to(self.dev) for x in (E0, E1, cmd, CH))
            return e0, e1, c, ch

        q, log = self.q.clone().requires_grad_(True), []
        opt, part = torch.optim.Adam([q], lr=lr), 1 if self.max_rows < 4 else 2
        arm = torch.arange(A, device=self.dev).repeat_interleave(part)
        for i in range(steps):
            opt.param_groups[0]["lr"] = lr * (1 - i / steps) + 0.002
            opt.zero_grad()
            (q.square().sum() / 2).backward()
            seen = 0.0
            for _ in range(per_arm // part):  # in parts, to save memory
                e0, e1, c, ch = own(range(A), part)
                nll = self._loss(lambda e, x, z: self.predict(e, x, z, arm), e0, e1, c, q[arm], ch).mean() * part / per_arm
                (A * N * n_eff * nll / (2 * self.sigma2)).backward()
                seen += nll.item()
            opt.step()
            log.append(seen)
        self.q = q.detach()
        free(self.dev)
        out = dict(fit_before=sum(log[:20]) / len(log[:20]), fit_after=sum(log[-20:]) / len(log[-20:]))
        if "weights" in self.learn:
            out.update(self._tune(own, gen, tune_steps, tune_lr))
        return out

    def _tune(self, own, gen, steps, lr):
        import copy
        seen = []
        for a in range(len(self.nets)):
            if self.nets[a] is self.net:
                self.nets[a] = copy.deepcopy(self.net)
            net = self.nets[a]
            ps = [p for n, p in net.named_parameters() if n.startswith(("p_", "s_in", "z_in", "pred"))]
            for p in ps:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(ps, lr=lr, weight_decay=0.0)
            for i in range(steps):
                e0, e1, c, ch = own([a], 8)
                r0, r1, rc, rz, rch = self._replay(8, gen)
                z = self.q[a:a + 1].expand(8, -1)
                mine = self._loss(net.predict, e0, e1, c, z, ch).mean()
                old = self._loss(net.predict, r0, r1, rc, rz, rch).mean()
                opt.zero_grad()
                (mine + old).backward()
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
                opt.step()
                if i in (0, steps - 1):
                    seen.append((mine.item(), old.item()))
            opt.zero_grad(set_to_none=True)
            for p in ps:
                p.requires_grad_(False)
            free(self.dev)
        t = torch.tensor(seen).view(len(self.nets), 2, 2).mean(0)
        return dict(tune_own=t[:, 0].tolist(), tune_replay=t[:, 1].tolist())


# --- the planner ----------------------------------------------------------------------------------
def total(wm, now, goal, ctrl, base, arm, progress, trust):
    """Planner's score per row: mismatch over the look-ahead, plus a weak pull towards the target."""
    c = wm.cost(wm.rollout(now, ctrl, arm), goal, progress).mean(1)
    return c + trust * ((ctrl - base) * sim.PAGE_MM).square().mean((1, 2, 3))


def descend(wm, now, goal, base, move, arm, steps, lr_mm=0.35, trust=0.002):
    """Adam on the control points; `move` (B, K, 4, 2) is the correction so far, in mm."""
    n = getattr(wm, "max_rows", len(base))
    if len(base) > n:  # rows do not depend on each other
        return torch.cat([descend(wm, now[i:i + n], goal[i:i + n], base[i:i + n], move[i:i + n], arm[i:i + n], steps, lr_mm, trust)
                          for i in range(0, len(base), n)])
    d = move.clone().requires_grad_(True)
    opt = torch.optim.Adam([d], lr=lr_mm, betas=(0.8, 0.95))
    for i in range(steps):
        f = i / steps
        opt.param_groups[0]["lr"] = lr_mm * (1 - f) + 0.02
        loss = total(wm, now, goal, base + d * sim.MM, base, arm, f, trust).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            d.clamp_(-FAR, FAR)
        if d.device.type == "mps":
            torch.mps.synchronize()
    return d.detach()


@torch.no_grad()
def cem(wm, now, goal, base, move, arm, rounds, pop, spread_mm=1.2, elite=0.125, trust=0.002, seed=0, chunk=8):
    """Sample corrections, keep the best, repeat. A stroke's samples mix a whole-stroke shift with
    separate moves of the control points, since most errors are shifts."""
    B, K = move.shape[:2]
    gen = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=gen).to(move.device)
    mean, std = move.clone(), torch.full_like(move, spread_mm)
    for r in range(rounds):
        e = 0.8 * rnd(pop, B, K, 1, 2) + 0.6 * rnd(pop, B, K, 4, 2)
        d = (mean + std * e).clamp(-FAR, FAR)
        d[0] = mean
        s = [torch.stack([total(wm, now, goal, base + x * sim.MM, base, arm, r / rounds, trust) for x in d[i:i + chunk]])
             for i in range(0, pop, chunk)]
        top = torch.cat(s).topk(max(2, int(pop * elite)), 0, largest=False).indices  # n, B
        best = d.gather(0, top[..., None, None, None].expand(-1, -1, K, 4, 2))
        mean, std = best.mean(0), 0.7 * best.std(0) + 0.3 * std * 0.7 ** (r + 1)
    return mean


def plan(wm, photo, strokes, move=None, method="gd", steps=40, rounds=6, pop=48, arm=None):
    """Commands (B, K, 4, 2) that should make the page look like `strokes` were drawn on it."""
    B, K = strokes.shape[:2]
    arm = torch.arange(B, device=strokes.device) if arm is None else arm
    move = torch.zeros_like(strokes) if move is None else move
    with torch.no_grad():
        goal = wm.goals(photo, strokes)
    now = goal[:, 0]
    if method in ("cem", "mix"):
        move = cem(wm, now, goal, strokes, move, arm, rounds, pop)
    if method in ("gd", "mix"):
        move = descend(wm, now, goal, strokes, move, arm, steps)
    free(strokes.device)
    return strokes + move * sim.MM, move


def draw_portrait(arm, wm, strokes, ahead=5, execute=1, device="cpu", **kw):
    """Draw strokes (A, T, 4, 2) on a fresh page. wm=None is open loop. Returns the T + 1 photos and
    the commands: all that a model may learn from."""
    T = strokes.shape[1]
    photos, cmds, move, plan_ = [arm.new_page()], [], None, None
    for t in range(T):
        if wm is None:
            c = strokes[:, t]
        else:
            k = t % execute
            if k == 0:
                want = strokes[:, t:t + ahead].to(device)
                if move is not None:  # start from what was planned before for the same strokes
                    keep = move[:, execute:]
                    new = keep.mean((1, 2), keepdim=True) if keep.numel() else move.mean((1, 2), keepdim=True)
                    move = torch.cat([keep, new.expand(-1, want.size(1), 4, -1)], 1)[:, :want.size(1)]
                plan_, move = plan(wm, photos[-1].to(device), want, move, **kw)
            c = plan_[:, k].cpu()
        photos.append(arm.draw(c))
        cmds.append(c)
    return torch.stack(photos, 1), torch.stack(cmds, 1)
