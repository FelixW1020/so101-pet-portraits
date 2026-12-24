"""World models that are drawn, not learned: the control for the JEPA, and the ceiling.

All of them predict the page after a stroke with sim.render and differ only in `pen`, which turns a
commanded stroke into the line they believe the arm draws:

  RendererModel    plain calibration: offset, rotation, scale, quadratic warp, line width (12 numbers),
                   fitted by gradient descent to (photo before, command, photo after). THE CONTROL.
  OracleModel      the simulator with the arm's true numbers. The ceiling; learns nothing.
  StrongRenderer   extra control: calibration + a 12 x 12 bending grid + a shift that depends on which way
                   the pen is moving. Generic terms, no simulator equations.
  PlayRenderer     extra control: calibration + gear play, two numbers (x and y): the pen stays still inside
                   a dead band, then trails by half of it. The textbook model of play; no lag.
  FittedSimulator  diagnostic: the simulator's own equations with z unknown and fitted from photos.
                   It is what a perfect JEPA with a perfect z-fit could reach. Not a fair control.

Rows of a batch belong to arms: `arm` (B,) says which arm's numbers each row uses.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import sim

DARK = 0.85        # mean darkness of ink in sim.photo
COARSE_TO_FINE = (2.5, 1.2, 0.7)  # blur, in pixels at size 112


def photo_to_ink(photo):
    """(B, H, W) photo -> estimated ink 0-1. Fits a plane of light to the bare paper."""
    B, H, W = photo.shape
    g = torch.linspace(-1, 1, W, device=photo.device)
    X = torch.stack([torch.ones(H, W, device=photo.device), g[None].expand(H, W), g[:, None].expand(H, W)], -1).view(-1, 3)
    y = photo.reshape(B, -1)
    w = (y > y.mean(1, keepdim=True)).float()
    for _ in range(3):
        XtX = torch.einsum("bn,ni,nj->bij", w, X, X).cpu()
        Xty = torch.einsum("bn,ni->bi", w * y, X).cpu()
        light = torch.linalg.solve(XtX, Xty).to(photo.device) @ X.T
        w = ((y - light).abs() < 0.05).float()
    return ((1 - y / light) / DARK).clamp(0, 1).view(B, H, W)


def wanted_pages(strokes, size):
    """(B, K, 4, 2) target strokes -> ink of the first 1 .. K of them (B, K, H, W). As sim.ideal, but in
    smaller pieces: on MPS one sim.ideal call with 40 strokes keeps 1.1 GB for good."""
    B, K = strokes.shape[:2]
    pts = sim.bezier(strokes.reshape(-1, 4, 2), 22)
    one = torch.ones(pts.shape[:2], device=pts.device)
    return sim.render(pts, sim.MM * one, one, size, chunk=3).view(B, K, size, size).cummax(1).values


def blur(x, sigma):
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    s = x.shape
    x = F.conv2d(x.reshape(-1, 1, *s[-2:]), k.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0)).view(s)


class StrokeModel:
    """Shared by every drawn model. The state is a page of ink (B, H, W)."""

    learns = False

    def __init__(self, n_arms, size=112, device="cpu", n_num=0):
        self.size, self.dev = size, device
        self.q = torch.zeros(n_arms, n_num, device=device)  # what is learned, in units of prior spread

    def pen(self, ctrl, q, arm):
        """(B, 4, 2) command -> points, width, ink along the line this model expects."""
        raise NotImplementedError

    # --- what the planner uses -------------------------------------------------------------------
    def goals(self, photo, strokes):
        """The page now, then with the first 1, 2 .. K target strokes added: (B, K + 1, H, W)."""
        now = photo_to_ink(photo)[:, None]
        return torch.cat([now, torch.maximum(now, wanted_pages(strokes, self.size))], 1)

    def rollout(self, state, ctrl, arm):
        """The pages expected after each of K commanded strokes: (B, K, H, W)."""
        B, K = ctrl.shape[:2]
        pts, w, ink = self.pen(ctrl.reshape(-1, 4, 2), self.q, arm.repeat_interleave(K))
        s = sim.render(pts, w, ink, self.size, chunk=3).view(B, K, self.size, self.size)
        pages = [torch.maximum(state, s[:, 0])]
        for k in range(1, K):
            pages.append(torch.maximum(pages[-1], s[:, k]))
        return torch.stack(pages, 1)

    def cost(self, pred, goal, progress=1.0):
        """Predicted pages (B, K, ..) against goals (B, K + 1, ..) -> (B, K). About 1 when a stroke is
        missing or far away, 0 when it matches. `progress` 0 to 1 sharpens the picture."""
        sig = COARSE_TO_FINE[min(int(progress * len(COARSE_TO_FINE)), len(COARSE_TO_FINE) - 1)] * self.size / 112
        with torch.no_grad():
            one = blur(goal[:, 1:] - goal[:, :-1], sig).square().sum((-1, -2)).mean(1, keepdim=True).clamp_min(0.5)
        return blur(pred - goal[:, 1:], sig).square().sum((-1, -2)) / one

    # --- learning from the arm's own strokes -----------------------------------------------------
    def update(self, before, cmd, after, steps=200, per_arm=6, lr=0.08, ridge=2e-4, seed=0):
        """Fit q to N strokes per arm: photos (A, N, H, W) and commands (A, N, 4, 2)."""
        if not self.learns:
            return {}
        A, N = cmd.shape[:2]
        q = self.q.clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=lr)
        gen = torch.Generator().manual_seed(seed)
        arm = torch.arange(A, device=self.dev).repeat_interleave(per_arm)
        crop, first, last = 72 * self.size // 112, [], []
        for i in range(steps):
            f = i / steps
            for g in opt.param_groups:
                g["lr"] = lr * (1 - f) + 0.002
            n = torch.randint(N, (A, per_arm), generator=gen)
            a = torch.arange(A)[:, None]
            c = cmd[a, n].reshape(-1, 4, 2).to(self.dev)
            b = photo_to_ink(before[a, n].reshape(-1, self.size, self.size).to(self.dev))
            t = photo_to_ink(after[a, n].reshape(-1, self.size, self.size).to(self.dev))
            # look only at a window around the stroke: same picture, 2.4 times less work
            mid = ((c.amin(1) + c.amax(1)) / 2 * self.size - crop / 2).round().long().clamp(0, self.size - crop)
            ij = torch.arange(crop, device=self.dev)
            rows, cols = mid[:, 1:] + ij, mid[:, :1] + ij
            k = torch.arange(len(c), device=self.dev)[:, None, None]
            b, t = b[k, rows[:, :, None], cols[:, None]], t[k, rows[:, :, None], cols[:, None]]
            pts, w, ink = self.pen(c, q, arm)
            z = self.size / crop
            s = sim.render((pts - mid[:, None] / self.size) * z, w * z, ink, crop, chunk=3)
            miss = lambda sig: (blur(torch.maximum(b, s) - t, sig).square().sum((-1, -2))
                                / blur(s.detach(), sig).square().sum((-1, -2)).clamp_min(1.0)).view(A, per_arm).mean(1)
            d = miss((2.5 if f < 0.3 else 1.0) * self.size / 112)
            (d.sum() + ridge * q.square().sum()).backward()
            opt.step()
            opt.zero_grad()
            if i < 5 or i >= steps - 20:  # how far off it was and is, at the same blur
                with torch.no_grad():
                    now = miss(self.size / 112)
                first += [now] if i < 5 else []
                last += [now] if i >= steps - 20 else []
        self.q = q.detach()
        return dict(fit_before=torch.stack(first).mean().item(), fit_after=torch.stack(last).mean().item())


class RendererModel(StrokeModel):
    learns = True

    def __init__(self, n_arms, size=112, device="cpu", more=0):
        super().__init__(n_arms, size, device, 12 + more)

    def calibrated(self, pts, q):
        a = dict(offset=q[:, 0:2] * 1.5 * sim.MM, rot=q[:, 2:3] * 0.01745, scale=q[:, 3:5] * 0.015, warp=q[:, 5:11] * 0.8 * sim.MM)
        return sim.smooth_error(pts, a)

    def pen(self, ctrl, q, arm):
        pts = sim.bezier(ctrl, 14)
        q = q[arm]
        one = torch.ones(pts.shape[:2], device=pts.device)
        return self.calibrated(pts, q), (1 + 0.2 * q[:, 11:12]).clamp_min(0.4) * sim.MM * one, one


class StrongRenderer(RendererModel):
    G = 12

    def __init__(self, n_arms, size=112, device="cpu"):
        super().__init__(n_arms, size, device, more=4 + 2 * self.G ** 2)

    def pen(self, ctrl, q, arm):
        pts, w, one = super().pen(ctrl, q, arm)
        raw = sim.bezier(ctrl, 14)
        q = q[arm]
        go = torch.cat([raw[:, 1:2] - raw[:, :1], raw[:, 2:] - raw[:, :-2], raw[:, -1:] - raw[:, -2:-1]], 1)
        go = go / go.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pts = pts + 0.5 * sim.MM * torch.einsum("bnk,bkd->bnd", go, q[:, 12:16].view(-1, 2, 2))
        # bilinear bending grid (written out: grid_sample has no gradient on MPS)
        at = raw.clamp(0, 1)[..., None] * (self.G - 1) - torch.arange(self.G, device=raw.device)
        hx, hy = (1 - at.abs()).clamp_min(0).unbind(2)
        bend = torch.einsum("bni,bnj,bijk->bnk", hx, hy, q[:, 16:].view(-1, self.G, self.G, 2))
        return pts + 0.4 * sim.MM * bend, w, one


class PlayRenderer(RendererModel):
    def __init__(self, n_arms, size=112, device="cpu"):
        super().__init__(n_arms, size, device, more=2)

    def pen(self, ctrl, q, arm):
        half = (0.5 * (1 + q[arm][:, 12:14]).clamp_min(0)) * sim.MM  # starts at 1 mm of play
        one = torch.ones(len(ctrl), 40, device=ctrl.device)
        want = self.calibrated(sim.bezier(ctrl, 40), q[arm])
        p, out = want[:, 0] - half, []                                # strokes are approached from the top left
        for i in range(40):
            p = torch.maximum(torch.minimum(p, want[:, i] + half), want[:, i] - half)
            out.append(p)
        width = (1 + 0.2 * q[arm][:, 11:12]).clamp_min(0.4) * sim.MM
        return torch.stack(out, 1)[:, ::3], (width * one)[:, ::3], one[:, ::3]


class OracleModel(StrokeModel):
    def __init__(self, z, extra=None, size=112, device="cpu"):
        super().__init__(len(z), size, device)
        self.z, self.extra = z.to(device), None if extra is None else extra.to(device)

    def pen(self, ctrl, q, arm):
        ex = None if self.extra is None else self.extra.rows(arm)
        pts, w, ink = sim.distort(ctrl, self.z[arm], noise=False, extra=ex)
        return pts[:, ::3], w[:, ::3], ink[:, ::3]


class FittedSimulator(StrokeModel):
    learns = True

    def __init__(self, n_arms, size=112, device="cpu"):
        super().__init__(n_arms, size, device, sim.ARM_DIM)

    def pen(self, ctrl, q, arm):
        pts, w, ink = sim.distort(ctrl, q[arm], noise=False)
        return pts[:, ::3], w[:, ::3], ink[:, ::3]
