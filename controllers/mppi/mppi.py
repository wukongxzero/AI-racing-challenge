"""MPPI (Model Predictive Path Integral control) baseline, NumPy, CPU.

Sampling-based MPC (Williams et al., 2017). Every control step:
  1. sample K noisy input sequences around the current plan  u_k = u + eps_k,  eps ~ N(0, Sigma)
  2. roll each one out through a car model for N steps (all K at once, vectorised)
  3. score each rollout with a cost S_k (racing line, speed, road edges, grip)
  4. new plan = cost-weighted average:  u <- u + sum_k w_k eps_k,
     w_k = exp(-(S_k - min S) / lambda) / sum(...)
  5. apply the first input, shift the plan by one step for the next call.

Model: kinematic bicycle with the car's understeer gradient (curvature = delta / (L + K v^2)),
the steering rate limit as a state, and the car's accel/brake limits. Grip is handled in the
cost (a_lat = v^2 |curvature| above a_lat_max is penalised). The kinematic model is stable
at the 50 ms control step, so one Euler step per control step is enough; this keeps the
rollouts cheap enough for a CPU. Same racing line + speed plan as MPCC (RacingLine), so the
two optimisation-based controllers chase the same reference.

    from controllers.mppi.mppi import MPPI
    mppi = MPPI(env)                 # uses env.track, env.car_params, env.dt
    accel, steer = mppi.solve(info)  # m/s^2, rad
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from controllers.mpc.racing_line import RacingLine


@dataclass
class MPPIConfig:
    samples: int = 512          # K, rollouts per control step
    horizon: int = 20           # N steps of env.dt (20 x 50 ms = 1 s look-ahead)
    sigma_accel: float = 2.0    # m/s^2, exploration noise on acceleration
    sigma_steer: float = 0.04   # rad, exploration noise on steering target
    lam: float = 1.0            # temperature lambda: smaller = trust the best rollouts more
    speed: float = 8.0          # m/s speed cap
    lat_frac: float = 0.85      # speed plan uses this share of a_lat_max (MPCC RACE: 0.92)
    line_margin: float = 0.30   # m, racing line distance from the road edge (same as MPCC)
    q_contour: float = 20.0     # (e_c - racing-line offset)^2
    q_speed: float = 1.0        # (v - v_ref)^2
    q_progress: float = 2.0     # reward for metres of progress
    q_edge: float = 2000.0      # outside the road (minus half car width)
    q_grip: float = 50.0        # lateral acceleration above grip_frac * a_lat_max
    grip_frac: float = 1.0      # share of a_lat_max the rollouts may use without penalty
    edge_margin: float = 0.15   # m, extra distance to the road edge (on top of half car width)
    q_dsteer: float = 2.0       # steering-target changes between steps
    seed: int = 0


class MPPI:
    def __init__(self, env, config: MPPIConfig | None = None):
        self.cfg = c = config or MPPIConfig()
        p = env.car_params
        self.p, self.dt, self.track = p, env.dt, env.track
        self.v_top = min(c.speed, p["v_max"])
        self.L, self.K_us = p["wheelbase"], p.get("understeer_gradient", 0.0)
        self.margin = p["width"] / 2 + c.edge_margin
        self.rng = np.random.default_rng(c.seed)
        # dense centerline lookup table (periodic), ds = 5 cm
        tr = env.track
        self.Ltr = tr.length
        n = int(round(self.Ltr / 0.05))
        self.ds = self.Ltr / n
        s = np.arange(n) * self.ds
        xy = np.array([tr.point_at(v) for v in s])
        th = np.array([tr.heading(v) for v in s])
        w = np.array([tr.width(v) for v in s])
        line = RacingLine(tr, p, margin=c.line_margin, lat_frac=c.lat_frac, v_max=self.v_top)
        self.tab = dict(x=xy[:, 0], y=xy[:, 1], c=np.cos(th), s=np.sin(th),
                        wl=w[:, 0] - self.margin, wr=w[:, 1] - self.margin,
                        n=line.offset(s), v=line.speed(s))
        self.n_tab = n
        self.sigma = np.array([c.sigma_accel, c.sigma_steer])
        self.reset()

    def reset(self):
        self.u = np.zeros((self.cfg.horizon, 2))       # nominal plan [accel, steer]

    def _lookup(self, s):
        i = np.floor(s / self.ds).astype(np.int64) % self.n_tab   # nearest-below grid cell
        return i

    def solve(self, info):
        c, p, dt = self.cfg, self.p, self.dt
        K, N = c.samples, c.horizon
        eps = self.rng.standard_normal((K, N, 2)) * self.sigma
        U = self.u[None] + eps
        U[..., 0] = np.clip(U[..., 0], -p["b_max"], p["a_max"])
        U[..., 1] = np.clip(U[..., 1], -p["delta_max"], p["delta_max"])
        eps = U - self.u[None]                         # noise actually applied (after clipping)

        x = np.full(K, info["x"]); y = np.full(K, info["y"]); psi = np.full(K, info["psi"])
        v = np.full(K, max(info["vx"], 0.0)); d = np.full(K, info["delta"])
        s = np.full(K, float(info["progress"]) % self.Ltr)
        s0 = s.copy()
        cost = np.zeros(K)
        dmax = p["delta_rate_max"] * dt
        t = self.tab
        d_prev = d.copy()
        for k in range(N):
            a, dc = U[:, k, 0], U[:, k, 1]
            d = d + np.clip(dc - d, -dmax, dmax)          # steering rate limit
            kap = np.tan(d) / (self.L + self.K_us * v * v)
            x = x + v * np.cos(psi) * dt
            y = y + v * np.sin(psi) * dt
            psi = psi + v * kap * dt
            v = np.clip(v + a * dt, 0.0, self.v_top)
            # progress: advance s along the tangent, then one projection correction
            i = self._lookup(s)
            s = s + (t["c"][i] * (x - t["x"][i]) + t["s"][i] * (y - t["y"][i])) - (s - i * self.ds)
            i = self._lookup(s)
            dx, dy = x - t["x"][i], y - t["y"][i]
            s = s + (t["c"][i] * dx + t["s"][i] * dy) - (s - i * self.ds)
            e = -t["s"][i] * dx + t["c"][i] * dy          # lateral offset, left positive
            out = np.maximum(e - t["wl"][i], 0) + np.maximum(-e - t["wr"][i], 0)
            alat = np.maximum(v * v * np.abs(kap) - c.grip_frac * p["a_lat_max"], 0)
            cost += (c.q_contour * (e - t["n"][i]) ** 2 + c.q_speed * (v - t["v"][i]) ** 2
                     + c.q_edge * (out + out * out) + c.q_grip * alat * alat
                     + c.q_dsteer * (dc - d_prev) ** 2)
            d_prev = dc
        prog = np.mod(s - s0 + self.Ltr / 2, self.Ltr) - self.Ltr / 2
        cost -= c.q_progress * prog
        # MPPI control-cost term  lambda * u^T Sigma^-1 eps  (Williams et al. 2017)
        cost += c.lam * np.einsum("nj,knj->k", self.u / self.sigma ** 2, eps)
        w = np.exp(-(cost - cost.min()) / c.lam)
        w /= w.sum()
        self.u = self.u + np.einsum("k,knj->nj", w, eps)
        u0 = self.u[0].copy()
        self.u = np.vstack([self.u[1:], self.u[-1:]])   # shift for next call (warm start)
        self.last_cost = float(cost.min())
        return float(u0[0]), float(u0[1])


class MPPIDriver:
    """policy(obs, info) -> [throttle, steering], same shape as the other drivers."""
    name = "MPPI"

    def __init__(self, env, **overrides):
        self.env = env
        self.mppi = MPPI(env, MPPIConfig(**overrides))
        self.settings = dict(self.mppi.cfg.__dict__)

    def reset(self):
        self.mppi.reset()

    def __call__(self, obs, info):
        a, d = self.mppi.solve(info)
        return self.env.to_action(a, d)
