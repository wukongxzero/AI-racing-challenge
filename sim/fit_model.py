"""Fit the team's bicycle model to the MuJoCo car (system identification by least squares).

    python -m sim.fit_model                 # collect drives, fit, print the comparison

Why: MPCC plans with a model (sim/car_casadi.py, the dynamic bicycle model with Pacejka
tires). The MuJoCo car is not built from those equations, so its tire numbers have to be
measured. This script finds the tire numbers that make the model predict the MuJoCo car best.

What is fitted and what is not:
  * model: the exact equations of sim.car_casadi.dynamic_model (x = [X, Y, psi, vx, vy, r],
    u = [a, delta]); mass, yaw inertia, lf, lr are the car's own values (known).
  * peak tire force D = mu * axle load (measured: the car's grip is exactly mu * weight).
  * fitted: the tire shape numbers B_f, C_f, B_r, C_r (E = 0, as in Liniger's model).
How: log drives of the MuJoCo car at 20 Hz (random steering and throttle at 1.5-8 m/s, plus
demo laps of the training track). For each 50 ms step the model predicts the next state from
the logged state, the commanded acceleration (throttle * a_max or b_max) and the logged wheel
angle (it moves linearly within the step, as the rate limiter makes it). Least squares
(scipy.optimize.least_squares) minimises the one-step errors in vx, vy and yaw rate, each
divided by its typical size. Steps below 1 m/s (the model breaks down at standstill) and at top
speed (motor cut-off) are left out. Braking steps are included (the car brakes at b_max, as
the model assumes); leaving them out made the model predict the yaw rate while braking clearly
worse (0.36 vs 0.29 rad/s one step ahead) and the 0.4 s error larger (10.7 vs 8.7 cm).
Checked on separate drives (different random seeds + the hidden track): one-step errors and
the error after 0.4 s (an MPCC horizon) of open-loop prediction, compared with the NumPy car's
tire numbers (Liniger) that the MuJoCo car's car_params had before.

Stiffness cap (B <= 10). The best fit wants very stiff tires (B_f ~130, B_r at the search
limit 200: the MuJoCo car barely slips) and predicts best (3.6 cm / 1.3 deg after 0.4 s;
2.9 cm / 1.4 deg when fitted without braking steps), but the team's dynamic
MPCC (2 RK4 sub-steps per 50 ms) then crawls without a lap: stiff tires make its solves slow
and its coarse integration poor. Tested with the MPCC driving the MuJoCo car:
  * controllers/mpc/driver.py RACE preset (horizon 8, at most 35 ms per solve): B <= 5, 8, 10
    -> 0 fallbacks, laps as with the Liniger numbers (median solve ~10 ms, 95 % < 15 ms, as
    with Liniger); B <= 15 -> 12-81 fallbacks and a slow first lap; B <= 20 -> 96-720.
  * eval/drivers.py MPCC (horizon 6, no time limit): fine up to B <= 20, B <= 30 left the road.
B <= 10 is the stiffest that the RACE preset runs as before. Those numbers are the MuJoCo
car's car_params; the uncapped fit is printed too (for an MPCC with more integration
sub-steps or more time per solve). Run this script for the comparison with the Liniger
numbers (the numbers in sim/README.md come from it). One honest gap: while braking, the
Liniger numbers still predict the yaw rate one step ahead a little better.
"""
from __future__ import annotations

import math

import numpy as np

from .car_numpy import G, CarParams

STEP = 0.05          # control period (s)
SUB = 10             # RK4 sub-steps per control step for the model (as the NumPy car)


# ----------------------------------------------------------------------------- model
def model_rhs(x, a, delta, p, tire):
    """Dynamic bicycle model, vectorised over samples (same equations as sim.car_casadi).
    x: (n, 6) [X, Y, psi, vx, vy, r]; a, delta: (n,); tire: (B_f, C_f, B_r, C_r)."""
    B_f, C_f, B_r, C_r = tire
    L = p.lf + p.lr
    Fzf, Fzr = p.mass * G * p.lr / L, p.mass * G * p.lf / L
    psi, vx, vy, r = x[:, 2], x[:, 3], x[:, 4], x[:, 5]
    vxs = np.maximum(vx, 1e-3)
    af = delta - np.arctan2(vy + p.lf * r, vxs)
    ar = -np.arctan2(vy - p.lr * r, vxs)
    Fyf = p.mu * Fzf * np.sin(C_f * np.arctan(B_f * af))
    Fyr = p.mu * Fzr * np.sin(C_r * np.arctan(B_r * ar))
    cd, sd = np.cos(delta), np.sin(delta)
    return np.stack([vx * np.cos(psi) - vy * np.sin(psi),
                     vx * np.sin(psi) + vy * np.cos(psi),
                     r,
                     a - Fyf * sd / p.mass + vy * r,
                     (Fyf * cd + Fyr) / p.mass - vx * r,
                     (p.lf * Fyf * cd - p.lr * Fyr) / p.Iz], axis=1)


def predict_step(x, a, d0, d1, p, tire, sub=SUB):
    """One 50 ms step with RK4; the wheel angle moves linearly from d0 to d1."""
    h = STEP / sub
    for k in range(sub):
        t0, t1 = k / sub, (k + 1) / sub
        da, dm, db = d0 + (d1 - d0) * t0, d0 + (d1 - d0) * (t0 + t1) / 2, d0 + (d1 - d0) * t1
        k1 = model_rhs(x, a, da, p, tire)
        k2 = model_rhs(x + 0.5 * h * k1, a, dm, p, tire)
        k3 = model_rhs(x + 0.5 * h * k2, a, dm, p, tire)
        k4 = model_rhs(x + h * k3, a, db, p, tire)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


# ------------------------------------------------------------------------------ data
def _random_drive(car, rng, seconds):
    """Smooth random steering and throttle (held 0.25-1 s, steering filtered), mixed speeds."""
    p = car.p
    car.reset(0.0, 0.0, 0.0, vx=float(rng.uniform(1.5, 6.0)))
    rows, steer, thr, v_goal, hold = [], 0.0, 0.0, 4.0, 0
    for _ in range(round(seconds / STEP)):
        if hold <= 0:
            hold = int(rng.integers(5, 21))
            target = float(rng.uniform(-1, 1)) * p.delta_max * float(rng.choice([0.3, 0.6, 1.0]))
            v_goal = float(rng.uniform(1.5, 8.0))
        hold -= 1
        steer += 0.3 * (target - steer)
        thr = float(np.clip(1.5 * (v_goal - car.state[3]), -1.0, 1.0))
        before = list(car.state)
        car.step(thr, steer)
        rows.append(before + [thr] + list(car.state))
    return rows


def _lap_drive(track, car_kind="mujoco"):
    """Laps with the demo controller (realistic racing inputs)."""
    import os
    import sys
    from .env import RacingEnv
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples"))
    from drive_lap import controller
    env = RacingEnv(car=car_kind, track=track, max_laps=2, time_limit=90.0, log=False)
    _, info = env.reset(seed=0)
    rows, done = [], False
    while not done:
        before = list(env._car.state)
        action = controller(env, info)
        _, _, term, trunc, info = env.step(action)
        rows.append(before + [float(action[0])] + list(env._car.state))
        done = term or trunc
    return rows


def collect(seeds, seconds=60.0, track=None):
    """Logged steps as an array: 7 state values before, throttle, 7 state values after
    (state = x, y, psi, vx, vy, r, delta)."""
    from .car_mujoco import MujocoCar
    rows = []
    for s in seeds:
        rows += _random_drive(MujocoCar(), np.random.default_rng(s), seconds)
    if track is not None:
        rows += _lap_drive(track)
    return np.array(rows)


def usable(data, p):
    """Steps the model is meant for: moving (> 1 m/s) and below top speed."""
    before_vx, after_vx = data[:, 3], data[:, 11]
    return (before_vx > 1.0) & (after_vx > 1.0) & (before_vx < p.v_max - 0.2)


def _split(data, p):
    """Model inputs and targets from logged steps."""
    x0 = data[:, 0:6]
    thr = data[:, 7]
    a = np.where(thr >= 0, thr * p.a_max, thr * p.b_max)
    return x0, a, data[:, 6], data[:, 14], data[:, 8:14]


# ------------------------------------------------------------------------------- fit
SCALE = np.array([0.02, 0.02, 0.05])   # typical one-step changes of vx, vy, r: residual units


def residuals(tire, data, p):
    x0, a, d0, d1, x1 = _split(data, p)
    pred = predict_step(x0, a, d0, d1, p, tire)
    return ((pred[:, 3:6] - x1[:, 3:6]) / SCALE).ravel()


STARTS = ((2.6, 1.2, 3.4, 1.27), (20.0, 1.0, 20.0, 1.0), (150.0, 0.6, 150.0, 0.6),
          (60.0, 1.8, 10.0, 1.8), (5.0, 1.5, 50.0, 0.8))


STIFFNESS_CAP = 10.0   # largest B allowed (see "Stiffness cap" above)


def fit(data, p, starts=STARTS, b_max=STIFFNESS_CAP):
    """Least squares from several starting guesses (the problem has more than one dip; one
    start got stuck in a worse one); keeps the best. b_max caps B_f and B_r (None = 200)."""
    from scipy.optimize import least_squares
    b_max = 200.0 if b_max is None else b_max
    best = None
    for start in starts:
        start = np.clip(start, 0.5, [b_max, 2.0, b_max, 2.0])
        res = least_squares(residuals, start, args=(data, p),
                            bounds=([0.5, 0.5, 0.5, 0.5], [b_max, 2.0, b_max, 2.0]), x_scale="jac")
        if best is None or res.cost < best.cost:
            best = res
    return tuple(float(v) for v in best.x), best


def one_step_rms(tire, data, p):
    x0, a, d0, d1, x1 = _split(data, p)
    err = predict_step(x0, a, d0, d1, p, tire)[:, 3:6] - x1[:, 3:6]
    return np.sqrt(np.mean(err ** 2, axis=0))           # vx, vy, r


def horizon_error(tire, data, p, steps=8):
    """Open-loop prediction over `steps` x 50 ms from each start (an MPCC horizon): median and
    90th percentile of position error (m) and heading error (rad) at the end. Uses runs of
    consecutive usable steps only."""
    ok = usable(data, p)
    pos, head = [], []
    for i in range(len(data) - steps):
        if not ok[i:i + steps].all():
            continue
        # consecutive logged rows (the 'after' of one is the 'before' of the next)
        if not np.allclose(data[i + 1:i + steps, 0:7], data[i:i + steps - 1, 8:15]):
            continue
        x = data[i:i + 1, 0:6].copy()
        for k in range(steps):
            row = data[i + k:i + k + 1]
            x0, a, d0, d1, _ = _split(row, p)
            x = predict_step(x, a, d0, d1, p, tire)
        true = data[i + steps - 1, 8:14]
        pos.append(math.hypot(x[0, 0] - true[0], x[0, 1] - true[1]))
        head.append(abs((x[0, 2] - true[2] + math.pi) % (2 * math.pi) - math.pi))
    pos, head = np.array(pos), np.array(head)
    return {"n": len(pos), "pos_median": float(np.median(pos)), "pos_p90": float(np.percentile(pos, 90)),
            "head_median": float(np.median(head)), "head_p90": float(np.percentile(head, 90))}


def understeer_of(tire, p):
    """Understeer gradient the fitted tires give (textbook formula, small slip: C = B*C*D)."""
    B_f, C_f, B_r, C_r = tire
    L = p.lf + p.lr
    c_front = B_f * C_f * p.mu * p.mass * G * p.lr / L
    c_rear = B_r * C_r * p.mu * p.mass * G * p.lf / L
    return p.mass / L * (p.lr / c_front - p.lf / c_rear)


def main():
    from .car_mujoco import MujocoCarParams
    p = MujocoCarParams()
    liniger = (CarParams.B_f, CarParams.C_f, CarParams.B_r, CarParams.C_r)
    print("collecting fitting drives (seeds 0-5, 60 s each + 2 laps of the training track) ...")
    train = collect(range(6), track="training")
    print("collecting check drives (seeds 100-102 + 2 laps of the hidden track) ...")
    check = collect(range(100, 103), track="hidden")
    tr, ck = train[usable(train, p)], check[usable(check, p)]
    print(f"usable steps: fitting {len(tr)} of {len(train)}, checking {len(ck)} of {len(check)}")
    tire, _ = fit(tr, p)
    free, _ = fit(tr, p, b_max=None)
    in_params = (p.B_f, p.C_f, p.B_r, p.C_r)
    print(f"fitted, B <= {STIFFNESS_CAP:g}:  B_f {tire[0]:.3f}  C_f {tire[1]:.4f}  B_r {tire[2]:.3f}  C_r {tire[3]:.4f}"
          f"   (in car_params now: {tuple(round(v, 4) for v in in_params)})")
    print(f"fitted, no cap:   B_f {free[0]:.3f}  C_f {free[1]:.4f}  B_r {free[2]:.3f}  C_r {free[3]:.4f}")
    print(f"Liniger:          {liniger}")
    print(f"understeer gradient of the models: capped {understeer_of(tire, p):.4f}, no cap {understeer_of(free, p):.4f} "
          f"(measured on the car: {p.understeer_gradient:.4f})")
    for name, t in (("Liniger tires", liniger), (f"fitted, B <= {STIFFNESS_CAP:g}", tire), ("fitted, no cap", free)):
        rms = one_step_rms(t, ck, p)
        h = horizon_error(t, check, p)
        print(f"{name:24s} one-step RMS error: vx {rms[0]:.4f} m/s, vy {rms[1]:.4f} m/s, yaw rate {rms[2]:.4f} rad/s | "
              f"after 0.4 s: position {h['pos_median'] * 100:.1f} cm (90 % {h['pos_p90'] * 100:.1f}), "
              f"heading {math.degrees(h['head_median']):.2f} deg (90 % {math.degrees(h['head_p90']):.2f}) [{h['n']} starts]")


if __name__ == "__main__":
    main()
