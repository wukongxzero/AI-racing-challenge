"""Measure a car's handling numbers from test drives (the same for the NumPy and MuJoCo car).

    python -m sim.measure_car --car mujoco            # grip, understeer, launch, braking
    python -m sim.measure_car --car numpy --mu-scales 1.0 0.7

What it measures (the values env.car_params reports, so they can be checked):
  * launch: speed after 1 s of full throttle from rest (should be about a_max)
  * braking: deceleration over 0.2 s of full brake from 6 m/s (should be about b_max)
  * grip a_lat_max: steady circles. For each speed and steering angle the car drives a
    circle at held speed for 5 s; sideways acceleration a_y = vx * yaw_rate, averaged
    over the last 1.5 s. Only runs that settled count (the two halves of that window agree
    within 2 %, ripple < 10 %, speed within 0.2 m/s of the target); a_lat_max = the largest
    settled a_y. Holding speed in a circle needs some throttle
    (the tires drag), so this is the grip available while cornering at constant speed.
  * understeer K: on the settled circles below half the grip and no tighter than the
    tracks' tightest corner (R >= 2.5 m), the steering the car needs beyond the geometric
    (no-slip) angle: delta - atan(L / sqrt(R^2 - lr^2)) = K * a_y (least-squares slope
    through the origin; R = radius of the centre of mass's circle). Tighter circles than
    any corner on the tracks are left out: there the MuJoCo car's wide tires scrub.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from .car_interface import default_params, make_car
from .car_numpy import G

SPEEDS = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
MIN_RADIUS = 2.5    # m, the tightest corner allowed on our tracks
STEERS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30)


def _car(kind, mu_scale):
    p = default_params(kind)
    p.mu *= mu_scale
    return make_car(kind, p), p


def steady_circle(kind, mu_scale, v, steer, seconds=5.0, average=1.5):
    """Drive a circle at held speed v and constant steering. Returns a dict: settled, vx, a_y,
    R (radius of the centre of mass's path) and delta (actual wheel angle)."""
    car, p = _car(kind, mu_scale)
    car.reset(0.0, 0.0, 0.0, vx=v)
    n, k = round(seconds / p.dt), round(average / p.dt)
    rows = []
    for _ in range(n):
        car.step(float(np.clip(5.0 * (v - car.state[3]), -1.0, 1.0)), steer)   # hold speed
        rows.append(car.state)
    s = np.array(rows[-k:])
    vx, r, delta = s[:, 3], s[:, 5], s[:, 6]
    ay = vx * r
    scale = max(abs(ay.mean()), 0.5)
    h = len(ay) // 2
    settled = (abs(ay[:h].mean() - ay[h:].mean()) < 0.02 * scale and np.ptp(ay) < 0.10 * scale
               and abs(vx.mean() - v) < 0.2)
    return {"v": v, "steer": steer, "settled": bool(settled), "vx": vx.mean(), "a_y": ay.mean(),
            "R": vx.mean() / max(r.mean(), 1e-9), "delta": delta.mean()}


def measure(kind="mujoco", mu_scale=1.0, verbose=True):
    car, p = _car(kind, mu_scale)
    L, lr = p.wheelbase, p.lr
    out = {}
    car.reset(0.0, 0.0, 0.0)
    for _ in range(round(1.0 / p.dt)):
        car.step(1.0, 0.0)
    out["launch"] = car.state[3]
    car.reset(0.0, 0.0, 0.0, vx=6.0)
    for _ in range(round(0.2 / p.dt)):
        car.step(-1.0, 0.0)
    out["braking"] = (6.0 - car.state[3]) / 0.2

    circles = [steady_circle(kind, mu_scale, v, d) for v in SPEEDS for d in STEERS]
    settled = [c for c in circles if c["settled"]]
    a_lat = max(c["a_y"] for c in settled)
    lin = [c for c in settled if 0.5 < c["a_y"] < 0.5 * a_lat and c["R"] >= MIN_RADIUS]
    x = np.array([c["a_y"] for c in lin])
    y = np.array([c["delta"] - math.atan(L / math.sqrt(c["R"] ** 2 - lr ** 2))   # beyond the
                  for c in lin])                                                 # geometric angle
    K = float(x @ y / (x @ x))
    out.update(a_lat_max=a_lat, a_lat_over_mu_g=a_lat / (p.mu * G), understeer_K=K,
               K_fit_rms=float(np.sqrt(np.mean((y - K * x) ** 2))), n_settled=len(settled),
               n_circles=len(circles))
    if verbose:
        print(f"{kind} car, mu_scale {mu_scale} (mu = {p.mu:.3f}, mu*g = {p.mu * G:.2f} m/s^2)")
        print(f"  launch 0-1 s     {out['launch']:.2f} m/s^2   (a_max {p.a_max})")
        print(f"  braking 0.2 s    {out['braking']:.2f} m/s^2   (b_max {p.b_max})")
        print(f"  a_lat_max        {a_lat:.2f} m/s^2 = {out['a_lat_over_mu_g']:.3f} mu g   "
              f"(car_params says {p.a_lat_max:.2f}; {len(settled)}/{len(circles)} circles settled)")
        print(f"  understeer K     {K:.4f} rad/(m/s^2)   (car_params says {p.understeer_gradient:.4f}; "
              f"fit rms {out['K_fit_rms'] * 1000:.2f} mrad over {len(lin)} circles)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car", default="mujoco", choices=["numpy", "mujoco"])
    ap.add_argument("--mu-scales", type=float, nargs="+", default=[1.0, 0.7])
    args = ap.parse_args()
    for m in args.mu_scales:
        measure(args.car, m)


if __name__ == "__main__":
    main()
