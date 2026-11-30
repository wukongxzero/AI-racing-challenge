"""Tests for the MuJoCo car (RacingEnv(car="mujoco")). Needs `pip install mujoco`.

    python sim/tests/test_mujoco.py      (or: pytest sim/tests)

The car must behave like the agreed car (same limits as the NumPy car) and env.car_params
must tell the truth about it (grip, understeer), because Pure Pursuit and MPCC plan with them.
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sim import RacingEnv  # noqa: E402
from sim.car_mujoco import MujocoCar, MujocoCarParams  # noqa: E402


def _hold_speed(car, v, steer, steps):
    """Drive the car alone at constant steering, holding speed v; return the last state."""
    for _ in range(steps):
        car.step(float(np.clip(2.0 * (v - car.state[3]), -1, 1)), steer)
    return car.state


def test_interface():
    """Provides what sim/car_interface.py says every car must provide."""
    from sim.car_interface import make_car
    car = make_car("mujoco", MujocoCarParams())
    for attr in ("p", "state", "reset", "step"):
        assert hasattr(car, attr)
    car.reset(1.0, 2.0, 0.5, vx=3.0)
    x, y, psi, vx, vy, r, delta = car.state
    assert abs(x - 1.0) < 1e-6 and abs(y - 2.0) < 1e-6 and abs(psi - 0.5) < 1e-6 and abs(vx - 3.0) < 1e-6
    car.step(0.5, 0.1, grass=False)
    assert len(car.state) == 7 and all(np.isfinite(car.state))


def test_rest_is_still():
    """Standing still: no jitter, no creeping, no bouncing."""
    car = MujocoCar()
    car.reset(0.0, 0.0, 0.0)
    for _ in range(40):
        car.step(0.0, 0.0)
    x, y, psi, vx, vy, r, _ = car.state
    assert max(abs(x), abs(y), abs(vx), abs(vy), abs(r)) < 1e-3
    assert abs(car.data.qpos[2] - car.p.wheel_radius) < 2e-3


def test_launch_brake_top_speed_no_reverse():
    p = MujocoCarParams()
    car = MujocoCar(p)
    car.reset(0.0, 0.0, 0.0)
    for _ in range(20):                                   # 1 s full gas
        car.step(1.0, 0.0)
    assert abs(car.state[3] - p.a_max) < 0.03 * p.a_max   # 5 m/s^2 within 3 %
    for _ in range(60):
        car.step(1.0, 0.0)
    assert abs(car.state[3] - p.v_max) < 0.1              # top speed
    car.reset(0.0, 0.0, 0.0, vx=6.0)
    for _ in range(4):                                    # 0.2 s full brake
        car.step(-1.0, 0.0)
    assert abs((6.0 - car.state[3]) / 0.2 - p.b_max) < 0.03 * p.b_max  # 8 m/s^2 within 3 %
    for _ in range(40):
        car.step(-1.0, 0.0)
    assert abs(car.state[3]) < 0.01                        # stopped, not reversing
    car.reset(0.0, 0.0, 0.0, vx=8.0)
    for _ in range(20):                                   # 1 s coasting: no drag (as agreed)
        car.step(0.0, 0.0)
    assert car.state[3] > 8.0 - 0.02


def test_brakes_do_not_lock():
    """ABS: under full braking the wheels keep turning, so the car still steers."""
    car = MujocoCar()
    car.reset(0.0, 0.0, 0.0, vx=6.0)
    for _ in range(4):
        car.step(-1.0, 0.0)
    vx = car.state[3]
    for i in car._spin_v:
        assert car.data.qvel[i] * car.p.wheel_radius > 0.9 * vx   # rolling, not skidding
    car.reset(0.0, 0.0, 0.0, vx=6.0)
    for _ in range(10):
        car.step(-1.0, 0.3)
    assert car.state[5] > 0.5                              # turning left while braking


def test_abs_at_low_grip():
    """With 30 % less grip full braking asks for more than the tires give: ABS keeps the wheels
    turning and the car brakes at the grip limit mu*g."""
    p = MujocoCarParams()
    p.mu *= 0.7
    car = MujocoCar(p)
    car.reset(0.0, 0.0, 0.0, vx=6.0)
    for _ in range(4):
        car.step(-1.0, 0.0)
    assert abs((6.0 - car.state[3]) / 0.2 - p.mu * 9.81) < 0.03 * p.mu * 9.81
    for i in car._spin_v:
        assert car.data.qvel[i] * p.wheel_radius > 0.75 * car.state[3]


def test_same_result_with_smaller_physics_step():
    """The physics is resolved: halving MuJoCo's time step (2 ms -> 1 ms) changes launch,
    braking, cornering grip and yaw response by less than 2 %."""
    def numbers(dt):
        car = MujocoCar(MujocoCarParams(physics_dt=dt))
        car.reset(0.0, 0.0, 0.0)
        for _ in range(20):
            car.step(1.0, 0.0)
        launch = car.state[3]
        car.reset(0.0, 0.0, 0.0, vx=6.0)
        for _ in range(4):
            car.step(-1.0, 0.0)
        brake = 6.0 - car.state[3]
        car.reset(0.0, 0.0, 0.0, vx=6.0)
        _, _, _, vx, _, r, _ = _hold_speed(car, 6.0, 0.08, 80)
        car.reset(0.0, 0.0, 0.0, vx=4.0)
        yaw = [car.step(0.3, 0.1)["r"] for _ in range(5)][-1]
        return np.array([launch, brake, vx * r, yaw])
    a, b = numbers(0.002), numbers(0.001)
    assert np.all(np.abs(a - b) < 0.02 * np.abs(b)), (a, b)


def test_steering_rate_and_angle_limit():
    env = RacingEnv(car="mujoco")
    env.reset(options={"v0": 2.0})
    deltas = []
    for _ in range(12):
        _, _, _, _, info = env.step([0.0, 1.0])
        deltas.append(info["delta"])
    assert np.all(np.diff(deltas) < 3.2 * 0.05 + 1e-3)    # never faster than 3.2 rad/s
    assert abs(deltas[-1] - 0.42) < 0.01                   # reaches the 0.42 rad limit


def test_left_positive():
    env = RacingEnv(car="mujoco")
    env.reset(options={"v0": 2.0})
    for _ in range(5):
        _, _, _, _, info = env.step([0.0, 1.0])
    assert info["yaw_rate"] > 0 and info["e_c"] > 0


def test_a_lat_max_matches_car():
    """car_params['a_lat_max'] = the most sideways grip the car holds in steady cornering
    (within 5 %), at full and at 70 % friction. Same steady circles as sim/measure_car.py."""
    from sim.measure_car import steady_circle
    for mu_scale in (1.0, 0.7):
        best = max(c["a_y"] for c in (steady_circle("mujoco", mu_scale, v, d)
                                      for v, d in ((4.0, 0.2), (5.0, 0.13), (6.0, 0.1), (7.0, 0.06)))
                   if c["settled"])
        a = RacingEnv(car="mujoco", mu_scale=mu_scale).car_params["a_lat_max"]
        assert abs(best - a) < 0.05 * a, (mu_scale, best, a)


def test_understeer_gradient_matches_car():
    """car_params['understeer_gradient'] matches the steering the car needs beyond the
    geometric angle per m/s^2 of cornering, measured like sim/measure_car.py (below half the
    grip, circles no tighter than the tracks' 2.5 m), within 0.0005, at full and 70 % grip."""
    from sim.measure_car import steady_circle
    for mu_scale in (1.0, 0.7):
        p = RacingEnv(car="mujoco", mu_scale=mu_scale).car_params
        x, y = [], []
        for v, d in ((3.0, 0.06), (4.0, 0.04), (4.0, 0.06), (5.0, 0.04), (6.0, 0.02), (7.0, 0.02)):
            c = steady_circle("mujoco", mu_scale, v, d)
            assert c["settled"] and c["R"] >= 2.5 and c["a_y"] < 0.5 * p["a_lat_max"], c
            x.append(c["a_y"])
            y.append(c["delta"] - math.atan(p["wheelbase"] / math.sqrt(c["R"] ** 2 - p["lr"] ** 2)))
        x, y = np.array(x), np.array(y)
        k_measured = float(x @ y / (x @ x))          # least squares, as in measure_car
        assert abs(k_measured - p["understeer_gradient"]) < 0.0005, (mu_scale, k_measured, p["understeer_gradient"])


def test_grip_shared_matches_both_cars():
    """car_params['grip_shared'] tells the truth: on the MuJoCo car, full brake or full throttle
    in a corner keeps the total acceleration within ~a_lat_max; the NumPy car exceeds it."""
    from sim.car_interface import default_params, make_car

    def largest_total(kind):
        p = default_params(kind)
        best = 0.0
        for d in (0.07, 0.13):
            for thr in (1.0, -1.0):
                car = make_car(kind, p)
                car.reset(0.0, 0.0, 0.0, vx=5.0)
                _hold_speed(car, 5.0, d, 60)
                s = []
                for _ in range(3):
                    car.step(thr, d)
                    s.append(list(car.state))
                s = np.array(s)
                ax = (s[2, 3] - s[0, 3]) / 0.1 - s[1, 4] * s[1, 5]
                ay = s[1, 3] * s[1, 5] + (s[2, 4] - s[0, 4]) / 0.1
                best = max(best, math.hypot(ax, ay))
        return best, p

    total, p = largest_total("mujoco")
    assert p.grip_shared and total < 1.05 * p.a_lat_max, (total, p.a_lat_max)
    total, p = largest_total("numpy")
    assert not p.grip_shared and total > 1.1 * p.a_lat_max, (total, p.a_lat_max)


def test_fitted_model_predicts_the_car():
    """The bicycle model with the MuJoCo car's car_params (the fitted tire numbers, as MPCC
    gets them) predicts fresh drives clearly better than with the NumPy car's Liniger numbers,
    and it is the same model as sim.car_casadi.dynamic_model."""
    from sim.car_casadi import dynamic_model
    from sim.car_numpy import CarParams
    from sim.fit_model import collect, horizon_error, model_rhs, one_step_rms, usable
    p = MujocoCarParams()
    fitted, liniger = (p.B_f, p.C_f, p.B_r, p.C_r), (CarParams.B_f, CarParams.C_f, CarParams.B_r, CarParams.C_r)
    x = np.array([[0.0, 0.0, 0.3, 4.0, 0.2, 1.0]])
    assert np.allclose(model_rhs(x, np.array([1.0]), np.array([0.1]), p, fitted)[0],
                       np.array(dynamic_model(RacingEnv(car="mujoco").car_params)(x[0], [1.0, 0.1])).ravel())
    logged = collect([7], seconds=30.0)
    data = logged[usable(logged, p)]
    good, old = one_step_rms(fitted, data, p), one_step_rms(liniger, data, p)
    # one step ahead: sideways speed clearly better (here 0.078 vs 0.175 m/s), yaw rate about
    # the same (0.202 vs 0.213 rad/s; braking included)
    assert good[1] < 0.6 * old[1] and good[2] < 1.1 * old[2], (good, old)
    # 0.4 s ahead (an MPCC horizon): position error clearly smaller
    h_good, h_old = horizon_error(fitted, logged, p), horizon_error(liniger, logged, p)
    assert h_good["pos_median"] < 0.7 * h_old["pos_median"], (h_good, h_old)


def test_grass_slows():
    env = RacingEnv(car="mujoco", off_track="grass")
    env.reset(options={"e_c0": 1.2, "v0": 6.0})             # start on grass
    for _ in range(40):
        _, _, term, _, info = env.step([1.0, 0.0])
    assert not term and info["off_track"] and info["vx"] < 3.0


def test_wheelspin_is_limited():
    """Full throttle on grass at low grip: the wheels spin, but never faster than top speed at
    the rim (the motor's limit). Unlimited wheelspin once made the car hop and flip."""
    p = MujocoCarParams()
    p.mu *= 0.6
    car = MujocoCar(p)
    car.reset(0.0, 0.0, 0.0, vx=1.0)
    fastest = 0.0
    for k in range(80):
        car.step(1.0, 0.3 * math.sin(k / 6), grass=True)
        fastest = max(fastest, max(abs(car.data.qvel[i]) * p.wheel_radius for i in car._spin_v))
        assert car.upright
    assert fastest < p.v_max + 0.5, fastest


def test_stays_sane_under_random_driving():
    """Random commands for 2 minutes on grass and track at low grip: the car never flips, never
    leaves the ground by more than a few mm, and every number stays finite."""
    rng = np.random.default_rng(0)
    env = RacingEnv(car="mujoco", track="hidden", mu_scale=0.6, time_limit=120.0, log=False)
    env.reset(seed=0)
    car, a = env._car, np.zeros(2)
    for k in range(2400):
        if k % 10 == 0:
            a = rng.uniform(-1.0, 1.0, 2)
        _, _, term, trunc, info = env.step(a)
        assert car.upright and np.all(np.isfinite(car.state))
        assert abs(car.data.qpos[2] - car.p.wheel_radius) < 0.005
        if term or trunc:
            break


def test_upright_in_hard_corner():
    """Full steering at top speed: the car slides but does not roll over or bounce."""
    car = MujocoCar()
    car.reset(0.0, 0.0, 0.0, vx=8.0)
    for _ in range(40):
        car.step(1.0, 0.42)
        assert car.upright
    assert abs(car.data.qpos[2] - car.p.wheel_radius) < 0.02


def test_drives_laps_and_is_repeatable():
    """The demo controller laps both tracks without leaving the road, and the same run
    gives exactly the same result twice (needed for seeds and fair comparisons)."""
    sys.path.insert(0, os.path.join(ROOT, "sim", "examples"))
    from drive_lap import controller
    for track in ("training", "hidden"):
        times = []
        for _ in range(2):
            env = RacingEnv(car="mujoco", track=track, max_laps=1, time_limit=60.0, log=False)
            _, info = env.reset(seed=0)
            done = False
            while not done:
                _, _, term, trunc, info = env.step(controller(env, info))
                done = term or trunc
            assert env.lap == 1 and info["off_track_count"] == 0, (track, info["off_track_count"])
            times.append(env.lap_times[0])
        assert times[0] == times[1], times


def test_mu_scale_and_params():
    env = RacingEnv(car="mujoco")
    base = env.car_params["mu"]
    env.reset(options={"mu_scale": 0.7})
    assert abs(env.car_params["mu"] - 0.7 * base) < 1e-12
    env.step([0.5, 0.0])
    assert np.allclose(env._car.model.geom_friction[env._car._tires, 0], 0.7 * base)
    for k in ("wheelbase", "mu", "a_lat_max", "understeer_gradient", "v_max", "a_max", "b_max",
              "delta_max", "delta_rate_max", "width", "length", "dt"):
        assert k in env.car_params and math.isfinite(env.car_params[k]), k


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(exc))
    sys.exit(1 if failed else 0)
