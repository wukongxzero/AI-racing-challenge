"""Human vs AI ghost car (game mode 1) - Nathaly.

    python -m game.race                              # you vs Pure Pursuit, training track, 2 laps
    python -m game.race --ai mpcc --track hidden     # race the MPCC's ghost on the hidden track
    python -m game.race --ai none                    # time trial, no ghost
    python -m game.race --ai ppo --track hidden      # race PPO (default model runs/ppo/dr_s2_mj)
    python -m game.race --ai ppo --ppo-model runs/ppo/dr_s1 --car numpy   # an older NumPy-car model
    python -m game.race --laps 3 --car numpy

How it works
  1. The AI drives its laps first, headless, on its own copy of the env (same car, same
     track, same 20 Hz commands). Its trajectory is recorded: that's the ghost. Recording
     first means a slow controller (MPCC solves, PPO inference) can't make the game stutter.
  2. You drive in real time with the arrow keys (sim/teleop.py, same limits as the
     controllers, assists ON by default - reported on the results screen).
  3. The ghost is replayed at the same race time as you. It never touches your car
     (separate envs), like ghost cars in racing games.
  4. After your last lap: results screen with both lap times. R = race again, Esc = quit.

Keys: Up = gas, Down = brake, Left/Right = steer, Z = close-up / whole track,
      A = steering assist on/off, B = braking assist on/off, R = restart, Esc = quit.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from sim import RacingEnv
from sim.teleop import KeyboardTeleop
from sim.viewer import TopDownView

HUMAN_COLOR = (220, 40, 40)
HUMAN_OFF_COLOR = (240, 140, 30)
GHOST_COLOR = (90, 160, 255)
CLOSE_UP = 3.0
COUNTDOWN = 3.0          # s


# ------------------------------------------------------------------------ AI drivers
def ai_names():
    from eval.evaluate import DRIVERS
    names = ["none"] + list(DRIVERS)
    return names if "ppo" in names else names + ["ppo"]


PPO_DEFAULT = "runs/ppo/dr_s2_mj"      # Pavan's pick: MuJoCo car, cleanest seed


def make_ai(name, env, args=None):
    if name == "ppo":           # built here so the game controls which model folder is used
        from controllers.ppo.driver import PPODriver
        path = getattr(args, "ppo_model", None) or PPO_DEFAULT
        driver = PPODriver(path)
        print(f"PPO ghost: {driver.model_path}")
        return "PPO", (lambda obs, info: driver(info))
    from eval.evaluate import DRIVERS
    if name in DRIVERS:
        label, make = DRIVERS[name]
        return label, make(env, None)
    raise SystemExit(f"unknown --ai {name!r}")


def record_ghost(name, args, view):
    """Run the AI headless for the race laps and return its trajectory + lap times."""
    env = RacingEnv(car=args.car, track=args.track, off_track="grass",
                    max_laps=args.laps, time_limit=args.ghost_time_limit)
    label, driver = make_ai(name, env, args)
    if hasattr(driver, "reset"):
        driver.reset()
    obs, info = env.reset(seed=0)
    rows = [(info["t"], info["x"], info["y"], info["psi"], info["progress"])]
    done = False
    t_wall = time.perf_counter()
    while not done:
        obs, _, terminated, truncated, info = env.step(driver(obs, info))
        rows.append((info["t"], info["x"], info["y"], info["psi"], info["progress"]))
        done = terminated or truncated
        if time.perf_counter() - t_wall > 0.25:          # keep the window alive + show progress
            t_wall = time.perf_counter()
            if not view.draw([], f"Recording the {label} ghost...  {info['t']:5.1f} s of race time"
                                 f"   lap {info['lap'] + 1}/{args.laps}\n(Esc = quit)"):
                raise SystemExit
    g = np.array(rows)
    ghost = {"label": label, "t": g[:, 0], "x": g[:, 1], "y": g[:, 2], "psi": np.unwrap(g[:, 3]),
             "progress": np.maximum.accumulate(g[:, 4]), "lap_times": list(env.lap_times),
             "off_track": info["off_track_count"], "finished": env.lap >= args.laps}
    env.close()
    return ghost


def ghost_pose(ghost, t):
    """Ghost position at race time t (it stays parked at its last point when done)."""
    t = min(t, ghost["t"][-1])
    return {"x": float(np.interp(t, ghost["t"], ghost["x"])),
            "y": float(np.interp(t, ghost["t"], ghost["y"])),
            "psi": float(np.interp(t, ghost["t"], ghost["psi"])),
            "color": GHOST_COLOR}


def gap_to_ghost(ghost, t, progress):
    """Seconds you are behind (+) or ahead (-) of the ghost at the same point of the race."""
    if progress > ghost["progress"][-1]:
        return None
    t_ghost = float(np.interp(progress, ghost["progress"], ghost["t"]))
    return t - t_ghost


# ------------------------------------------------------------------------- the race
def fmt(t):
    return "  --  " if t is None or not math.isfinite(t) else f"{t:6.2f} s"


def hud(info, env, teleop, ghost, args, t_race):
    laps = " ".join(fmt(x) for x in env.lap_times) or "-"
    line1 = (f"YOU  lap {min(env.lap + 1, args.laps)}/{args.laps}   time {t_race:6.2f} s   "
             f"speed {info['vx']:4.1f} m/s   off-track {info['off_track_count']}   laps: {laps}")
    lines = [line1]
    if ghost is not None:
        gap = gap_to_ghost(ghost, t_race, info["progress"])
        gap_txt = ("ghost finished" if gap is None else
                   f"{abs(gap):.2f} s {'behind' if gap > 0 else 'ahead of'} the ghost")
        lines.append(f"GHOST ({ghost['label']}, blue)   {gap_txt}")
    lines.append(f"assists: steer {'ON' if teleop.steer_assist else 'off'} (A)   "
                 f"brake {'ON' if teleop.brake_assist else 'off'} (B)   Z zoom   R restart   Esc quit")
    return "\n".join(lines)


def results_text(env, ghost, teleop, args):
    you_best = min(env.lap_times) if env.lap_times else None
    you_total = sum(env.lap_times) if env.lap_times else None
    lines = ["RESULTS", "",
             f"YOU    laps: {' '.join(fmt(x) for x in env.lap_times)}   best {fmt(you_best)}   "
             f"total {fmt(you_total)}   off-track {env.off_track_count}",
             f"       assists used: steer {'ON' if teleop.steer_assist else 'off'}, "
             f"brake {'ON' if teleop.brake_assist else 'off'}"]
    if ghost is not None:
        g_best = min(ghost["lap_times"]) if ghost["lap_times"] else None
        g_total = sum(ghost["lap_times"]) if ghost["finished"] else None
        lines.append(f"{ghost['label']:6s} laps: {' '.join(fmt(x) for x in ghost['lap_times'])}   "
                     f"best {fmt(g_best)}   total {fmt(g_total)}   off-track {ghost['off_track']}")
        lines.append("")
        if you_total is not None and g_total is not None:
            diff = you_total - g_total
            lines.append("YOU WIN!" if diff < 0 else f"{ghost['label']} wins")
            lines.append(f"by {abs(diff):.2f} s")
    lines += ["", "R = race again     Esc = quit"]
    return "\n".join(lines)


def race(args, view, ghost):
    """One race. Returns True to race again, False to quit."""
    import pygame
    env = RacingEnv(car=args.car, track=args.track, off_track="grass", max_laps=args.laps)
    teleop = KeyboardTeleop(env.car_params, track=env.track, steer_assist=not args.no_assist)
    obs, info = env.reset(seed=0)
    me = lambda: {"x": info["x"], "y": info["y"], "psi": info["psi"],
                  "color": HUMAN_OFF_COLOR if info["off_track"] else HUMAN_COLOR}

    # countdown (the ghost waits on the start line too)
    t0 = time.perf_counter()
    while (left := COUNTDOWN - (time.perf_counter() - t0)) > 0:
        cars = ([ghost_pose(ghost, 0.0)] if ghost else []) + [me()]
        if not view.draw(cars, f"   {math.ceil(left)}   \nUp = gas, arrows = steer", center=(info["x"], info["y"])):
            return False
        time.sleep(0.03)

    prev = pygame.key.get_pressed()
    next_frame = time.perf_counter()
    done = False
    while not done:
        pygame.event.pump()
        keys = pygame.key.get_pressed()
        pressed = lambda k: keys[k] and not prev[k]
        if pressed(pygame.K_r):
            env.close()
            return True
        if pressed(pygame.K_a):
            teleop.steer_assist = not teleop.steer_assist
        if pressed(pygame.K_b):
            teleop.brake_assist = not teleop.brake_assist
        if pressed(pygame.K_z):
            view.set_zoom(1.0 if view.zoom > 1.0 else CLOSE_UP)
        prev = keys

        action = teleop.action_from_pygame(info["vx"], s=info["s"])
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if info["lap_completed"]:
            lap = env.lap_log[-1]
            print(f"you, lap {lap['lap']}: {lap['lap_time']:.2f} s  off-track {lap['off_track_count']}")

        t_race = info["t"]
        cars = ([ghost_pose(ghost, t_race)] if ghost else []) + [me()]   # you drawn on top
        if not view.draw(cars, hud(info, env, teleop, ghost, args, t_race), center=(info["x"], info["y"])):
            env.close()
            return False

        next_frame += env.dt                                  # real time: 20 steps per second
        time.sleep(max(0.0, next_frame - time.perf_counter()))
        next_frame = max(next_frame, time.perf_counter())

    # results screen: whole track, both cars parked
    view.set_zoom(1.0)
    text = results_text(env, ghost, teleop, args)
    print(text)
    final = ([ghost_pose(ghost, 1e9)] if ghost else []) + [me()]
    env.close()
    while True:
        if not view.draw(final, text):
            return False
        if pygame.key.get_pressed()[pygame.K_r]:
            view.set_zoom(CLOSE_UP)
            return True
        time.sleep(0.03)


def main():
    ap = argparse.ArgumentParser(description="Human vs AI ghost car")
    ap.add_argument("--ai", default="pure_pursuit", help=f"ghost driver: {', '.join(ai_names())}")
    ap.add_argument("--track", default="training")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--car", default="mujoco", choices=["mujoco", "numpy"])
    ap.add_argument("--no-assist", action="store_true", help="start with the steering assist off")
    ap.add_argument("--ghost-time-limit", type=float, default=180.0)
    ap.add_argument("--ppo-model", default=None,
                    help=f"PPO run folder (with best/ or final/), default {PPO_DEFAULT}")
    args = ap.parse_args()
    if args.ai not in ai_names():
        ap.error(f"--ai must be one of {ai_names()}")

    probe = RacingEnv(car=args.car, track=args.track)
    p = probe.car_params
    view = TopDownView(probe.track, car_length=p["length"], car_width=p["width"], zoom=CLOSE_UP,
                       caption="AI Racing Challenge - Human vs AI ghost")
    probe.close()

    ghost = None if args.ai == "none" else record_ghost(args.ai, args, view)
    if ghost is not None:
        print(f"ghost {ghost['label']}: laps {[round(x, 2) for x in ghost['lap_times']]}, "
              f"off-track {ghost['off_track']}")
    while race(args, view, ghost):
        pass
    view.close()


if __name__ == "__main__":
    main()
