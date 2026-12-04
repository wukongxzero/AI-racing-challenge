"""Watch drivers race each other as ghosts (same track, same car, no collisions).

Each driver gets its own copy of the simulator; all copies are stepped together and drawn
in one window. First version of the game's "all-AI race" mode.

From the repository root:
    python -m eval.race                                   # Pure Pursuit vs MPCC, 1 lap, live window
    python -m eval.race --laps 2 --track hidden
    python -m eval.race --video race.mp4                  # save a video instead (no window)
    python -m eval.race --drivers pure_pursuit            # just one driver
    python -m eval.race --zoom 3                          # close-up camera following the leader
    python -m eval.race --drivers pure_pursuit mpcc mpcc_robust ppo --track hidden --laps 2 --video showcase.mp4
"""
from __future__ import annotations

import argparse
import time

from sim import RacingEnv
from eval.evaluate import DRIVERS
from eval.plots import DRIVER_COLORS


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drivers", nargs="+", default=["pure_pursuit", "mpcc"], choices=list(DRIVERS))
    ap.add_argument("--track", default="training")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--mu-scale", type=float, default=1.0)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--video", default=None, help="save an MP4 here instead of opening a window")
    ap.add_argument("--mpcc-speed", type=float, default=8.0)
    ap.add_argument("--mpcc-horizon", type=int, default=6)
    ap.add_argument("--mpcc-substeps", type=int, default=2)
    ap.add_argument("--controllers-assume-mu", type=float, default=None)
    ap.add_argument("--car", default="mujoco")     # the final results use the MuJoCo car
    ap.add_argument("--bestmodel", default="runs/ppo/dr_s2_mj", help="PPO run folder (for --drivers ppo)")
    args = ap.parse_args()

    racers = []
    for key in args.drivers:
        name, make = DRIVERS[key]
        print(f"loading {name} ...", flush=True)
        env = RacingEnv(car=args.car, track=args.track, off_track="grass", max_laps=args.laps,
                        time_limit=60.0 * args.laps + 60.0, mu_scale=args.mu_scale)
        plan_env = env
        if args.controllers_assume_mu is not None:
            from eval.drivers import AssumedGrip
            plan_env = AssumedGrip(env, args.controllers_assume_mu, car=args.car)
        policy = make(plan_env, args)
        obs, info = env.reset(seed=0)
        if hasattr(policy, "reset"):
            policy.reset()
        color = hex_to_rgb(DRIVER_COLORS.get(name.lower(), "#e87ba4"))
        racers.append({"name": name, "env": env, "policy": policy, "obs": obs, "info": info,
                       "done": False, "color": color, "finish": None})

    from sim.viewer import TopDownView
    p = racers[0]["env"].car_params
    view = TopDownView(racers[0]["env"].track, car_length=p["length"], car_width=p["width"],
                       caption="AI race: " + " vs ".join(r["name"] for r in racers),
                       headless=bool(args.video), zoom=args.zoom)
    frames = []
    t0 = time.perf_counter()
    t = 0.0
    while True:
        for r in racers:
            if r["done"]:
                continue
            action = r["policy"](r["obs"], r["info"])
            r["obs"], _, term, trunc, r["info"] = r["env"].step(action)
            if r["info"]["lap_completed"]:
                print(f"{r['name']}: lap {r['info']['lap']} in {r['env'].lap_log[-1]['lap_time']:.2f} s")
            if term or trunc:
                r["done"] = True
                r["finish"] = r["info"]["t"] if r["info"]["lap"] >= args.laps else None
        t += racers[0]["env"].dt

        # leader first, so a zoomed camera follows the leader
        order = sorted(racers, key=lambda r: -(r["info"]["lap"] * 1e4 + r["info"]["s"]))
        cars = [{"x": r["info"]["x"], "y": r["info"]["y"], "psi": r["info"]["psi"], "color": r["color"]}
                for r in order]
        lines = [f"t {t:5.1f} s   {args.track} track   lap goal {args.laps}"]
        for r in racers:
            laps = r["env"].lap_log
            last = f"last lap {laps[-1]['lap_time']:.2f} s" if laps else "lap 1"
            status = (f"FINISHED {r['finish']:.2f} s" if r["finish"] is not None
                      else ("stopped" if r["done"] else f"{r['info']['vx']:4.1f} m/s  {last}"))
            lines.append(f"{r['name']:<13} {status}   off-track {r['info']['off_track_count']}")
        if not view.draw(cars, "\n".join(lines)):
            break
        if args.video:
            frames.append(view.frame())
        else:
            time.sleep(max(0.0, t0 + t - time.perf_counter()))     # real time
        if all(r["done"] for r in racers):
            if args.video:
                frames.extend([frames[-1]] * 40)                     # hold the result 2 s
            else:
                time.sleep(3)
            break

    view.close()
    if args.video:
        from sim.video import save_video
        save_video(frames, args.video, fps=20)
        print(f"saved {args.video}")
    print("\nresults:")
    for r in sorted(racers, key=lambda r: r["finish"] if r["finish"] is not None else 1e9):
        laps = ", ".join(f"{l['lap_time']:.2f}" for l in r["env"].lap_log)
        fin = f"{r['finish']:.2f} s" if r["finish"] is not None else "did not finish"
        print(f"  {r['name']:<13} total {fin}   laps [{laps}]   off-track {r['info']['off_track_count']}")


if __name__ == "__main__":
    main()
