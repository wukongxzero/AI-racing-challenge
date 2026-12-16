"""Offline planned lap times (RacingLine.lap_estimate) quoted in the final report.

MPCC RACE: speed plan with lat_frac 0.92, brake_frac 0.75, v_max 8 (report: 17.53 s training).
MPPI:      speed plan with lat_frac 0.85 (MPPIConfig defaults)  (report: 17.96 s training / 14.14 s hidden).
No simulation is run: this only builds the racing line and its speed plan.

    python docs/eval/final_report_sources/planned_laps/planned_laps.py
"""
from sim import RacingEnv
from controllers.mpc.racing_line import RacingLine
from controllers.mpc import driver as d
from controllers.mpc.dynamic_mpcc import DynamicConfig
from controllers.mppi.mppi import MPPIConfig

for track in ("training", "hidden"):
    env = RacingEnv(car="mujoco", track=track)
    p = env.car_params
    for name, cfg in (("MPCC RACE", DynamicConfig(**d.RACE)), ("MPCC ROBUST", DynamicConfig(**d.ROBUST))):
        line = RacingLine(env.track, p, margin=cfg.line_margin, lat_frac=cfg.lat_frac,
                          brake_frac=cfg.brake_frac, v_max=min(cfg.speed, p["v_max"]),
                          min_curvature=cfg.racing_line)
        print(f"{name:12s} {track:8s} planned lap {line.lap_estimate:6.2f} s  (lat_frac {cfg.lat_frac})")
    m = MPPIConfig()
    line = RacingLine(env.track, p, margin=m.line_margin, lat_frac=m.lat_frac, v_max=min(m.speed, p["v_max"]))
    print(f"{'MPPI':12s} {track:8s} planned lap {line.lap_estimate:6.2f} s  (lat_frac {m.lat_frac})")
    env.close()
