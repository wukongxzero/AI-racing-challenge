# Evaluation re-run, 2026-12-08

All controllers, both tracks, 3 laps each from a standing start, MuJoCo car, 20 Hz control, run one after another on one laptop (no other load). Tests: 58/58 pass (`sim/tests/test_racing.py`, `sim/tests/test_mujoco.py`).

## 1. Normal grip (μ 1.0)
`python -m eval.evaluate`

| controller | track | best_lap | mean_lap | completion | clean_laps | off_track_events | max_abs_e_c | mean_speed | steer_rate_rms | compute_ms_mean | compute_ms_p95 | compute_ms_max | deadline_misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pure Pursuit | training | 21.395 | 21.667 | 1.000 | 3 | 0 | 0.122 | 5.856 | 0.388 | 0.028 | 0.032 | 0.049 | 0 |
| MPCC | training | 17.443 | 17.714 | 1.000 | 3 | 0 | 0.556 | 6.798 | 1.234 | 4.912 | 7.594 | 14.698 | 0 |
| MPCC robust | training | 19.840 | 20.106 | 1.000 | 3 | 0 | 0.493 | 5.999 | 0.477 | 4.217 | 5.815 | 16.825 | 0 |
| MPPI | training | 22.411 | 22.908 | 1.000 | 3 | 0 | 0.479 | 5.280 | 2.882 | 1.557 | 1.787 | 2.990 | 0 |
| PPO | training | 19.049 | 19.329 | 1.000 | 3 | 0 | 0.370 | 6.398 | 4.961 | 0.148 | 0.168 | 0.621 | 0 |
| Pure Pursuit | hidden | 17.422 | 17.708 | 1.000 | 3 | 0 | 0.281 | 5.393 | 0.504 | 0.030 | 0.043 | 0.307 | 0 |
| MPCC | hidden | 14.076 | 14.379 | 1.000 | 3 | 0 | 0.500 | 6.254 | 1.715 | 5.333 | 8.429 | 28.371 | 0 |
| MPCC robust | hidden | 15.690 | 15.972 | 1.000 | 3 | 0 | 0.491 | 5.578 | 0.737 | 5.005 | 7.377 | 27.584 | 0 |
| MPPI | hidden | 17.637 | 18.015 | 1.000 | 3 | 0 | 0.495 | 4.959 | 2.845 | 1.494 | 1.647 | 2.598 | 0 |
| PPO | hidden | 14.885 | 15.224 | 1.000 | 3 | 0 | 0.473 | 6.019 | 4.315 | 0.154 | 0.191 | 0.461 | 0 |

![Lap times, normal grip](lap_times_mu1.0.png)
![Racing lines, hidden track](lines_hidden_mu1.0.png)

## 2. 30 % less grip, controllers told (μ 0.7)
`python -m eval.evaluate --mu-scale 0.7`

| controller | track | best_lap | mean_lap | completion | clean_laps | off_track_events | max_abs_e_c | mean_speed | steer_rate_rms | compute_ms_mean | compute_ms_p95 | compute_ms_max | deadline_misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pure Pursuit | training | 25.091 | 25.391 | 1.000 | 3 | 0 | 0.100 | 4.999 | 0.343 | 0.028 | 0.032 | 0.106 | 0 |
| MPCC | training | 20.699 | 20.951 | 1.000 | 3 | 0 | 0.530 | 5.845 | 1.552 | 5.028 | 7.752 | 15.681 | 0 |
| MPCC robust | training | 22.611 | 22.887 | 1.000 | 3 | 0 | 0.486 | 5.278 | 0.857 | 4.650 | 7.122 | 16.004 | 0 |
| MPPI | training | 26.406 | 26.892 | 1.000 | 3 | 0 | 0.472 | 4.508 | 2.598 | 1.530 | 1.658 | 2.959 | 0 |
| PPO | training | 22.066 | 22.342 | 1.000 | 3 | 0 | 0.407 | 5.687 | 3.519 | 0.152 | 0.189 | 0.648 | 0 |
| Pure Pursuit | hidden | 20.638 | 20.899 | 1.000 | 3 | 0 | 0.163 | 4.571 | 0.432 | 0.029 | 0.035 | 0.055 | 0 |
| MPCC | hidden | 18.755 | 18.755 | 0.333 | 1 | 1 | 1.324 | 0.753 | 0.977 | 33.220 | 44.084 | 92.957 | 43 |
| MPCC robust | hidden | 18.178 | 18.408 | 1.000 | 3 | 0 | 0.550 | 4.867 | 1.489 | 4.944 | 8.781 | 26.950 | 0 |
| MPPI | hidden | 21.160 | 21.366 | 1.000 | 3 | 0 | 0.468 | 4.207 | 2.863 | 1.556 | 1.611 | 2.893 | 0 |
| PPO | hidden | 17.953 | 18.217 | 1.000 | 3 | 0 | 0.421 | 5.214 | 2.745 | 0.161 | 0.219 | 0.911 | 0 |

![Lap times, μ 0.7 told](lap_times_mu0.7_told.png)

## 3. 30 % less grip, controllers NOT told (μ 0.7, models assume 1.0)
`python -m eval.evaluate --mu-scale 0.7 --controllers-assume-mu 1.0`

| controller | track | best_lap | mean_lap | completion | clean_laps | off_track_events | max_abs_e_c | mean_speed | steer_rate_rms | compute_ms_mean | compute_ms_p95 | compute_ms_max | deadline_misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pure Pursuit | training | - | - | 0.000 | 0 | 34 | 8.130 | 1.447 | 2.740 | 0.029 | 0.035 | 0.213 | 0 |
| MPCC | training | - | - | 0.000 | 0 | 1 | 1.229 | 0.267 | 0.419 | 48.385 | 57.789 | 104.930 | 1145 |
| MPCC robust | training | - | - | 0.000 | 0 | 1 | 0.759 | 0.305 | 0.345 | 53.489 | 67.984 | 156.474 | 1704 |
| MPPI | training | 23.719 | 24.367 | 1.000 | 3 | 0 | 0.528 | 5.085 | 3.336 | 1.561 | 1.786 | 3.383 | 0 |
| PPO | training | 22.066 | 22.342 | 1.000 | 3 | 0 | 0.407 | 5.687 | 3.519 | 0.154 | 0.201 | 0.623 | 0 |
| Pure Pursuit | hidden | - | - | 0.000 | 0 | 32 | 11.285 | 1.556 | 2.459 | 0.028 | 0.033 | 0.090 | 0 |
| MPCC | hidden | - | - | 0.000 | 0 | 1 | 0.856 | 0.065 | 0.290 | 53.299 | 71.387 | 138.562 | 1758 |
| MPCC robust | hidden | - | - | 0.000 | 0 | 1 | 0.829 | 0.051 | 0.196 | 54.895 | 61.261 | 103.008 | 1765 |
| MPPI | hidden | 19.214 | 19.457 | 1.000 | 3 | 0 | 0.448 | 4.744 | 3.413 | 1.505 | 1.531 | 2.201 | 0 |
| PPO | hidden | 17.953 | 18.217 | 1.000 | 3 | 0 | 0.421 | 5.214 | 2.745 | 0.147 | 0.177 | 0.348 | 0 |

![Lap times, μ 0.7 not told](lap_times_mu0.7_not_told.png)
![Racing lines, hidden track, μ 0.7 not told](lines_hidden_mu0.7_not_told.png)

## 4. Normal grip, lockstep (the simulator waits for each controller)
`python -m eval.evaluate --lockstep`

| controller | track | best_lap | mean_lap | completion | clean_laps | off_track_events | max_abs_e_c | mean_speed | steer_rate_rms | compute_ms_mean | compute_ms_p95 | compute_ms_max | deadline_misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pure Pursuit | training | 21.395 | 21.667 | 1.000 | 3 | 0 | 0.122 | 5.856 | 0.388 | 0.027 | 0.030 | 0.049 | 0 |
| MPCC | training | 17.443 | 17.714 | 1.000 | 3 | 0 | 0.556 | 6.798 | 1.234 | 4.740 | 6.931 | 15.425 | 0 |
| MPCC robust | training | 19.840 | 20.106 | 1.000 | 3 | 0 | 0.493 | 5.999 | 0.477 | 4.150 | 5.824 | 15.393 | 0 |
| MPPI | training | 22.411 | 22.908 | 1.000 | 3 | 0 | 0.479 | 5.280 | 2.882 | 1.540 | 1.575 | 2.409 | 0 |
| PPO | training | 19.049 | 19.329 | 1.000 | 3 | 0 | 0.370 | 6.398 | 4.961 | 0.150 | 0.158 | 0.576 | 0 |
| Pure Pursuit | hidden | 17.422 | 17.708 | 1.000 | 3 | 0 | 0.281 | 5.393 | 0.504 | 0.028 | 0.035 | 0.056 | 0 |
| MPCC | hidden | 14.076 | 14.379 | 1.000 | 3 | 0 | 0.500 | 6.254 | 1.715 | 5.275 | 8.308 | 26.828 | 0 |
| MPCC robust | hidden | 15.690 | 15.972 | 1.000 | 3 | 0 | 0.491 | 5.578 | 0.737 | 4.661 | 6.391 | 28.253 | 0 |
| MPPI | hidden | 17.637 | 18.015 | 1.000 | 3 | 0 | 0.495 | 4.959 | 2.845 | 1.540 | 1.723 | 2.253 | 0 |
| PPO | hidden | 14.885 | 15.224 | 1.000 | 3 | 0 | 0.473 | 6.019 | 4.315 | 0.148 | 0.166 | 0.397 | 0 |

Identical to run 1 to 0.01 s: on this machine no controller misses its 50 ms deadline, so lap times do not depend on computer speed. Small differences seen between machines (e.g. PPO's mean lap at μ 0.7 of 22.25 s on the team's 12-05 run vs 22.34 s here) come from floating-point differences between machines and library versions, and from comparing best lap vs mean lap vs lap 1.

## 5. Racing lines coloured by speed (speed maps)

Best lap of each controller (dark = fast, light = slow; the black bar is the start line). A driver that does not finish shows how far it got. Files: [`speedmaps/`](speedmaps/).

### Normal grip (μ 1.0)
From `python -m eval.evaluate`.

| Controller | Training track | Hidden track |
|---|---|---|
| MPCC | <img src="speedmaps/mu1.0/speedmap_mpcc_training.png" width="380"> | <img src="speedmaps/mu1.0/speedmap_mpcc_hidden.png" width="380"> |
| PPO | <img src="speedmaps/mu1.0/speedmap_ppo_training.png" width="380"> | <img src="speedmaps/mu1.0/speedmap_ppo_hidden.png" width="380"> |
| MPCC robust | <img src="speedmaps/mu1.0/speedmap_mpcc_robust_training.png" width="380"> | <img src="speedmaps/mu1.0/speedmap_mpcc_robust_hidden.png" width="380"> |
| Pure Pursuit | <img src="speedmaps/mu1.0/speedmap_pure_pursuit_training.png" width="380"> | <img src="speedmaps/mu1.0/speedmap_pure_pursuit_hidden.png" width="380"> |
| MPPI | <img src="speedmaps/mu1.0/speedmap_mppi_training.png" width="380"> | <img src="speedmaps/mu1.0/speedmap_mppi_hidden.png" width="380"> |

### 30 % less grip, controllers told (μ 0.7)
From `python -m eval.evaluate --mu-scale 0.7`.

| Controller | Training track | Hidden track |
|---|---|---|
| MPCC | <img src="speedmaps/mu0.7_told/speedmap_mpcc_training.png" width="380"> | <img src="speedmaps/mu0.7_told/speedmap_mpcc_hidden.png" width="380"> |
| PPO | <img src="speedmaps/mu0.7_told/speedmap_ppo_training.png" width="380"> | <img src="speedmaps/mu0.7_told/speedmap_ppo_hidden.png" width="380"> |
| MPCC robust | <img src="speedmaps/mu0.7_told/speedmap_mpcc_robust_training.png" width="380"> | <img src="speedmaps/mu0.7_told/speedmap_mpcc_robust_hidden.png" width="380"> |
| Pure Pursuit | <img src="speedmaps/mu0.7_told/speedmap_pure_pursuit_training.png" width="380"> | <img src="speedmaps/mu0.7_told/speedmap_pure_pursuit_hidden.png" width="380"> |
| MPPI | <img src="speedmaps/mu0.7_told/speedmap_mppi_training.png" width="380"> | <img src="speedmaps/mu0.7_told/speedmap_mppi_hidden.png" width="380"> |

### 30 % less grip, controllers NOT told (μ 0.7, models assume 1.0)
From `python -m eval.evaluate --mu-scale 0.7 --controllers-assume-mu 1.0`.

| Controller | Training track | Hidden track |
|---|---|---|
| MPCC | <img src="speedmaps/mu0.7_not_told/speedmap_mpcc_training.png" width="380"> | <img src="speedmaps/mu0.7_not_told/speedmap_mpcc_hidden.png" width="380"> |
| PPO | <img src="speedmaps/mu0.7_not_told/speedmap_ppo_training.png" width="380"> | <img src="speedmaps/mu0.7_not_told/speedmap_ppo_hidden.png" width="380"> |
| MPCC robust | <img src="speedmaps/mu0.7_not_told/speedmap_mpcc_robust_training.png" width="380"> | <img src="speedmaps/mu0.7_not_told/speedmap_mpcc_robust_hidden.png" width="380"> |
| Pure Pursuit | <img src="speedmaps/mu0.7_not_told/speedmap_pure_pursuit_training.png" width="380"> | <img src="speedmaps/mu0.7_not_told/speedmap_pure_pursuit_hidden.png" width="380"> |
| MPPI | <img src="speedmaps/mu0.7_not_told/speedmap_mppi_training.png" width="380"> | <img src="speedmaps/mu0.7_not_told/speedmap_mppi_hidden.png" width="380"> |

## Notes
- PPO model: `runs/ppo/dr_s2_mj` (friction randomized 0.6–1.0 in training). It never receives μ, so told and not told give the same result.
- MPCC's low-grip result depends on its horizon. These evaluations use the preset (8 steps); `eval.race` defaults to 6. Race videos in `docs/media/` were recorded with `--mpcc-horizon 8` to match (except the two older `race_hidden_*.gif`, horizon 6).
