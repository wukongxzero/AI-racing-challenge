# AI Racing Challenge

ROB-GY 6323 (Reinforcement Learning & Optimal Control) team project, Fall 2026.

Four "drivers" race the **same simulated 1:10 race car on the same track**: a Pure Pursuit baseline,
MPCC (model predictive contouring control), a PPO agent (reinforcement learning) and a human with the
keyboard. Car, track and limits are identical for everyone, so differences in results come from the
controllers alone. The simulator doubles as a Pygame game.

## Results

**Normal grip, hidden track** (none of the controllers was tuned or trained on it): all five drivers as ghost cars, one lap from a standing start.

![Five controllers racing the hidden track](docs/media/race_2_all_hidden_mu1.0.gif)

| Controller | Training track best lap | Hidden track best lap | Off-track | Compute per step (mean) |
|---|---|---|---|---|
| MPCC | **17.44 s** | **14.08 s** | 0 | ~5–6 ms |
| PPO | 19.05 s | 14.89 s | 0 | **0.15 ms** |
| MPCC robust | 19.84 s | 15.69 s | 0 | ~4–5 ms |
| Pure Pursuit | 21.40 s | 17.42 s | 0 | 0.03 ms |
| MPPI | 22.41 s | 17.64 s | 0 | 1.5 ms |

MuJoCo car, 3 laps per run, 20 Hz control, 0 missed deadlines. **All four evaluations (normal grip, low grip told / not told, lockstep), plots and race GIFs: [`docs/eval/2026-12-08/`](docs/eval/2026-12-08/README.md).**

**30 % less grip, controllers not told** (μ 0.7, models still assume 1.0): MPCC, MPCC robust and Pure Pursuit leave the road; MPPI finishes slower; PPO, trained with friction randomized between 0.6 and 1.0, is the fastest clean finisher.

![Low-grip race, not told: MPCC, MPCC robust and Pure Pursuit go off; PPO and MPPI finish](docs/media/race_4_all_hidden_mu0.7_not_told.gif)

| μ 0.7, not told | Training track | Hidden track |
|---|---|---|
| PPO (randomized friction) | finishes, best lap 22.1 s | finishes, best lap 18.0 s |
| MPPI | finishes, best lap 23.7 s | finishes, best lap 19.2 s |
| PPO without randomization (3 seeds) | 0/3 clean | 0/3 clean |
| MPCC | did not finish | did not finish |
| MPCC robust | did not finish | did not finish |
| Pure Pursuit | did not finish | did not finish |

**Takeaway:** MPCC is fastest when its model is right; PPO trained with randomized friction is robust when the model is wrong, and the randomization is what makes the difference (without it PPO fails like MPCC). PPO is robust inside its training range (μ 0.6–1.0), not beyond it.

Reproduce:
```bash
python -m eval.evaluate                                              # full table
python -m eval.evaluate --mu-scale 0.7 --controllers-assume-mu 1.0  # low grip, not told
python -m eval.race --drivers mpcc ppo mpcc_robust pure_pursuit mppi --track hidden   # watch the race
```

## Parameters

The settings each controller uses in the evaluation (`python -m eval.evaluate`). Every value is read from the code (file in each heading). All controllers run at **20 Hz (dt = 50 ms)** on the same car and track, and in the evaluation they run in **real time** (the simulator does not wait for them; a late answer is applied one step late and counted in `deadline_misses`).

### Pure Pursuit (`controllers/pure_pursuit/pure_pursuit.py`, `PurePursuitParams`)
| Parameter | Value | Meaning |
|---|---|---|
| `ld_min` | 0.4 m | look-ahead at standstill |
| `k_v` | 0.15 s | look-ahead grows with speed: L_d = ld_min + k_v·v |
| `understeer_comp` | on | steering × (1 + K v²/L) |
| `lat_margin` | 0.9 | speed profile uses 90 % of the car's lateral grip a_lat_max |
| `brake_margin` / `accel_margin` | 0.7 / 1.0 | share of max braking / acceleration in the speed profile |
| `ds` | 0.1 m | spacing of the speed profile |
| `k_p` | 3.0 1/s | proportional gain on speed error |
| `preview` | 0.3 s | reads the speed profile this far ahead (actuator lag) |

### MPCC (`controllers/mpc/driver.py` presets `RACE` / `ROBUST`, defaults in `controllers/mpc/dynamic_mpcc.py`, `DynamicConfig`)
| Parameter | RACE | ROBUST | Meaning |
|---|---|---|---|
| model | dynamic bicycle, Pacejka tires | same | kinematic MPCC (horizon 12) launches the car below 1.5 m/s |
| `horizon` | 8 | 8 | steps of 50 ms (0.4 s) |
| `substeps` | 2 | 2 | RK4 substeps per step |
| `speed` | 8.0 m/s | 8.0 m/s | speed cap |
| `lat_frac` | **0.92** | **0.62** | share of a_lat_max the speed plan uses (ROBUST leaves ~30 % grip spare) |
| `brake_frac` | 0.75 | 0.75 | share of max braking in the speed plan |
| `racing_line`, `line_margin` | min-curvature line, 0.30 m | same | reference line and its distance from the road edge |
| `q_contour` | 220 | 220 | weight on lateral error to the racing line |
| `q_speed` | 12 | 12 | weight on speed-target tracking |
| `margin_extra` | 0.03 m | 0.03 m | road-edge margin on top of half the car width |
| `soft_bounds` | on | on | road edges and top speed as penalised slack constraints |
| solver | CasADi + IPOPT, `max_iter` 120, `tol` 1e-4 | same | |
| real-time settings | JIT-compiled to C, primal + dual warm start, `mu_init` 1e-3, **12 ms cap per solve** (`max_cpu_time`) | same | on a failed or capped solve: next input of the previous plan, then one cold retry, then brake |

### MPPI (`controllers/mppi/mppi.py`, `MPPIConfig` defaults)
| Parameter | Value | Meaning |
|---|---|---|
| `samples` (K) | 512 | rollouts per control step |
| `horizon` (N) | 20 | steps of 50 ms (1 s look-ahead) |
| `sigma_accel` / `sigma_steer` | 2.0 m/s² / 0.04 rad | exploration noise |
| `lam` (λ) | 1.0 | temperature: smaller trusts the best rollouts more |
| `speed` | 8.0 m/s | speed cap |
| `lat_frac` | 0.85 | share of a_lat_max in the speed plan |
| `line_margin` | 0.30 m | racing line distance from the road edge |
| `q_contour` / `q_speed` / `q_progress` | 20 / 1 / 2 | lateral error to the line / speed error / reward per metre of progress |
| `q_edge`, `edge_margin` | 2000, 0.15 m | penalty for leaving the road (half car width + margin) |
| `q_grip`, `grip_frac` | 50, 1.0 | penalty on lateral acceleration above a_lat_max |
| `q_dsteer` | 2.0 | penalty on steering changes |
| `seed` | 0 | |

### PPO (`controllers/ppo/train.py`, `controllers/ppo/wrapper.py`; evaluated model `runs/ppo/dr_s2_mj`, `config.json`)
| Parameter | Value | Meaning |
|---|---|---|
| algorithm | Stable-Baselines3 PPO, `MlpPolicy` | |
| network | actor 64-64, critic 64-64 (separate) | only the actor runs at race time |
| observation (15-D) | vx, vy, yaw rate, steering angle δ, lateral error e_c, heading error e_ψ, previous throttle and steering, track curvature at 0.5/1.0/1.5/2.0/2.5/3.0 m ahead, half track width | normalised with frozen `VecNormalize` statistics (clip 10) |
| action | [throttle, steering] in [-1, 1] | deterministic (mean action) at evaluation |
| reward | w_prog·Δs − w_c·e_c² − w_ψ·e_ψ² − w_du·\|u − u_prev\|² − w_time, −r_crash on leaving the road | w_prog 1.0, w_c 0.05, w_ψ 0.05, w_du 0.05, w_time 0.01, r_crash 10 |
| training steps | 1,000,000 | 8 parallel envs, MuJoCo car, training track only |
| `learning_rate` | 3e-4 | |
| `n_steps` × envs | 2048 × 8 | rollout per update |
| `batch_size` / `n_epochs` | 64 / 10 | |
| `gamma` / `gae_lambda` | 0.99 / 0.95 | |
| `clip_range` / `ent_coef` | 0.2 / 0.0 | |
| friction randomization | μ ~ U(0.6, 1.0), new value each episode | why PPO stays on the road at μ 0.7 |
| model selection | per run: best checkpoint by deterministic eval on the training track (every 50k steps). Across runs: seed 2 = best of 5 seeds on the training track (0 off-track events at μ 1.0 and 0.7, then fastest μ 0.7 lap); all 5 seeds in [`controllers/ppo/RESULTS.md`](controllers/ppo/RESULTS.md) | the hidden track is never used for training or selection |

## Racing lines

Each controller's best lap on the **hidden track**, coloured by speed (dark = fast). Left: normal grip. Right: 30 % less grip, controllers not told; MPCC and MPCC robust run wide at the first corner and stop there; Pure Pursuit keeps its speed, spins out and wanders across the grass; PPO and MPPI complete the lap. All 30 maps (both tracks, 3 grip conditions): [`docs/eval/2026-12-08/`](docs/eval/2026-12-08/README.md#5-racing-lines-coloured-by-speed-speed-maps).

| Controller | Normal grip | 30 % less grip, not told |
|---|---|---|
| MPCC | <img src="docs/eval/2026-12-08/speedmaps/mu1.0/speedmap_mpcc_hidden.png" width="380"> | <img src="docs/eval/2026-12-08/speedmaps/mu0.7_not_told/speedmap_mpcc_hidden.png" width="380"> |
| PPO | <img src="docs/eval/2026-12-08/speedmaps/mu1.0/speedmap_ppo_hidden.png" width="380"> | <img src="docs/eval/2026-12-08/speedmaps/mu0.7_not_told/speedmap_ppo_hidden.png" width="380"> |
| MPCC robust | <img src="docs/eval/2026-12-08/speedmaps/mu1.0/speedmap_mpcc_robust_hidden.png" width="380"> | <img src="docs/eval/2026-12-08/speedmaps/mu0.7_not_told/speedmap_mpcc_robust_hidden.png" width="380"> |
| Pure Pursuit | <img src="docs/eval/2026-12-08/speedmaps/mu1.0/speedmap_pure_pursuit_hidden.png" width="380"> | <img src="docs/eval/2026-12-08/speedmaps/mu0.7_not_told/speedmap_pure_pursuit_hidden.png" width="380"> |
| MPPI | <img src="docs/eval/2026-12-08/speedmaps/mu1.0/speedmap_mppi_hidden.png" width="380"> | <img src="docs/eval/2026-12-08/speedmaps/mu0.7_not_told/speedmap_mppi_hidden.png" width="380"> |

## Race videos

One lap from a standing start per video, so times are about 0.8 s slower than the best laps above. MPCC uses horizon 8, the same as the evaluation. Each GIF links to a full-quality MP4 (0.1–1 MB).

**1. Normal grip, training track, all 5 drivers:** everyone finishes: MPCC 18.4 s, PPO 19.8 s, MPCC robust 20.7 s, Pure Pursuit 22.2 s, MPPI 23.7 s. ([MP4](docs/media/race_1_all_training_mu1.0.mp4))

![Normal grip, training track, all 5 drivers](docs/media/race_1_all_training_mu1.0.gif)

**2. Normal grip, hidden track, all 5 drivers:** everyone finishes: MPCC 15.0 s, PPO 15.8 s, MPCC robust 16.6 s, Pure Pursuit 18.3 s, MPPI 18.5 s. ([MP4](docs/media/race_2_all_hidden_mu1.0.mp4))

![Normal grip, hidden track, all 5 drivers](docs/media/race_2_all_hidden_mu1.0.gif)

**3. 30 % less grip, not told, training track:** MPCC, MPCC robust and Pure Pursuit go off; PPO and MPPI finish. ([MP4](docs/media/race_3_all_training_mu0.7_not_told.mp4))

![30 % less grip, not told, training track](docs/media/race_3_all_training_mu0.7_not_told.gif)

**4. 30 % less grip, not told, hidden track:** MPCC, MPCC robust and Pure Pursuit go off; PPO (18.75 s) and MPPI (19.75 s) finish. ([MP4](docs/media/race_4_all_hidden_mu0.7_not_told.mp4))

![30 % less grip, not told, hidden track](docs/media/race_4_all_hidden_mu0.7_not_told.gif)

**5. 30 % less grip, controllers told, hidden track:** everyone finishes: PPO 18.75 s, MPCC 18.85 s, MPCC robust 19.05 s, Pure Pursuit 21.45 s, MPPI 21.70 s. ([MP4](docs/media/race_5_all_hidden_mu0.7_told.mp4))

![30 % less grip, controllers told, hidden track](docs/media/race_5_all_hidden_mu0.7_told.gif)

**6. PPO trained **without** friction randomization, 30 % less grip, hidden track:** goes off the road 3 times and does not finish. ([MP4](docs/media/race_6_ppo_NO_randomization_hidden_mu0.7.mp4))

![PPO trained **without** friction randomization, 30 % less grip, hidden track](docs/media/race_6_ppo_NO_randomization_hidden_mu0.7.gif)

**7. PPO trained **with** friction randomization (0.6–1.0), same conditions:** finishes cleanly in 18.75 s. ([MP4](docs/media/race_7_ppo_randomized_hidden_mu0.7.mp4))

![PPO trained **with** friction randomization (0.6–1.0), same conditions](docs/media/race_7_ppo_randomized_hidden_mu0.7.gif)

**8. Close-up, MPCC vs PPO, normal grip, hidden track:** MPCC 15.20 s, PPO 15.80 s. ([MP4](docs/media/race_8_closeup_hidden_mu1.0.mp4))

![Close-up, MPCC vs PPO, normal grip, hidden track](docs/media/race_8_closeup_hidden_mu1.0.gif)

Reproduce a video: `python -m eval.race --drivers mpcc ppo mpcc_robust pure_pursuit mppi --track hidden --mpcc-horizon 8` (add `--mu-scale 0.7 --controllers-assume-mu 1.0` for low grip, not told).

## Team

| Member | Name | Area |
|---|---|---|
| 1 | Cristhian Moreno | Environment & dynamics: MuJoCo car, track module, Gymnasium env |
| 2 | Berinay Demirci | Optimal control: MPCC (CasADi + IPOPT) |
| 3 | Pavan Velagaleti | Reinforcement learning: PPO observations, reward, training |
| 4 | Nathaly Berrezueta | Integration & analytics: Pure Pursuit, game modes, metrics, plots |

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .                   # makes `import sim` / `import controllers` work from any folder; run it
                                   # again after a pull that changes pyproject.toml (else "No module named ...")
```

Try it:

```bash
python sim/examples/drive_lap.py         # watch a demo lap
python sim/examples/drive_keyboard.py    # drive it yourself with the arrow keys
python sim/tests/test_racing.py          # run the tests (a few seconds)
```

## Layout

| Folder | Owner | Contents |
|---|---|---|
| `sim/` | Cristhian | the shared racing environment: car, track code, Gymnasium env, viewer, keyboard teleop |
| `tracks/` | Cristhian | track CSVs: `training_track.csv` (127 m) and `hidden_track.csv` (95 m, never used for training) |
| `controllers/pure_pursuit/` | Nathaly | Pure Pursuit baseline |
| `controllers/mpc/` | Berinay | MPCC (CasADi + IPOPT) |
| `controllers/ppo/` | Pavan | observation/reward wrapper, PPO training |
| `game/` | Nathaly | Pygame front end, race modes |
| `eval/` | Nathaly | metrics, comparison plots |
| `docs/` | all | proposal, reports |

## The shared environment

Every controller drives through the same `RacingEnv`
([full guide, including a "start here by role" section: `sim/README.md`](sim/README.md)):

```python
from sim import RacingEnv
env = RacingEnv(track="training")   # the MuJoCo car (default); car="numpy": the NumPy car; or gymnasium.make("Racing-v0", ...)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step([throttle, steering])
```

Rules everyone follows (agreed by the team, see [`CLAUDE.md`](CLAUDE.md)):

- **Commands:** two numbers in [-1, 1], `[throttle, steering]` (+1 = full gas / full left), sent at
  **20 Hz** (each held 50 ms). The car limits steering to 0.42 rad and 3.2 rad/s for everyone.
- **Units:** meters, seconds, radians; **left = positive**.
- **Interface only:** use `RacingEnv`, `env.track`, `env.to_action` and `env.car_params`; never the
  car's internals, so the MuJoCo car can replace the NumPy car without changing your code.
- **Changes to shared decisions** are proposed to the whole team first and recorded in the
  change log in `CLAUDE.md`.

## Tests

GitHub runs the environment's tests on every pull request (Python 3.12 and 3.15): a **green check**
means the shared environment still works; a **red X** means something broke (**Details** shows which
test). Locally: `python sim/tests/test_racing.py` and `python sim/tests/test_mujoco.py`. Workflow: [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

## Where to find things

| What | Where |
|---|---|
| How to use the environment, notes for each role | [`sim/README.md`](sim/README.md) |
| Agreed decisions, timeline, change log | [`CLAUDE.md`](CLAUDE.md) (also read by AI assistants; [`AGENTS.md`](AGENTS.md) points other AI tools there) |
| What changed in each update | the pull requests ([#1](https://github.com/wukongxzero/AI-racing-challenge/pull/1), [#2](https://github.com/wukongxzero/AI-racing-challenge/pull/2)) |
| Proposal and reports | [`docs/`](docs/) |
