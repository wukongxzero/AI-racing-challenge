# Racing environment (`sim/`)

The shared environment every controller drives: the car, the track code and a Gymnasium env with
the agreed interface. Two cars behind the same interface: `car="mujoco"` (real-wheel MuJoCo car,
the default) and `car="numpy"` (dynamic bicycle model); see [Cars](#cars-envcar_params).
Owner: Cristhian. Setup: see the main README.

## Quick start

```python
from sim import RacingEnv

env = RacingEnv(track="training", off_track="grass", max_laps=3, time_limit=120)   # MuJoCo car
# RacingEnv(car="numpy", ...) = the NumPy car
obs, info = env.reset(seed=None, options=None)
obs, reward, terminated, truncated, info = env.step(action)   # [throttle, steering] in [-1, 1]
action = env.to_action(accel, steer)                          # m/s^2, rad -> [-1, 1]

track = env.track
s, e_c, e_psi, kappa = track.project(x, y, psi, s_prev)       # s_prev=None: search whole lap
x_c, y_c = track.point_at(s)                                  # wraps around the lap
```

Try it: `python sim/examples/drive_lap.py` (demo lap) · `python sim/examples/drive_keyboard.py`
(drive it yourself) · `python sim/tests/test_racing.py` and `sim/tests/test_mujoco.py` (tests).
The scripts use the MuJoCo car; `--car numpy` picks the NumPy car; options: `--help`.

## Start here by role

What the environment provides for each part.

**PPO (Pavan)**
- Also available as `gymnasium.make("Racing-v0", ...)` with the same arguments; created that way,
  Gymnasium's `check_env` passes every check with zero warnings. `time_limit=50` = 1000 steps.
- All 15 inputs of the PPO plan are in `info` by name (see [Observation and info](#observation-and-info)).
  The env's own `obs` vector is ordered as `env.obs_names`.
- Off track ends the episode in `off_track="terminate"` mode; `e_psi` is the heading error and
  `progress_rate` the speed along the track (m/s, negative = going backwards).
- `reset()` options accept `(low, high)` ranges, drawn at every reset and reproducible with `seed`.
- Speed (`log=False`, one laptop): NumPy car about 4,700 steps/s per env, 7,900 in total with 8
  parallel processes; MuJoCo car about 650-1,000 per env, 2,400 in total with 8 processes (MuJoCo's
  physics takes ~60 % of it). `controllers/ppo/train.py --car mujoco` was run with 4 processes.
- Videos: `render_mode="rgb_array"` + `sim.video.record_episode(env, act, "lap.mp4")`. Gymnasium's
  `RecordVideo` needs `moviepy`, which can't be installed on Python 3.15.

**MPCC (Berinay)**
- Track as CasADi B-splines: `env.track.casadi_centerline()` → x(s), y(s), theta(s), kappa(s), over
  s ∈ [−5, L+20] m.
- The car as CasADi equations (`sim/car_casadi.py`), with the car values of the env:
  ```python
  from sim.car_casadi import dynamic_model, kinematic_model, discretize, state_from_info
  f = dynamic_model(env.car_params)   # xdot = f(x, u); x = [X, Y, psi, vx, vy, r], u = [a, delta]
  F = discretize(f, dt=0.05)          # one 50 ms step, RK4 like the simulator
  ```
  NumPy car: identical to the simulator. MuJoCo car: a bicycle model *fitted* to it
  (`sim/fit_model.py`): 0.4 s ahead it is off by 8.7 cm / 3.7° (median over all driving incl.
  braking; 90 %: 20 cm / 9.5°), vs 17.8 cm / 4.9° with the NumPy car's tire numbers; while
  braking, the NumPy car's numbers predict the yaw rate one step ahead a little better. Its tire
  stiffness is capped (B ≤ 10): with stiffer tires the solves get slower; with
  `controllers/mpc/driver.py`'s RACE preset (35 ms per solve) B ≤ 15 already gave 12-81
  fallbacks, B ≤ 10 none or one (median solve ~10 ms, 95 % < 17 ms, as with the NumPy car's
  tire numbers). The uncapped fit (tires as stiff as allowed) predicts 3.6 cm / 1.3° but made
  the dynamic MPCC crawl without a lap. On the MuJoCo car with the fitted numbers the dynamic
  MPCC lapped: RACE preset 17.4 s / 14.1 s (training / hidden, 0 off-track);
  `eval/evaluate.py --car mujoco` (horizon 6): 17.44 s / 14.06 s, steering-rate rms 1.15 / 1.64
  (2.90 / 2.02 with the NumPy car's tire numbers).
- NumPy car: understeers gradually (at 5 m/s it turns about half as sharply as a kinematic model
  predicts). MuJoCo car: goes almost where its wheels point, then pushes wide at the grip limit;
  speeding up or braking uses the same grip as cornering (`car_params["grip_shared"]`).
- The simulator limits steering to 3.2 rad/s and 0.42 rad; the current wheel angle is `info["delta"]`.
  Positions are at the centre of mass, not the rear axle.
- Our `e_c` is positive to the left; the common MPCC contouring formula has the opposite sign.
- IPOPT solved a simple tracking MPC with `dynamic_model` in ~18 ms (1 s horizon) / ~33 ms (2 s)
  warm-started on one laptop; the control period is 50 ms.

**Pure Pursuit, game and evaluation (Nathaly)**
- Centerline point at any progress: `env.track.point_at(s)`; wheelbase etc. in `env.car_params`.
- `env.car_params["a_lat_max"]` is the sideways grip the car actually reaches in steady cornering:
  NumPy car ≈ 7.9 m/s² (μ·g is about 12 % higher), MuJoCo car ≈ 8.7 m/s² (0.99·μ·g).
  `understeer_gradient` and `grip_shared` describe each car (see [Cars](#cars-envcar_params)).
- `env.lap_log`: lap time, off-track count and `clean` per lap; every recorded lap is a full lap.
  Corner cuts across the grass are slower but can gain a little time. `info["lap_timer"]` is the
  time in the current lap. Per-step logs: `env.get_log()` / `env.save_log(path)`.
- The viewer (`sim/viewer.py`) draws several cars at once, whole track or a close-up that follows a
  car. The human driver uses `sim.teleop` (see [Keyboard teleop](#keyboard-teleop)).

## What the env offers
- `car`: `"mujoco"` (default; needs `mujoco`, in `requirements.txt`) or `"numpy"`. `track`:
  `"training"`, `"hidden"` or a CSV path.
- `car_params`: car values to override (a `CarParams` or a dict like `env.car_params`; converted to
  the chosen car; misspelled names raise an error). `env.car_params["mu"]` includes `mu_scale`.
- `off_track`: `"grass"` (less grip and extra drag, keeps going, events counted) or `"terminate"`.
  Off track = any part of the car past the road edge (|e_c| > half road width − half car width).
- `max_laps` → `terminated`; `time_limit` (s) → `truncated`.
- `mu_scale`: friction multiplier (at creation or `reset(options={"mu_scale": 0.7})`).
- `reset(options=...)`: default = start line, centred, at rest. `s0, e_c0, e_psi0, v0` as numbers or
  `(low, high)` ranges; `random_start: True` draws the rest. Misspelled options raise an error.
- Default reward = metres of progress this step − `off_track_penalty` while off track;
  `reward_fn=lambda info: ...` replaces it.
- `render_mode`: `None` (default, fastest), `"rgb_array"` (960×640 picture) or `"human"` (window).
- Each step is one 50 ms command; the sim waits for the controller.

## Observation and info
`info` has everything by name each step:
- car: `x, y, psi, vx, vy, yaw_rate, delta`, last command `prev_throttle, prev_steer`, time `t`
- track: `s, e_c, e_psi, kappa, w_left, w_right`, `kappa_ahead` and `heading_ahead` (6 values each,
  0.5–3.0 m ahead), `progress` (unwrapped m), `ds`, `progress_rate`
- race: `lap, lap_times, lap_completed, lap_timer, off_track, off_track_count, mu_scale`

`obs` is a float32 vector of 21 of these, in the order of `env.obs_names`.

## Laps
A lap counts when the car crosses the start line after covering the whole track (time interpolated
within the 50 ms step); reversing over the line doesn't count. Only a start on the line times lap 1.

## Cars (`env.car_params`)
Both: F1TENTH size (3.74 kg, wheelbase 0.33 m, width 0.31 m), all-wheel drive, μ = 0.9, steering
0.42 rad max / 3.2 rad/s, accel 5 m/s², brake 8 m/s², top speed 8 m/s (speed values provisional),
no air drag. `env.car_params` gives each car's own values:

| | NumPy car (`car="numpy"`) | MuJoCo car (`car="mujoco"`) |
|---|---|---|
| What it is | The team's dynamic bicycle model with Pacejka tires (`sim/car_numpy.py`) | A car body on four sprung wheels that touch the floor; grip from MuJoCo's contacts (`sim/car_mujoco.py`) |
| Grip `a_lat_max` | ≈ 7.9 m/s² (0.89·μ·g) | ≈ 8.7 m/s² (0.99·μ·g) |
| Understeer `understeer_gradient` (rad per m/s²) | ≈ 0.010: understeers gradually | 0.0005·0.9/μ: almost none until the grip limit, then pushes wide |
| `grip_shared` (speeding up / braking uses cornering grip) | `False`: total acceleration in a corner reached 1.25·`a_lat_max` | `True`: total acceleration ≤ about `a_lat_max` (measured ≤ 1.01×) |
| Tire numbers `B_f, C_f, B_r, C_r` | Liniger et al. (2015), used by the simulator | Fitted to the car (`sim/fit_model.py`), for `sim.car_casadi`; the car itself doesn't use them |
| Weight shift, suspension | No | Yes (springs 5 Hz) |
| Braking | Exactly b_max | b_max split by axle load, with ABS (full braking at low μ = μ·g, wheels keep turning) |

Where the numbers come from: `python -m sim.measure_car --car mujoco` (launch, braking, grip and
understeer from 70 steady circles at held speed; it reproduces the NumPy car's formula values) and
`python -m sim.fit_model` (least-squares fit of the bicycle model to logged MuJoCo drives).
Tests check them (`sim/tests/test_mujoco.py`). The MuJoCo car's results don't change with a smaller
physics step (2 ms → 1 ms), MuJoCo's contact settings, or suspension stiffness 3-8 Hz.
`requirements.txt` pins `mujoco==4.0.1`: the measured values are for that version.
Tire shape of the NumPy car: Liniger et al. (2015); the numbers are in the authors' code
(github.com/alexliniger/MPCC), scaled to this car's weight.

## Keyboard teleop
`python sim/examples/drive_keyboard.py`: arrow keys drive; Z = close-up / whole track, A / B =
steering / braking assist, [ / ] = steering assist strength, R = restart, Esc = quit;
`--log human.csv` saves every attempt, including the assist settings used.

For the game: `KeyboardTeleop(env.car_params, track=env.track).action_from_pygame(speed=info["vx"], s=info["s"])`
gives the same `[throttle, steering]` command as the controllers. The human goes through the same car
limits. **Human-only input shaping (report it in results):** gas ramps up over 0.3 s; steering
assist (on) caps steering at speed to what the tires can grip (strength ×1.4); braking assist (on)
cuts the gas or brakes when the car is too fast for a corner within 8 m. All of these only make
the human's input gentler.

## Adding a new car
`sim/car_interface.py` lists what a car must provide (`p`, `reset`, `step`, `state`); one line in
`make_car()` and `default_params()` adds it. Its values become `env.car_params`.

## Known simplifications
For the report.
- Both cars: no air drag (top speed is a hard limit), provisional speed limits. Off track uses the
  car's width only; when the car slides at a large angle its corners can be up to ~10 cm further out.
- NumPy car: no load transfer between axles, no longitudinal tire slip, braking / accelerating
  doesn't reduce cornering grip, tire shape from a 1:43 RC car scaled to the F1TENTH car.
- MuJoCo car: its tires grip almost rigidly (about 1-2° of sideways slide) until the grip limit, then
  let go; real tires slide gradually more. While a front tire slides it bounces off the floor by up
  to ~1.5 mm at ~90 Hz, a property of MuJoCo's soft contacts ("the only way to initiate slip is to
  generate some motion in the normal direction", MuJoCo docs); its average grip is right and what a
  controller sees at 20 Hz varies by < 1.5 %. In circles tighter than any track corner (R < 2 m) its
  wide tires scrub (more steering needed). Grass drag acts against the car's motion in every
  direction (NumPy car: forward speed only). Each wheel's motor stops at top speed, so wheels
  spinning on grass never exceed 8 m/s at the rim. Brake balance is set for full braking.
