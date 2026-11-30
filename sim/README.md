# Racing environment (`sim/`)

The shared environment every controller drives: the car, the track code and a Gymnasium env with
the agreed interface. Two cars behind the same interface: `car="mujoco"` (real-wheel MuJoCo car,
the default) and `car="numpy"` (dynamic bicycle model); see [Cars](#cars-envcar_params).
Owner: Cristhian. Setup: see the main README.

## Start here by role

**New (Nov 30):** the default car is the MuJoCo car (`RacingEnv()`); `car="numpy"` gives the NumPy
car, unchanged. Scripts that name `car="numpy"` keep it until their owner switches them. Needs
`pip install -r requirements.txt` (adds `mujoco`).

**PPO (Pavan)**
- `train.py` / `evaluate.py --car mujoco` and `make_env(car="mujoco")`: training runs and learns to
  lap with your default settings (checked). Existing trained models are NumPy-car models.
- The MuJoCo car is ~3× slower to simulate: 8 processes ≈ 2,400 steps/s (NumPy car 7,900).
- `info`, `obs`, rewards, reset options and off-track modes are the same on both cars.

**MPCC (Berinay)**
- On the MuJoCo car, `dynamic_model(env.car_params)` is a bicycle model *fitted* to it, not exact:
  ~9 cm / 4° off 0.4 s ahead (half the error of the NumPy car's tire numbers).
- Its tire stiffness is capped (B ≤ 10) so the RACE preset solves within 35 ms. With more sub-steps
  or time per solve a stiffer fit predicts better: `python -m sim.fit_model` refits (`STIFFNESS_CAP`).
- What the model leaves out: speeding up or braking uses cornering grip (`car_params["grip_shared"]`),
  and the car goes where its wheels point until the grip limit, then pushes wide.
- RACE, ROBUST and the MPCC in `eval/evaluate.py` lap the MuJoCo car cleanly (checked).
- Unchanged: steering ≤ 0.42 rad and 3.2 rad/s, current wheel angle `info["delta"]`; positions at
  the centre of mass; `e_c` positive to the left.

**Pure Pursuit, game and evaluation (Nathaly)**
- MuJoCo car `car_params`: `a_lat_max` ≈ 8.7 m/s², `understeer_gradient` ≈ 0.0005 (almost none),
  `grip_shared` = True (speeding up or braking uses cornering grip; total ≈ `a_lat_max`). Pure
  Pursuit leaves the road on the hidden track: corner exits at full throttle exceed the shared grip.
- `eval/evaluate.py --car mujoco` works (also `--controllers-assume-mu`). `run.py` / `tune.py` don't
  name a car, so they use the MuJoCo car. Your clean-laps test is pinned to `car="numpy"`.
- Game: the viewer draws several cars; human input via `KeyboardTeleop(env.car_params,
  track=env.track)`, assists on by default (the MuJoCo car drives well with the braking assist).
- Logs: `env.lap_log` (lap time, off-track count, `clean`), `info["lap_timer"]`, `env.get_log()` /
  `save_log()`.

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
- Also `gymnasium.make("Racing-v0", ...)` with the same arguments (`check_env` passes with zero
  warnings); `time_limit=50` = 1000 steps.
- Videos: `render_mode="rgb_array"` + `sim.video.record_episode(env, act, "lap.mp4")` (Gymnasium's
  `RecordVideo` needs `moviepy`, which can't be installed on Python 3.15).
- Track for MPCC: `env.track.casadi_centerline()` → CasADi B-splines x(s), y(s), theta(s),
  kappa(s) over s ∈ [−5, L+20] m; the car as CasADi equations: `sim/car_casadi.py`
  (`dynamic_model`, `kinematic_model`, `discretize`, `state_from_info`).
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

Where the numbers come from:
- `python -m sim.measure_car --car mujoco`: launch, braking, grip and understeer from 70 steady
  circles at held speed (it reproduces the NumPy car's formula values).
- `python -m sim.fit_model`: least-squares fit of the bicycle model to logged MuJoCo drives.
- `sim/tests/test_mujoco.py` checks them. The MuJoCo car's results don't change with a smaller
  physics step (2 ms → 1 ms), MuJoCo's contact settings, or suspension stiffness 3-8 Hz.
- `requirements.txt` pins `mujoco==4.0.1`: the measured values are for that version.
- NumPy car's tire shape: Liniger et al. (2015); the numbers are in the authors' code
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
- MuJoCo car:
  - Tires grip almost rigidly (about 1-2° of sideways slide) until the grip limit, then let go;
    real tires slide gradually more.
  - A sliding front tire bounces off the floor by up to ~1.5 mm at ~90 Hz, a property of MuJoCo's
    soft contacts ("the only way to initiate slip is to generate some motion in the normal
    direction", MuJoCo docs); average grip is right, < 1.5 % effect on what a controller sees at 20 Hz.
  - In circles tighter than any track corner (R < 2 m) its wide tires scrub (more steering needed).
  - Grass drag acts against the car's motion in every direction (NumPy car: forward speed only).
  - Each wheel's motor stops at top speed, so wheels spinning on grass never exceed 8 m/s at the rim.
  - Brake balance is set for full braking.
  - At low grip it can't reach a_max (e.g. 4.4 m/s² at mu_scale 0.5): the tires can't transmit more.
