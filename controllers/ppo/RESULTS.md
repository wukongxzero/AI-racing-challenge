# PPO results – friction randomization (5 seeds, updated 2026-11-25)

Training PPO with random friction (`--mu-range 0.6 1.0`) keeps **4 of 5 seeds** on track at
30% less grip (baseline: 0 of 5), at a cost of about 4–5% lap time on normal grip. One
randomized seed (`dr_s3`) still goes off track at μ 0.7, so randomization makes robustness
likely, not guaranteed.

All numbers: NumPy car, 3-lap race from a standing start on the start line, deterministic
policy, frozen `VecNormalize` stats, `best/` checkpoint of each run. Every run trained on the
**training track only**; the hidden track was used only in these final evaluations (no tuning,
retraining or model selection on it). Per-run numbers: `eval_results_2026-11-25.csv`
(40 evaluations = 10 runs × 2 tracks × 2 frictions; the 2026-11-23 file has the first 3 seeds).

## Summary over 5 seeds

"Clean" = all 3 laps finished with 0 off-track events. Lap time = mean ± std over the seeds
that finished all 3 laps.

| Condition | Baseline PPO | Friction-randomized PPO (μ 0.6–1.0) |
|---|---|---|
| Training track, μ 1.0 | 5/5 clean, **20.05 ± 0.48 s** | 5/5 clean, 20.98 ± 0.51 s |
| Training track, μ 0.7 | **0/5 clean**, 3/5 finished, 32.60 ± 1.97 s, 14.8 off-track per run | **4/5 clean**, 5/5 finished, 24.36 ± 2.38 s, 3.0 off-track per run |
| Hidden track, μ 1.0 | 5/5 clean, **16.38 ± 0.53 s** | 5/5 clean, 17.06 ± 0.48 s |
| Hidden track, μ 0.7 | **0/5 clean**, 4/5 finished, 26.15 ± 1.53 s, 16.2 off-track per run | **3/5 clean**, 5/5 finished, 20.32 ± 1.68 s, 2.4 off-track per run |

## Per seed (mean lap time s / off-track events; "0 laps" = did not finish)

| Run | Group | Train μ 1.0 | Train μ 0.7 | Hidden μ 1.0 | Hidden μ 0.7 |
|---|---|---|---|---|---|
| `full_v0fix` (seed 0) | baseline | 19.91 / 0 | 33.12 / 21 | 16.09 / 0 | 26.00 / 21 |
| `full_s1` | baseline | 20.81 / 0 | 30.43 / 24 | 17.26 / 0 | 24.17 / 18 |
| `full_s2` | baseline | 20.06 / 0 | 0 laps / 5 | 16.34 / 0 | 26.56 / 21 |
| `full_s3` | baseline | 19.99 / 0 | 0 laps / 3 | 16.34 / 0 | 0 laps / 3 |
| `full_s4` | baseline | 19.48 / 0 | 34.26 / 21 | 15.88 / 0 | 27.86 / 18 |
| `dr_s0` | randomized | 21.38 / 0 | 23.61 / 0 | 17.38 / 0 | 19.90 / 3 |
| `dr_s1` | randomized | 20.90 / 0 | 22.88 / 0 | 16.97 / 0 | 19.15 / 0 |
| `dr_s2` | randomized | 21.01 / 0 | 23.42 / 0 | 17.09 / 0 | 19.64 / 0 |
| `dr_s3` | randomized | 20.16 / 0 | 28.59 / 15 | 16.31 / 0 | 23.29 / 9 |
| `dr_s4` | randomized | 21.43 / 0 | 23.31 / 0 | 17.54 / 0 | 19.64 / 0 |

Both groups: `full` reward, SB3 PPO defaults (see README), 1M steps (62 rollouts × 16,384),
8 envs. The only difference is `--mu-range 0.6 1.0`.

**What 5 seeds change vs the 3-seed result (2026-11-23):** the low-grip benefit holds but is
smaller than 3 seeds suggested (0 off-track per run → 2–3 on average) because `dr_s3`
did not learn a robust policy. The full-grip cost is now clearer: +0.9 s (≈4.6%) on the
training track and +0.7 s (≈4.2%) on the hidden track, about 1.5–2 std of the seed spread.

**Caveats:** one deterministic 3-lap run per seed and condition; 5 seeds show spread and
failure rate, not statistical significance. NumPy car only (MuJoCo retrain pending).
Main PPO for the comparison: `dr_s1` (clean in every condition; shared in the team Drive).

## Reproduce

```bash
python -m controllers.ppo.train --run-name full_s1 --seed 1                      # baseline (full_v0fix = seed 0; seeds 0–4)
python -m controllers.ppo.train --run-name dr_s1 --seed 1 --mu-range 0.6 1.0     # randomized
python -m controllers.ppo.evaluate runs/ppo/dr_s1 --track training --mu-scale 0.7
python -m controllers.ppo.evaluate runs/ppo/dr_s1 --track hidden --mu-scale 1.0 --video lap.mp4
```

Models (`runs/`) and videos (`*.mp4`) are not in git; videos are in the team Drive folder
"AI Racing – PPO videos (2026-11-23)".

---

# MuJoCo car: friction-randomized PPO retrained (5 seeds, 2026-12-02)

The team's final table uses the MuJoCo car (PR #10), so the friction-randomized policy was
retrained on it with the same settings as `dr_s*`: `--car mujoco --mu-range 0.6 1.0`, 1M steps,
8 envs, seeds 0–4 (`dr_s<seed>_mj`). About 8.5 min per run alone, ~20 min for two in parallel
(16-core CPU). Evaluation as above (3 laps, standing start, deterministic, `best/`), with
`--car mujoco`. Per-run numbers: `eval_results_2026-12-02_mujoco.csv`.

| Condition | Friction-randomized PPO, MuJoCo car (5 seeds) |
|---|---|
| Training track, μ 1.0 | 5/5 clean, 5/5 finished, 19.48 ± 0.17 s, 0.0 off-track per run |
| Training track, μ 0.7 | 2/5 clean, 5/5 finished, 22.76 ± 0.26 s, 1.0 off-track per run |
| Hidden track, μ 1.0 | 5/5 clean, 5/5 finished, 15.32 ± 0.14 s, 0.0 off-track per run |
| Hidden track, μ 0.7 | 4/5 clean, 5/5 finished, 18.42 ± 0.18 s, 0.4 off-track per run |

Per seed (mean lap time s / off-track events):

| Run | Train μ 1.0 | Train μ 0.7 | Hidden μ 1.0 | Hidden μ 0.7 |
|---|---|---|---|---|
| `dr_s0_mj` (seed 0) | 19.39 / 0 | 22.76 / 0 | 15.24 / 0 | 18.34 / 0 |
| `dr_s1_mj` (seed 1) | 19.32 / 0 | 22.87 / 3 | 15.26 / 0 | 18.67 / 2 |
| `dr_s2_mj` (seed 2) | 19.36 / 0 | 22.34 / 0 | 15.22 / 0 | 18.22 / 0 |
| `dr_s3_mj` (seed 3) | 19.56 / 0 | 22.80 / 1 | 15.31 / 0 | 18.34 / 0 |
| `dr_s4_mj` (seed 4) | 19.74 / 0 | 23.05 / 1 | 15.56 / 0 | 18.52 / 0 |

**Reading it**
- Normal grip: every seed laps both tracks cleanly, about 1.5 s faster than on the NumPy car
  (the MuJoCo car has more grip: `a_lat_max` 8.74 vs 7.86 m/s²).
- 30 % less grip: robustness is similar to the NumPy car (NumPy: 4/5 and 3/5 clean). **Seed 1
  is the weakest of the five** at μ 0.7, so it should not be used as the "representative" seed
  on this car; report mean ± std over the seeds.
- Sim-to-sim check: `dr_s1_mj` driven on the NumPy car finishes 3 laps with 0 clean laps and 18
  off-track events (34.90 s best lap), against 3/3 clean (19.06 s) on MuJoCo. The policy has
  learned the MuJoCo car's dynamics; a model trained on one simulator does not transfer for free.

Reproduce one run: `python -m controllers.ppo.train --run-name dr_s1_mj --car mujoco --mu-range 0.6 1.0 --seed 1`
and `python -m controllers.ppo.evaluate runs/ppo/dr_s1_mj --car mujoco --track hidden --mu-scale 0.7`.
Needs `mujoco==4.0.1` (`requirements.txt`).

---

# Extra PPO runs behind the final report (2026-12-16)

Evaluation as above: 3 laps, standing start, deterministic, `best/` checkpoint. Per-run numbers:
`eval_results_2026-12-16_report_checks.csv`.

## MuJoCo-trained seeds on the NumPy car (no retraining, μ 1.0)

Laps finished of 3 / off-track events / mean lap of the finished laps:

| Run | Training track | Hidden track |
|---|---|---|
| `dr_s0_mj` | 0 / 1 / – | 3 / 2 / 19.45 s |
| `dr_s1_mj` | 3 / 18 / 37.05 s | 3 / 18 / 27.87 s |
| `dr_s2_mj` (reported) | 3 / 0 / 24.27 s | 3 / 0 / 19.37 s |
| `dr_s3_mj` | 1 / 1 / 24.04 s | 3 / 2 / 19.17 s |
| `dr_s4_mj` | 0 / 6 / – | 0 / 1 / – |

Only seed 2 drives both tracks cleanly, and it is slower than on the MuJoCo car (19.36 s / 15.22 s).

## Smoothness penalty removed (`w_du = 0`, NumPy car, one seed, μ 1.0)

RMS rate of change of the steering command (1/s, [-1, 1] scale):

| Run | Training track | Hidden track |
|---|---|---|
| `full_v0fix` (`w_du = 0.05`) | 2.27 | 1.13 |
| `full_du0` (`w_du = 0`) | 18.56 (8.2×) | 15.80 (14×) |

## PPO trained at fixed grip (MuJoCo car, 3 seeds)

Laps finished of 3 / off-track events:

| Run | Train μ 1.0 | Train μ 0.7 | Hidden μ 1.0 | Hidden μ 0.7 |
|---|---|---|---|---|
| `full_s0_mj` | 3 / 0 | 0 / 2 | 3 / 0 | 0 / 3 |
| `full_s1_mj` | 3 / 0 | 3 / 24 | 3 / 0 | 1 / 9 |
| `full_s2_mj` | 3 / 0 | 0 / 4 | 3 / 2 | 0 / 4 |

At μ 0.7 all three leave the road on both tracks.
