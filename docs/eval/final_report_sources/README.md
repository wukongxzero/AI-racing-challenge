# Raw results behind final-report numbers

Sources for numbers in `docs/final_report/main.tex` that were not yet in the repo.

## MPCC ablation – Table III (`tab:mpcc_ablation`) and the 45 ms limit (`mpcc_ablation/`)

| File | What it is |
|---|---|
| `ablation_results.jsonl` | Original runs (2026-12-13, 4-vCPU cloud machine, MuJoCo car, 3 laps, real-time mode). One JSON row per run: lap times, off-track events, max \|e_c\|, steering-rate RMS, compute ms (mean/p95/max), missed deadlines, plan reuses, fallbacks. |
| `ablation_sweep.py` | Runs one variant: `python ablation_sweep.py NAME '<DynamicConfig overrides as JSON>' TRACK MU told\|nottold rt`. Overrides are applied on top of `controllers.mpc.driver.RACE`. |
| `run_ablation.sh` | Exact overrides for the three Table III rows (run from the repo root). |
| `reruns_2026-12-16.jsonl` | Re-run of the three Table III rows on the training track (2026-12-16, 4-vCPU cloud machine) to check the overrides. |
| `ablation_config_fields.diff` | Extra `DynamicConfig` fields (`q_progress`, `q_lag`, `launch_soft`) used only by the `*_lsoft` rows at μ = 0.7. Not needed for Table III. |

Variant names: `N8_base` = RACE (N = 8, 12 ms cap); `N20` = horizon 20 with a 45 ms cap
(`max_cpu_time = 0.045`), same cost; `ctr` = no racing line (`racing_line = false`, centerline);
`qc2` = `q_contour = 2`; `qv0` = `q_speed = 0` (no speed target). The 45 ms limit in the text is
the `max_cpu_time` the long horizon needed: at the RACE value of 12 ms, N = 12 already fails at
the start (`N12` row: 1522 missed deadlines, 0 clean laps).

Table III rows ← `ablation_results.jsonl`:

| Row | Train | Hidden |
|---|---|---|
| RACE (N=8) | main evaluation `docs/eval/2026-12-08/README.md` (real-time table): 17.44 s, 4.74 ms mean, 15.4 ms max, 0 misses; re-run here 17.43 s | `N8_base` hidden 14.08 s, 5.5 ms, 28.5 ms max |
| N=20, same cost | `N20` training 17.44 s | `N20` hidden 14.05 s |
| N=20, no line, no speed target | `N20_ctr_qc2_qv0` training 17.83 s | `N20_ctr_qc2_qv0` hidden 14.18 s |

Note: Table III currently shows 17.41 s for RACE on the training track. That value is from an
earlier evaluation run (2026-12-05) that is not in the repo; the evaluation in the repo
(2026-12-08) and the report text both give 17.44 s, so Table III should read 17.44.

The re-runs give the same laps within 0.07 s; compute times and missed deadlines vary
from run to run because evaluation is real time.

## Planned lap times – 17.53 s (MPCC) and 17.96 s (MPPI) (`planned_laps/`)

`planned_laps.py` builds each controller's offline racing line and speed plan and prints
`RacingLine.lap_estimate` (no simulation). Output in `planned_laps_output.txt`:
MPCC RACE 17.53 s (training) / 13.79 s (hidden); MPPI 17.96 s / 14.14 s.

```bash
python docs/eval/final_report_sources/planned_laps/planned_laps.py
```
