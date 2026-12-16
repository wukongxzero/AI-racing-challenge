#!/usr/bin/env bash
# Re-runs the MPCC ablation behind Table III (tab:mpcc_ablation) of the final report.
# Run from the repo root. Each line prints one JSON row (same fields as ablation_results.jsonl).
# Real-time mode: compute times and missed deadlines depend on the machine.
set -e
S=docs/eval/final_report_sources/mpcc_ablation/ablation_sweep.py
L45='"horizon":20,"max_cpu_time":0.045'
for T in training hidden; do
  python $S N8_base '{}' $T 1.0 told rt                                                   # RACE (N=8, 12 ms cap)
  python $S N20 "{$L45}" $T 1.0 told rt                                                   # N=20, same cost, 45 ms cap
  python $S N20_ctr_qc2_qv0 "{$L45,\"racing_line\":false,\"q_contour\":2.0,\"q_speed\":0.0}" $T 1.0 told rt  # no line, no speed target
done
