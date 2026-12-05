#!/bin/bash
# Rebuild every summary table and Figures 1-7 from the per-trial JSON in results/. CPU only, numpy and matplotlib.
# Run from the repository root: bash scripts/reproduce_tables.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export B2L_FIG_DIR=figures
AUDIT=results/phase0/data_audit.json

echo "== Phase 1 depth sweep, upstream calibration (Figures 1a, 3a) and Phase 2 loop (Figure 2)"
B2L_CALIB=upstream B2L_FIG_SUFFIX=_upstream_calib \
  python3 scripts/evaluate_all.py results/runs results/phase1 "$AUDIT" > /dev/null

echo "== Phase 1 depth sweep, corrected calibration (Figures 1b, 3b)"
B2L_CALIB=corrected B2L_FIG_SUFFIX=_corrected_calib \
  python3 scripts/evaluate_all.py results/runs/fixcal results/phase1_fixcal "$AUDIT" > /dev/null

echo "== Corrected layer 6, five seeds pooled"
python3 scripts/l6_seeds.py > results/phase1_fixcal/l6_seeds.txt

echo "== Gate 1, Experiments A-C (Figures 4-6)"
python3 scripts/gate1_report.py results/runs/gate1 results/gate1 "$AUDIT" results/runs > /dev/null

echo "== Gate 2, Experiment D (Figure 7)"
python3 scripts/gate2_report.py results/runs/gate2 results/gate2 "$AUDIT" results/runs results/runs/gate1 > /dev/null

echo "Tables: results/phase1/{depth_sweep_table,loop_table}.md, results/phase1_fixcal/depth_sweep_table.md,"
echo "        results/phase1_fixcal/l6_seeds.txt, results/gate1/gate1_tables.md, results/gate2/gate2_tables.md"
echo "Figures: figures/"
