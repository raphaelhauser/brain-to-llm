#!/bin/bash
# Full GPU reproduction, one stage at a time: bash scripts/run_full_pipeline.sh <stage>
#
# These are the Python commands of the original cluster jobs, run in sequence on one machine.
# The original runs used single GPUs of several types (A40, L40S, A100, H100, H200), one job per
# training run. This sequential form has not been run end to end. Greedy decoding differs
# slightly between GPU types, so expect small differences in per-trial outputs.
#
# Required environment:
#   DATA_DIR     folder for the 7 T12 .mat files (filled by the "assets" stage)
#   WEIGHTS_DIR  folder for the released adapter checkpoints (filled by the "assets" stage)
#   UPSTREAM     checkout of github.com/pioborgelt/thought-transfer at commit 56b0d0a
# Optional:
#   RUNS_DIR     output folder (default runs_new, so the committed results/ stay untouched)
#
# Stages, in order: assets phase0 phase1 phase1_corrected sinktest phase2 gate1 gate2 gate2_checks
# Rough single-A100 times: one adapter training 35 min, one eval_ext pass 3 to 10 min,
# one Phase 2 bridge 20 to 40 min, one Gate 2 bridge 10 to 20 min.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA_DIR:?set DATA_DIR}" "${WEIGHTS_DIR:?set WEIGHTS_DIR}" "${UPSTREAM:?set UPSTREAM}"
RUNS_DIR="${RUNS_DIR:-runs_new}"
REL="$WEIGHTS_DIR/is5_ckpt_Qwen25_7B_T12.pt"
C="--data-dir $DATA_DIR --upstream $UPSTREAM"
mkdir -p "$RUNS_DIR"

train_and_eval() {  # <train_script> <out_dir> <layer> <seed>
  mkdir -p "$2"
  [ -f "$2/is5_ckpt_Qwen25_7B_T12.pt" ] || python3 "$1" --data-dir "$DATA_DIR" --out-dir "$2" --layer "$3" --seed "$4"
  python3 scripts/eval_ext.py --checkpoint "$2/is5_ckpt_Qwen25_7B_T12.pt" $C --out "$2/evalext.json"
  python3 scripts/rep_diagnostics.py --checkpoint "$2/is5_ckpt_Qwen25_7B_T12.pt" $C --out "$2/rep_diag.json"
}

case "${1:-}" in
assets)  # Qwen at the pinned revision, the T12 recordings from a pinned mirror, the released adapter; writes sha256s
  python3 scripts/fetch_assets.py "$DATA_DIR" "$WEIGHTS_DIR" "$RUNS_DIR/asset_manifest.json" ;;
phase0)  # data audit, release reproduction (upstream eval.py and eval_ext.py), L18 retrain
  python3 scripts/audit_data.py "$UPSTREAM" "$DATA_DIR" "$RUNS_DIR/data_audit.json"
  mkdir -p "$RUNS_DIR/release"
  python3 "$UPSTREAM/eval.py" --checkpoint "$REL" --data-dir "$DATA_DIR" --out "$RUNS_DIR/release/upstream_eval.json"
  python3 scripts/eval_ext.py --checkpoint "$REL" $C --out "$RUNS_DIR/release/evalext_fp32.json"
  python3 scripts/rep_diagnostics.py --checkpoint "$REL" $C --out "$RUNS_DIR/release/rep_diag_fp32.json"
  python3 scripts/calib_check.py "$REL" ;;
phase1)  # depth sweep, unchanged upstream recipe
  for L in 2 6 10 14 18 22 26; do train_and_eval "$UPSTREAM/train_t12.py" "$RUNS_DIR/L${L}_s20261124" "$L" 20261124; done
  train_and_eval "$UPSTREAM/train_t12.py" "$RUNS_DIR/L18_s20261125" 18 20261125 ;;
phase1_corrected)  # depth sweep with the corrected projector calibration (train_fixedcalib.py)
  export UPSTREAM
  for L in 2 6 10 14 18 22 26; do train_and_eval scripts/train_fixedcalib.py "$RUNS_DIR/fixcal/L${L}_s20261124" "$L" 20261124; done
  for L in 6 10 14 18; do train_and_eval scripts/train_fixedcalib.py "$RUNS_DIR/fixcal/L${L}_s20261125" "$L" 20261125; done
  for S in 20261126 20261127 20261128; do train_and_eval scripts/train_fixedcalib.py "$RUNS_DIR/fixcal/L6_s${S}" 6 "$S"; done ;;
sinktest)  # attention-sink rescale and its equal-energy control, release and L18 retrain
  mkdir -p "$RUNS_DIR/sinktest"
  for E in sink8 rand8; do
    python3 scripts/eval_ext.py --checkpoint "$REL" $C --slot-edit $E --out "$RUNS_DIR/sinktest/release_$E.json"
    python3 scripts/eval_ext.py --checkpoint "$RUNS_DIR/L18_s20261124/is5_ckpt_Qwen25_7B_T12.pt" $C --slot-edit $E --out "$RUNS_DIR/sinktest/L18_$E.json"
  done ;;
phase2)  # continuous latent loop on the frozen release L18 adapter: source:k:l_out:bridge[:seed]
  for spec in brain:0:24:linear brain:1:24:linear brain:1:24:mlp brain:1:27:linear brain:2:24:linear brain:3:24:linear \
              clean:0:24:linear clean:1:24:linear brain:0:24:linear:20261205 brain:1:24:linear:20261205 clean:1:24:linear:20261205; do
    IFS=: read -r SRC K LO BR SD <<< "$spec"; SD="${SD:-20261204}"
    R="$RUNS_DIR/loop/${SRC}_k${K}_lo${LO}_${BR}_s${SD}"; mkdir -p "$R"
    python3 scripts/run_latent_loop.py --checkpoint "$REL" $C --out-dir "$R" --source "$SRC" --k "$K" --l-out "$LO" --bridge "$BR" --seed "$SD"
    python3 scripts/eval_ext.py --checkpoint "$REL" $C --prefs-file "$R/prefs_test.pt" --inject-layer 0 --out "$R/evalext_test.json"
    [ "$SRC" = clean ] && python3 scripts/eval_ext.py --checkpoint "$REL" $C --prefs-file "$R/prefs_test_noise.pt" --inject-layer 0 --out "$R/evalext_test_noise.json"
  done ;;
gate1)  # Experiments A (context poisoning), B (soft-token CoT), C (verbatim-matched noise curve)
  G="$RUNS_DIR/gate1"; F="$RUNS_DIR/fixcal"; mkdir -p "$G/A" "$G/B" "$G/C"
  for spec in fc_L10_s1:$F/L10_s20261124 fc_L10_s2:$F/L10_s20261125 fc_L6_s2:$F/L6_s20261125 fc_L6_s5:$F/L6_s20261128 \
              fc_L6_s3:$F/L6_s20261126 fc_L18_s1:$F/L18_s20261124; do
    IFS=: read -r LAB D <<< "$spec"
    python3 scripts/exp_a_poisoning.py --checkpoint "$D/is5_ckpt_Qwen25_7B_T12.pt" --evalext "$D/evalext.json" $C --label "$LAB" --out "$G/A/$LAB.json"
  done
  python3 scripts/exp_a_poisoning.py --checkpoint "$REL" --evalext "$RUNS_DIR/release/evalext_fp32.json" $C --label release_L18 --out "$G/A/release_L18.json"
  python3 scripts/exp_b_soft_cot.py --checkpoint "$REL" --evalext "$RUNS_DIR/release/evalext_fp32.json" $C --label release_L18 --out-dir "$G/B/release_L18"
  python3 scripts/exp_b_soft_cot.py --checkpoint "$RUNS_DIR/L18_s20261124/is5_ckpt_Qwen25_7B_T12.pt" --evalext "$RUNS_DIR/L18_s20261124/evalext.json" $C --label up_L18_s1 --out-dir "$G/B/up_L18_s1"
  python3 scripts/exp_c_noise_curve.py --checkpoint "$REL" $C --bridges "$RUNS_DIR/loop/clean_k0_lo24_linear_s20261204" "$RUNS_DIR/loop/clean_k1_lo24_linear_s20261204" --out-dir "$G/C" ;;
gate2)  # synthetic QA from training-only sentences, then the D0-D3 bridges
  G="$RUNS_DIR/gate2"; MAN="$G/synthetic_qa_manifest.json"; mkdir -p "$G"
  [ -f "$MAN" ] || python3 scripts/gate2_build_qa.py $C --out "$MAN"
  run_d() { local N="$1_$2_$3_$4_s$5"; mkdir -p "$G/$N"
    python3 scripts/exp_d_xattn_bridge.py --checkpoint "$REL" $C --manifest "$MAN" --out-dir "$G/$N" --source "$2" --bridge "$3" --loss "$4" --seed "$5"; }
  run_d D0 clean xattn joint 20261204
  for S in 20261204 20261205; do run_d D1 brain xattn trans $S; done
  for S in 20261204 20261205 20261206 20261207 20261208; do run_d D2 brain mlp joint $S; run_d D3 brain xattn joint $S; done ;;
gate2_checks)  # robustness checks on the trained bridges (perm24, 20 random swaps, length-matched swap, same-topic foils)
  for R in "$RUNS_DIR"/gate2/D[23]_brain_*_joint_s*; do
    python3 scripts/exp_d_checks.py --checkpoint "$REL" $C --run-dir "$R"
  done ;;
*)
  sed -n 2,20p "$0"; exit 1 ;;
esac
