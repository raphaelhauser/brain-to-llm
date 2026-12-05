#!/usr/bin/env python3
"""Automatic Phase 0 -> Phase 1 gate, run as a CPU job before the full depth sweep.

Criteria were fixed before any result was seen:
  1. Upstream eval.py on the released fp32 checkpoint reproduces the released numbers
     (results/v2_release_standalone_eval.json) within 3 trials on CoT exact, CoT QA4,
     no-CoT QA4 and swapped QA4.
  2. The L18 retrain and the L6 sanity run each produced evalext.json with all 8 arms and
     rep_diag.json with finite values.
Exit 0 = pass (sweep may start), 1 = fail (dependent sweep jobs never run).
Usage: phase0_gate.py <runs_dir> <upstream_dir> <out_json>
"""
import json, math, os, sys

runs, up, out = sys.argv[1:4]
rep = {"criteria": {}, "pass": False}
ARMS = ["e2e_cot", "nocot", "swap50_e2e_cot", "swap50_nocot", "swap7_e2e_cot", "swap7_nocot", "swapperm_e2e_cot", "swapperm_nocot"]


def get(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return None


ref = get(os.path.join(up, "results/v2_release_standalone_eval.json"))
ref = [c for c in ref["evaluated_checkpoints"] if c["checkpoint_dtype"] == "float32"][0]["splits"]["t12_imagined_50w_eval"]
new = get(os.path.join(runs, "release/upstream_eval.json"))
c1 = {"ok": False}
if new:
    s = new["splits"]["t12_imagined_50w_eval"]
    pairs = {"cot_exact": (ref["e2e_cot"]["wer"]["exact_hits"], s["e2e_cot"]["wer"]["exact_hits"]),
             "cot_qa4": (ref["e2e_cot"]["qa"]["qa4_hits"], s["e2e_cot"]["qa"]["qa4_hits"]),
             "nocot_qa4": (ref["nocot"]["qa"]["qa4_hits"], s["nocot"]["qa"]["qa4_hits"]),
             "swapped_qa4": (ref["shuffled_null_e2e"]["qa"]["qa4_hits"], s["shuffled_null_e2e"]["qa"]["qa4_hits"])}
    c1 = {"released_vs_reproduced": pairs, "ok": all(abs(a - b) <= 3 for a, b in pairs.values())}
rep["criteria"]["release_reproduces"] = c1

for run in ("L18_s20261124", "L6_s20261124"):
    ev, rd = get(os.path.join(runs, run, "evalext.json")), get(os.path.join(runs, run, "rep_diag.json"))
    ok_ev = bool(ev) and all(a in ev.get("arms", {}) for a in ARMS)
    ok_rd = bool(rd) and all(isinstance(v, (int, float)) and math.isfinite(v) for k, v in rd.items() if isinstance(v, (int, float)))
    rep["criteria"][run] = {"evalext_ok": ok_ev, "rep_diag_ok": ok_rd,
                            "qa4": {a: ev["arms"][a]["qa4_hits"] for a in ARMS} if ok_ev else None}
rep["pass"] = c1["ok"] and all(rep["criteria"][r]["evalext_ok"] and rep["criteria"][r]["rep_diag_ok"] for r in ("L18_s20261124", "L6_s20261124"))
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(rep, open(out, "w"), indent=2)
print(json.dumps(rep, indent=2))
sys.exit(0 if rep["pass"] else 1)
