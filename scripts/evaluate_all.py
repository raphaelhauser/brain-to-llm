#!/usr/bin/env python3
"""Collect per-run JSON (evalext.json, rep_diag.json, train summaries) into one table and draw
Figure 1 (depth tradeoff) and Figure 3 (alignment across depth). Runs on CPU.

Usage: python evaluate_all.py <runs_dir> <out_dir> [data_audit.json]
With the audit file, verbatim and QA4 hits are also split into test trials whose sentence
appears in training ("seen", 19 of 100) and the rest ("unseen").
Run folders are named L<layer>_s<seed>. Per-seed values are averaged for the curves; each seed is
also listed in the table. Error bars are 95% bootstrap intervals over the 100 test trials (single
seed) or the min-max across seeds when several seeds exist. Also collects Phase 2 loop runs
(<runs_dir>/loop/*) into loop_table.json/.md with exact McNemar tests against the matched
direct-to-L0 bridge (k=0) and the L18 baseline, and draws Figure 2.
"""
import glob
import json
import os
import re
import sys

import numpy as np


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save_fig(fig, out_dir, name, dpi=200):
    """Save PNG and SVG with an opaque white background, into $B2L_FIG_DIR if set, else out_dir."""
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "b2l"  # stable SVG element ids, so reruns give identical files
    d = os.environ.get("B2L_FIG_DIR") or out_dir
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else None)


CALIB = os.environ.get("B2L_CALIB", "")          # e.g. "upstream" or "corrected", used in titles
SUFFIX = os.environ.get("B2L_FIG_SUFFIX", "")    # e.g. "_upstream_calib", appended to figure 1 and 3 names


def pretty_loop(tag):
    """brain_k1_lo24_linear_s20261204 [+noise] -> readable label."""
    m = re.match(r"(brain|clean)_k(\d+)_lo(\d+)_(linear|mlp)_s(\d+)( \+noise)?$", tag)
    if not m:
        return tag
    src, k, lo, br, sd, nz = m.groups()
    return f"{'Brain' if src == 'brain' else 'Clean text'}, k = {k}, read at L{lo}, {'MLP' if br == 'mlp' else br} bridge, seed {sd}{', + matched noise' if nz else ''}"


def main():
    runs_dir, out_dir = sys.argv[1], sys.argv[2]
    global SEEN
    aud = load(sys.argv[3]) if len(sys.argv) > 3 else None
    SEEN = set(aud["test_sentences_in_training_list"]) if aud and "test_sentences_in_training_list" in aud else None
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "L*_s*"))):
        m = re.match(r"L(\d+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        ev, rd = load(os.path.join(d, "evalext.json")), load(os.path.join(d, "rep_diag.json"))
        tr = load(os.path.join(d, "t12_train_eval_summary.json"))
        if ev is None:
            continue
        a = ev["arms"]
        r = {"layer": int(m.group(1)), "seed": int(m.group(2))}
        for arm in a:
            r[f"{arm}_qa4"] = a[arm]["qa4_hits"]
            r[f"{arm}_exact"] = a[arm]["exact_hits"]
            r[f"{arm}_wer"] = a[arm]["wer"]
            r[f"{arm}_qa4_ci"] = [100 * c for c in a[arm]["qa4_ci95"]]
            r[f"{arm}_exact_ci"] = [100 * c for c in a[arm]["exact_ci95"]]
            r.update(seen_split(ev, arm))
            rows_a = ev.get("trials", {}).get(arm, [])
            ex = [t for t in rows_a if t.get("exact")]
            r[f"{arm}_qa4_given_exact"] = f"{sum(bool(t['qa4_correct']) for t in ex)}/{len(ex)}" if rows_a else None
        if rd:
            for k in ("cka_pooled", "cka_null_q95", "cos_centered_match", "cos_centered_mismatch_shift7",
                      "retrieval_top1", "retrieval_top5", "brain_vec_norm_mean", "native_token_norm_mean"):
                r[k] = rd.get(k)
        if tr:
            r["train_minutes"] = tr.get("elapsed_minutes")
            r["best_val_ce"] = tr.get("config", {}).get("selected_winner_best_val_ce")
        rows.append(r)
    rows.sort(key=lambda x: (x["layer"], x["seed"]))
    json.dump(rows, open(os.path.join(out_dir, "depth_sweep_table.json"), "w"), indent=2)

    cols = ["layer", "seed", "e2e_cot_exact", "e2e_cot_exact_unseen", "n_unseen", "e2e_cot_wer", "nocot_exact", "nocot_wer", "e2e_cot_qa4", "e2e_cot_qa4_given_exact", "nocot_qa4",
            "swap50_e2e_cot_qa4", "swapperm_e2e_cot_qa4", "swapperm_nocot_qa4", "cka_pooled", "retrieval_top1",
            "best_val_ce", "train_minutes"]
    with open(os.path.join(out_dir, "depth_sweep_table.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join("" if r.get(c) is None else (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows:
        print("no depth-sweep runs yet")
        loop_report(runs_dir, out_dir, plt)
        return

    layers = sorted({r["layer"] for r in rows})

    def series(key):
        mean, lo, hi = [], [], []
        for L in layers:
            v = [r[key] for r in rows if r["layer"] == L and r.get(key) is not None]
            if not v:
                mean.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            mean.append(np.mean(v))
            if len(v) > 1:
                lo.append(min(v)); hi.append(max(v))
            else:  # single seed: 95% bootstrap CI over the 100 test trials (from eval_ext)
                ci = [r.get(key + "_ci") for r in rows if r["layer"] == L and r.get(key) is not None][0]
                lo.append(ci[0] if ci else np.nan); hi.append(ci[1] if ci else np.nan)
        return np.array(mean), np.array(lo), np.array(hi)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, lab, col in [("e2e_cot_exact", "Verbatim exact (CoT)", "#4C72B0"),
                          ("nocot_qa4", "4-way meaning, no CoT", "#DD8452"),
                          ("e2e_cot_qa4", "4-way meaning, CoT", "#55A868"),
                          ("swapperm_e2e_cot_qa4", "Swapped recordings (CoT)", "#8C8C8C")]:
        m, lo, hi = series(key)
        ax.plot(layers, m, "o-", color=col, label=lab)
        ax.fill_between(layers, lo, hi, color=col, alpha=0.15)
    ax.axhline(25, ls="--", c="k", lw=0.8, label="Chance (4-way)")
    ax.set_xlabel("Injection layer of Qwen2.5-7B-Instruct")
    ax.set_ylabel("Correct out of 100 test recordings")
    ax.set_xticks(layers)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Injection depth sweep, T12" + (f" ({CALIB} calibration)" if CALIB else ""))
    fig.tight_layout()
    save_fig(fig, out_dir, f"fig1_depth_tradeoff{SUFFIX}", dpi=300)

    if any(r.get("cka_pooled") is not None for r in rows):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for key, lab, col in [("cka_pooled", "Linear CKA (pooled)", "#4C72B0"),
                              ("cka_null_q95", "CKA shuffled-pair 95th pct.", "#8C8C8C"),
                              ("cos_centered_match", "Centered cosine, matched", "#55A868"),
                              ("retrieval_top1", "Sentence retrieval top-1", "#C44E52")]:
            m = [np.nanmean([r[key] for r in rows if r["layer"] == L and r.get(key) is not None] or [np.nan]) for L in layers]
            ax.plot(layers, m, "o-", color=col, label=lab)
        ax.set_xlabel("Injection layer")
        ax.set_ylabel("Similarity to Qwen's own states for the true sentence")
        ax.set_xticks(layers)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title("Brain-adapter vs. native text states across depth" + (f" ({CALIB} calibration)" if CALIB else ""))
        fig.tight_layout()
        save_fig(fig, out_dir, f"fig3_alignment{SUFFIX}", dpi=300)
    print(open(os.path.join(out_dir, "depth_sweep_table.md")).read())
    loop_report(runs_dir, out_dir, plt)


SEEN = None


def seen_split(ev, arm):
    """Hits on test trials whose true sentence is / is not in the training set."""
    if SEEN is None or arm not in ev.get("trials", {}):
        return {}
    rows = ev["trials"][arm]
    out = {}
    for tag, sel in (("seen", True), ("unseen", False)):
        sub = [r for r in rows if (r["true_sentence"] in SEEN) == sel]
        out[f"{arm}_exact_{tag}"] = sum(bool(r["exact"]) for r in sub)
        out[f"{arm}_qa4_{tag}"] = sum(bool(r["qa4_correct"]) for r in sub)
        out[f"n_{tag}"] = len(sub)
    return out


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired 0/1 outcomes (same trials)."""
    from math import comb
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return {"b_only": 0, "a_only": 0, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p": float(f"{p:.2g}")}


def loop_report(runs_dir, out_dir, plt):
    conds = []
    base = load(os.path.join(runs_dir, "release", "evalext_fp32.json"))
    if base:
        conds.append(("L18 adapter (release), no loop", base))
    for d in sorted(glob.glob(os.path.join(runs_dir, "loop", "*"))):
        for f in sorted(glob.glob(os.path.join(d, "evalext_*.json"))):
            ev = load(f)
            if ev:
                tag = os.path.basename(d) + ("" if f.endswith("evalext_test.json") else " +noise")
                conds.append((tag, ev))
    if len(conds) <= 1:
        return
    corr = lambda ev, arm: [r["qa4_correct"] for r in ev["trials"][arm]]
    ref_k0 = next((ev for t, ev in conds if t.startswith("brain_k0_lo24_linear")), None)
    rows = []
    for tag, ev in conds:
        a = ev["arms"]
        r = {"condition": tag}
        for arm in ("nocot", "e2e_cot", "swapperm_nocot", "swapperm_e2e_cot"):
            if arm in a:
                r[f"{arm}_qa4"] = a[arm]["qa4_hits"]; r[f"{arm}_qa4_ci"] = [100 * c for c in a[arm]["qa4_ci95"]]
                r[f"{arm}_exact"] = a[arm]["exact_hits"]; r[f"{arm}_wer"] = a[arm]["wer"]
        for arm in ("nocot", "e2e_cot"):
            r.update(seen_split(ev, arm))
        r["flag_swap_above_chance"] = any(a[x]["qa4_hits"] > 25 for x in a if x.startswith("swap"))
        if base and ev is not base and "nocot" in a:
            r["vs_L18_nocot"] = mcnemar_exact(corr(ev, "nocot"), corr(base, "nocot"))
        if ref_k0 is not None and ev is not ref_k0 and "nocot" in a:
            r["vs_k0_nocot"] = mcnemar_exact(corr(ev, "nocot"), corr(ref_k0, "nocot"))
        rows.append(r)
    json.dump(rows, open(os.path.join(out_dir, "loop_table.json"), "w"), indent=2)
    cols = ["condition", "nocot_qa4", "e2e_cot_qa4", "swapperm_nocot_qa4", "swapperm_e2e_cot_qa4", "nocot_exact", "nocot_exact_unseen", "nocot_wer", "vs_k0_nocot", "vs_L18_nocot"]
    with open(os.path.join(out_dir, "loop_table.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join("" if r.get(c) is None else (f"{r[c]:.3f}" if isinstance(r[c], float) else (f"+{r[c]['a_only']}/-{r[c]['b_only']} p={r[c]['p']}" if isinstance(r[c], dict) else str(r[c]))) for c in cols) + " |\n")
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.5))
    y = np.arange(len(rows))
    for off, key, lab, col in [(-0.2, "nocot_qa4", "no CoT", "#DD8452"), (0.0, "e2e_cot_qa4", "CoT", "#55A868"),
                               (0.2, "swapperm_nocot_qa4", "swapped, no CoT", "#8C8C8C")]:
        m = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        ci = np.array([r.get(key + "_ci", [np.nan, np.nan]) for r in rows], dtype=float)
        ax.errorbar(m, y + off, xerr=[np.clip(m - ci[:, 0], 0, None), np.clip(ci[:, 1] - m, 0, None)], fmt="o", color=col, label=lab, ms=4, capsize=2)
    ax.axvline(25, ls="--", c="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([pretty_loop(r["condition"]) for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("4-way meaning correct / 100 (95% bootstrap CI), dashed: chance", fontsize=9)
    ax.set_title("Latent loop: injected at L18, read late, bridged back to layer 0", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_latent_loop", dpi=300)
    print(open(os.path.join(out_dir, "loop_table.md")).read())


if __name__ == "__main__":
    main()
