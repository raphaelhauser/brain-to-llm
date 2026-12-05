#!/usr/bin/env python3
"""Tables and Figures 4-6 for Gate 1 (Experiments A, B, C).

Usage: python3 gate1_report.py <gate1_runs_dir> <out_dir> <data_audit.json> <runs_dir>
<runs_dir> holds release/ and loop/ (brain operating points for Figure 6).
Writes gate1_tables.md, gate1_tables.json, fig4_poisoning.{png,svg}, fig5_soft_cot.{png,svg},
fig6_snr_fidelity.{png,svg}. Trials are the unit for every interval (95% bootstrap, 10000 draws)
and every paired test (two-sided exact McNemar). "Unseen" excludes the 19 test trials whose
sentence occurs in training. Swapped controls above 25 hits are flagged.
"""
import glob
import json
import re
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_all import mcnemar_exact  # noqa: E402


def save_fig(fig, out_dir, name, dpi=200):
    """Save PNG and SVG with an opaque white background, into $B2L_FIG_DIR if set, else out_dir."""
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "b2l"  # stable SVG element ids, so reruns give identical files
    d = os.environ.get("B2L_FIG_DIR") or out_dir
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else None)


def pretty_ck(l, short=False):
    """fc_L10_s1 -> corrected L10, seed 1; release_L18 -> release L18; up_L18_s1 -> upstream retrain L18."""
    m = re.match(r"fc_L(\d+)_s(\d+)$", l)
    if m:
        return f"L{m[1]}, seed {m[2]}\n(corrected)" if short else f"corrected L{m[1]}, seed {m[2]}"
    if l == "release_L18":
        return "L18\n(release)" if short else "release L18"
    m = re.match(r"up_L(\d+)_s(\d+)$", l)
    if m:
        return f"retrain L{m[1]}" if short else f"upstream retrain L{m[1]}"
    return l


A_LEGEND = {"standard": "standard (slots visible)", "kvmask": "kvmask (question cannot see slots)",
            "postmask": "postmask (nothing after the transcript sees slots)", "replay": "replay (transcript alone, fresh context)"}


def ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [round(100 * float(np.percentile(m, 2.5)), 1), round(100 * float(np.percentile(m, 97.5)), 1)]


def fmt(k, n, c=None):
    s = f"{k}/{n}" if n != 100 else f"{k}"
    return s + (f" [{c[0]:.0f}, {c[1]:.0f}]" if c and c[0] is not None else "")


A_ORDER = ["fc_L10_s1", "fc_L10_s2", "fc_L6_s2", "fc_L6_s5", "fc_L6_s3", "fc_L18_s1", "release_L18"]
A_COND = ["standard", "kvmask", "postmask", "replay"]


def exp_a(gdir, seen, md, J, plt):
    files = {os.path.basename(f)[:-5]: f for f in glob.glob(f"{gdir}/A/*.json") if "_limit" not in f}
    labs = [l for l in A_ORDER if l in files]
    if not labs:
        return
    md.append("## Experiment A: slot masking during QA\n")
    md.append("Meaning (4-way) hits under each condition. Columns per condition: all 100 trials [95% CI], exact-transcript trials k/n, unseen-sentence trials k/n. Swap = foil-free derangement swap, all 100.\n")
    md.append("| checkpoint | exact | " + " | ".join(f"{c} all | {c} exact | {c} unseen | {c} swap" for c in A_COND) + " | kvmask vs standard, exact trials | replay vs standard, exact trials |")
    md.append("|" + "---|" * (2 + 4 * len(A_COND) + 2))
    J["A"] = {}
    fig_rows = {}
    for lab in labs:
        d = json.load(open(files[lab]))
        tr, sw = d["arms"]["ident"]["trials"], d["arms"]["swapperm"]["trials"]
        ex = [t for t in tr if t["exact"]]
        un = [t for t in tr if t["true_sentence"] not in seen]
        cells, jj = [], {"n_exact": len(ex), "ref": {k: v for k, v in d["arms"]["ident"]["summary"].items() if k.startswith("ref")}}
        fig_rows[lab] = {}
        for c in A_COND:
            a_all = [t[c]["qa4_correct"] for t in tr]
            a_ex = [t[c]["qa4_correct"] for t in ex]
            a_un = [t[c]["qa4_correct"] for t in un]
            a_sw = sum(t[c]["qa4_correct"] for t in sw)
            cells += [fmt(sum(a_all), 100, ci(a_all)), f"{sum(a_ex)}/{len(ex)}", f"{sum(a_un)}/{len(un)}",
                      f"{a_sw}{' (flag)' if a_sw > 25 else ''}"]
            jj[c] = {"all": sum(a_all), "all_ci": ci(a_all), "exact": [sum(a_ex), len(ex)], "exact_ci": ci(a_ex),
                     "unseen": [sum(a_un), len(un)], "swap": a_sw}
            fig_rows[lab][c] = (100 * np.mean(a_ex) if a_ex else np.nan, ci(a_ex))
        st = [t["standard"]["qa4_correct"] for t in ex]
        for c in ("kvmask", "replay"):
            m = mcnemar_exact(st, [t[c]["qa4_correct"] for t in ex])
            cells.append(f"{m['a_only']} vs {m['b_only']}, p = {m['p']}")
            jj[f"{c}_vs_standard_exact"] = m
        md.append(f"| {lab} | {len(ex)} | " + " | ".join(cells) + " |")
        # attention mass and residual norms on exact-transcript identity trials
        dg = {}
        for c in ("standard", "kvmask"):
            rows = [t[c] for t in ex if "attn_mass" in t[c]]
            if not rows:
                continue
            dg[c] = {g: (np.mean([r["attn_mass"][g] for r in rows], 0).round(4).tolist() if rows[0]["attn_mass"][g] is not None else None)
                     for g in ("slots", "cot", "options", "bos")}
            dg[c]["resid_norm"] = np.mean([r["resid_norm"] for r in rows], 0).round(2).tolist()
        jj["diag_exact_trials"] = dg
        J["A"][lab] = jj
    md.append("")
    md.append("Layer-averaged attention mass from the 4-way answer position, exact-transcript trials (standard condition): slots / transcript / options / BOS.\n")
    md.append("| checkpoint | slots | transcript | options | BOS | max slot mass (layer) |\n|---|---|---|---|---|---|")
    for lab in labs:
        dg = J["A"][lab]["diag_exact_trials"].get("standard")
        if not dg:
            continue
        s = np.array(dg["slots"])
        md.append(f"| {lab} | {s.mean():.3f} | {np.mean(dg['cot']):.3f} | {np.mean(dg['options']):.3f} | {np.mean(dg['bos']):.3f} | {s.max():.3f} ({int(s.argmax())}) |")
    md.append("")
    if plt is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    w = 0.2
    cols = {"standard": "#4C72B0", "kvmask": "#DD8452", "postmask": "#937860", "replay": "#55A868"}
    for i, c in enumerate(A_COND):
        xs = np.arange(len(labs)) + (i - 1.5) * w
        ys = [fig_rows[l][c][0] for l in labs]
        lo = [max(0, y - (fig_rows[l][c][1][0] or y)) for l, y in zip(labs, ys)]
        hi = [max(0, (fig_rows[l][c][1][1] or y) - y) for l, y in zip(labs, ys)]
        ax[0].bar(xs, ys, w, yerr=[lo, hi], color=cols[c], label=A_LEGEND.get(c, c), capsize=2)
    ax[0].axhline(25, color="gray", ls=":", lw=1)
    ax[0].set_xticks(range(len(labs))); ax[0].set_xticklabels([f"{pretty_ck(l, True)}\nn = {J['A'][l]['n_exact']}" for l in labs], fontsize=8)
    ax[0].set_ylabel("meaning correct, exact-transcript trials (%)"); ax[0].set_ylim(0, 105)
    ax[0].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax[0].set_title("A. Meaning given an exact transcript")
    for k, g in enumerate(("slots", "cot")):
        M = np.array([J["A"][l]["diag_exact_trials"]["standard"][g] for l in labs if J["A"][l]["diag_exact_trials"].get("standard")])
        im = ax[1 + k].imshow(M, aspect="auto", cmap="viridis")
        ax[1 + k].set_yticks(range(len(labs))); ax[1 + k].set_yticklabels([pretty_ck(l) for l in labs], fontsize=8)
        ax[1 + k].set_xlabel("layer"); ax[1 + k].set_title(f"Answer-position attention onto {'brain slots' if g == 'slots' else 'transcript'}", fontsize=10)
        fig.colorbar(im, ax=ax[1 + k], fraction=0.05)
    fig.tight_layout()
    save_fig(fig, J["_out"], "fig4_poisoning", dpi=150)
    plt.close(fig)


def exp_b(gdir, seen, md, J, plt):
    labs = sorted(os.path.basename(d) for d in glob.glob(f"{gdir}/B/*") if os.path.isdir(d))
    if not labs:
        return
    J["B"] = {}
    md.append("## Experiment B: soft-token CoT\n")
    md.append("Per variant: meaning hits with slots visible [95% CI] / with question masked from slots, swapped control (slots visible), verbatim exact of the argmax trajectory, mean steps, trajectories reaching </think>, mean cos(e_t, E_argmax), mean norm ratio, mean entropy of the feeding distribution. Unseen = 81-trial subset, slots visible.\n")
    for lab in labs:
        md.append(f"### {lab}\n")
        md.append("| variant | meaning, visible | meaning, masked | unseen | swap | verbatim | steps | stopped | cos | norm ratio | entropy |\n|---|---|---|---|---|---|---|---|---|---|---|")
        J["B"][lab] = {}
        fs = {os.path.basename(f)[:-5]: f for f in glob.glob(f"{gdir}/B/{lab}/*.json") if "_limit" not in f}
        base = None
        for name in sorted(fs, key=lambda n: (not n.startswith("tau"), n.endswith("_nm"),
                                              float(n[3:].replace("_nm", "")) if n.startswith("tau") else int(n[3:].split("_")[0]))):
            d = json.load(open(fs[name]))
            tr, sw = d["arms"]["ident"]["trials"], d["arms"]["swapperm"]["trials"]
            s = d["arms"]["ident"]["summary"]
            v = [t["standard"]["qa4_correct"] for t in tr]
            m = [t["kvmask"]["qa4_correct"] for t in tr]
            un = sum(t["standard"]["qa4_correct"] for t in tr if t["true_sentence"] not in seen)
            nun = sum(1 for t in tr if t["true_sentence"] not in seen)
            swh = sum(t["standard"]["qa4_correct"] for t in sw)
            if name == "tau0":
                base = v
            mc = mcnemar_exact(base, v) if base is not None and name != "tau0" else None
            J["B"][lab][name] = {"tau": d["tau"], "topk": d["topk"], "nm": d["norm_matched"], "qa4": sum(v), "qa4_ci": ci(v),
                                 "qa4_masked": sum(m), "swap": swh, "exact": s["exact"], "steps": s["mean_steps"],
                                 "stopped": s["stopped"], "cos": s["mean_cos"], "ratio": s["mean_norm_ratio"], "H": s["mean_H_tau"],
                                 "unseen": [un, nun], "vs_tau0": mc, "ref_same_text": s.get("ref_same_text")}
            pv = "" if mc is None else f" (vs tau0 p = {mc['p']})"
            md.append(f"| {name} | {fmt(sum(v), 100, ci(v))}{pv} | {sum(m)} | {un}/{nun} | {swh}{' (flag)' if swh > 25 else ''} | {s['exact']} | {s['mean_steps']} | {s['stopped']} | {s['mean_cos']:.3f} | {s['mean_norm_ratio']:.3f} | {s['mean_H_tau']:.2f} |")
        md.append("")
    if plt is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sty = {labs[0]: "-", labs[-1]: "--"} if len(labs) > 1 else {labs[0]: "-"}
    for lab in labs:
        R = J["B"][lab]
        for nm, col in ((False, "#4C72B0"), (True, "#C44E52")):
            pts = sorted((r["tau"], r) for n, r in R.items() if r["topk"] is None and (r["nm"] == nm or r["tau"] == 0))
            t = [p[0] for p in pts]
            ax[0].plot(t, [p[1]["qa4"] for p in pts], sty[lab], color=col, marker="o", label=f"{pretty_ck(lab)}, {'norm-matched' if nm else 'raw'}, slots visible")
            ax[0].plot(t, [p[1]["qa4_masked"] for p in pts], sty[lab], color=col, marker="x", alpha=0.5, label=f"{pretty_ck(lab)}, {'norm-matched' if nm else 'raw'}, slots masked")
            ax[0].plot(t, [p[1]["swap"] for p in pts], sty[lab], color="gray", lw=0.8)
            ax[1].plot(t, [p[1]["exact"] for p in pts], sty[lab], color=col, marker="o", label=f"{pretty_ck(lab)}, {'norm-matched' if nm else 'raw'}")
            ax[2].plot(t, [p[1]["steps"] for p in pts], sty[lab], color=col, marker="o", label=f"{pretty_ck(lab)}, {'norm-matched' if nm else 'raw'}")
    TAU = "τ (temperature of the fed-back token distribution)"
    ax[0].axhline(25, color="gray", ls=":"); ax[0].set_xlabel(TAU); ax[0].set_ylabel("meaning hits / 100"); ax[0].set_title("B. Meaning after soft CoT (thin gray: swapped recordings)")
    ax[0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax[1].set_xlabel(TAU); ax[1].set_ylabel("verbatim exact / 100 (argmax trajectory)"); ax[1].set_title("Rollout verbatim retention"); ax[1].legend(fontsize=7)
    ax[2].set_xlabel(TAU); ax[2].set_ylabel("mean rollout steps"); ax[2].set_title("Rollout length"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, J["_out"], "fig5_soft_cot", dpi=150)
    plt.close(fig)


def brain_points(runs_dir):
    pts = {}
    for name, f in (("brain, release L18 adapter", f"{runs_dir}/release/evalext_fp32.json"),
                    ("brain, k = 0 bridge", f"{runs_dir}/loop/brain_k0_lo24_linear_s20261204/evalext_test.json"),
                    ("brain, k = 1 loop", f"{runs_dir}/loop/brain_k1_lo24_linear_s20261204/evalext_test.json")):
        if os.path.exists(f):
            a = json.load(open(f))["arms"]["nocot"]
            pts[name] = (a["exact_hits"], a["qa4_hits"])
    return pts


def exp_c(gdir, seen, md, J, plt, runs_dir):
    fs = [f for f in glob.glob(f"{gdir}/C/*.json") if "_limit" not in f and "calibration" not in f]
    if not fs:
        return
    cal = json.load(open(f"{gdir}/C/calibration.json"))
    R = {}
    for f in fs:
        d = json.load(open(f))
        key = (d["bridge"], d["kind"], d["alpha"])
        R.setdefault(key, []).append(d)
    md.append("## Experiment C: verbatim-matched noise curve (clean bridges)\n")
    md.append(f"Noise SD vector: mean {cal['noise_sd_mean']:.2f}, median {cal['noise_sd_median']:.2f}, {100 * cal['frac_noise_var_in_top8']:.0f}% of its variance in 8 dimensions. Procrustes residual SD (held-out trial means): mean {cal['procrustes_resid_sd_mean_val']:.2f} (unrotated {cal['unrotated_trialmean_resid_sd_mean_val']:.2f}, fit {cal['procrustes_resid_sd_mean_fit']:.2f}). Values are means over noise seeds (range in brackets).\n")
    md.append("| bridge | noise | no-CoT verbatim | no-CoT meaning | swapped | n seeds |\n|---|---|---|---|---|---|")
    J["C"] = {"calibration": cal, "points": []}
    for key in sorted(R, key=lambda k: (k[0], k[1] != "alpha", k[1], k[2])):
        ds = R[key]
        ex = [d["arms"]["nocot"]["exact"] for d in ds]
        qa = [d["arms"]["nocot"]["qa4"] for d in ds]
        sw = [d["arms"]["swapperm_nocot"]["qa4"] for d in ds]
        J["C"]["points"].append({"bridge": key[0], "kind": key[1], "alpha": key[2], "exact": float(np.mean(ex)), "qa4": float(np.mean(qa)),
                                 "swap": float(np.mean(sw)), "exact_range": [min(ex), max(ex)], "qa4_range": [min(qa), max(qa)], "n": len(ds)})
        md.append(f"| {key[0].split('_lo')[0]} | {key[1]} {key[2]:g} | {np.mean(ex):.1f} [{min(ex)}, {max(ex)}] | {np.mean(qa):.1f} [{min(qa)}, {max(qa)}] | {np.mean(sw):.1f}{' (flag)' if np.mean(sw) > 25 else ''} | {len(ds)} |")
    md.append("")
    # interpolate meaning at verbatim 15 and 23 along the alpha curve
    bp = brain_points(runs_dir)
    J["C"]["brain_points"] = bp
    md.append("Interpolated no-CoT meaning on each alpha curve where its verbatim accuracy equals the brain range:\n")
    for br in sorted({k[0] for k in R}):
        pts = sorted([p for p in J["C"]["points"] if p["bridge"] == br and p["kind"] == "alpha"], key=lambda p: p["alpha"])
        ex = np.array([p["exact"] for p in pts]); qa = np.array([p["qa4"] for p in pts]); al = np.array([p["alpha"] for p in pts])
        out = []
        for target in (23, 15):
            idx = np.where((ex[:-1] >= target) & (ex[1:] <= target))[0]
            if len(idx):
                i = idx[0]; f = (ex[i] - target) / max(1e-9, ex[i] - ex[i + 1])
                out.append(f"verbatim {target}: alpha {al[i] + f * (al[i + 1] - al[i]):.2f}, meaning {qa[i] + f * (qa[i + 1] - qa[i]):.1f}")
            else:
                out.append(f"verbatim {target}: not crossed")
        md.append(f"- {br.split('_lo')[0]}: " + "; ".join(out))
        J["C"].setdefault("interp", {})[br] = out
    md.append("- brain operating points (verbatim, meaning): " + ", ".join(f"{k} ({v[0]}, {v[1]})" for k, v in bp.items()))
    md.append("")
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cols = {}
    for br in sorted({k[0] for k in R}):
        c = "#4C72B0" if "k0" in br else "#C44E52"
        cols[br] = c
        pts = sorted([p for p in J["C"]["points"] if p["bridge"] == br and p["kind"] == "alpha"], key=lambda p: p["alpha"])
        ax.plot([p["exact"] for p in pts], [p["qa4"] for p in pts], "-o", color=c, label=f"clean text, {br.split('_')[1].replace('k', 'k = ')}, + α · noise")
        for p in pts:
            ax.annotate(f"{p['alpha']:g}", (p["exact"], p["qa4"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for p in J["C"]["points"]:
            if p["bridge"] == br and p["kind"] != "alpha":
                ax.plot(p["exact"], p["qa4"], "s" if p["kind"] == "procrustes" else "^", color=c, mfc="white",
                        label=f"clean text, {br.split('_')[1].replace('k', 'k = ')}, " + {"nosink": "noise without sink dims", "procrustes": "Procrustes residual"}.get(p["kind"], p["kind"]) + f", α = {p['alpha']:g}")
    for (k, (e, q)), (off, ha, arrow) in zip(bp.items(), (((8, 4), "left", None), ((14, 30), "left", dict(arrowstyle="-", color="k", lw=0.6)),
                                                          ((8, -12), "left", None))):
        ax.plot(e, q, "k*", ms=11); ax.annotate(k, (e, q), fontsize=8, xytext=off, textcoords="offset points", ha=ha, arrowprops=arrow)
    ax.axhline(25, color="gray", ls=":"); ax.axvspan(15, 23, color="gray", alpha=0.12)
    ax.set_xlabel("no-CoT verbatim exact / 100"); ax.set_ylabel("no-CoT meaning hits / 100")
    ax.set_title("C. Verbatim fidelity vs meaning without CoT (shaded: brain verbatim range)", fontsize=10); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_fig(fig, J["_out"], "fig6_snr_fidelity", dpi=150)
    plt.close(fig)


def main():
    gdir, out, audit, runs_dir = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    seen = set(json.load(open(audit))["test_sentences_in_training_list"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    md, J = ["# Gate 1 tables\n"], {"_out": out}
    exp_a(gdir, seen, md, J, plt)
    exp_b(gdir, seen, md, J, plt)
    exp_c(gdir, seen, md, J, plt, runs_dir)
    J.pop("_out")
    open(f"{out}/gate1_tables.md", "w").write("\n".join(md) + "\n")
    json.dump(J, open(f"{out}/gate1_tables.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
