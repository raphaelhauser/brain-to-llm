#!/usr/bin/env python3
"""Tables and Figure 7 for Gate 2 (Experiment D).

Usage: python3 gate2_report.py <gate2_runs_dir> <out_dir> <data_audit.json> <runs_dir> <gate1_runs_dir>
Primary metric: no-CoT 4-way meaning on the 81 test trials whose sentence is not in training
("unseen"), with a 95% bootstrap CI, a one-sided binomial test against 25%, and a paired exact
McNemar test against the Phase 2 brain k = 1 loop on the same trials. Also reported: the 19
seen trials, all 100, a sensitivity set excluding the two unseen sentences that occur in the
upstream calibration text, the derangement swap, the two constant-slot controls, verbatim
exact and meaning given an exact no-CoT transcript, and the synthetic QA accuracies.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_all import mcnemar_exact  # noqa: E402
from gate1_report import ci  # noqa: E402

def binom_sf(k, n, p=0.25):
    from math import comb
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def save_fig(fig, out_dir, name, dpi=200):
    """Save PNG and SVG with an opaque white background, into $B2L_FIG_DIR if set, else out_dir."""
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "b2l"  # stable SVG element ids, so reruns give identical files
    d = os.environ.get("B2L_FIG_DIR") or out_dir
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else None)


def pretty_d(n):
    """D2_brain_mlp_joint_s20261205 [noise0.5_s0] -> readable label."""
    import re
    m = re.match(r"(D\d)_(brain|clean)_(xattn|mlp)_(joint|trans)_s(\d+)(?: \[noise0\.5_s(\d)\])?$", n)
    if not m:
        return n
    d, src, br, loss, sd, nz = m.groups()
    br = "cross-attn" if br == "xattn" else "MLP"
    loss = "joint loss" if loss == "joint" else "transcription loss"
    if d == "D0":
        return f"D0 clean text, {br}, {loss}" + (f", + noise (seed {nz})" if nz else "")
    return f"{d} brain, {br}, {loss}, seed {sd}"


CALIB_SENTS = {"i need my nurse right here", "i feel very hungry"}


def norm(s):
    import re
    return " ".join(w for w in re.sub(r"[^a-z0-9' ]+", " ", str(s).lower().replace("*", " ")).split() if w)


def main():
    gdir, out, audit, runs_dir, g1 = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    seen = {norm(s) for s in json.load(open(audit))["test_sentences_in_training_list"]}
    ref = json.load(open(f"{runs_dir}/release/evalext_fp32.json"))["trials"]["nocot"]
    sent = [norm(t["true_sentence"]) for t in ref]
    U = [i for i in range(100) if sent[i] not in seen]
    S = [i for i in range(100) if sent[i] in seen]
    U2 = [i for i in U if sent[i] not in CALIB_SENTS]
    k1 = [t["qa4_correct"] for t in json.load(open(f"{runs_dir}/loop/brain_k1_lo24_linear_s20261204/evalext_test.json"))["trials"]["nocot"]]
    base = {"L18 adapter alone": {"ident": [t["qa4_correct"] for t in ref],
                                  "swap": [t["qa4_correct"] for t in json.load(open(f"{runs_dir}/release/evalext_fp32.json"))["trials"]["swapperm_nocot"]]},
            "Phase 2 brain k=1": {"ident": k1, "swap": [t["qa4_correct"] for t in json.load(open(f"{runs_dir}/loop/brain_k1_lo24_linear_s20261204/evalext_test.json"))["trials"]["swapperm_nocot"]]}}
    cs = [json.load(open(f)) for f in sorted(glob.glob(f"{g1}/C/clean_k1_lo24_linear_s20261204__alpha0.5_s?.json"))]
    if cs:
        base["Exp C clean k=1 + noise 0.5 (seed 0)"] = {"ident": [t["qa4_correct"] for t in cs[0]["arms"]["nocot"]["trials"]],
                                                       "swap": [t["qa4_correct"] for t in cs[0]["arms"]["swapperm_nocot"]["trials"]]}
    rows, J = [], {}

    def summarise(name, ident, swap, extra=None):
        u = [ident[i] for i in U]
        r = {"unseen": sum(u), "n_unseen": len(U), "unseen_ci": ci(u), "unseen_p_vs_chance": float(f"{binom_sf(sum(u), len(U)):.2g}"),
             "unseen_excl_calib": [sum(ident[i] for i in U2), len(U2)], "seen": [sum(ident[i] for i in S), len(S)], "all": sum(ident),
             "swap_unseen": sum(swap[i] for i in U), "swap_all": sum(swap),
             "vs_brain_k1_unseen": mcnemar_exact([k1[i] for i in U], u),
             "vs_swap_unseen": mcnemar_exact([swap[i] for i in U], u)}
        if extra:
            r.update(extra)
        J[name] = r
        rows.append(name)

    for name, d in base.items():
        summarise(name, d["ident"], d["swap"])
    for f in sorted(glob.glob(f"{gdir}/*/test_eval.json")):
        cond = os.path.basename(os.path.dirname(f))
        if cond == "smoke":
            continue
        d = json.load(open(f))
        A = d["arms"]
        g = lambda arm: [t["qa4_correct"] for t in A[arm]["trials"]]
        ex = [t["exact"] for t in A["ident"]["trials"]]
        extra = {"exact_all": sum(ex), "exact_unseen": sum(ex[i] for i in U),
                 "meaning_given_exact": [sum(1 for i in range(100) if ex[i] and g("ident")[i]), sum(ex)],
                 "zero_l18_unseen": sum(g("zero_l18")[i] for i in U), "mean_fit_slots_unseen": sum(g("mean_fit_slots")[i] for i in U),
                 "zero_l18_all": sum(g("zero_l18")), "mean_fit_slots_all": sum(g("mean_fit_slots")),
                 "val_qa_acc": round(d["final_val"][3], 3), "fit_qa_acc": round(d["final_fit"][3], 3),
                 "val_qa_acc_const_slots": round(d["final_val_const_slots"][3], 3), "val_trans_ce": round(d["final_val"][1], 3),
                 "best_epoch": d["best_epoch"]}
        summarise(cond, g("ident"), g("swapperm"), extra)
        for arm in A:
            if arm.startswith("noise0.5_s") and not arm.endswith("swapperm"):
                nm = f"{cond} [{arm}]"
                sw = g("noise0.5_s0_swapperm") if "noise0.5_s0_swapperm" in A else g("swapperm")
                nex = [t["exact"] for t in A[arm]["trials"]]
                summarise(nm, g(arm), sw, {"exact_all": sum(nex), "meaning_given_exact": [sum(1 for i in range(100) if nex[i] and g(arm)[i]), sum(nex)]})

    md = ["# Gate 2 tables\n", f"Unseen = {len(U)} test trials whose sentence is not in training. Sensitivity set excludes the {len(U) - len(U2)} unseen trials whose sentence is in the upstream calibration text.\n",
          "| condition | unseen meaning [95% CI, %] | p vs 25% | vs brain k=1 (unseen) | vs own swap (unseen) | unseen excl. calib | seen | all 100 | swap unseen / all | zero L18 / mean slots (unseen) | verbatim all / unseen | meaning given exact | val QA acc (const slots) / fit QA acc | best epoch |",
          "|" + "---|" * 14]
    for n in rows:
        r = J[n]
        f = lambda k, d="": r.get(k, d)
        sw_flag = " (flag)" if r["swap_all"] > 25 else ""
        mge = r.get("meaning_given_exact")
        md.append(f"| {n} | {r['unseen']}/{r['n_unseen']} [{r['unseen_ci'][0]:.0f}, {r['unseen_ci'][1]:.0f}] | {r['unseen_p_vs_chance']} | "
                  f"{r['vs_brain_k1_unseen']['a_only']} vs {r['vs_brain_k1_unseen']['b_only']}, p = {r['vs_brain_k1_unseen']['p']} | "
                  f"{r['vs_swap_unseen']['a_only']} vs {r['vs_swap_unseen']['b_only']}, p = {r['vs_swap_unseen']['p']} | "
                  f"{r['unseen_excl_calib'][0]}/{r['unseen_excl_calib'][1]} | {r['seen'][0]}/{r['seen'][1]} | {r['all']} | {r['swap_unseen']} / {r['swap_all']}{sw_flag} | "
                  f"{f('zero_l18_unseen')} / {f('mean_fit_slots_unseen')} | {f('exact_all')} / {f('exact_unseen')} | "
                  f"{'' if not mge else f'{mge[0]}/{mge[1]}'} | {f('val_qa_acc')} ({f('val_qa_acc_const_slots')}) / {f('fit_qa_acc')} | {f('best_epoch')} |")
    # pre-registered seed rule (PREREGISTRATION.md): a joint run counts as trained if final val QA acc >= 0.50
    md += ["", "## Seeds of the joint brain bridges", "",
           "Rule fixed before the extra seeds finished: a run counts as trained if its final validation QA accuracy is at least 0.50.", "",
           "| architecture | seed | val QA acc | trained | unseen /81 | all 100 | swap all |", "|---|---|---|---|---|---|---|"]
    seeds = {}
    for n in rows:
        if n.startswith(("D2_brain_mlp_joint", "D3_brain_xattn_joint")) and "[" not in n:
            arch = "D2 MLP" if n.startswith("D2") else "D3 xattn"
            r = J[n]
            tr = r["val_qa_acc"] >= 0.50
            seeds.setdefault(arch, []).append((r["unseen"], r["all"], tr))
            md.append(f"| {arch} | {n.rsplit('_s', 1)[1]} | {r['val_qa_acc']} | {'yes' if tr else 'no'} | {r['unseen']} | {r['all']} | {r['swap_all']} |")
    # earlier completed attempts of the same run (a job requeued after its first run had finished)
    extra = []
    for f in sorted(glob.glob(f"{gdir}/*_joint_s*/train_log.jsonl")):
        ev = [json.loads(l) for l in open(f)]
        dones = [i for i, e in enumerate(ev) if e["event"] == "done"]
        for k in dones[:-1]:
            prev = [e for e in ev[:k] if e["event"] == "test"]
            start = max([i for i in dones if i < k] + [-1])
            tests = {e["arm"]: e["qa4"] for e in ev[start + 1:k] if e["event"] == "test"}
            extra.append((os.path.basename(os.path.dirname(f)), round(ev[k]["final_val"][3], 3), tests.get("ident"), tests.get("swapperm")))
    if extra:
        md += ["", "Earlier completed attempts (the job was requeued after this run had finished, and the rerun with the same seed overwrote test_eval.json; only totals out of 100 survive in train_log.jsonl):", "",
               "| run | val QA acc | trained | all 100 | swap all |", "|---|---|---|---|---|"]
        for n, v, i, sw in extra:
            md.append(f"| {n}, first attempt | {v} | {'yes' if v >= 0.5 else 'no'} | {i} | {sw} |")
        J["_earlier_attempts"] = extra
    md += ["", "| architecture | runs | trained | mean unseen, all seeds | mean unseen, trained runs | mean all 100, all seeds | mean all 100, trained runs |", "|---|---|---|---|---|---|---|"]
    m = lambda v: f"{np.mean(v):.1f}" if v else "n/a"
    for arch, v in seeds.items():
        t = [x for x in v if x[2]]
        md.append(f"| {arch} | {len(v)} | {len(t)} | {m([x[0] for x in v])}/81 | {m([x[0] for x in t])}/81 | {m([x[1] for x in v])} | {m([x[1] for x in t])} |")
        J.setdefault("_seeds", {})[arch] = {"runs": len(v), "trained": len(t), "unseen": [x[0] for x in v], "all": [x[1] for x in v], "trained_flags": [x[2] for x in v]}
    # robustness checks (exp_d_checks.py)
    chk = sorted(glob.glob(f"{gdir}/*/checks.json"))
    if chk:
        md += ["", "## Robustness checks (exp_d_checks.py)", "",
               "perm24: each trial scored in all 24 option orders, slots fixed. Swaps: 20 random derangements and one recording-length-matched swap. Hard foils: the 3 test gists whose sentences share the most content words with the true one.", "",
               "| run | identity all / unseen | perm24 mean share true | perm24 majority / all-24 correct | length-matched swap | 20 random swaps: mean [min, max], identity beats | hard foils: identity / swap / length swap (unseen) | shared content words per hard foil |",
               "|---|---|---|---|---|---|---|---|"]
        for f in chk:
            c = json.load(open(f))
            nm = os.path.basename(os.path.dirname(f))
            idn, hf, rs = c["identity"], c["hardfoils"], c["random_swaps"]
            u = lambda h: sum(h[i] for i in U)
            md.append(f"| {nm} | {sum(idn)} / {u(idn)} | {c['perm24']['mean_frac_true']:.2f} | {c['perm24']['majority_correct']} / {c['perm24']['all24_correct']} | "
                      f"{sum(c['lenmatch_swap'])} | {np.mean(rs):.1f} [{min(rs)}, {max(rs)}], {sum(sum(idn) > x for x in rs)}/20 | "
                      f"{sum(hf['identity'])} / {sum(hf['swapperm'])} / {sum(hf['lenmatch_swap'])} ({u(hf['identity'])} / {u(hf['swapperm'])} / {u(hf['lenmatch_swap'])}) | {hf['mean_shared_content_words_per_foil']} |")
            J.setdefault("_checks", {})[nm] = {"identity": sum(idn), "identity_unseen": u(idn), "perm24": {k: v for k, v in c["perm24"].items() if k != "per_trial"},
                                               "lenmatch_swap": sum(c["lenmatch_swap"]), "random_swaps": rs,
                                               "hardfoils": {k: (sum(v) if isinstance(v, list) and k != "options" else v) for k, v in hf.items() if k != "options"},
                                               "hardfoils_unseen": {k: u(hf[k]) for k in ("identity", "swapperm", "lenmatch_swap")},
                                               "hardfoils_vs_swap_unseen": mcnemar_exact([hf["swapperm"][i] for i in U], [hf["identity"][i] for i in U])}
    open(f"{out}/gate2_tables.md", "w").write("\n".join(md) + "\n")
    json.dump(J, open(f"{out}/gate2_tables.json", "w"), indent=1)
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = [n for n in rows if "noise0.5_s1" not in n and "noise0.5_s2" not in n]
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(names)), 4.8))
    for i, n in enumerate(names):
        r = J[n]
        y = 100 * r["unseen"] / r["n_unseen"]
        failed = "val_qa_acc" in r and "joint" in n and not n.startswith("D0") and r["val_qa_acc"] < 0.50
        col = "#999999" if i < len(base) else ("#55A868" if n.startswith("D0") else ("#8172B2" if n.startswith("D1") else ("#AEC4E5" if failed else "#4C72B0")))
        ax.bar(i, y, color=col, yerr=[[y - r["unseen_ci"][0]], [r["unseen_ci"][1] - y]], capsize=3)
        ax.plot(i, 100 * r["swap_unseen"] / r["n_unseen"], "o", mfc="white", mec="k", ms=6)
    ax.axhline(25, color="gray", ls=":")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([pretty_d(n) for n in names], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("no-CoT meaning, 81 unseen trials (%)")
    ax.set_title("Figure 7. No-CoT meaning on unseen sentences (bars: 95% CI, circles: swapped control,\ngrey: baselines, green: clean D0, purple: D1 transcription-only,\nblue: joint brain bridges, pale: joint runs that failed the pre-registered training rule)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, out, "fig7_gate2", dpi=150)


if __name__ == "__main__":
    main()
