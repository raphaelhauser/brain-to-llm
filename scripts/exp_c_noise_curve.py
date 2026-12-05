#!/usr/bin/env python3
"""Experiment C: noise curve for the clean latent-loop control, calibrated by verbatim fidelity.

Phase 2 added Gaussian noise with per-dimension SD = SD(brain - clean) over training slots
(mean 4.36) to the clean layer-18 slots of the test trials. That residual mixes brain noise
with slot misalignment (clean slot i is token i, brain slots are unordered) and with the
release adapter's attention-sink scale, so it may overstate the brain's noise. Here the same
trained clean bridges (k = 0 and k = 1 read at layer 24, no retraining) are scored on
    clean + alpha * noise_sd * z,    alpha in {0, .1, .2, .3, .4, .5, .6, .75, 1}
with 3 noise seeds per alpha (the same z per seed across alpha), plus two calibrations:
  procrustes  per-dimension SD of the held-out residual of trial-mean slot vectors after an
              orthogonal rotation brain -> clean. 900 centred fit vectors cannot determine a
              3584-dim rotation, so each side is reduced to its top-R_DIM principal directions
              (fitted on the fit trials), R is fitted there, and the held-out residual on the
              100 inner-validation trials includes the clean variance outside the subspace
              (reported separately). The residual is a trial-mean quantity, so this noise is
              drawn once per trial and added identically to all 40 slots.
  nosink      noise_sd with its 8 largest dimensions set to the median (alpha .5 and 1), to
              see how much of the damage comes from the sink-scale dimensions
Each set is scored on no-CoT (identity and foil-free derangement swap) exactly as eval_ext.py
does with --inject-layer 0 (no-CoT QA context [BOS, sep, slots, sep]). alpha = 0 must
reproduce the Phase 2 clean runs. One JSON per set in --out-dir (resumable).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from b2l_harness import Harness

R_DIM = 256
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
SEEDS = [0, 1, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="release L18 adapter")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--bridges", nargs="+", required=True, help="clean loop run dirs (bridge.pt, prefs_test.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    H = Harness(a.checkpoint, a.upstream, a.data_dir)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_latent_loop import Bridge
    import train_t12 as tt
    core, dev, K, D, W, tok = H.core, H.dev, H.K, H.D, H.WEMB, H.tok
    L_in = H.adapter_layer
    tr = []
    for rel, mode, sid in tt.T12_TRAIN_FILES:
        tr.extend(core.extract_kunz_mat(core.resolve_or_download_kunz_file(a.data_dir, rel), mode, sid))
    v_m = np.zeros(len(tr), dtype=bool); v_m[::10] = True
    fit = [t for i, t in enumerate(tr) if not v_m[i]]
    val = [t for i, t in enumerate(tr) if v_m[i]]
    base = H.prefix_emb("nocot")[:, :3 + K]

    @torch.no_grad()
    def clean_slots(trials):  # identical to run_latent_loop.clean_slots
        out = []
        for s in range(0, len(trials), 16):
            sub = trials[s:s + 16]
            e = base.expand(len(sub), -1, -1).clone()
            for i, t in enumerate(sub):
                ids = tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"][:K]
                e[i, 2:2 + len(ids)] = W[torch.tensor(ids, device=dev)]
            hs = H.lm.model(inputs_embeds=e, output_hidden_states=True).hidden_states[L_in]
            out.append(hs[:, 2:2 + K].float())
        return torch.cat(out, 0)

    def brain_slots(trials):
        return torch.cat([p.float() for p in H.brain_prefixes(trials)], 0)

    Cf, Bf, Cv, Bv, Ct = clean_slots(fit), brain_slots(fit), clean_slots(val), brain_slots(val), clean_slots(H.ev)
    noise_sd = (Bf - Cf).reshape(-1, D).std(0)
    top8 = torch.argsort(noise_sd, descending=True)[:8]
    # orthogonal Procrustes on centred trial means, brain -> clean
    bm, cm = Bf.mean(1), Cf.mean(1)
    mb, mc = bm.mean(0), cm.mean(0)
    Pb = torch.linalg.svd((bm - mb).double(), full_matrices=False)[2][:R_DIM].T  # [D, r]
    Pc = torch.linalg.svd((cm - mc).double(), full_matrices=False)[2][:R_DIM].T
    U, S, Vt = torch.linalg.svd(((bm - mb).double() @ Pb).T @ ((cm - mc).double() @ Pc))
    M = (Pb @ (U @ Vt) @ Pc.T).float()  # brain (centred) -> clean (centred)
    res_fit = (bm - mb) @ M + mc - cm
    cvc = Cv.mean(1) - mc
    res_val = (Bv.mean(1) - mb) @ M + mc - Cv.mean(1)
    out_sub = (cvc - (cvc.double() @ Pc @ Pc.T).float())
    raw_val = Bv.mean(1) - mb + mc - Cv.mean(1)
    proc_sd = res_val.std(0)
    nosink_sd = noise_sd.clone(); nosink_sd[top8] = noise_sd.median()
    calib = {"noise_sd_mean": float(noise_sd.mean()), "noise_sd_median": float(noise_sd.median()),
             "noise_sd_top8_dims": top8.tolist(), "noise_sd_top8": [round(float(noise_sd[i]), 2) for i in top8],
             "frac_noise_var_in_top8": float((noise_sd[top8] ** 2).sum() / (noise_sd ** 2).sum()),
             "clean_slot_sd_mean": float(Cf.reshape(-1, D).std(0).mean()),
             "procrustes_resid_sd_mean_fit": float(res_fit.std(0).mean()), "procrustes_resid_sd_mean_val": float(proc_sd.mean()),
             "unrotated_trialmean_resid_sd_mean_val": float(raw_val.std(0).mean()),
             "clean_trialmean_sd_mean": float(cm.std(0).mean()),
             "procrustes_r_dim": R_DIM,
             "clean_val_trialmean_var_outside_subspace_frac": float(out_sub.pow(2).sum() / cvc.pow(2).sum()),
             "procrustes_frac_var_in_top8": float((proc_sd[top8] ** 2).sum() / (proc_sd ** 2).sum()),
             "n_fit": len(fit), "n_val": len(val)}
    print("CALIB", json.dumps(calib), flush=True)
    json.dump(calib, open(os.path.join(a.out_dir, "calibration.json"), "w"), indent=2)

    # ---- bridges: build every prefix set first (needs the layer-18 hook) ----
    sets = []
    for bd in a.bridges:
        bk = torch.load(os.path.join(bd, "bridge.pt"), map_location="cpu", weights_only=False)
        ba = bk["args"]
        br = Bridge(D, ba["bridge"], torch.zeros(D), torch.ones(D)).to(dev)
        br.load_state_dict(bk["bridge"]); br.eval()
        tag = os.path.basename(bd.rstrip("/"))

        @torch.no_grad()
        def to_prefs(x, br=br, ba=ba):
            outs = []
            for s in range(0, len(x), 16):
                z = x[s:s + 16]
                if ba["k"] >= 1:
                    H.inject(z)
                    hs = H.lm.model(inputs_embeds=base.expand(len(z), -1, -1), output_hidden_states=True).hidden_states[ba["l_out"]]
                    H.inject(None)
                    z = hs[:, 2:2 + K].float()
                e = br(z)
                for _ in range(max(0, ba["k"] - 1)):
                    hs = H.lm.model(inputs_embeds=torch.cat([base[:, :2].expand(len(e), -1, -1), e.to(W.dtype),
                                                             base[:, 2 + K:].expand(len(e), -1, -1)], 1),
                                    output_hidden_states=True).hidden_states[ba["l_out"]]
                    e = br(hs[:, 2:2 + K].float())
                outs.append(e.float())
            return torch.cat(outs, 0).to(torch.bfloat16)

        P0 = to_prefs(Ct)
        old = torch.load(os.path.join(bd, "prefs_test.pt"), map_location="cpu", weights_only=False)["prefs"]
        print("REPRO", tag, "max|prefs - phase2 prefs| =", float((P0.float().cpu() - old.float()).abs().max()), flush=True)
        Z = {s: torch.randn(Ct.shape, generator=torch.Generator(device=dev).manual_seed(20261210 + s), device=dev) for s in SEEDS}
        Zt = {s: torch.randn((Ct.shape[0], 1, D), generator=torch.Generator(device=dev).manual_seed(20261310 + s), device=dev) for s in SEEDS}
        for al in ALPHAS:
            for s in (SEEDS if al > 0 else [0]):
                sets.append((f"{tag}__alpha{al:g}_s{s}", tag, "alpha", al, s, P0 if al == 0 else to_prefs(Ct + al * Z[s] * noise_sd)))
        for s in SEEDS:
            sets.append((f"{tag}__procrustes_s{s}", tag, "procrustes", 1.0, s, to_prefs(Ct + Zt[s] * proc_sd)))
        for al in (0.5, 1.0):
            for s in SEEDS:
                sets.append((f"{tag}__nosink{al:g}_s{s}", tag, "nosink", al, s, to_prefs(Ct + al * Z[s] * nosink_sd)))
    print("built", len(sets), "prefix sets", round((time.time() - t0) / 60, 1), "min", flush=True)

    # ---- score every set at layer 0, no-CoT ----
    H.set_inject_layer(0)
    n = a.limit or H.N
    for name, tag, kind, al, s, P in sets:
        path = os.path.join(a.out_dir, f"{name}.json")
        if os.path.exists(path) and not a.limit:
            continue
        res = {"set": name, "bridge": tag, "kind": kind, "alpha": al, "seed": s,
               "slot_norm": float(P.float().norm(dim=-1).mean()), "arms": {}}
        for arm, src in (("nocot", H.ident), ("swapperm_nocot", H.perm)):
            rows = []
            for gi in range(n):
                vals = P[src[gi]:src[gi] + 1].to(dev)
                emb = H.prefix_emb("nocot")
                g, raw = H.greedy(emb, vals, "nocot")
                dec = H.decoded_sentence(raw, "nocot")
                r, _, pos4 = H.qa(emb[:, :3 + K], vals, gi, modes=("none",))
                rows.append({"idx": gi, "src": src[gi], "decoded": dec, "exact": H.is_exact(gi, dec), **r["none"]})
            res["arms"][arm] = {"qa4": sum(r["qa4_correct"] for r in rows), "exact": sum(r["exact"] for r in rows), "trials": rows}
        print(json.dumps({"set": name, "nocot_qa4": res["arms"]["nocot"]["qa4"], "nocot_exact": res["arms"]["nocot"]["exact"],
                          "swap_qa4": res["arms"]["swapperm_nocot"]["qa4"], "min": round((time.time() - t0) / 60, 1)}), flush=True)
        if a.limit:
            path = path.replace(".json", f"_limit{a.limit}.json")
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    print("EXP_C_OK", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
