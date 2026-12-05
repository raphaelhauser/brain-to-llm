#!/usr/bin/env python3
"""Representation diagnostics for one adapter checkpoint (Phase 1, Figure 3).

Compares the 40 injected brain vectors with Qwen's own residual-stream states for the
ground-truth sentence at the injection site (input of layer L, i.e. hidden_states[L]).
Native states: frozen Qwen run on "Decoded thought: <sentence>" (the training target
format); states of the sentence tokens are mean-pooled. Brain states: the 40 vectors,
mean-pooled. Both are computed for the 100 held-out T12 trials (no tuning happens here).

Reports per checkpoint:
  * linear CKA between pooled brain and pooled native states across trials, with a
    permutation null (rows of the native matrix shuffled)
  * mean cosine between each trial's pooled brain vector and its own sentence's native
    vector, after subtracting each side's mean over trials; same for mismatched pairs
  * top-1 / top-5 retrieval of the true sentence among the unique test sentences
  * norms: mean per-vector L2 norm of the injected vectors and of native token states
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

EVAL_REL = "sentenceData/t12.2023.11.28_imagined_50words_eval.mat"


def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    # Gram form (n x n), stable for d >> n
    K, L = X @ X.T, Y @ Y.T
    hsic = (K * L).sum()
    return float(hsic / (np.sqrt((K * K).sum()) * np.sqrt((L * L).sum()) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.upstream))
    import is5_core as core
    core.SMOKE = False
    dev = torch.device("cuda")

    ev = core.extract_kunz_mat(core.resolve_or_download_kunz_file(args.data_dir, EVAL_REL), "imagined", 0)
    N = len(ev)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    L = int(cfg["inject_layer"])
    lm, tok = core.load_frozen_llm(cfg["model_name"])

    bb = core.NeuralBackboneV5(c_in=int(cfg["c_in"]), n_sessions=int(cfg["n_sessions"]), d_lat=int(cfg["d_lat"]),
                               patch_size=int(cfg["patch_size"]), patch_stride=int(cfg["patch_stride"]),
                               n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    bb.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["backbone"].items()})
    bb.eval()
    pr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["proj"].items()}
    pr = core.LayerProjectorV5(d_lat=int(cfg["d_lat"]), d_hid=int(cfg["d_hid"]), emb_std=float(cfg["emb_std"]),
                               l_mu=pr_sd["l_mu"], l_sd=pr_sd["l_sd"], k_tok=int(cfg["k_tok"]),
                               n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    pr.load_state_dict(pr_sd)
    pr.eval()

    # Brain vectors, intact batches of 16 (same as eval)
    brain = []
    with torch.no_grad():
        for a in range(0, N, 16):
            sub = ev[a:a + 16]
            lens = torch.tensor([t["X"].shape[0] for t in sub], dtype=torch.long, device=dev)
            x = torch.zeros(len(sub), int(lens.max()), int(cfg["c_in"]), device=dev)
            for i, t in enumerate(sub):
                x[i, :t["X"].shape[0], :t["X"].shape[1]] = torch.from_numpy(t["X"].astype(np.float32)).to(dev)
            s_ids = torch.tensor([t["session_id"] for t in sub], device=dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sl, pl, cl, _, _ = bb(x, lens, s_ids, is_in)
                p = pr(h, sl, pl, cl)
            brain.append(p.float().cpu().numpy())
    brain = np.concatenate(brain, 0)  # [N, 40, D]

    # Native states for each unique sentence at hidden_states[L] (input to layer L)
    sents = sorted({t["clean_text"] for t in ev})
    native, native_norm = {}, []
    pre_ids = tok("Decoded thought:", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        for s in sents:
            s_ids = tok(f" {s}", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([pre_ids + s_ids], device=dev)
            hs = lm.model(input_ids=ids, output_hidden_states=True).hidden_states[L][0].float()
            seg = hs[len(pre_ids):]
            native[s] = seg.mean(0).cpu().numpy()
            native_norm.append(float(seg.norm(dim=-1).mean()))

    Xb = brain.mean(1)                                   # [N, D]
    Yn = np.stack([native[t["clean_text"]] for t in ev])  # [N, D]
    cka = linear_cka(Xb, Yn)
    rng = np.random.default_rng(20261203)
    null = [linear_cka(Xb, Yn[rng.permutation(N)]) for _ in range(args.n_perm)]

    Xc = Xb - Xb.mean(0, keepdims=True)
    S = np.stack([native[s] for s in sents])
    Sc = S - Yn.mean(0, keepdims=True)
    Yc = Yn - Yn.mean(0, keepdims=True)
    nx = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    ny = Yc / (np.linalg.norm(Yc, axis=1, keepdims=True) + 1e-9)
    cos_match = float((nx * ny).sum(1).mean())
    cos_mis = float((nx * np.roll(ny, 7, axis=0)).sum(1).mean())
    ns = Sc / (np.linalg.norm(Sc, axis=1, keepdims=True) + 1e-9)
    sims = nx @ ns.T                                     # [N, n_sent]
    true_j = np.array([sents.index(t["clean_text"]) for t in ev])
    ranks = (sims > sims[np.arange(N), true_j][:, None]).sum(1)
    out = {
        "checkpoint": os.path.abspath(args.checkpoint), "inject_layer": L, "n_trials": N, "n_sentences": len(sents),
        "cka_pooled": round(cka, 4), "cka_null_mean": round(float(np.mean(null)), 4),
        "cka_null_q95": round(float(np.quantile(null, 0.95)), 4),
        "cka_perm_p": round(float((np.sum(np.array(null) >= cka) + 1) / (len(null) + 1)), 4),
        "cos_centered_match": round(cos_match, 4), "cos_centered_mismatch_shift7": round(cos_mis, 4),
        "retrieval_top1": round(float(np.mean(ranks == 0)), 4), "retrieval_top5": round(float(np.mean(ranks < 5)), 4),
        "retrieval_chance_top1": round(1.0 / len(sents), 4),
        "brain_vec_norm_mean": round(float(np.linalg.norm(brain, axis=-1).mean()), 2),
        "native_token_norm_mean": round(float(np.mean(native_norm)), 2),
        "l_mu_norm": round(float(pr_sd["l_mu"].norm()), 2), "l_sd_mean": round(float(pr_sd["l_sd"].mean()), 4),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("REP_DIAG_OK")


if __name__ == "__main__":
    main()
