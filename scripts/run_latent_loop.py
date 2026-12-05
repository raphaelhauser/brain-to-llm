#!/usr/bin/env python3
"""Phase 2: continuous latent loop on frozen Qwen2.5-7B-Instruct (Regime A, end-to-end).

The trained L18 adapter (backbone + projector, frozen) writes 40 slot vectors into layer 18.
Pass 1 runs the prompt prefix [BOS, sep, 40 slots, sep] and reads the slot states at
hidden_states[l_out]. A trainable bridge maps them to layer-0 embeddings, which replace the
slot embeddings in the next pass. With k loops the bridge is applied k times (shared
weights; passes 2..k read hidden_states[l_out] again). The final pass carries the task
prompt, so the question tokens see the bridged slots from layer 0 on.

  --k 0        matched direct baseline: the same bridge maps the adapter's own layer-18
               vectors straight to layer 0, with no late processing (a loop gain
               must beat this, not only the L18 baseline).
  --source clean
               loop control: the 40 slots hold Qwen's own layer-18 states of the true
               sentence (sentence token embeddings in the slot positions, padded with the
               learned placeholder), so no brain noise enters. The bridge is trained the
               same way. At test it is also run with Gaussian noise added to the clean
               layer-18 slots, per-dimension SD matched to (brain - clean) on training trials.

Training: only the bridge learns. Loss = token-averaged next-token CE (upstream averages per
trial first, so longer sentences weigh slightly more here; kept fixed across all loop runs) on the no-CoT target
"\nDecoded thought: <sentence>" (same 20% target-embedding dropout as upstream no-CoT
mode). Validation = upstream inner_val (every 10th training trial). No test data is used
for training or selection. Output: bridge checkpoint, per-epoch log, norm log, and slot
vectors for the 100 test trials (prefs_*.pt) to be scored by eval_ext.py --inject-layer 0.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EVAL_REL = "sentenceData/t12.2023.11.28_imagined_50words_eval.mat"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="trained L18 adapter checkpoint")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--source", choices=["brain", "clean"], default="brain")
    ap.add_argument("--l-out", type=int, default=24)
    ap.add_argument("--bridge", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261204)
    return ap.parse_args()


class Bridge(nn.Module):
    """LN -> Linear (+ residual 2-layer MLP) -> LN, rescaled to the per-dim mean/SD of Qwen's
    token embeddings, so outputs start at the scale of ordinary layer-0 inputs."""

    def __init__(self, d, kind, e_mu, e_sd):
        super().__init__()
        self.ln_in = nn.LayerNorm(d)
        self.lin = nn.Linear(d, d)
        nn.init.eye_(self.lin.weight); nn.init.zeros_(self.lin.bias)
        self.mlp = None
        if kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.ln_out = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.1)
        self.register_buffer("e_mu", e_mu.float().clone())
        self.register_buffer("e_sd", e_sd.float().clone())

    def forward(self, z):
        x = self.drop(self.ln_in(z.float()))
        h = self.lin(x)
        if self.mlp is not None:
            h = h + self.mlp(x)
        return self.e_mu + self.ln_out(h) * self.e_sd


def main():
    args = parse_args()
    assert args.bs >= 2, "batches of one are skipped in training"
    sys.path.insert(0, os.path.abspath(args.upstream))
    import is5_core as core
    import train_t12 as tt
    core.SMOKE = False
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    logf = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")

    def jlog(**kw):
        kw["t_min"] = round((time.time() - t0) / 60, 2)
        print(json.dumps(kw), flush=True)
        logf.write(json.dumps(kw) + "\n"); logf.flush()

    # ---- data: same training pool and inner split as upstream train_neural_backbone ----
    tr = []
    for rel, mode, sid in tt.T12_TRAIN_FILES:
        tr.extend(core.extract_kunz_mat(core.resolve_or_download_kunz_file(args.data_dir, rel), mode, sid))
    v_m = np.zeros(len(tr), dtype=bool); v_m[::10] = True
    fit = [t for i, t in enumerate(tr) if not v_m[i]]
    val = [t for i, t in enumerate(tr) if v_m[i]]
    ev = core.extract_kunz_mat(core.resolve_or_download_kunz_file(args.data_dir, EVAL_REL), "imagined", 0)
    test_sents = {t["clean_text"] for t in ev}
    jlog(event="data", n_fit=len(fit), n_val=len(val), n_test=len(ev),
         fit_trials_with_test_sentence=sum(t["clean_text"] in test_sents for t in fit))

    # ---- frozen LLM + frozen adapter ----
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    L_in = int(cfg["inject_layer"]); K = int(cfg["k_tok"])
    assert args.k == 0 or L_in < args.l_out <= 28, "readout must come after the injection layer"
    lm, tok = core.load_frozen_llm(cfg["model_name"])
    WEMB = lm.get_input_embeddings().weight
    D = WEMB.shape[1]
    BOS = core.get_bos_emb(lm, tok)
    EOS = tok.eos_token_id
    bb = core.NeuralBackboneV5(c_in=int(cfg["c_in"]), n_sessions=int(cfg["n_sessions"]), d_lat=int(cfg["d_lat"]),
                               patch_size=int(cfg["patch_size"]), patch_stride=int(cfg["patch_stride"]),
                               n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    bb.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["backbone"].items()})
    bb.eval()
    pr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["proj"].items()}
    pr = core.LayerProjectorV5(d_lat=int(cfg["d_lat"]), d_hid=D, emb_std=float(cfg["emb_std"]), l_mu=pr_sd["l_mu"],
                               l_sd=pr_sd["l_sd"], k_tok=K, n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    pr.load_state_dict(pr_sd); pr.eval()
    for p in list(bb.parameters()) + list(pr.parameters()):
        p.requires_grad_(False)
    SEP = pr.sep.detach().to(WEMB.dtype); PH = pr.ph.detach().to(WEMB.dtype)

    hook = {"vals": None}

    def _pre(module, a, kw):
        if hook["vals"] is None:
            return None
        hs = (a[0] if a else kw["hidden_states"]).clone()
        hs[:, 2:2 + K, :] = hook["vals"].to(hs.dtype)
        if a:
            return (hs,) + tuple(a[1:]), kw
        kw = dict(kw); kw["hidden_states"] = hs
        return a, kw

    hook_h = lm.model.layers[L_in].register_forward_pre_hook(_pre, with_kwargs=True)

    def prefix(B, slots0=None):
        e = torch.empty(B, K + 3, D, dtype=WEMB.dtype, device=dev)
        e[:, 0] = BOS.to(WEMB.dtype); e[:, 1] = SEP[0]; e[:, 2 + K] = SEP[1]
        e[:, 2:2 + K] = PH[None] if slots0 is None else slots0.to(WEMB.dtype)
        return e

    @torch.no_grad()
    def adapter_slots(trials):
        out = []
        for a in range(0, len(trials), 16):
            sub = trials[a:a + 16]
            lens = torch.tensor([t["X"].shape[0] for t in sub], dtype=torch.long, device=dev)
            x = torch.zeros(len(sub), int(lens.max()), int(cfg["c_in"]), device=dev)
            for i, t in enumerate(sub):
                x[i, :t["X"].shape[0], :t["X"].shape[1]] = torch.from_numpy(t["X"].astype(np.float32)).to(dev)
            s_ids = torch.tensor([t["session_id"] for t in sub], device=dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sl, pl, cl, _, _ = bb(x, lens, s_ids, is_in)
                out.append(pr(h, sl, pl, cl).float())
        return torch.cat(out, 0)  # [N, K, D] at layer-L_in scale

    @torch.no_grad()
    def clean_slots(trials):
        """Qwen's own hidden_states[L_in] at the slot positions when the slots hold the true
        sentence's token embeddings (rest: learned placeholder)."""
        out = []
        for a in range(0, len(trials), 16):
            sub = trials[a:a + 16]
            e = prefix(len(sub))
            for i, t in enumerate(sub):
                ids = tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"][:K]
                e[i, 2:2 + len(ids)] = WEMB[torch.tensor(ids, device=dev)]
            hs = lm.model(inputs_embeds=e, output_hidden_states=True).hidden_states[L_in]
            out.append(hs[:, 2:2 + K].float())
        return torch.cat(out, 0)

    def late(slots, at_layer):
        """One prefix pass with `slots` entering layer `at_layer`; returns slot states at l_out."""
        B = slots.shape[0]
        if at_layer == 0:
            hook["vals"] = None
            e = prefix(B, slots)
        else:
            hook["vals"] = slots
            e = prefix(B)
        try:
            # hook only fires on layers[L_in]; for at_layer==0 it is off
            assert at_layer in (0, L_in)
            hs = lm.model(inputs_embeds=e, output_hidden_states=True).hidden_states[args.l_out]
        finally:
            hook["vals"] = None
        return hs[:, 2:2 + K]

    # ---- layer-L_in inputs for all splits ----
    def inputs_for(trials):
        return adapter_slots(trials) if args.source == "brain" else clean_slots(trials)

    X = {"fit": inputs_for(fit), "val": inputs_for(val), "test": inputs_for(ev)}
    noise_sd = None
    if args.source == "clean":
        res = adapter_slots(fit) - X["fit"]
        noise_sd = res.reshape(-1, D).std(0)  # per-dim SD of brain - clean, training trials only
        jlog(event="noise_calib", noise_sd_mean=float(noise_sd.mean()), clean_slot_sd_mean=float(X["fit"].reshape(-1, D).std(0).mean()),
             brain_minus_clean_rms=float(res.pow(2).mean().sqrt()))
        del res

    # Pass 1 is frozen, so its output is cached (k>=1). For k=0 the bridge reads X directly.
    @torch.no_grad()
    def first_states(x):
        if args.k == 0:
            return x
        return torch.cat([late(x[a:a + 16], L_in).float() for a in range(0, len(x), 16)], 0)

    Z1 = {s: first_states(x) for s, x in X.items()}

    # ---- bridge ----
    uniq = sorted({i for t in fit for i in tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"]})
    E_tr = WEMB[torch.tensor(uniq, device=dev)].float()
    bridge = Bridge(D, args.bridge, E_tr.mean(0), E_tr.std(0)).to(dev)
    jlog(event="norms_in", inject_layer=L_in, l_out=args.l_out, k=args.k, source=args.source, bridge=args.bridge,
         slot_in_norm=float(X["fit"].norm(dim=-1).mean()), z1_norm=float(Z1["fit"].norm(dim=-1).mean()),
         token_emb_norm=float(E_tr.norm(dim=-1).mean()), n_bridge_params=sum(p.numel() for p in bridge.parameters()))

    def run_loop(z1):
        e = bridge(z1)
        for _ in range(max(0, args.k - 1)):
            e = bridge(late(e, 0).float())
        return e  # [B, K, D] layer-0 slot embeddings

    cue = tok(cfg["cues"]["nocot"], add_special_tokens=False)["input_ids"]

    def ce_batch(trials, z1, train):
        bridge.train(train)
        B = len(trials)
        slots = run_loop(z1)
        tg = [tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"][:32] + [EOS] for t in trials]
        T = K + 3 + len(cue) + max(len(x) for x in tg)
        e = torch.zeros(B, T, D, dtype=WEMB.dtype, device=dev)
        am = torch.zeros(B, T, dtype=torch.long, device=dev)
        lab = torch.full((B, T), -100, dtype=torch.long, device=dev)
        e[:, :K + 3] = prefix(B, slots)
        c_t = torch.tensor(cue, device=dev)
        for i, ids in enumerate(tg):
            p0 = K + 3; p1 = p0 + len(cue); p2 = p1 + len(ids)
            e[i, p0:p1] = WEMB[c_t]
            t_t = torch.tensor(ids, device=dev)
            te = WEMB[t_t]
            if train and len(ids) > 3:
                keep = torch.rand(len(ids), 1, device=dev) > 0.20
                keep[-1] = True
                te = torch.where(keep, te, torch.zeros_like(te))
            e[i, p1:p2] = te; am[i, :p2] = 1; lab[i, p1:p2] = t_t
        hook["vals"] = None
        hs = lm.model(inputs_embeds=e, attention_mask=am, use_cache=False).last_hidden_state
        sel = lab[:, 1:] != -100
        logit = lm.lm_head(hs[:, :-1][sel]).float()
        return F.cross_entropy(logit, lab[:, 1:][sel]), slots

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr / 10)
    rng = np.random.default_rng(args.seed)
    best, best_sd = math.inf, None
    for ep in range(args.epochs):
        perm = rng.permutation(len(fit)); tl, nb = 0.0, 0
        for a in range(0, len(perm), args.bs):
            idx = perm[a:a + args.bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss, _ = ce_batch([fit[i] for i in idx], Z1["fit"][idx], True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step(); tl += float(loss); nb += 1
        sched.step()
        with torch.no_grad():
            vl, sn = [], []
            for a in range(0, len(val), args.bs):
                l, s = ce_batch(val[a:a + args.bs], Z1["val"][a:a + args.bs], False)
                vl.append(float(l)); sn.append(float(s.float().norm(dim=-1).mean()))
        v = float(np.mean(vl))
        if v < best:
            best = v; best_sd = {k: t.detach().clone() for k, t in bridge.state_dict().items()}
        jlog(event="epoch", ep=ep + 1, fit_ce=round(tl / max(1, nb), 4), val_ce=round(v, 4), best_val_ce=round(best, 4),
             bridged_slot_norm=round(float(np.mean(sn)), 3))
    bridge.load_state_dict(best_sd); bridge.eval()
    torch.save({"bridge": best_sd, "args": vars(args), "best_val_ce": best}, os.path.join(args.out_dir, "bridge.pt"))

    @torch.no_grad()
    def test_prefs(x):
        z = first_states(x)
        return torch.cat([run_loop(z[a:a + 16]).float().cpu() for a in range(0, len(z), 16)], 0)

    outs = {"prefs_test.pt": test_prefs(X["test"])}
    if noise_sd is not None:
        g = torch.Generator(device=dev).manual_seed(args.seed + 1)
        noisy = X["test"] + torch.randn(X["test"].shape, generator=g, device=dev) * noise_sd
        outs["prefs_test_noise.pt"] = test_prefs(noisy)
    for name, P in outs.items():
        torch.save({"prefs": P.to(torch.bfloat16), "args": vars(args)}, os.path.join(args.out_dir, name))
        jlog(event="saved", file=name, slot_norm=float(P.norm(dim=-1).mean()))
    hook_h.remove()
    json.dump({"args": vars(args), "best_val_ce": best, "minutes": round((time.time() - t0) / 60, 2),
               "files": sorted(outs)}, open(os.path.join(args.out_dir, "loop_summary.json"), "w"), indent=2)
    print("LATENT_LOOP_OK", flush=True)


if __name__ == "__main__":
    main()
