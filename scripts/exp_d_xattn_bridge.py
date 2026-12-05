#!/usr/bin/env python3
"""Experiment D: can slot reordering and direct meaning supervision make brain slots readable
without CoT?

Frozen Qwen2.5-7B-Instruct and the frozen release L18 adapter. Pass 1 (frozen, cached): the 40
slots (brain: adapter output; clean: Qwen's own layer-18 states of the true sentence, as in
run_latent_loop.py) enter layer 18 and are read at hidden_states[24]. A trainable bridge maps
them to layer-0 embeddings that fill the slot positions of [BOS, sep, slots, sep, ...]:
  xattn  2-layer pre-norm transformer decoder (d_model 1024, 8 heads, FFN 4096) with M = 16
         learned queries attending over the 40 slots (plus learned slot-index embeddings),
         then Linear -> LayerNorm -> rescaled to the per-dimension mean / SD of Qwen's input
         embeddings of the training sentences' tokens (real tokens, no BOS)
  mlp    the Phase 2 pointwise bridge (run_latent_loop.Bridge, kind "mlp"), 40 -> 40 slots
Losses (token-averaged CE as in Phase 2):
  trans  "\\nDecoded thought: <sentence>" after the slots (20% target-embedding dropout)
  qa     no-CoT 4-way question after [BOS, sep, slots, sep] in the test-harness format, with
         options drawn fresh at every step from the synthetic manifest (1 description of the
         trial's sentence, 3 from distinct other training sentences, random letter); CE over
         the 4 letter scores, each letter scored as logaddexp(" X", "X") like the evaluation
  joint  0.5 trans + 0.5 qa
Data hygiene: bridge training uses only trials whose sentence is in the manifest's QA-train
split. Trials of QA-val sentences (sentence-disjoint) select the epoch. Trials whose sentence
also occurs in the test set are not used at all. The frozen release adapter itself was trained
by upstream on all training trials.
Test (100 trials, real test options from the checkpoint): no-CoT transcript and no-CoT 4-way
meaning, on the identity pairing, the foil-free derangement swap, zero_l18 (the 40 layer-18
slot inputs set to zero) and mean_fit_slots (the bridge output replaced by its per-slot mean
over the fit trials). The QA validation accuracy is also measured with mean_fit_slots, to
expose any option-text or letter shortcut learnt from the synthetic questions.
Note: the xattn and mlp bridges differ in output count, cross-slot mixing and capacity, so
D2 against D3 compares whole bridge designs, not reordering alone. Clean source:
also clean + 0.5 * Phase 2 noise (3 noise seeds, as Experiment C).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2l_harness import Harness, QSTEM  # noqa: E402


class XAttnBridge(nn.Module):
    def __init__(self, d, n_in, M, e_mu, e_sd, dm=1024, heads=8, layers=2):
        super().__init__()
        self.ln_in = nn.LayerNorm(d)
        self.inp = nn.Linear(d, dm)
        self.slot_pos = nn.Parameter(torch.randn(n_in, dm) * 0.02)
        self.q = nn.Parameter(torch.randn(M, dm) * 0.02)
        layer = nn.TransformerDecoderLayer(dm, heads, 4 * dm, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(dm, d)
        self.ln_out = nn.LayerNorm(d)
        self.register_buffer("e_mu", e_mu.float().clone())
        self.register_buffer("e_sd", e_sd.float().clone())

    def forward(self, z):
        mem = self.inp(self.ln_in(z.float())) + self.slot_pos
        h = self.dec(self.q.expand(z.shape[0], -1, -1), mem)
        return self.e_mu + self.ln_out(self.out(h)) * self.e_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="release L18 adapter")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--source", choices=["brain", "clean"], default="brain")
    ap.add_argument("--bridge", choices=["xattn", "mlp"], default="xattn")
    ap.add_argument("--loss", choices=["trans", "joint"], default="joint")
    ap.add_argument("--l-out", type=int, default=24)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap trials per split and epochs")
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = random.Random(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    logf = open(os.path.join(a.out_dir, "train_log.jsonl"), "a")

    def jlog(**kw):
        kw["t_min"] = round((time.time() - t0) / 60, 2)
        print(json.dumps(kw), flush=True)
        logf.write(json.dumps(kw) + "\n"); logf.flush()

    H = Harness(a.checkpoint, a.upstream, a.data_dir)
    core, dev, K, D, W, tok = H.core, H.dev, H.K, H.D, H.WEMB, H.tok
    from run_latent_loop import Bridge
    import train_t12 as tt
    man = json.load(open(a.manifest))
    desc = {s: v for s, v in man["descriptions"].items() if v}
    tr_s, va_s = set(man["qa_train_sentences"]), set(man["qa_val_sentences"])
    norm = lambda s: " ".join(core.clean_text_for_wer(s))
    test_norm = {norm(t["clean_text"]) for t in H.ev}
    assert not any(norm(s) in test_norm for s in tr_s | va_s | set(desc)), "test sentence in QA manifest"
    tr = []
    for rel, mode, sid in tt.T12_TRAIN_FILES:
        tr.extend(core.extract_kunz_mat(core.resolve_or_download_kunz_file(a.data_dir, rel), mode, sid))
    fit = [t for t in tr if t["clean_text"] in tr_s and t["clean_text"] in desc]
    val = [t for t in tr if t["clean_text"] in va_s and t["clean_text"] in desc]
    assert not any(norm(t["clean_text"]) in test_norm for t in fit + val)
    if a.limit:
        fit, val = fit[:a.limit], val[:max(8, a.limit // 4)]
        a.epochs = 2
    jlog(event="data", n_fit=len(fit), n_val=len(val), n_fit_sent=len({t["clean_text"] for t in fit}),
         n_val_sent=len({t["clean_text"] for t in val}), args=vars(a))

    # ---- pass 1 inputs (frozen) ----
    with torch.no_grad():
        base = H.prefix_emb("nocot")[:, :3 + K].detach()
    BOS, SEP0, SEP1 = base[:, 0:1], base[:, 1:2], base[:, 2 + K:3 + K]

    @torch.no_grad()
    def clean_l18(trials):
        out = []
        for s in range(0, len(trials), 16):
            sub = trials[s:s + 16]
            e = base.expand(len(sub), -1, -1).clone()
            for i, t in enumerate(sub):
                ids = tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"][:K]
                e[i, 2:2 + len(ids)] = W[torch.tensor(ids, device=dev)]
            out.append(H.lm.model(inputs_embeds=e, output_hidden_states=True).hidden_states[H.adapter_layer][:, 2:2 + K].float())
        return torch.cat(out, 0)

    def l18(trials):
        if a.source == "clean":
            return clean_l18(trials)
        return torch.cat([p.float() for p in H.brain_prefixes(trials)], 0)

    @torch.no_grad()
    def pass1(x):
        out = []
        for s in range(0, len(x), 16):
            H.inject(x[s:s + 16])
            hs = H.lm.model(inputs_embeds=base.expand(len(x[s:s + 16]), -1, -1), output_hidden_states=True).hidden_states[a.l_out]
            H.inject(None)
            out.append(hs[:, 2:2 + K].to(torch.bfloat16))
        return torch.cat(out, 0)

    X18 = {"fit": l18(fit), "val": l18(val), "test": l18(H.ev)}
    Z = {k: pass1(v) for k, v in X18.items()}
    jlog(event="pass1", z_norm=float(Z["fit"].float().norm(dim=-1).mean()))

    # ---- bridge ----
    torch.manual_seed(a.seed)  # Harness reset the Torch seed; reseed so --seed sets init and dropout
    uniq = sorted({i for t in fit for i in tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"]})
    E_tr = W[torch.tensor(uniq, device=dev)].float()
    if a.bridge == "xattn":
        br = XAttnBridge(D, K, a.M, E_tr.mean(0), E_tr.std(0)).to(dev)
    else:
        br = Bridge(D, "mlp", E_tr.mean(0), E_tr.std(0)).to(dev)
    jlog(event="bridge", kind=a.bridge, n_params=sum(p.numel() for p in br.parameters() if p.requires_grad))
    opt_ids = H.opt_ids
    cue = torch.tensor(H.cue["nocot"], device=dev)

    def prefix(slots):
        B = slots.shape[0]
        return torch.cat([BOS.expand(B, -1, -1), SEP0.expand(B, -1, -1), slots.to(W.dtype), SEP1.expand(B, -1, -1)], 1)

    def trans_loss(slots, trials, train):
        B, P = slots.shape[0], slots.shape[1] + 3
        tg = [tok(f" {t['clean_text']}", add_special_tokens=False)["input_ids"][:32] + [H.EOS] for t in trials]
        T = P + len(cue) + max(len(x) for x in tg)
        e = torch.zeros(B, T, D, dtype=W.dtype, device=dev)
        am = torch.zeros(B, T, dtype=torch.long, device=dev)
        lab = torch.full((B, T), -100, dtype=torch.long, device=dev)
        e[:, :P] = prefix(slots)
        for i, ids in enumerate(tg):
            p1 = P + len(cue); p2 = p1 + len(ids)
            e[i, P:p1] = W[cue]
            t_t = torch.tensor(ids, device=dev); te = W[t_t]
            if train and len(ids) > 3:
                keep = torch.rand(len(ids), 1, device=dev) > 0.20
                keep[-1] = True
                te = torch.where(keep, te, torch.zeros_like(te))
            e[i, p1:p2] = te; am[i, :p2] = 1; lab[i, p1:p2] = t_t
        hs = H.lm.model(inputs_embeds=e, attention_mask=am, use_cache=False).last_hidden_state
        sel = lab[:, 1:] != -100
        return F.cross_entropy(H.lm.lm_head(hs[:, :-1][sel]).float(), lab[:, 1:][sel])

    nd = lambda d: " ".join(core.clean_text_for_wer(d))

    def synth_q(t, r, pool):
        """Foil sentences are drawn from the split's trials (with their frequencies), so every
        description is as likely to be a foil as a target. All 4 options are distinct."""
        s = t["clean_text"]
        d = r.choice(desc[s])
        foils, used_s, used_d = [], {norm(s)}, {nd(d)}
        while len(foils) < 3:
            f = r.choice(pool)
            if norm(f) in used_s:
                continue
            fd = r.choice(desc[f])
            if nd(fd) in used_d:
                continue
            foils.append(fd); used_s.add(norm(f)); used_d.add(nd(fd))
        pos = r.randrange(4)
        opts = foils[:]; opts.insert(pos, d)
        return QSTEM + "".join(f"({L}) {o}\n" for L, o in zip("ABCD", opts)) + "Answer (A, B, C, or D):", pos

    def qa_logits(slots, qtexts):
        """4 letter scores for each no-CoT question after [BOS, sep, slots, sep]."""
        B, P = slots.shape[0], slots.shape[1] + 3
        q_ids = [tok(q, add_special_tokens=False)["input_ids"] for q in qtexts]
        T = P + max(len(q) for q in q_ids)
        e = torch.zeros(B, T, D, dtype=W.dtype, device=dev)
        am = torch.zeros(B, T, dtype=torch.long, device=dev)
        e[:, :P] = prefix(slots)
        for i, q in enumerate(q_ids):
            e[i, P:P + len(q)] = W[torch.tensor(q, device=dev)]; am[i, :P + len(q)] = 1
        hs = H.lm.model(inputs_embeds=e, attention_mask=am, use_cache=False).last_hidden_state
        last = am.sum(1) - 1
        lp = F.log_softmax(H.lm.lm_head(hs[torch.arange(B, device=dev), last]).float(), -1)
        return torch.stack([torch.logaddexp(lp[:, i1], lp[:, i2]) for i1, i2 in opt_ids], 1)

    fit_pool, val_pool = [t["clean_text"] for t in fit], [t["clean_text"] for t in val]
    for pool in (fit_pool, val_pool):
        assert len(set(pool)) >= 4, "need at least 4 sentences per split for 4-way foils"

    def batch_loss(idx, split, train, r, const=None):
        trials = [(fit if split == "fit" else val)[i] for i in idx]
        slots = br(Z[split][idx].float()) if const is None else const.expand(len(idx), -1, -1)
        lt = trans_loss(slots, trials, train) if a.loss in ("trans", "joint") else None
        lq, acc = None, None
        pool = fit_pool if split == "fit" else val_pool
        if a.loss == "joint" or not train:
            qs = [synth_q(t, r, pool) for t in trials]
            sc = qa_logits(slots, [q for q, _ in qs])
            tgt = torch.tensor([p for _, p in qs], device=dev)
            lq = F.cross_entropy(sc, tgt)
            acc = (sc.argmax(1) == tgt).float().mean().item()
        loss = lt if a.loss == "trans" else 0.5 * lt + 0.5 * lq
        return loss, lt, lq, acc

    params = [p for p in br.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr / 10)
    best, best_sd = math.inf, None
    nrng = np.random.default_rng(a.seed)

    @torch.no_grad()
    def evaluate(split, n_max, seed, const=None):
        br.eval()
        data = fit if split == "fit" else val
        r = random.Random(seed)
        idx_all = list(range(min(n_max, len(data))))
        L, LT, LQ, AC = [], [], [], []
        for s in range(0, len(idx_all), a.bs):
            idx = idx_all[s:s + a.bs]
            l, lt, lq, acc = batch_loss(idx, split, False, r, const)
            L.append(float(l)); LT.append(float(lt)); LQ.append(float(lq)); AC.append(acc * len(idx))
        return float(np.mean(L)), float(np.mean(LT)), float(np.mean(LQ)), float(sum(AC) / len(idx_all))

    for ep in range(a.epochs):
        br.train()
        perm = nrng.permutation(len(fit)); tl, nb = 0.0, 0
        for s in range(0, len(perm), a.bs):
            idx = perm[s:s + a.bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss, _, _, _ = batch_loss(idx, "fit", True, rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); tl += float(loss); nb += 1
        sched.step()
        v, vt, vq, vacc = evaluate("val", 10 ** 9, 777)
        sel = v if a.loss == "joint" else vt
        if sel < best:
            best = sel; best_sd = {k: t.detach().clone() for k, t in br.state_dict().items()}; best_ep = ep + 1
        _, ft, fq, facc = evaluate("fit", 200, 778)
        jlog(event="epoch", ep=ep + 1, fit_loss=round(tl / max(1, nb), 4), val_loss=round(v, 4), val_trans_ce=round(vt, 4),
             val_qa_ce=round(vq, 4), val_qa_acc=round(vacc, 4), fit200_trans_ce=round(ft, 4), fit200_qa_acc=round(facc, 4),
             best_sel=round(best, 4))
    br.load_state_dict(best_sd); br.eval()
    torch.save({"bridge": best_sd, "args": vars(a), "best_sel": best, "best_epoch": best_ep}, os.path.join(a.out_dir, "bridge.pt"))
    final_val = evaluate("val", 10 ** 9, 777)
    final_fit = evaluate("fit", 10 ** 9, 778)

    @torch.no_grad()
    def bridged(z):
        return torch.cat([br(z[s:s + 16].float()).to(W.dtype) for s in range(0, len(z), 16)], 0)

    # per-slot mean of the bridged FIT trials: a constant input with no trial information
    mean_fit = bridged(Z["fit"]).float().mean(0, keepdim=True)
    final_val_const = evaluate("val", 10 ** 9, 777, const=mean_fit)

    # ---- test ----
    test_sets = {"ident": (bridged(Z["test"]), H.ident), "swapperm": (bridged(Z["test"]), H.perm)}
    # zero_l18: the 40 layer-18 slot inputs set to zero (the adapter's output, not the raw neural data)
    test_sets["zero_l18"] = (bridged(pass1(torch.zeros_like(X18["test"]))), H.ident)
    test_sets["mean_fit_slots"] = (mean_fit.expand(len(H.ev), -1, -1).to(W.dtype), H.ident)
    if a.source == "clean":
        A = os.path.dirname(os.path.abspath(__file__))
        fitall = [t for i, t in enumerate(tr) if i % 10 != 0]  # Phase 2 fit split (noise SD definition)
        nsd = (torch.cat([p.float() for p in H.brain_prefixes(fitall)], 0) - clean_l18(fitall)).reshape(-1, D).std(0)
        for s in range(3):
            g = torch.Generator(device=dev).manual_seed(20261210 + s)
            zt = torch.randn(X18["test"].shape, generator=g, device=dev)
            test_sets[f"noise0.5_s{s}"] = (bridged(pass1(X18["test"] + 0.5 * zt * nsd)), H.ident)
            if s == 0:
                test_sets["noise0.5_s0_swapperm"] = (test_sets["noise0.5_s0"][0], H.perm)
    res = {"args": vars(a), "best_epoch": best_ep, "final_val": final_val, "final_fit": final_fit,
           "final_val_const_slots": final_val_const, "arms": {}}
    n = len(H.ev) if not a.limit else 4
    for arm, (S, src) in test_sets.items():
        rows = []
        for gi in range(n):
            pref = prefix(S[src[gi]:src[gi] + 1])
            emb = torch.cat([pref, W[cue][None]], 1)
            g, raw = H.greedy(emb, None, "nocot")
            dec = H.decoded_sentence(raw, "nocot")
            r, opts4, pos4 = H.qa(pref, None, gi, modes=("none",))
            rows.append({"idx": gi, "src": src[gi], "true_sentence": H.ev[gi]["clean_text"], "decoded": dec,
                         "exact": H.is_exact(gi, dec), "answer_pos": pos4, **r["none"]})
        res["arms"][arm] = {"qa4": sum(r["qa4_correct"] for r in rows), "exact": sum(r["exact"] for r in rows), "trials": rows}
        jlog(event="test", arm=arm, qa4=res["arms"][arm]["qa4"], exact=res["arms"][arm]["exact"])
    json.dump(res, open(os.path.join(a.out_dir, "test_eval.json" if not a.limit else "test_eval_limit.json"), "w"))
    jlog(event="done", final_val=final_val, final_fit=final_fit, final_val_const_slots=final_val_const)
    print("EXP_D_OK", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
