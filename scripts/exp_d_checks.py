#!/usr/bin/env python3
"""Robustness checks for a trained Experiment D bridge (no training).

For one run directory (bridge.pt from exp_d_xattn_bridge.py), on the 100 test trials, no-CoT:
  perm24     each trial's 4 test options in all 24 orders, slots fixed. Reports how often the
             chosen gist is the true one per order, and the majority-vote accuracy. A content
             answer follows the gist when its letter moves.
  swaps      20 seeded derangements of the recordings (questions fixed) plus one
             length-matched swap (trials sorted by recording length, each paired with its
             neighbour in that order), against the identity pairing.
  hardfoils  each trial's 3 foils replaced by the gists of the 3 other test sentences that
             share the most content words with the true sentence (distinct gists, different
             normalised sentence), answer letter = trial index mod 4; identity, the standard
             derangement swap and the length-matched swap.
Output: <run_dir>/checks.json
"""
import argparse
import itertools
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2l_harness import Harness, QSTEM, derangement  # noqa: E402

STOP = {"a", "an", "the", "i", "you", "is", "are", "am", "to", "of", "and", "it", "my", "me", "your", "be", "do", "for", "in",
        "on", "at", "not", "what", "how", "they", "we", "that", "this", "here", "there", "please", "yes", "no", "very"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    H = Harness(a.checkpoint, a.upstream, a.data_dir)
    dev, K, D, W, tok = H.dev, H.K, H.D, H.WEMB, H.tok
    bk = torch.load(os.path.join(a.run_dir, "bridge.pt"), map_location="cpu", weights_only=False)
    ba = bk["args"]
    assert ba["source"] == "brain"
    if ba["bridge"] == "xattn":
        from exp_d_xattn_bridge import XAttnBridge
        br = XAttnBridge(D, K, ba["M"], torch.zeros(D), torch.ones(D)).to(dev)
    else:
        from run_latent_loop import Bridge
        br = Bridge(D, "mlp", torch.zeros(D), torch.ones(D)).to(dev)
    br.load_state_dict(bk["bridge"]); br.eval()
    with torch.no_grad():
        base = H.prefix_emb("nocot")[:, :3 + K]
        x = torch.cat([p.float() for p in H.brain_prefixes()], 0)
        Z = []
        for s in range(0, len(x), 16):
            H.inject(x[s:s + 16])
            hs = H.lm.model(inputs_embeds=base.expand(len(x[s:s + 16]), -1, -1), output_hidden_states=True).hidden_states[ba["l_out"]]
            H.inject(None)
            Z.append(br(hs[:, 2:2 + K].float()).to(W.dtype))
        S = torch.cat(Z, 0)  # [100, M, D] layer-0 slots
    N = H.N
    pref = lambda i: torch.cat([base[:, 0:2], S[i:i + 1], base[:, 2 + K:3 + K]], 1)

    @torch.no_grad()
    def score(i_slots, option_lists):
        """4-way letter scores for each option list after the slots of trial i_slots."""
        P = pref(i_slots)
        qs = [QSTEM + "".join(f"({L}) {o}\n" for L, o in zip("ABCD", ol)) + "Answer (A, B, C, or D):" for ol in option_lists]
        ids = [tok(q, add_special_tokens=False)["input_ids"] for q in qs]
        T = P.shape[1] + max(len(q) for q in ids)
        e = torch.zeros(len(qs), T, D, dtype=W.dtype, device=dev)
        am = torch.zeros(len(qs), T, dtype=torch.long, device=dev)
        for j, q in enumerate(ids):
            e[j, :P.shape[1]] = P[0]
            e[j, P.shape[1]:P.shape[1] + len(q)] = W[torch.tensor(q, device=dev)]
            am[j, :P.shape[1] + len(q)] = 1
        hs = H.lm.model(inputs_embeds=e, attention_mask=am, use_cache=False).last_hidden_state
        lp = F.log_softmax(H.lm.lm_head(hs[torch.arange(len(qs), device=dev), am.sum(1) - 1]).float(), -1)
        return torch.stack([torch.logaddexp(lp[:, i1], lp[:, i2]) for i1, i2 in H.opt_ids], 1).cpu().numpy()

    true_g = [H.options(i)[0] for i in range(N)]
    std_opts = [H.options(i)[2] for i in range(N)]
    pos = [H.options(i)[3] for i in range(N)]

    def acc_with(src, opts, ans):
        hits = []
        for i in range(N):
            sc = score(src[i], [opts[i]])[0]
            hits.append(bool(int(np.argmax(sc)) == ans[i]))
        return hits

    out = {"run_dir": a.run_dir}
    # perm24
    per = []
    for i in range(N):
        orders = list(itertools.permutations(std_opts[i]))
        sc = score(i, [list(o) for o in orders])
        chose_true = [o[int(np.argmax(s))] == true_g[i] for o, s in zip(orders, sc)]
        per.append(float(np.mean(chose_true)))
    out["perm24"] = {"mean_frac_true": round(float(np.mean(per)), 4), "majority_correct": int(sum(p > 0.5 for p in per)),
                     "all24_correct": int(sum(p == 1.0 for p in per)), "per_trial": per}
    print("perm24", json.dumps({k: v for k, v in out["perm24"].items() if k != "per_trial"}), round((time.time() - t0) / 60, 1), flush=True)
    # swaps
    ident = list(range(N))
    lens = [H.ev[i]["X"].shape[0] for i in range(N)]
    order = sorted(range(N), key=lambda i: lens[i])
    lenmatch = [0] * N
    for r, i in enumerate(order):
        lenmatch[i] = order[(r + 1) % N]
    out["identity"] = acc_with(ident, std_opts, pos)
    out["lenmatch_swap"] = acc_with(lenmatch, std_opts, pos)
    out["random_swaps"] = []
    for s in range(20):
        perm = derangement(N, 30000 + s, set())
        out["random_swaps"].append(sum(acc_with(perm, std_opts, pos)))
    print("swaps", sum(out["identity"]), sum(out["lenmatch_swap"]), out["random_swaps"], round((time.time() - t0) / 60, 1), flush=True)
    # hard foils
    norm = lambda s: " ".join(re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split())
    cw = lambda s: set(norm(s).split()) - STOP
    sents = [H.ev[i]["clean_text"] for i in range(N)]
    hard, overlap = [], []
    for i in range(N):
        cand = sorted((j for j in range(N) if norm(sents[j]) != norm(sents[i])),
                      key=lambda j: (-len(cw(sents[i]) & cw(sents[j])), j))
        foils, used = [], {norm(true_g[i])}
        for j in cand:
            g = H.sent2gist[sents[j]]
            if norm(g) not in used:
                foils.append(g); used.add(norm(g)); overlap.append(len(cw(sents[i]) & cw(sents[j])))
            if len(foils) == 3:
                break
        o = foils[:]; o.insert(pos[i], true_g[i])
        hard.append(o)
    out["hardfoils"] = {"mean_shared_content_words_per_foil": round(float(np.mean(overlap)), 3),
                        "identity": acc_with(ident, hard, pos), "swapperm": acc_with(H.perm, hard, pos),
                        "lenmatch_swap": acc_with(lenmatch, hard, pos), "options": hard}
    print("hardfoils", sum(out["hardfoils"]["identity"]), sum(out["hardfoils"]["swapperm"]), sum(out["hardfoils"]["lenmatch_swap"]),
          out["hardfoils"]["mean_shared_content_words_per_foil"], flush=True)
    out["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(out, open(os.path.join(a.run_dir, "checks.json"), "w"))
    print("EXP_D_CHECKS_OK", flush=True)


if __name__ == "__main__":
    main()
