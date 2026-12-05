#!/usr/bin/env python3
"""Experiment B: soft-token CoT. Is the discrete token choice in the transcript needed?

The CoT rollout is the same as eval_ext.py (brain slots injected, cue "\\n<think>\\nNeural
phonemes:"), except that each generated step is fed back as a continuous embedding
    e_t = sum_v softmax(z_t / tau)_v E_v          (z_t: float32 logits, E: frozen input embeddings)
instead of the embedding of the argmax token. tau = 0 is ordinary hard greedy decoding. The
whole thinking rollout is soft (phoneme lattice and decoded thought). The argmax token of each
step is still recorded: it decides stopping (EOS, or "</think>" in the decoded argmax string,
cap 64 steps for every variant, as in eval_ext; the stop reason is recorded) and gives the
verbatim readout of the soft trajectory. The QA prompt then follows the soft embeddings
(including the last step's), with the brain slots injected, and is scored with the slots
visible (standard) and with the question tokens masked from the slots (kvmask, as in Exp A).

Variants (each on the identity pairing and the foil-free derangement swap):
  tau in {0, .1, .25, .5, .75, 1, 1.25, 1.5, 2}, full-vocabulary expectation
  top-k at tau = 1 for k in {2, 5, 10, 50} (renormalised over the top k)
  each soft variant raw and norm-matched (e_t rescaled to the norm of the argmax token's
  embedding at that step; a soft average is shorter than any of its tokens)

Rollouts are batched (20 trials; all prefixes have the same length, so no padding), and every
variant is written to its own JSON in --out-dir, so a preempted job resumes where it stopped.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from b2l_harness import Harness

TAUS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
TOPK = [2, 5, 10, 50]


def variants():
    v = [("tau0", 0.0, None, False)]
    for t in TAUS[1:]:
        for nm in (False, True):
            v.append((f"tau{t:g}{'_nm' if nm else ''}", t, None, nm))
    for k in TOPK:
        for nm in (False, True):
            v.append((f"top{k}_tau1{'_nm' if nm else ''}", 1.0, k, nm))
    return v


@torch.no_grad()
def soft_rollout(H, vals_b, tau, topk, nm, WF, bs_eos_cap):
    """vals_b: [B, K, D] slot values. Returns per trial: argmax ids, soft embeddings, stats."""
    B = vals_b.shape[0]
    emb = H.prefix_emb("e2e_cot", B)
    H.inject(vals_b)
    out = H.lm.model(inputs_embeds=emb, use_cache=True)
    H.inject(None)
    pkv, lh = out.past_key_values, out.last_hidden_state[:, -1, :]
    cap = 64
    ids = [[] for _ in range(B)]
    embs = [[] for _ in range(B)]
    st = [{"H_tau": [], "H_1": [], "cos": [], "ratio": []} for _ in range(B)]
    done = [False] * B
    why = ["cap"] * B
    for _ in range(cap):
        z = H.lm.lm_head(lh).float()  # [B, V]
        y = z.argmax(-1)
        Ey = H.WEMB[y].float()
        if tau == 0:
            e = Ey
            p1 = F.softmax(z, -1)
            Ht = torch.zeros(B, device=H.dev)
        else:
            zz = z / tau
            if topk:
                tv, ti = zz.topk(topk, -1)
                p = F.softmax(tv, -1)
                e = torch.einsum("bk,bkd->bd", p, WF[ti])
                Ht = -(p * p.clamp_min(1e-30).log()).sum(-1)
            else:
                p = F.softmax(zz, -1)
                e = p @ WF
                Ht = -(p * p.clamp_min(1e-30).log()).sum(-1)
            p1 = F.softmax(z, -1)
            if nm:
                e = e * (Ey.norm(dim=-1, keepdim=True) / e.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        H1 = -(p1 * p1.clamp_min(1e-30).log()).sum(-1)
        cos = F.cosine_similarity(e, Ey, dim=-1)
        ratio = e.norm(dim=-1) / Ey.norm(dim=-1)
        for b in range(B):
            if done[b]:
                continue
            yb = int(y[b])
            if yb == H.EOS:
                done[b] = True
                why[b] = "eos"
                continue
            ids[b].append(yb)
            embs[b].append(e[b].to(H.WEMB.dtype))
            for k_, v_ in (("H_tau", Ht), ("H_1", H1), ("cos", cos), ("ratio", ratio)):
                st[b][k_].append(float(v_[b]))
            if "</think>" in H.tok.decode(ids[b]):
                done[b] = True
                why[b] = "close_tag"
        if all(done):
            break
        step = H.lm.model(inputs_embeds=e.to(H.WEMB.dtype)[:, None, :], past_key_values=pkv, use_cache=True)
        pkv, lh = step.past_key_values, step.last_hidden_state[:, -1, :]
    return emb[:1], ids, embs, st, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--evalext", help="evalext.json of this checkpoint (tau = 0 reproduction check)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default="", help="comma list of variant names (default all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    H = Harness(a.checkpoint, a.upstream, a.data_dir)
    prefs = H.brain_prefixes()
    WF = H.WEMB.float()
    ref = json.load(open(a.evalext))["trials"] if a.evalext else None
    n = a.limit or H.N
    want = set(x for x in a.only.split(",") if x)
    for name, tau, topk, nm in variants():
        if want and name not in want:
            continue
        path = os.path.join(a.out_dir, f"{name}.json")
        if os.path.exists(path) and not a.limit:
            print("skip", name, flush=True)
            continue
        res = {"label": a.label, "variant": name, "tau": tau, "topk": topk, "norm_matched": nm, "arms": {}}
        for arm, src, ref_arm in (("ident", H.ident, "e2e_cot"), ("swapperm", H.perm, "swapperm_e2e_cot")):
            rows = []
            for s in range(0, n, a.bs):
                gis = list(range(s, min(n, s + a.bs)))
                vals_b = torch.cat([prefs[src[g]] for g in gis], 0)
                emb1, ids, embs, st, why = soft_rollout(H, vals_b, tau, topk, nm, WF, None)
                for b, gi in enumerate(gis):
                    raw = H.tok.decode(ids[b], skip_special_tokens=True)
                    dec = H.decoded_sentence(raw, "e2e_cot")
                    ctx = torch.cat([emb1, torch.stack(embs[b], 0)[None]], 1) if embs[b] else emb1
                    r, _, pos4 = H.qa(ctx, prefs[src[gi]], gi, modes=("none", "qa"))
                    m = lambda k_: round(sum(st[b][k_]) / max(1, len(st[b][k_])), 4)
                    row = {"idx": gi, "src": src[gi], "true_sentence": H.ev[gi]["clean_text"], "argmax_generation": raw, "decoded": dec,
                           "exact": H.is_exact(gi, dec), "n_steps": len(ids[b]),
                           "stopped": "</think>" in raw, "stop_reason": why[b], "mean_H_tau": m("H_tau"), "mean_H_1": m("H_1"),
                           "mean_cos": m("cos"), "mean_norm_ratio": m("ratio"),
                           "standard": r["none"], "kvmask": r["qa"], "answer_pos": pos4}
                    if ref is not None:
                        row["ref_same_text"] = ref[ref_arm][gi]["raw_generation"] == raw
                    rows.append(row)
            summ = {"qa4_standard": sum(r["standard"]["qa4_correct"] for r in rows),
                    "qa4_kvmask": sum(r["kvmask"]["qa4_correct"] for r in rows),
                    "exact": sum(r["exact"] for r in rows), "mean_steps": round(sum(r["n_steps"] for r in rows) / len(rows), 2),
                    "stopped": sum(r["stopped"] for r in rows),
                    "mean_cos": round(sum(r["mean_cos"] for r in rows) / len(rows), 4),
                    "mean_norm_ratio": round(sum(r["mean_norm_ratio"] for r in rows) / len(rows), 4),
                    "mean_H_tau": round(sum(r["mean_H_tau"] for r in rows) / len(rows), 4)}
            if ref is not None:
                summ["ref_same_text"] = sum(r["ref_same_text"] for r in rows)
            res["arms"][arm] = {"summary": summ, "trials": rows}
            print(json.dumps({"variant": name, "arm": arm, **summ, "min": round((time.time() - t0) / 60, 1)}), flush=True)
        if a.limit:
            path = path.replace(".json", f"_limit{a.limit}.json")
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    print("EXP_B_OK", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
