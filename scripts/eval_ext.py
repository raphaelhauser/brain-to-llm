#!/usr/bin/env python3
"""Extended evaluation of a thought-transfer adapter checkpoint (any injection layer).
Derived from thought-transfer (github.com/pioborgelt/thought-transfer, MIT, Copyright (c) 2026 Pio Borgelt). See LICENSE.

Scoring is copied line for line from upstream eval.py (greedy decoding, 4-way intent QA with
foils at offsets N//2, N//3, 2N//3, answer position gi % 4). Additions:
  * per-trial JSON log for every arm (decoded text, options, option scores, correctness)
  * swapped-recording control for BOTH the CoT and the no-CoT arm
  * extra swap controls that avoid the foil offsets: a fixed shift (default 7) and a seeded
    random derangement. With upstream's offset N//2 the swapped recording comes from the trial
    whose intent is the first foil, so a working decoder tends to score below chance there.
  * brain prefixes are computed once in intact batches and reused (see compute_prefixes)
  * QA4 also scored by option text (credit when the chosen option text equals the true intent)
  * Wilson 95% intervals next to bootstrap intervals
  * 95% bootstrap confidence intervals over trials
Only the T12 50-word held-out split is evaluated (the passphrase split is not needed here).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

EVAL_REL = "sentenceData/t12.2023.11.28_imagined_50words_eval.mat"
EVAL_SID = 0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True, help="path to the thought-transfer checkout (for is5_core)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="e2e_cot,nocot,swap50_e2e_cot,swap50_nocot,swap7_e2e_cot,swap7_nocot,swapperm_e2e_cot,swapperm_nocot")
    ap.add_argument("--neutral-offset", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--prefs-file", default=None,
                    help="optional torch file with precomputed slot vectors [N,40,D] for the 100 test trials "
                         "(Phase 2 latent loop); replaces the adapter's own prefixes")
    ap.add_argument("--slot-edit", choices=["none", "sink8", "rand8"], default="none",
                    help="sink8: map the 8 attention-sink dims of every slot vector (largest l_sd) from the "
                         "projector's calibration scale to ordinary-token scale at hidden_states[L]; rand8: "
                         "equal-energy control, the same per-slot change norm added to 8 random other dims")
    ap.add_argument("--inject-layer", type=int, default=None,
                    help="override the checkpoint's injection layer (0 = replace the slot embeddings)")
    return ap.parse_args()


def boot_ci(x, n_boot, seed=20261203):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 4), round(float(c + h), 4)]


def derangement(n, seed, forbidden_offsets):
    """Seeded random permutation with no fixed points and no source at a foil offset."""
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        p = rng.permutation(n)
        if all(p[i] != i and (p[i] - i) % n not in forbidden_offsets for i in range(n)):
            return [int(x) for x in p]
    raise RuntimeError("no derangement found")


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(args.upstream))
    import is5_core as core

    t0 = time.time()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    core.SMOKE = False

    mat_path = core.resolve_or_download_kunz_file(args.data_dir, EVAL_REL)
    ev_trials = core.extract_kunz_mat(mat_path, "imagined", EVAL_SID)
    N = len(ev_trials)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    sent2gist = ck["sent2gist"]
    inject_layer = int(cfg["inject_layer"]) if args.inject_layer is None else int(args.inject_layer)
    k_tok = int(cfg["k_tok"])
    c_in = int(cfg["c_in"])
    d_hid = int(cfg["d_hid"])

    lm, tok = core.load_frozen_llm(cfg["model_name"])
    WEMB = lm.get_input_embeddings().weight
    BOS = core.get_bos_emb(lm, tok)
    EOS_ID = tok.eos_token_id
    opt_ids = core.get_opt_token_ids(tok)
    cue_nocot_ids = tok(cfg["cues"]["nocot"], add_special_tokens=False)["input_ids"]
    cue_e2e_ids = tok(cfg["cues"]["e2e_cot"], add_special_tokens=False)["input_ids"]

    bb = core.NeuralBackboneV5(c_in=c_in, n_sessions=int(cfg["n_sessions"]), d_lat=int(cfg["d_lat"]),
                               patch_size=int(cfg["patch_size"]), patch_stride=int(cfg["patch_stride"]),
                               n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    bb.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["backbone"].items()}, strict=True)
    bb.eval()
    pr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["proj"].items()}
    pr = core.LayerProjectorV5(d_lat=int(cfg["d_lat"]), d_hid=d_hid, emb_std=float(cfg["emb_std"]),
                               l_mu=pr_sd["l_mu"], l_sd=pr_sd["l_sd"], k_tok=k_tok,
                               n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
    pr.load_state_dict(pr_sd, strict=True)
    pr.eval()

    hook_state = {"active": False, "pos_slice": (2, 2 + k_tok), "vals": None}

    def _layer_hook(module, h_args, h_kwargs):
        if not hook_state["active"] or hook_state["vals"] is None:
            return None
        hs = h_args[0] if h_args else h_kwargs["hidden_states"]
        hs = hs.clone()
        s0, s1 = hook_state["pos_slice"]
        if hs.shape[1] >= s1:
            hs[:, s0:s1, :] = hook_state["vals"].to(hs.dtype)
        if h_args:
            return (hs,) + tuple(h_args[1:]), h_kwargs
        kw = dict(h_kwargs)
        kw["hidden_states"] = hs
        return h_args, kw

    hook_h = lm.model.layers[inject_layer].register_forward_pre_hook(_layer_hook, with_kwargs=True)

    @torch.no_grad()
    def greedy_gen(emb_in, pref_vec, max_tok, stop_str):
        hook_state["active"] = True
        hook_state["vals"] = pref_vec
        out = lm.model(inputs_embeds=emb_in, use_cache=True)
        hook_state["active"] = False
        hook_state["vals"] = None
        pkv = out.past_key_values
        lh = out.last_hidden_state[:, -1:, :]
        g_ids = []
        for _ in range(max_tok):
            nxt = int(torch.argmax(lm.lm_head(lh[:, 0, :]).float(), dim=-1).item())
            if nxt == EOS_ID:
                break
            g_ids.append(nxt)
            if stop_str and stop_str in tok.decode(g_ids):
                break
            st = lm.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=pkv, use_cache=True)
            pkv = st.past_key_values
            lh = st.last_hidden_state
        return g_ids, tok.decode(g_ids, skip_special_tokens=True)

    # Brain prefixes are computed ONCE, in the intact upstream batch order (bs=16), and cached.
    # The BiGRU reads padded timesteps, so a recording's prefix depends on its batch-mates; swap
    # arms reuse the cached prefix of the source recording so only the pairing changes.
    @torch.no_grad()
    def compute_prefixes():
        prefs = []
        bs = 16
        for a in range(0, N, bs):
            sub_tr = ev_trials[a:a + bs]
            B = len(sub_tr)
            lens = torch.tensor([t["X"].shape[0] for t in sub_tr], dtype=torch.long, device=dev)
            Tm = int(lens.max().item())
            x_pad = torch.zeros(B, Tm, c_in, dtype=torch.float32, device=dev)
            for bi, t in enumerate(sub_tr):
                x = t["X"]
                x_pad[bi, :x.shape[0], :x.shape[1]] = torch.from_numpy(x.astype(np.float32)).to(dev)
            s_ids = torch.tensor([t["session_id"] for t in sub_tr], dtype=torch.long, device=dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub_tr], dtype=torch.bool, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sub_lens, phon_l, char_l, _, kw_l = bb(x_pad, lens, s_ids, is_in)
                pref_b = pr(h, sub_lens, phon_l, char_l)
            prefs.extend([pref_b[bi:bi + 1].clone() for bi in range(B)])
        return prefs

    if args.prefs_file:
        P = torch.load(args.prefs_file, map_location="cpu", weights_only=False)
        P = P["prefs"] if isinstance(P, dict) else P
        assert P.shape[0] == N and P.shape[1] == k_tok, P.shape
        PREFS = [P[i:i + 1].to(dev) for i in range(N)]
    else:
        PREFS = compute_prefixes()

    slot_edit_info = None
    if args.slot_edit != "none":
        calib = [
            "<think>\nPhoneme lattice: W EH R | IH Z | DH AH | T UH R IH S T\nLexical gloss: \"where is the tourist\"\nDecoded thought: Where is the tourist area?\n</think>",
            "<think>\nPhoneme lattice: AY | F IY L | V EH R IY | HH AH NG G R IY\nLexical gloss: \"i feel very hungry\"\nDecoded thought: I feel very hungry.\n</think>",
            "Decoded thought: I need my nurse right here.",
        ]
        side = tok.padding_side
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        with torch.no_grad():
            enc = tok(calib, padding=True, return_tensors="pt").to(dev)
            hs_c = lm.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                            output_hidden_states=True).hidden_states[inject_layer].float()
        tok.padding_side = side
        msk = enc["attention_mask"].bool().clone(); msk[:, 0] = False
        ordv = hs_c[msk]
        mu_o, sd_o = ordv.mean(0), ordv.std(0).clamp_min(1e-3)
        lmu, lsd = pr.l_mu.float(), pr.l_sd.float()
        sink = torch.argsort(lsd, descending=True)[:8]

        def edit_sink(P):
            Q = P.float().clone()
            Q[..., sink] = mu_o[sink] + (Q[..., sink] - lmu[sink]) / lsd[sink] * sd_o[sink]
            return Q

        before = torch.cat([P.float() for P in PREFS], 0)
        if args.slot_edit == "sink8":
            PREFS = [edit_sink(P) for P in PREFS]
            rd = None
        else:
            g = torch.Generator(device="cpu").manual_seed(20261204)
            sset = set(sink.tolist())
            cand = torch.tensor([d for d in range(before.shape[-1]) if d not in sset])
            rd = cand[torch.randperm(len(cand), generator=g)[:8]].to(dev)
            newp = []
            for P in PREFS:
                e = (edit_sink(P) - P.float()).norm(dim=-1, keepdim=True)  # [1,40,1] per-slot change norm
                z = torch.randn(P.shape[0], P.shape[1], 8, generator=g).to(dev)
                z = z / z.norm(dim=-1, keepdim=True) * e
                Q = P.float().clone(); Q[..., rd] += z
                newp.append(Q)
            PREFS = newp
        after = torch.cat([P.float() for P in PREFS], 0)
        frac = lambda X: float((X[..., sink] ** 2).sum() / (X ** 2).sum())
        slot_edit_info = {"mode": args.slot_edit, "sink_dims": sink.tolist(), "rand_dims": None if rd is None else rd.tolist(),
                          "slot_norm_before": round(float(before.norm(dim=-1).mean()), 2),
                          "slot_norm_after": round(float(after.norm(dim=-1).mean()), 2),
                          "ordinary_token_norm": round(float(ordv.norm(dim=-1).mean()), 2),
                          "frac_norm2_in_sink_before": round(frac(before), 3), "frac_norm2_in_sink_after": round(frac(after), 3)}
        core.log(f"[eval_ext slot-edit] {json.dumps(slot_edit_info)}")

    @torch.no_grad()
    def eval_arm(mode, src_idx):
        foil_offset = max(1, N // 2)
        rows = []
        for a in range(0, N, 16):
            B = len(ev_trials[a:a + 16])
            for bi in range(B):
                gi = a + bi
                if mode == "nocot":
                    c_ids, max_tok, stop_s = cue_nocot_ids, 26, "\n"
                else:
                    c_ids, max_tok, stop_s = cue_e2e_ids, 64, "</think>"
                p_pre = 3 + k_tok + len(c_ids)
                emb = torch.zeros(1, p_pre, d_hid, dtype=WEMB.dtype, device=dev)
                emb[0, 0] = BOS.to(WEMB.dtype)
                emb[0, 1] = pr.sep[0].to(WEMB.dtype)
                emb[0, 2:2 + k_tok] = pr.ph.to(WEMB.dtype)
                emb[0, 2 + k_tok] = pr.sep[1].to(WEMB.dtype)
                emb[0, 3 + k_tok:] = WEMB[torch.tensor(c_ids, dtype=torch.long, device=dev)]

                pref_i = PREFS[src_idx[gi]]
                g_ids, raw_txt = greedy_gen(emb, pref_i, max_tok, stop_s)
                if mode == "nocot":
                    dec_s = " ".join(raw_txt.strip().split())
                    ctx_emb = emb[:, :3 + k_tok, :]
                else:
                    _, dec_s = core.parse_cot_output(raw_txt)
                    ctx_emb = (torch.cat([emb, WEMB[torch.tensor(g_ids, dtype=torch.long, device=dev)][None, :, :]], dim=1)
                               if g_ids else emb)

                g_true = sent2gist[ev_trials[gi]["clean_text"]]
                g_foil = sent2gist[ev_trials[(gi + foil_offset) % N]["clean_text"]]
                f2 = sent2gist[ev_trials[(gi + max(2, N // 3)) % N]["clean_text"]]
                f3 = sent2gist[ev_trials[(gi + max(3, (2 * N) // 3)) % N]["clean_text"]]
                pos4 = gi % 4
                opts4 = [g_foil, f2, f3]
                opts4.insert(pos4, g_true)
                # Same 3-prompt padded batch as upstream eval.py, so bf16 numerics match exactly.
                qs = [
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):",
                    f"\nQuestion: Which communicative intent matches the person's thought above?\n(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\nAnswer (A, B, C, or D):",
                ]
                q_es = [WEMB[torch.tensor(tok(q, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev)] for q in qs]
                mql = max(qe.shape[0] for qe in q_es)
                qa_in = torch.zeros(3, ctx_emb.shape[1] + mql, d_hid, dtype=WEMB.dtype, device=dev)
                qa_am = torch.zeros(3, ctx_emb.shape[1] + mql, dtype=torch.long, device=dev)
                Ls = []
                for qi, qe in enumerate(q_es):
                    Li = ctx_emb.shape[1] + qe.shape[0]
                    Ls.append(Li)
                    qa_in[qi, :Li] = torch.cat([ctx_emb[0], qe], dim=0)
                    qa_am[qi, :Li] = 1
                hook_state["active"] = True
                hook_state["vals"] = pref_i.expand(3, -1, -1)
                qa_hs = lm.model(inputs_embeds=qa_in, attention_mask=qa_am, use_cache=False).last_hidden_state
                hook_state["active"] = False
                hook_state["vals"] = None
                lp1 = F.log_softmax(lm.lm_head(qa_hs[0, Ls[0] - 1]).float(), dim=-1)
                lp2 = F.log_softmax(lm.lm_head(qa_hs[1, Ls[1] - 1]).float(), dim=-1)
                lp4 = F.log_softmax(lm.lm_head(qa_hs[2, Ls[2] - 1]).float(), dim=-1)
                sA1 = float(torch.logaddexp(lp1[opt_ids[0][0]], lp1[opt_ids[0][1]]).item())
                sB1 = float(torch.logaddexp(lp1[opt_ids[1][0]], lp1[opt_ids[1][1]]).item())
                sA2 = float(torch.logaddexp(lp2[opt_ids[0][0]], lp2[opt_ids[0][1]]).item())
                sB2 = float(torch.logaddexp(lp2[opt_ids[1][0]], lp2[opt_ids[1][1]]).item())
                margin2 = 0.5 * ((sA1 - sB1) + (sB2 - sA2))
                sc4 = [float(torch.logaddexp(lp4[i1], lp4[i2]).item()) for (i1, i2) in opt_ids]
                pred = int(np.argmax(sc4))
                ref = ev_trials[gi]["clean_text"]
                rows.append({
                    "idx": gi,
                    "recording_from_idx": src_idx[gi],
                    "recording_sentence": ev_trials[src_idx[gi]]["clean_text"],
                    "true_sentence": ref,
                    "decoded": dec_s,
                    "raw_generation": raw_txt,
                    "options": opts4,
                    "answer_pos": pos4,
                    "pred_pos": pred,
                    "option_logprobs": [round(s, 4) for s in sc4],
                    "qa4_correct": bool(pred == pos4),
                    "qa2_margin": margin2,
                    "qa4_correct_text": bool(opts4[pred] == g_true),
                    "n_unique_options": len(set(opts4)),
                    "exact": bool(core.clean_text_for_wer(ref) and core.clean_text_for_wer(ref) == core.clean_text_for_wer(dec_s)),
                })
        refs = [r["true_sentence"] for r in rows]
        hyps = [r["decoded"] for r in rows]
        wer = core.compute_wer(refs, hyps)
        c4 = [r["qa4_correct"] for r in rows]
        ex = [r["exact"] for r in rows]
        summ = {
            "n": len(rows),
            "qa4_hits": int(sum(c4)), "qa4_acc": round(float(np.mean(c4)), 4), "qa4_ci95": boot_ci(c4, args.n_boot),
            "qa4_text_equal_hits": int(sum(r["qa4_correct_text"] for r in rows)),
            "qa4_wilson95": wilson(sum(c4), len(c4)),
            "qa2_acc": round(float(np.mean([r["qa2_margin"] > 0 for r in rows])), 4),
            "exact_hits": int(sum(ex)), "exact_ci95": boot_ci(ex, args.n_boot),
            "wer": wer.get("wer"),
            "n_trials_duplicate_options": int(sum(r["n_unique_options"] < 4 for r in rows)),
            "n_swap_same_sentence": int(sum(r["recording_from_idx"] != r["idx"] and r["recording_sentence"] == r["true_sentence"] for r in rows)),
        }
        return summ, rows

    foil_offs = {max(1, N // 2), max(2, N // 3), max(3, (2 * N) // 3)}
    ident = list(range(N))
    shift = lambda o: [(i + o) % N for i in range(N)]
    perm = derangement(N, 20261203, foil_offs)
    arm_defs = {
        "e2e_cot": ("e2e_cot", ident), "nocot": ("nocot", ident),
        "swap50_e2e_cot": ("e2e_cot", shift(max(1, N // 2))), "swap50_nocot": ("nocot", shift(max(1, N // 2))),
        f"swap{args.neutral_offset}_e2e_cot": ("e2e_cot", shift(args.neutral_offset)),
        f"swap{args.neutral_offset}_nocot": ("nocot", shift(args.neutral_offset)),
        "swapperm_e2e_cot": ("e2e_cot", perm), "swapperm_nocot": ("nocot", perm),
    }
    out = {"checkpoint": os.path.abspath(args.checkpoint), "inject_layer": inject_layer, "n_trials": N,
           "prefs_file": os.path.abspath(args.prefs_file) if args.prefs_file else None,
           "slot_edit": slot_edit_info,
           "arms": {}, "trials": {}}
    try:
        for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
            mode, src = arm_defs[arm]
            summ, rows = eval_arm(mode, src)
            summ["swapped"] = src != ident
            out["arms"][arm] = summ
            out["trials"][arm] = rows
            core.log(f"[eval_ext L{inject_layer}] {arm}: QA4={summ['qa4_hits']}/{summ['n']} CI={summ['qa4_ci95']} "
                     f"exact={summ['exact_hits']} WER={summ['wer']}")
    finally:
        hook_h.remove()
    out["elapsed_minutes"] = round((time.time() - t0) / 60, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("EVAL_EXT_OK", args.out, flush=True)


if __name__ == "__main__":
    main()
