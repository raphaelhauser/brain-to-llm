#!/usr/bin/env python3
"""Experiment A: does keeping the brain slots visible during QA spoil early-layer adapters?

For one checkpoint, per test trial (identity pairing and the foil-free derangement swap):
  1. Generate the CoT transcript exactly as eval_ext.py (hard greedy, brain slots injected).
  2. Score the 4-way question after that transcript under
       standard  slots visible to every token (eval_ext.py behaviour)
       kvmask    question tokens may not attend to the 40 slot positions (the transcript
                 keeps the keys and values it computed with the slots visible)
       postmask  the closing separator and every later token (cue, transcript, question)
                 may not attend to the slots, so the transcript is re-read without them
       replay    fresh text-only context [BOS, cue, transcript tokens, question], no slots
  3. On the identity arm, log per-layer attention mass from the 4-way answer position onto
     the slots, the transcript, the four option texts and BOS, and the residual norm at that
     position for layers 0..28, under standard and kvmask.

The standard condition must reproduce the checkpoint's evalext.json; agreement is logged.
Output: one JSON with per-trial rows and diagnostics (summaries are made by gate1_report.py).
"""
import argparse
import json
import os
import time

import torch

from b2l_harness import Harness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--evalext", help="evalext.json of this checkpoint, for the reproduction check")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first n trials only")
    a = ap.parse_args()
    t0 = time.time()
    H = Harness(a.checkpoint, a.upstream, a.data_dir)
    prefs = H.brain_prefixes()
    ref = json.load(open(a.evalext))["trials"] if a.evalext else None
    W = H.WEMB
    n = a.limit or H.N
    out = {"label": a.label, "checkpoint": os.path.abspath(a.checkpoint), "inject_layer": H.inject_layer,
           "n_trials": n, "arms": {}}
    for arm, src, ref_arm in (("ident", H.ident, "e2e_cot"), ("swapperm", H.perm, "swapperm_e2e_cot")):
        rows = []
        for gi in range(n):
            vals = prefs[src[gi]]
            emb = H.prefix_emb("e2e_cot")
            g, raw = H.greedy(emb, vals, "e2e_cot")
            dec = H.decoded_sentence(raw, "e2e_cot")
            g_t = torch.tensor(g, dtype=torch.long, device=H.dev)
            ctx = torch.cat([emb, W[g_t][None]], 1) if g else emb
            diag = {"cot_span": (emb.shape[1], ctx.shape[1])} if arm == "ident" else None
            r, opts4, pos4 = H.qa(ctx, vals, gi, modes=("none", "qa", "post"), diag=diag)
            tctx = H.text_prefix_emb("e2e_cot")
            tctx = torch.cat([tctx, W[g_t][None]], 1) if g else tctx
            rr, _, _ = H.qa(tctx, None, gi, modes=("none",))
            row = {"idx": gi, "src": src[gi], "true_sentence": H.ev[gi]["clean_text"], "raw_generation": raw,
                   "decoded": dec, "exact": H.is_exact(gi, dec), "answer_pos": pos4, "n_gen_tokens": len(g),
                   "standard": r["none"], "kvmask": r["qa"], "postmask": r["post"], "replay": rr["none"]}
            if ref is not None:
                e = ref[ref_arm][gi]
                row["ref_same_generation"] = e["raw_generation"] == raw
                row["ref_same_qa4"] = e["qa4_correct"] == r["none"]["qa4_correct"]
                row["ref_logprob_maxdiff"] = max(abs(x - y) for x, y in zip(e["option_logprobs"], r["none"]["option_logprobs"]))
            rows.append(row)
            if gi % 20 == 0:
                print(json.dumps({"arm": arm, "gi": gi, "exact": row["exact"],
                                  **{c: row[c]["qa4_correct"] for c in ("standard", "kvmask", "postmask", "replay")},
                                  "min": round((time.time() - t0) / 60, 1)}), flush=True)
        summ = {c: sum(r[c]["qa4_correct"] for r in rows) for c in ("standard", "kvmask", "postmask", "replay")}
        summ.update({f"{c}_text": sum(r[c]["qa4_correct_text"] for r in rows) for c in ("standard", "kvmask", "postmask", "replay")})
        summ["exact"] = sum(r["exact"] for r in rows)
        if ref is not None:
            summ["ref_same_generation"] = sum(r["ref_same_generation"] for r in rows)
            summ["ref_same_qa4"] = sum(r["ref_same_qa4"] for r in rows)
            summ["ref_logprob_maxdiff"] = max(r["ref_logprob_maxdiff"] for r in rows)
        print("SUMMARY", arm, json.dumps(summ), flush=True)
        out["arms"][arm] = {"summary": summ, "trials": rows}
    out["minutes"] = round((time.time() - t0) / 60, 2)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print("EXP_A_OK", a.out, flush=True)


if __name__ == "__main__":
    main()
