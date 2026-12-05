#!/usr/bin/env python3
"""Upstream train_t12.py with one change: the projector's scale calibration.
Derived from thought-transfer (github.com/pioborgelt/thought-transfer, MIT, Copyright (c) 2026 Pio Borgelt). See LICENSE.

Upstream sets l_mu / l_sd from hidden_states[L+1] of three calibration texts, averaging over
every position, including position 0 (Qwen's attention-sink token, whose massive activations
put 97% of l_sd^2 into 8 of 3584 dimensions) and right-padding positions. Each injected slot
vector then carries sink-sized values in those dimensions.

Here l_mu / l_sd are measured at hidden_states[L] (the input of layer L, where the pre-hook
writes), over attention-masked positions 1..end of the same three texts. Everything else
(data, seeds, losses, epochs, selection, saving) is the unmodified upstream code; the fixed
statistics are stored in the checkpoint's projector buffers, so eval_ext.py and
rep_diagnostics.py read them as usual.

Usage: same arguments as train_t12.py, plus UPSTREAM in the environment or --upstream first.
"""
import json
import os
import sys

UP = os.environ.get("UPSTREAM")
if len(sys.argv) > 2 and sys.argv[1] == "--upstream":
    UP = sys.argv[2]
    del sys.argv[1:3]
sys.path.insert(0, os.path.abspath(UP))

import torch  # noqa: E402
import is5_core as core  # noqa: E402
import train_t12  # noqa: E402

LAYER = None
for i, a in enumerate(sys.argv):
    if a == "--layer":
        LAYER = int(sys.argv[i + 1])
    elif a.startswith("--layer="):
        LAYER = int(a.split("=", 1)[1])
LAYER = 18 if LAYER is None else LAYER  # upstream default
CALIB = [
    "<think>\nPhoneme lattice: W EH R | IH Z | DH AH | T UH R IH S T\nLexical gloss: \"where is the tourist\"\nDecoded thought: Where is the tourist area?\n</think>",
    "<think>\nPhoneme lattice: AY | F IY L | V EH R IY | HH AH NG G R IY\nLexical gloss: \"i feel very hungry\"\nDecoded thought: I feel very hungry.\n</think>",
    "Decoded thought: I need my nurse right here.",
]
FIX = {}
_orig_load = core.load_frozen_llm


def _load_and_calibrate(name):
    lm, tok = _orig_load(name)
    side = tok.padding_side
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    with torch.no_grad():
        enc = tok(CALIB, padding=True, return_tensors="pt").to(core.dev)
        hs = lm.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                      output_hidden_states=True).hidden_states[LAYER].float()
        m = enc["attention_mask"].bool().clone()
        m[:, 0] = False
        v = hs[m]
        FIX["mu"] = v.mean(0)
        FIX["sd"] = v.std(0).clamp_min(1e-3)
    tok.padding_side = side
    s = FIX["sd"]
    top = torch.argsort(s, descending=True)[:8]
    core.log("[fixed calib] " + json.dumps({
        "layer": LAYER, "n_positions": int(v.shape[0]), "l_mu_norm": round(float(FIX["mu"].norm()), 2),
        "l_sd_median": round(float(s.median()), 3), "l_sd_top8": [round(float(s[i]), 2) for i in top],
        "frac_l_sd2_in_top8": round(float((s[top] ** 2).sum() / (s ** 2).sum()), 3),
        "native_token_norm_mean": round(float(v.norm(dim=-1).mean()), 2)}))
    return lm, tok


_OrigProj = core.LayerProjectorV5


class FixedCalibProjector(_OrigProj):
    def __init__(self, d_lat, d_hid, emb_std, l_mu, l_sd, *a, **kw):
        if FIX:
            l_mu, l_sd = FIX["mu"].to(l_mu.device), FIX["sd"].to(l_sd.device)
        super().__init__(d_lat, d_hid, emb_std, l_mu, l_sd, *a, **kw)


core.load_frozen_llm = _load_and_calibrate
core.LayerProjectorV5 = FixedCalibProjector

if __name__ == "__main__":
    train_t12.main()
    assert FIX, "calibration hook never ran"
