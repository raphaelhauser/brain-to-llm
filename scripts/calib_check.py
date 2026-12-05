#!/usr/bin/env python3
"""Inspect the projector's stored scale calibration (l_mu, l_sd) per checkpoint: how much of
l_sd^2 and l_mu^2 sits in the few largest dimensions. Usage: calib_check.py <ckpt> [<ckpt> ...]"""
import sys, json, torch
out = {}
for p in sys.argv[1:]:
    sd = torch.load(p, map_location="cpu", weights_only=False)
    L = sd["config"]["inject_layer"]; pr = sd["proj"]
    mu, s = pr["l_mu"].float(), pr["l_sd"].float()
    top = torch.argsort(s, descending=True)[:8]
    out[p] = {"layer": L, "l_sd_median": round(float(s.median()), 3), "l_sd_top8": [(int(i), round(float(s[i]), 1)) for i in top],
              "frac_l_sd2_in_top8": round(float((s[top] ** 2).sum() / (s ** 2).sum()), 3),
              "l_mu_norm": round(float(mu.norm()), 1), "frac_l_mu2_in_top8_by_sd": round(float((mu[top] ** 2).sum() / (mu ** 2).sum()), 3),
              "gain": round(float(pr["gain"]), 3)}
print(json.dumps(out, indent=1))
