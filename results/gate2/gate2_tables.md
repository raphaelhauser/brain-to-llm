# Gate 2 tables

Unseen = 81 test trials whose sentence is not in training. Sensitivity set excludes the 2 unseen trials whose sentence is in the upstream calibration text.

| condition | unseen meaning [95% CI, %] | p vs 25% | vs brain k=1 (unseen) | vs own swap (unseen) | unseen excl. calib | seen | all 100 | swap unseen / all | zero L18 / mean slots (unseen) | verbatim all / unseen | meaning given exact | val QA acc (const slots) / fit QA acc | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L18 adapter alone | 21/81 [16, 36] | 0.47 | 11 vs 14, p = 0.69 | 1 vs 5, p = 0.22 | 21/79 | 5/19 | 26 | 17 / 22 |  /  |  /  |  |  () /  |  |
| Phase 2 brain k=1 | 18/81 [14, 32] | 0.76 | 0 vs 0, p = 1.0 | 6 vs 5, p = 1.0 | 17/79 | 6/19 | 24 | 19 / 23 |  /  |  /  |  |  () /  |  |
| Exp C clean k=1 + noise 0.5 (seed 0) | 34/81 [31, 53] | 0.00061 | 5 vs 21, p = 0.0025 | 0 vs 18, p = 7.6e-06 | 32/79 | 11/19 | 45 | 16 / 24 |  /  |  /  |  |  () /  |  |
| D0_clean_xattn_joint_s20261204 | 74/81 [85, 96] | 1.3e-36 | 0 vs 56, p = 2.8e-17 | 3 vs 43, p = 4.6e-10 | 72/79 | 19/19 | 93 | 34 / 38 (flag) | 17 / 20 | 49 / 34 | 48/49 | 0.865 (0.258) / 0.958 | 20 |
| D0_clean_xattn_joint_s20261204 [noise0.5_s0] | 46/81 [46, 68] | 1.2e-09 | 6 vs 34, p = 8.4e-06 | 6 vs 24, p = 0.0014 | 46/79 | 12/19 | 58 | 28 / 32 (flag) |  /  | 1 /  | 1/1 |  () /  |  |
| D0_clean_xattn_joint_s20261204 [noise0.5_s1] | 38/81 [36, 58] | 1.6e-05 | 9 vs 29, p = 0.0017 | 11 vs 21, p = 0.11 | 38/79 | 12/19 | 50 | 28 / 32 (flag) |  /  | 0 /  | 0/0 |  () /  |  |
| D0_clean_xattn_joint_s20261204 [noise0.5_s2] | 41/81 [40, 62] | 6.4e-07 | 5 vs 28, p = 6.6e-05 | 7 vs 20, p = 0.019 | 41/79 | 10/19 | 51 | 28 / 32 (flag) |  /  | 2 /  | 1/2 |  () /  |  |
| D1_brain_xattn_trans_s20261204 | 22/81 [17, 37] | 0.37 | 6 vs 10, p = 0.45 | 6 vs 9, p = 0.61 | 21/79 | 7/19 | 29 | 19 / 26 (flag) | 18 / 17 | 7 / 3 | 2/7 | 0.382 (0.247) / 0.309 | 19 |
| D1_brain_xattn_trans_s20261205 | 23/81 [18, 38] | 0.28 | 7 vs 12, p = 0.36 | 1 vs 6, p = 0.12 | 22/79 | 8/19 | 31 | 18 / 26 (flag) | 18 / 20 | 9 / 5 | 3/9 | 0.247 (0.258) / 0.265 | 16 |
| D2_brain_mlp_joint_s20261204 | 23/81 [18, 38] | 0.28 | 16 vs 21, p = 0.51 | 3 vs 6, p = 0.51 | 23/79 | 4/19 | 27 | 20 / 25 | 16 / 15 | 12 / 8 | 3/12 | 0.236 (0.213) / 0.267 | 19 |
| D2_brain_mlp_joint_s20261205 | 59/81 [63, 82] | 2.3e-19 | 2 vs 43, p = 5.9e-11 | 4 vs 36, p = 1.9e-07 | 58/79 | 11/19 | 70 | 27 / 32 (flag) | 16 / 21 | 10 / 7 | 8/10 | 0.719 (0.315) / 0.783 | 20 |
| D2_brain_mlp_joint_s20261206 | 55/81 [58, 78] | 5.8e-16 | 4 vs 41, p = 9.3e-09 | 3 vs 34, p = 1.2e-07 | 54/79 | 14/19 | 69 | 24 / 29 (flag) | 17 / 22 | 18 / 12 | 15/18 | 0.753 (0.258) / 0.796 | 17 |
| D2_brain_mlp_joint_s20261207 | 20/81 [16, 35] | 0.57 | 8 vs 10, p = 0.81 | 9 vs 14, p = 0.4 | 19/79 | 11/19 | 31 | 15 / 21 | 17 / 17 | 15 / 8 | 7/15 | 0.281 (0.191) / 0.34 | 19 |
| D2_brain_mlp_joint_s20261208 | 18/81 [14, 32] | 0.76 | 14 vs 14, p = 1.0 | 14 vs 10, p = 0.54 | 17/79 | 5/19 | 23 | 22 / 29 (flag) | 18 / 18 | 3 / 1 | 0/3 | 0.236 (0.416) / 0.267 | 18 |
| D3_brain_xattn_joint_s20261204 | 15/81 [10, 27] | 0.93 | 13 vs 10, p = 0.68 | 14 vs 5, p = 0.064 | 15/79 | 6/19 | 21 | 24 / 30 (flag) | 17 / 14 | 3 / 2 | 1/3 | 0.236 (0.225) / 0.27 | 20 |
| D3_brain_xattn_joint_s20261205 | 52/81 [54, 74] | 1.2e-13 | 5 vs 39, p = 1.4e-07 | 4 vs 33, p = 1.1e-06 | 50/79 | 14/19 | 66 | 23 / 29 (flag) | 18 / 20 | 5 / 4 | 5/5 | 0.775 (0.202) / 0.814 | 20 |
| D3_brain_xattn_joint_s20261206 | 42/81 [41, 63] | 2e-07 | 4 vs 28, p = 1.9e-05 | 7 vs 20, p = 0.019 | 42/79 | 11/19 | 53 | 29 / 35 (flag) | 21 / 22 | 7 / 5 | 5/7 | 0.607 (0.258) / 0.667 | 20 |
| D3_brain_xattn_joint_s20261207 | 43/81 [42, 64] | 5.9e-08 | 6 vs 31, p = 4.1e-05 | 10 vs 23, p = 0.035 | 42/79 | 11/19 | 54 | 30 / 35 (flag) | 18 / 22 | 3 / 3 | 3/3 | 0.596 (0.281) / 0.588 | 20 |
| D3_brain_xattn_joint_s20261208 | 23/81 [18, 38] | 0.28 | 13 vs 18, p = 0.47 | 2 vs 1, p = 1.0 | 23/79 | 2/19 | 25 | 24 / 27 (flag) | 23 / 22 | 0 / 0 | 0/0 | 0.292 (0.236) / 0.254 | 20 |

## Seeds of the joint brain bridges

Rule fixed before the extra seeds finished: a run counts as trained if its final validation QA accuracy is at least 0.50.

| architecture | seed | val QA acc | trained | unseen /81 | all 100 | swap all |
|---|---|---|---|---|---|---|
| D2 MLP | 20261204 | 0.236 | no | 23 | 27 | 25 |
| D2 MLP | 20261205 | 0.719 | yes | 59 | 70 | 32 |
| D2 MLP | 20261206 | 0.753 | yes | 55 | 69 | 29 |
| D2 MLP | 20261207 | 0.281 | no | 20 | 31 | 21 |
| D2 MLP | 20261208 | 0.236 | no | 18 | 23 | 29 |
| D3 xattn | 20261204 | 0.236 | no | 15 | 21 | 30 |
| D3 xattn | 20261205 | 0.775 | yes | 52 | 66 | 29 |
| D3 xattn | 20261206 | 0.607 | yes | 42 | 53 | 35 |
| D3 xattn | 20261207 | 0.596 | yes | 43 | 54 | 35 |
| D3 xattn | 20261208 | 0.292 | no | 23 | 25 | 27 |

Earlier completed attempts (the job was requeued after this run had finished, and the rerun with the same seed overwrote test_eval.json; only totals out of 100 survive in train_log.jsonl):

| run | val QA acc | trained | all 100 | swap all |
|---|---|---|---|---|
| D3_brain_xattn_joint_s20261206, first attempt | 0.258 | no | 27 | 29 |

| architecture | runs | trained | mean unseen, all seeds | mean unseen, trained runs | mean all 100, all seeds | mean all 100, trained runs |
|---|---|---|---|---|---|---|
| D2 MLP | 5 | 2 | 35.0/81 | 57.0/81 | 44.0 | 69.5 |
| D3 xattn | 5 | 3 | 35.0/81 | 45.7/81 | 43.8 | 57.7 |

## Robustness checks (exp_d_checks.py)

perm24: each trial scored in all 24 option orders, slots fixed. Swaps: 20 random derangements and one recording-length-matched swap. Hard foils: the 3 test gists whose sentences share the most content words with the true one.

| run | identity all / unseen | perm24 mean share true | perm24 majority / all-24 correct | length-matched swap | 20 random swaps: mean [min, max], identity beats | hard foils: identity / swap / length swap (unseen) | shared content words per hard foil |
|---|---|---|---|---|---|---|---|
| D2_brain_mlp_joint_s20261204 | 30 / 26 | 0.27 | 2 / 0 | 27 | 24.5 [18, 32], 18/20 | 23 / 23 / 29 (20 / 18 / 25) | 1.103 |
| D2_brain_mlp_joint_s20261205 | 69 / 58 | 0.66 | 67 / 40 | 21 | 23.9 [18, 30], 20/20 | 53 / 29 / 29 (44 / 24 / 23) | 1.103 |
| D2_brain_mlp_joint_s20261206 | 70 / 56 | 0.69 | 70 / 37 | 23 | 25.1 [20, 37], 20/20 | 54 / 24 / 31 (45 / 19 / 25) | 1.103 |
| D3_brain_xattn_joint_s20261205 | 66 / 52 | 0.65 | 66 / 39 | 26 | 24.4 [18, 33], 20/20 | 47 / 32 / 29 (38 / 24 / 24) | 1.103 |
| D3_brain_xattn_joint_s20261206 | 54 / 42 | 0.55 | 51 / 26 | 34 | 24.9 [18, 29], 20/20 | 37 / 30 / 30 (27 / 23 / 24) | 1.103 |
| D3_brain_xattn_joint_s20261207 | 56 / 45 | 0.53 | 56 / 19 | 27 | 23.9 [19, 34], 20/20 | 39 / 27 / 18 (31 / 19 / 15) | 1.103 |
