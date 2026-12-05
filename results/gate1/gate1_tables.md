# Gate 1 tables

## Experiment A: slot masking during QA

Meaning (4-way) hits under each condition. Columns per condition: all 100 trials [95% CI], exact-transcript trials k/n, unseen-sentence trials k/n. Swap = foil-free derangement swap, all 100.

| checkpoint | exact | standard all | standard exact | standard unseen | standard swap | kvmask all | kvmask exact | kvmask unseen | kvmask swap | postmask all | postmask exact | postmask unseen | postmask swap | replay all | replay exact | replay unseen | replay swap | kvmask vs standard, exact trials | replay vs standard, exact trials |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fc_L10_s1 | 33 | 28 [19, 37] | 8/33 | 26/81 | 27 (flag) | 52 [42, 62] | 25/33 | 41/81 | 27 (flag) | 71 [62, 80] | 32/33 | 54/81 | 30 (flag) | 68 [59, 77] | 31/33 | 52/81 | 28 (flag) | 4 vs 21, p = 0.00091 | 0 vs 23, p = 2.4e-07 |
| fc_L10_s2 | 29 | 29 [20, 38] | 6/29 | 23/81 | 28 (flag) | 62 [53, 71] | 24/29 | 48/81 | 24 | 73 [64, 81] | 29/29 | 57/81 | 27 (flag) | 74 [65, 82] | 27/29 | 59/81 | 31 (flag) | 1 vs 19, p = 4e-05 | 1 vs 22, p = 5.7e-06 |
| fc_L6_s2 | 23 | 31 [22, 40] | 7/23 | 25/81 | 26 (flag) | 56 [46, 66] | 19/23 | 41/81 | 30 (flag) | 64 [54, 73] | 23/23 | 48/81 | 25 | 64 [54, 73] | 22/23 | 48/81 | 22 | 0 vs 12, p = 0.00049 | 0 vs 15, p = 6.1e-05 |
| fc_L6_s5 | 37 | 31 [22, 40] | 14/37 | 24/81 | 22 | 45 [35, 55] | 23/37 | 37/81 | 22 | 70 [61, 79] | 37/37 | 57/81 | 29 (flag) | 72 [63, 81] | 37/37 | 59/81 | 31 (flag) | 6 vs 15, p = 0.078 | 0 vs 23, p = 2.4e-07 |
| fc_L6_s3 | 38 | 70 [61, 79] | 35/38 | 54/81 | 30 (flag) | 72 [63, 81] | 36/38 | 57/81 | 27 (flag) | 71 [62, 80] | 38/38 | 55/81 | 23 | 74 [65, 82] | 38/38 | 58/81 | 25 | 1 vs 2, p = 1.0 | 0 vs 3, p = 0.25 |
| fc_L18_s1 | 30 | 62 [52, 71] | 29/30 | 45/81 | 25 | 64 [54, 73] | 29/30 | 47/81 | 25 | 67 [58, 76] | 30/30 | 50/81 | 27 (flag) | 64 [54, 73] | 28/30 | 49/81 | 25 | 0 vs 0, p = 1.0 | 2 vs 1, p = 1.0 |
| release_L18 | 20 | 63 [53, 72] | 20/20 | 48/81 | 31 (flag) | 59 [49, 69] | 20/20 | 46/81 | 27 (flag) | 62 [52, 71] | 20/20 | 48/81 | 22 | 65 [55, 74] | 20/20 | 50/81 | 22 | 0 vs 0, p = 1.0 | 0 vs 0, p = 1.0 |

Layer-averaged attention mass from the 4-way answer position, exact-transcript trials (standard condition): slots / transcript / options / BOS.

| checkpoint | slots | transcript | options | BOS | max slot mass (layer) |
|---|---|---|---|---|---|
| fc_L10_s1 | 0.408 | 0.054 | 0.047 | 0.000 | 0.708 (14) |
| fc_L10_s2 | 0.413 | 0.055 | 0.051 | 0.000 | 0.758 (14) |
| fc_L6_s2 | 0.267 | 0.094 | 0.070 | 0.000 | 0.694 (5) |
| fc_L6_s5 | 0.283 | 0.078 | 0.068 | 0.000 | 0.706 (4) |
| fc_L6_s3 | 0.113 | 0.066 | 0.039 | 0.000 | 0.236 (27) |
| fc_L18_s1 | 0.126 | 0.051 | 0.033 | 0.000 | 0.239 (18) |
| release_L18 | 0.426 | 0.055 | 0.036 | 0.000 | 0.696 (5) |

## Experiment B: soft-token CoT

Per variant: meaning hits with slots visible [95% CI] / with question masked from slots, swapped control (slots visible), verbatim exact of the argmax trajectory, mean steps, trajectories reaching </think>, mean cos(e_t, E_argmax), mean norm ratio, mean entropy of the feeding distribution. Unseen = 81-trial subset, slots visible.

### release_L18

| variant | meaning, visible | meaning, masked | unseen | swap | verbatim | steps | stopped | cos | norm ratio | entropy |
|---|---|---|---|---|---|---|---|---|---|---|
| tau0 | 60 [50, 69] | 55 | 46/81 | 29 (flag) | 21 | 29.33 | 98 | 1.000 | 1.000 | 0.00 |
| tau0.1 | 58 [48, 68] (vs tau0 p = 0.5) | 58 | 44/81 | 28 (flag) | 22 | 29.21 | 99 | 0.991 | 0.977 | 0.08 |
| tau0.25 | 58 [48, 68] (vs tau0 p = 0.69) | 56 | 45/81 | 28 (flag) | 21 | 29.43 | 99 | 0.978 | 0.941 | 0.23 |
| tau0.5 | 56 [46, 66] (vs tau0 p = 0.42) | 56 | 44/81 | 29 (flag) | 17 | 31.33 | 96 | 0.950 | 0.869 | 0.56 |
| tau0.75 | 45 [35, 55] (vs tau0 p = 0.0059) | 47 | 36/81 | 27 (flag) | 9 | 35.17 | 82 | 0.907 | 0.773 | 1.06 |
| tau1 | 43 [33, 53] (vs tau0 p = 0.0046) | 47 | 35/81 | 25 | 6 | 43.11 | 63 | 0.832 | 0.656 | 1.77 |
| tau1.25 | 28 [20, 37] (vs tau0 p = 1.8e-06) | 36 | 24/81 | 33 (flag) | 3 | 53.94 | 29 | 0.738 | 0.533 | 2.79 |
| tau1.5 | 24 [16, 33] (vs tau0 p = 4.4e-08) | 23 | 20/81 | 31 (flag) | 0 | 61.71 | 8 | 0.643 | 0.437 | 4.07 |
| tau2 | 25 [17, 34] (vs tau0 p = 3.6e-07) | 23 | 20/81 | 24 | 0 | 64.0 | 0 | 0.508 | 0.218 | 8.39 |
| tau0.1_nm | 57 [47, 67] (vs tau0 p = 0.45) | 59 | 44/81 | 29 (flag) | 22 | 29.13 | 99 | 0.990 | 1.000 | 0.08 |
| tau0.25_nm | 58 [48, 68] (vs tau0 p = 0.69) | 60 | 45/81 | 27 (flag) | 18 | 29.54 | 99 | 0.978 | 1.000 | 0.23 |
| tau0.5_nm | 52 [42, 62] (vs tau0 p = 0.12) | 54 | 43/81 | 28 (flag) | 19 | 30.87 | 96 | 0.949 | 1.000 | 0.57 |
| tau0.75_nm | 48 [38, 58] (vs tau0 p = 0.036) | 51 | 37/81 | 29 (flag) | 10 | 35.34 | 80 | 0.907 | 1.000 | 1.05 |
| tau1_nm | 35 [26, 44] (vs tau0 p = 1.1e-05) | 44 | 29/81 | 29 (flag) | 6 | 41.62 | 65 | 0.833 | 1.000 | 1.76 |
| tau1.25_nm | 26 [18, 35] (vs tau0 p = 5.7e-08) | 33 | 23/81 | 26 (flag) | 1 | 53.34 | 36 | 0.735 | 1.000 | 2.80 |
| tau1.5_nm | 23 [15, 32] (vs tau0 p = 2.5e-08) | 25 | 19/81 | 25 | 0 | 62.61 | 6 | 0.642 | 1.000 | 4.14 |
| tau2_nm | 26 [18, 35] (vs tau0 p = 2e-06) | 26 | 20/81 | 25 | 0 | 64.0 | 0 | 0.500 | 1.000 | 8.35 |
| top2_tau1 | 55 [45, 65] (vs tau0 p = 0.33) | 56 | 43/81 | 29 (flag) | 16 | 30.2 | 97 | 0.941 | 0.886 | 0.36 |
| top5_tau1 | 49 [39, 59] (vs tau0 p = 0.035) | 52 | 40/81 | 30 (flag) | 7 | 34.85 | 87 | 0.895 | 0.775 | 0.84 |
| top10_tau1 | 43 [33, 53] (vs tau0 p = 0.00091) | 47 | 36/81 | 27 (flag) | 7 | 38.57 | 73 | 0.867 | 0.714 | 1.22 |
| top50_tau1 | 38 [29, 48] (vs tau0 p = 0.0002) | 39 | 31/81 | 24 | 5 | 43.15 | 63 | 0.831 | 0.658 | 1.69 |
| top2_tau1_nm | 52 [42, 62] (vs tau0 p = 0.13) | 54 | 40/81 | 32 (flag) | 17 | 30.18 | 98 | 0.940 | 1.000 | 0.36 |
| top5_tau1_nm | 49 [39, 59] (vs tau0 p = 0.052) | 55 | 39/81 | 30 (flag) | 13 | 34.99 | 85 | 0.897 | 1.000 | 0.84 |
| top10_tau1_nm | 46 [36, 56] (vs tau0 p = 0.016) | 49 | 38/81 | 25 | 5 | 37.9 | 75 | 0.867 | 1.000 | 1.21 |
| top50_tau1_nm | 39 [30, 49] (vs tau0 p = 0.00075) | 43 | 30/81 | 26 (flag) | 6 | 41.88 | 63 | 0.832 | 1.000 | 1.67 |

### up_L18_s1

| variant | meaning, visible | meaning, masked | unseen | swap | verbatim | steps | stopped | cos | norm ratio | entropy |
|---|---|---|---|---|---|---|---|---|---|---|
| tau0 | 66 [57, 75] | 55 | 53/81 | 22 | 22 | 27.04 | 100 | 1.000 | 1.000 | 0.00 |
| tau0.1 | 68 [59, 77] (vs tau0 p = 0.69) | 55 | 54/81 | 23 | 28 | 27.4 | 100 | 0.993 | 0.984 | 0.06 |
| tau0.25 | 63 [53, 72] (vs tau0 p = 0.51) | 58 | 50/81 | 22 | 24 | 27.42 | 100 | 0.985 | 0.958 | 0.16 |
| tau0.5 | 63 [53, 72] (vs tau0 p = 0.55) | 57 | 50/81 | 23 | 23 | 27.65 | 100 | 0.964 | 0.902 | 0.41 |
| tau0.75 | 52 [42, 61] (vs tau0 p = 0.0066) | 50 | 40/81 | 23 | 19 | 30.71 | 98 | 0.927 | 0.822 | 0.82 |
| tau1 | 49 [39, 58] (vs tau0 p = 0.0033) | 44 | 40/81 | 22 | 9 | 34.87 | 79 | 0.851 | 0.703 | 1.53 |
| tau1.25 | 35 [26, 44] (vs tau0 p = 7.8e-07) | 32 | 29/81 | 22 | 5 | 42.45 | 61 | 0.766 | 0.577 | 2.56 |
| tau1.5 | 22 [14, 30] (vs tau0 p = 3.7e-11) | 25 | 18/81 | 29 (flag) | 0 | 56.16 | 23 | 0.669 | 0.442 | 4.15 |
| tau2 | 30 [21, 39] (vs tau0 p = 3.2e-06) | 26 | 25/81 | 22 | 0 | 63.4 | 0 | 0.524 | 0.232 | 8.13 |
| tau0.1_nm | 66 [57, 75] (vs tau0 p = 1.0) | 57 | 52/81 | 25 | 25 | 26.95 | 100 | 0.993 | 1.000 | 0.06 |
| tau0.25_nm | 65 [55, 74] (vs tau0 p = 1.0) | 54 | 52/81 | 24 | 25 | 27.08 | 100 | 0.984 | 1.000 | 0.17 |
| tau0.5_nm | 60 [50, 70] (vs tau0 p = 0.18) | 54 | 48/81 | 24 | 21 | 27.6 | 100 | 0.965 | 1.000 | 0.41 |
| tau0.75_nm | 59 [49, 68] (vs tau0 p = 0.19) | 53 | 48/81 | 22 | 19 | 30.61 | 97 | 0.924 | 1.000 | 0.83 |
| tau1_nm | 47 [37, 56] (vs tau0 p = 0.00055) | 41 | 37/81 | 21 | 11 | 35.14 | 75 | 0.855 | 1.000 | 1.51 |
| tau1.25_nm | 39 [30, 48] (vs tau0 p = 9.8e-05) | 36 | 34/81 | 24 | 5 | 41.72 | 68 | 0.769 | 1.000 | 2.57 |
| tau1.5_nm | 31 [22, 40] (vs tau0 p = 6.9e-07) | 24 | 25/81 | 27 (flag) | 0 | 54.94 | 24 | 0.668 | 1.000 | 4.22 |
| tau2_nm | 23 [15, 32] (vs tau0 p = 1.8e-08) | 20 | 18/81 | 25 | 0 | 63.41 | 0 | 0.519 | 1.000 | 8.17 |
| top2_tau1 | 60 [50, 69] (vs tau0 p = 0.18) | 57 | 47/81 | 23 | 25 | 27.54 | 100 | 0.956 | 0.905 | 0.30 |
| top5_tau1 | 59 [49, 68] (vs tau0 p = 0.17) | 55 | 45/81 | 22 | 21 | 29.58 | 99 | 0.922 | 0.820 | 0.68 |
| top10_tau1 | 52 [42, 62] (vs tau0 p = 0.013) | 50 | 41/81 | 25 | 13 | 32.67 | 87 | 0.879 | 0.753 | 1.05 |
| top50_tau1 | 47 [37, 57] (vs tau0 p = 0.00055) | 45 | 38/81 | 27 (flag) | 10 | 35.04 | 81 | 0.855 | 0.711 | 1.42 |
| top2_tau1_nm | 59 [49, 68] (vs tau0 p = 0.14) | 55 | 46/81 | 19 | 25 | 27.43 | 100 | 0.956 | 1.000 | 0.30 |
| top5_tau1_nm | 61 [51, 70] (vs tau0 p = 0.36) | 54 | 48/81 | 21 | 18 | 29.64 | 98 | 0.923 | 1.000 | 0.68 |
| top10_tau1_nm | 51 [41, 61] (vs tau0 p = 0.0081) | 46 | 39/81 | 27 (flag) | 16 | 32.66 | 89 | 0.886 | 1.000 | 1.02 |
| top50_tau1_nm | 50 [40, 60] (vs tau0 p = 0.007) | 45 | 39/81 | 26 (flag) | 10 | 35.08 | 79 | 0.855 | 1.000 | 1.41 |

## Experiment C: verbatim-matched noise curve (clean bridges)

Noise SD vector: mean 4.36, median 3.62, 78% of its variance in 8 dimensions. Procrustes residual SD (held-out trial means): mean 0.56 (unrotated 0.43, fit 0.56). Values are means over noise seeds (range in brackets).

| bridge | noise | no-CoT verbatim | no-CoT meaning | swapped | n seeds |
|---|---|---|---|---|---|
| clean_k0 | alpha 0 | 94.0 [94, 94] | 71.0 [71, 71] | 27.0 (flag) | 1 |
| clean_k0 | alpha 0.1 | 92.7 [91, 94] | 69.0 [68, 70] | 25.0 | 3 |
| clean_k0 | alpha 0.2 | 89.0 [87, 91] | 63.7 [61, 68] | 27.0 (flag) | 3 |
| clean_k0 | alpha 0.3 | 78.0 [72, 83] | 57.7 [54, 60] | 27.0 (flag) | 3 |
| clean_k0 | alpha 0.4 | 53.7 [50, 61] | 47.0 [43, 49] | 24.7 | 3 |
| clean_k0 | alpha 0.5 | 35.3 [35, 36] | 39.0 [38, 40] | 25.3 (flag) | 3 |
| clean_k0 | alpha 0.6 | 22.0 [18, 26] | 34.3 [32, 37] | 25.0 | 3 |
| clean_k0 | alpha 0.75 | 7.0 [5, 9] | 32.7 [29, 36] | 27.0 (flag) | 3 |
| clean_k0 | alpha 1 | 0.7 [0, 1] | 27.7 [25, 31] | 22.7 | 3 |
| clean_k0 | nosink 0.5 | 83.7 [81, 87] | 59.7 [58, 63] | 25.3 (flag) | 3 |
| clean_k0 | nosink 1 | 19.7 [19, 20] | 36.3 [33, 40] | 24.3 | 3 |
| clean_k0 | procrustes 1 | 92.7 [91, 94] | 69.0 [69, 69] | 26.0 (flag) | 3 |
| clean_k1 | alpha 0 | 93.0 [93, 93] | 87.0 [87, 87] | 27.0 (flag) | 1 |
| clean_k1 | alpha 0.1 | 93.0 [92, 94] | 84.7 [84, 85] | 28.0 (flag) | 3 |
| clean_k1 | alpha 0.2 | 86.0 [84, 88] | 76.7 [75, 78] | 29.3 (flag) | 3 |
| clean_k1 | alpha 0.3 | 59.0 [58, 60] | 66.7 [66, 67] | 26.3 (flag) | 3 |
| clean_k1 | alpha 0.4 | 33.3 [32, 35] | 54.7 [53, 57] | 23.0 | 3 |
| clean_k1 | alpha 0.5 | 15.0 [13, 18] | 45.0 [45, 45] | 25.3 (flag) | 3 |
| clean_k1 | alpha 0.6 | 5.7 [0, 11] | 37.0 [33, 41] | 24.7 | 3 |
| clean_k1 | alpha 0.75 | 2.3 [1, 3] | 30.0 [28, 32] | 26.0 (flag) | 3 |
| clean_k1 | alpha 1 | 1.3 [1, 2] | 25.7 [25, 27] | 26.0 (flag) | 3 |
| clean_k1 | nosink 0.5 | 64.0 [62, 68] | 67.0 [64, 69] | 27.7 (flag) | 3 |
| clean_k1 | nosink 1 | 4.7 [3, 6] | 32.7 [29, 38] | 25.7 (flag) | 3 |
| clean_k1 | procrustes 1 | 93.3 [93, 94] | 83.3 [81, 85] | 30.0 (flag) | 3 |

Interpolated no-CoT meaning on each alpha curve where its verbatim accuracy equals the brain range:

- clean_k0: verbatim 23: alpha 0.59, meaning 34.7; verbatim 15: alpha 0.67, meaning 33.6
- clean_k1: verbatim 23: alpha 0.46, meaning 49.2; verbatim 15: alpha 0.50, meaning 45.0
- brain operating points (verbatim, meaning): brain, release L18 adapter (23, 26), brain, k = 0 bridge (15, 26), brain, k = 1 loop (15, 24)

