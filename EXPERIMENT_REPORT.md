# Does brain-to-LLM merging need a discrete language bottleneck?

Report of December 5, 2026. One training seed per condition unless more seeds are listed. All numbers are hits out of the 100 held-out T12 imagined-speech test trials, with 95% bootstrap intervals over trials where given. Chance on the 4-way meaning question is 25.

## Summary

The question is whether a frozen LLM can use brain-decoded meaning without first writing it out as text. When the reader of the brain-conditioned slots is trained only to transcribe, it cannot. A bridge trained on gist questions can, with scores in the range of the written-transcript path, but that training succeeds in fewer than half of the runs.

The released thought-transfer adapter reproduces on our hardware, and a retrain at layer 18 matches it. Its meaning questions succeed only when Qwen first writes the decoded sentence (chain of thought, CoT): 63 of 100 with CoT, 26 without. The audit found two upstream bugs. The swapped-recording control shares its offset with the first wrong option, so it scores below chance by construction (15, against 31 for a clean derangement). The projector's scale calibration is dominated by Qwen's attention-sink position, which inflates slot norms and hurts early injection layers most ([UPSTREAM_BUG_NOTE.md](UPSTREAM_BUG_NOTE.md)).

With transcription-only training, no-CoT meaning stays at chance at every injection depth (layers 2 to 26, upstream and corrected calibration, five seeds at corrected layer 6) and for every continuous loop that feeds late slot states back into layer 0. Three experiments without retraining explain why (Gate 1). First, early-layer adapters that transcribe well still answer wrongly because the slots stay in context and disturb the question. Removing the slots after the transcript lifts corrected layers 6 and 10 from about 30 to 64 to 74. Second, the transcript need not be discrete, but it must stay close to single tokens. Feeding back Qwen's own soft distribution loses 17 points through drift. Third, brain slots are worse than Gaussian noise of matched damage: they let Qwen produce the words but not their meaning. The Phase 2 noise control seemed to tie the no-CoT failure to the noise level of the brain signal. Gate 1 shows that this control mostly measured the sink-scale mismatch.

Gate 2 trains a bridge on the slot states with a meaning loss on questions about training-only sentences, with Qwen and the adapter frozen. Five of eleven completed runs meet the pre-registered training rule. Those runs answer 42 to 59 of 81 questions about sentences never seen in training without any written transcript (chance 20, Phase 2 transcription-only loop 18, Gate 2 transcription-only bridge 22 and 23). Over all 100 trials they score 53 to 70, against 63 for the CoT path (48 of 81 unseen). The paired tests find no corrected difference, which does not establish equivalence, and the bridges practiced four-way selection on descriptions in the style of the test gists while the CoT adapter was trained only to transcribe. All five trained runs pass option reordering, 20 random swaps and a length-matched swap. Foils that share content words with the true sentence lower accuracy, and the matched recording still helps in four of the five. The other runs stay at chance, and the same seed produced both outcomes once.

So for this participant and this task, a discrete language bottleneck is not required: a bridge trained on gist questions selects the gist of unseen sentences without writing a transcript, while every transcription-only reader we tested stays near chance on that task. Gate 1 adds that even the transcript path tolerates a continuous rollout if it stays close to single tokens. A reliable training recipe, an adapter trained end to end for meaning, and other participants and datasets remain open.

## Phase 0: audit and reproduction

Data came from the Hugging Face mirror of the Kunz et al. (2025) Dryad deposit, pinned to one commit with per-file checksums. The Dryad API needs an account token, so a byte-level check against the Dryad archives is still open. The model is Qwen2.5-7B-Instruct at revision a09a354, frozen in bf16, with PyTorch 2.6 and CUDA 12.4.

Training uses 1000 trials from five T12 files, and the test set is 100 imagined-speech trials (98 unique sentences). Validation is every 10th training trial, so no test trial enters training or model selection. 19 test trials have a sentence that also occurs in training. Verbatim decoding is much easier on those (8 of 19 exact without CoT for the release, against 15 of 81 for the others), so we report unseen-sentence counts next to totals.

| Condition (out of 100) | Published release | Reproduced release | Retrain, L18 |
|---|---|---|---|
| Verbatim exact, CoT | 20 | 20 | 27 |
| 4-way meaning, CoT | 60 | 63 [53, 72] | 64 [55, 73] |
| 4-way meaning, no CoT | 25 | 26 [18, 35] | 26 [18, 35] |
| Swapped recording, CoT (upstream offset N/2) | 13 | 15 | 13 |
| Swapped recording, CoT (random derangement) | not reported | 31 [22, 40] | 20 [12, 28] |
| Swapped recording, no CoT (random derangement) | not reported | 22 | 26 |

The upstream-offset row comes from upstream eval.py. Our eval_ext.py, which computes each trial's slots once in the upstream batch order (point 4 below), gives 14 for the release on that control. The retrain took 33 minutes on one A100 40 GB, in line with the 35 minutes the upstream README gives. Evaluation of one checkpoint takes about 3 minutes.

The audit found six issues that matter for interpretation.

1. The upstream swapped control pairs trial i with trial i + 50. Offset 50 is also the offset of the first foil option, so the swapped decode usually matches a foil and the score falls below chance (13). We add a seeded derangement that avoids all foil offsets. On it, the release scores 31 with CoT, which is above 25 and flagged, but its interval includes chance.
2. The no-CoT meaning question is never trained. Only transcription targets are trained, so no-CoT accuracy measures whether question tokens can read the slots without help.
3. The projector's scale calibration (l_mu, l_sd) is measured at hidden_states[L+1], one layer after the injection site hidden_states[L]. It is also averaged over all positions, including position 0. Qwen's position 0 is an attention sink with massive activations, so 97% of l_sd squared lies in 8 of 3584 dimensions (l_sd up to 1560 against a median of 1.2). Injected slot vectors have mean norm 161 at layer 18 against 81 for Qwen's own sentence tokens, and 256 against 34 at layer 6.
4. The BiGRU encoder reads padded time steps, so a trial's slot vectors depend on its batch-mates. We compute each test trial's slots once, in the upstream batch order, and reuse them for every swap.
5. An earlier real-brain layer sweep ships with the upstream repository (is6_summary.json in its results folder, older pipeline). Its no-CoT numbers are at chance at every layer.
6. The upstream clean-text oracle injects Qwen's own text states. Its CoT condition writes the true sentence into the prompt, so CoT oracle accuracy is close to trivial.

## Phase 1: injection depth

The sweep over layers 2, 6, 10, 14, 18, 22 and 26 uses the unchanged upstream recipe (Figure 1a, [figures/fig1_depth_tradeoff_upstream_calib.png](figures/fig1_depth_tradeoff_upstream_calib.png), and Figure 3a for alignment, [figures/fig3_alignment_upstream_calib.png](figures/fig3_alignment_upstream_calib.png)). All seven layers are done. CKA is linear CKA between the trial-wise mean of the 40 injected vectors and Qwen's own mean state of the true sentence at hidden_states[L], with the 95th percentile of a 1000-permutation null in brackets.

| Layer | Verbatim, CoT (unseen) | 4-way, CoT | 4-way, no CoT | Swapped (derangement), CoT / no CoT | CKA (null) | Sentence retrieval, top 1 |
|---|---|---|---|---|---|---|
| 2 | 11 (6) | 46 [36, 56] | 31 [22, 40] | 22 / 28 | 0.40 (0.13) | 8% |
| 6 | 3 (2) | 31 [22, 40] | 25 | 29 / 26 | 0.27 (0.11) | 5% |
| 10 | 4 (2) | 37 [28, 47] | 27 | 27 / 29 | 0.37 (0.13) | 10% |
| 14 | 12 (6) | 50 [40, 60] | 26 | 28 / 26 | 0.38 (0.14) | 6% |
| 18 | 27 (16) | 64 [55, 73] | 26 | 20 / 26 | 0.33 (0.14) | 6% |
| 22 | 32 (21) | 73 [64, 82] | 27 [18, 36] | 27 / 21 | 0.38 (0.14) | 9% |
| 26 | 17 (10) | 57 [47, 67] | 29 [20, 38] | 30 / 31 | 0.37 (0.14) | 8% |

CoT meaning rises with depth from layer 6 onward, peaks at layer 22 (73, against 64 and 57 for the two layer-18 seeds, paired p = 0.12 against the first) and falls at layer 26 (57). Layer 26's swapped controls (30 with CoT, 31 without) are above 25 and flagged, with intervals that include chance. A second training seed at layer 18 (20261125) gives verbatim 13, CoT meaning 57, no-CoT 29, and a swapped CoT control of 35, above 25 and flagged. Seed-to-seed spread at one layer is therefore about 10 points on CoT meaning and 14 on verbatim decoding, as large as most differences between neighboring layers. Only the large gaps are firm. Layer 6 is worse than layer 18 on CoT meaning (paired exact McNemar test: layer 18 alone correct on 42 trials, layer 6 alone on 9, p = 3e-6). No layer lifts no-CoT meaning clearly above chance. Layer 2 reaches 31, but its interval includes 25. Under the upstream recipe, these results go against the simple form of the depth-bottleneck hypothesis H1: earlier injection leaves more depth, and still decodes worse without lifting no-CoT meaning. The corrected sweep below qualifies this. Representational alignment (CKA) does not track task accuracy across depth.

The calibration issue in point 3 could bias this comparison, so the sweep is repeated with a corrected calibration as a sensitivity analysis (Figure 1b, [figures/fig1_depth_tradeoff_corrected_calib.png](figures/fig1_depth_tradeoff_corrected_calib.png), and Figure 3b, [figures/fig3_alignment_corrected_calib.png](figures/fig3_alignment_corrected_calib.png)). That version measures l_mu and l_sd at hidden_states[L] over real tokens 1 to end and is otherwise the unchanged upstream code. With it, the top-8 share of l_sd squared falls from 97% to 6 to 9%, and injected norms come close to native ones at every layer (46 against 34 at layer 6, 80 against 81 at layer 18). The last column gives meaning accuracy on the trials whose CoT transcript is exactly right.

| Layer (corrected) | Verbatim, CoT | 4-way, CoT | 4-way, no CoT | Swapped, CoT / no CoT | Retrieval, top 1 | Meaning given exact transcript |
|---|---|---|---|---|---|---|
| 2 | 2 | 39 [30, 49] | 24 | 27 / 22 | 3% | 2 of 2 |
| 6 | 16 | 55 [45, 65] | 36 [27, 46] | 22 / 24 | 23% | 12 of 16 |
| 6, second seed | 25 | 34 [25, 43] | 33 [24, 42] | 32 / 22 | 28% | 10 of 25 |
| 6, third seed | 35 | 66 | 26 | 28 / 24 | 24% | 31 of 35 |
| 6, fourth seed | 31 | 59 | 29 | 30 / 23 | 31% | 24 of 31 |
| 6, fifth seed | 35 | 27 | 19 | 24 / 26 | 27% | 12 of 35 |
| 6, mean of 5 seeds | 28 | 48 [43, 54] | 29 [24, 33] | 27 / 24 | 27% | 89 of 142 |
| 10 | 34 | 33 [24, 42] | 27 | 22 / 33 | 32% | 9 of 34 |
| 10, second seed | 29 | 28 [20, 37] | 25 | 26 / 24 | 31% | 6 of 29 |
| 14 | 39 | 54 [44, 64] | 27 | 30 / 24 | 33% | 28 of 39 |
| 14, second seed | 26 | 53 | 24 [16, 33] | 25 / 21 | 26% | 20 of 26 |
| 18 | 34 | 63 [54, 72] | 26 | 23 / 26 | 26% | 33 of 34 |
| 18, second seed | 28 | 59 [49, 69] | 24 | 30 / 25 | 23% | 25 of 28 |
| 22 | 17 | 55 [45, 65] | 32 [23, 41] | 30 / 31 | 16% | 17 of 17 |
| 26 | 33 | 69 [60, 78] | 18 [11, 26] | 27 / 22 | 5% | 30 of 33 |

The fix changes the early layers most. At layer 6, verbatim decoding rises from 3 to between 16 and 35 in all five seeds. CoT meaning averages 48 [43, 54] over the five seeds against 31 for the single upstream seed, but single seeds range from 27 to 66. The two low seeds (34 and 27) write many exact transcripts (25 and 35) and still answer their meaning wrongly more often than not, the same dissociation seen at layer 10. Whether an early-layer adapter leaves Qwen able to use what it transcribes therefore depends on the training seed. At layer 10, verbatim decoding rises from 4 to 34. At layers 10 to 18, sentence retrieval from the pooled brain vectors goes from 5 to 10% to 23 to 33%, and this gain repeats with a second seed at layer 18. The flaw therefore did depress the early-layer results, and the upstream depth curve understates early injection.

Two results bear on H1. First, the corrected layer-6 no-CoT lead does not hold. The first two seeds gave 36 (p = 0.009 against 25) and 33 (p = 0.045). Three further seeds give 26, 29 and 19, none above chance, and the five-seed mean is 28.6 [24, 33] with trials resampled, against 23.8 [19, 28] for the swapped control. The first two seeds were the high end of a spread of about 17 points between seeds. A small no-CoT effect at layer 6 cannot be ruled out, but the data give no evidence for one. Swapped CoT controls are 32 and 30 in the second and fourth seeds, above 25 and flagged. The corrected layer-14 second seed repeats its first (CoT 53, no-CoT 24, meaning given an exact transcript 20 of 26). Second, corrected layer 10 separates transcription from use. Qwen writes the exact sentence on 34 trials but answers the meaning question correctly on only 9 of them (26%, chance), against 89% or more at layers 18 to 26. Slots injected at layer 10 can carry the words and still disturb how the rest of the prompt is processed. Its no-CoT swapped control is 33 [24, 42], above 25 and flagged. The second seed replicates the dissociation: 29 exact transcripts, of which 6 get the meaning right (21%), with CoT meaning 28 and both swapped controls at chance.

## Phase 2: continuous latent loop

The released layer-18 adapter is frozen. Pass 1 writes its 40 slot vectors into layer 18 of the prefix [BOS, sep, 40 slots, sep] and reads the slot states at hidden_states[l_out]. A bridge maps them to layer-0 embeddings, which replace the slot embeddings in the next pass. With k loops, the bridge is applied k times with shared weights. The final pass carries the question, so question tokens see the bridged slots from layer 0 on. Only the bridge trains (Regime A). Its loss is next-token cross-entropy on the no-CoT target "Decoded thought: <sentence>", with the same 20% target-embedding dropout upstream uses. It trains for 20 epochs, and the checkpoint is selected on validation loss.

The linear bridge is LayerNorm, then a 3584 by 3584 linear map, then LayerNorm, rescaled to the per-dimension mean and SD of Qwen's token embeddings (12.9M parameters). The MLP variant adds a residual two-layer MLP. Condition k = 0 is the matched direct baseline: the same bridge maps the adapter's own layer-18 vectors straight to layer 0, with no late processing. A loop gain has to beat this condition, because any loop ends in what is a layer-0 injection.

The clean control replaces the brain adapter with Qwen's own layer-18 states at the slot positions, computed with the true sentence's token embeddings in the slots. Its bridge trains the same way on the training sentences. At test, it also runs with Gaussian noise added to the clean layer-18 slots. The noise has a per-dimension SD equal to the SD of (brain slots minus clean slots) over training trials. That SD (mean 4.4) is as large as the spread of the clean states themselves (4.3), because brain slots and sentence tokens have no shared alignment.

Figure 2 ([figures/fig2_latent_loop.png](figures/fig2_latent_loop.png)) shows every loop run with intervals.

| Condition | 4-way, no CoT | 4-way, CoT | Swapped, no CoT | Verbatim, no CoT (unseen) |
|---|---|---|---|---|
| L18 adapter alone | 26 | 63 | 22 | 23 (15) |
| Brain, k = 0, direct to L0 | 26 | 35 | 25 | 15 (10) |
| Brain, k = 1, read at 24 | 24 | 37 | 23 | 15 (11) |
| Brain, k = 1, read at 24, MLP bridge | 26 | 40 | 27 | 18 (11) |
| Brain, k = 1, read at 27 | 17 | 35 | 23 | 1 (0) |
| Brain, k = 2, read at 24 | 27 | 30 | 24 | 3 (0) |
| Clean, k = 0 | 70 | 73 | 27 | 93 (74) |
| Clean, k = 1, read at 24 | 87 | 78 | 27 | 93 (74) |
| Clean, k = 0, matched noise at test | 32 | 34 | 20 | 0 (0) |
| Clean, k = 1, matched noise at test | 27 | 31 | 28 | 1 (1) |

The bridge was trained only on the no-CoT target, so the CoT column for loop conditions uses an untrained output format. No brain-driven loop differs from the k = 0 baseline or from the plain adapter on no-CoT meaning (all paired p > 0.1). A second bridge seed (20261205) on the same adapter gives 31 for k = 0 and 24 for k = 1. The clean k = 1 loop replicates with the second seed (80 without CoT, 28 with matched noise). In the clean control, one pass through layers 18 to 24 before bridging improves no-CoT meaning from 70 to 87 (26 against 9 discordant trials, p = 0.006). Late states are therefore a better source for the bridge than layer-18 states when the input is clean. H2 (a continuous loop recovers CoT-level accuracy) is not supported with brain input under this transcription-only training. The positive control shows the loop can work. The matched-noise rows alone suggest that the failure follows the noise level of the brain signal. Gate 1 Experiment C contradicts that reading: 78% of this noise vector's variance sits in the 8 attention-sink dimensions, and at matched verbatim accuracy, noisy clean slots answer far more meaning questions than brain slots do. Gate 2 then shows that a bridge trained with a meaning loss can read the brain slots without CoT.

Regime B (state matching) was not run. A pointwise slot-to-token target is ill-posed, because slot i has no defined relation to token i. A valid version needs an ordered token readout with a predicted or oracle length. It is left as a follow-up.

## Attention-sink test

If the slot vectors look like attention sinks, question tokens might ignore them, which could explain the no-CoT failure. To test this, we mapped the 8 sink dimensions of each layer-18 slot vector from the calibration scale to ordinary-token scale. As a control, a change of equal per-slot norm went into 8 random other dimensions. The rescale left no-CoT at chance (release 22, retrain 28). It lowered CoT meaning (release 63 to 45, retrain 64 to 44), more than the equal-energy control did (58 and 52). The sink dimensions carry information the adapter uses, and making them ordinary does not let questions read the slots. After training, only 16 to 22% of the slot energy at layer 18 lies in these dimensions.

## Gate 1: mechanism experiments without retraining

Scripts: scripts/exp_a_poisoning.py, exp_b_soft_cot.py, exp_c_noise_curve.py (shared code in b2l_harness.py), tables and Figures 4 to 6 from gate1_report.py, outputs in results/gate1 and results/runs/gate1. Every comparison below is made inside one script on one GPU. The earlier evalext files came from other GPU types, so greedy transcripts agree with them on 22 to 100% of trials (all within bf16 numerics). The standard condition is therefore recomputed in each experiment instead of reused.

### A. Early-layer adapters spoil the answer through the slots

Figure 4: [figures/fig4_poisoning.png](figures/fig4_poisoning.png).

After the CoT transcript is written, the 4-way question is scored in four ways: standard (slots visible), kvmask (question tokens cannot attend to the 40 slot positions, the transcript keeps what it read from them), postmask (no token from the closing separator on can attend to the slots) and replay (the transcript alone, as plain text, in a fresh context). Numbers are meaning hits on the trials whose transcript is exactly right.

| Checkpoint | Exact transcripts | Standard | kvmask | postmask | Replay | All 100: standard, postmask, replay |
|---|---|---|---|---|---|---|
| corrected L10, seed 1 | 33 | 8 | 25 | 32 | 31 | 28, 71, 68 |
| corrected L10, seed 2 | 29 | 6 | 24 | 29 | 27 | 29, 73, 74 |
| corrected L6, seed 2 | 23 | 7 | 19 | 23 | 22 | 31, 64, 64 |
| corrected L6, seed 5 | 37 | 14 | 23 | 37 | 37 | 31, 70, 72 |
| corrected L6, seed 3 | 38 | 35 | 36 | 38 | 38 | 70, 71, 74 |
| corrected L18, seed 1 | 30 | 29 | 29 | 30 | 28 | 62, 67, 64 |
| release L18 | 20 | 20 | 20 | 20 | 20 | 63, 62, 65 |

The failure at early layers is caused by the slots staying in context. In the four failing checkpoints, replay against standard on exact-transcript trials is 23 against 0, 22 against 1, 15 against 0 and 23 against 0 discordant trials (p from 6e-5 to 2e-7). Masking only the question tokens recovers most of it (p = 0.0009, 4e-5, 0.0005, 0.08). Masking the transcript as well recovers all of it, so the transcript tokens also carry the disruption in their keys and values. The healthy checkpoints do not change. Over all 100 trials, the failing early-layer adapters then reach 64 to 74 with postmask or replay, at or above the layer-18 adapters (62 to 65), because they write more exact transcripts. The 81 unseen-sentence trials show the same pattern (corrected L10 seed 1: 26 standard, 54 postmask). Swapped controls lie between 22 and 31 in every condition. Several are above 25 and flagged, and none is significantly above chance (31 of 100, one-sided p = 0.10).

The attention diagnostics do not single out the failing adapters. The answer position puts 27 to 41% of its attention on the slots in the failing checkpoints, 11 to 13% in the two healthy corrected ones, and 43% in the healthy release adapter. Residual norms at the answer position do not separate them either. What matters is what the early-injected slots contain after many layers, not how much they are attended. The first attention pass used transformers' eager fallback, whose bf16 logits were too coarse, so it was replaced by float32 attention, whose answers agree with the main pass on 97 to 100% of trials.

### B. Soft tokens work when sharp and fail when spread

Figure 5: [figures/fig5_soft_cot.png](figures/fig5_soft_cot.png).

The CoT rollout feeds back the expected embedding under softmax(logits / tau) instead of the chosen token (whole thinking rollout, release and upstream-retrain layer-18 adapters, 64-step cap for every variant). Meaning hits, release / retrain: hard tokens (tau 0) 60 / 66. tau 0.1 to 0.5: 56 to 58 / 63 to 68, no difference from hard (all p > 0.1). tau 0.75: 45 / 52 (p = 0.006 and 0.007). tau 1, the model's own distribution: 43 / 49 (p = 0.005 and 0.003). tau 1.25 and above: near chance. The full distribution truncated to its top 2 tokens keeps 55 / 60 (not different from hard), top 5 keeps 49 / 59, top 50 falls to 38 / 47. Rescaling the soft embedding to token norm does not help (tau 1: 35 / 47), so norm shrinkage is not the cause. The loss tracks drift of the rollout itself: verbatim accuracy of the argmax trajectory falls from 21 to 6 and 22 to 9 at tau 1, and the share of rollouts that close the thinking block falls from 98 to 63%. Masking the slots during QA changes nothing here, as Experiment A predicts for layer 18. So the transcript does not have to be discrete, but it has to stay close to single tokens: a two-token superposition is tolerated, while feeding back Qwen's own uncertainty compounds over steps and derails the transcript.

### C. Brain slots are worse than matched Gaussian noise

Figure 6: [figures/fig6_snr_fidelity.png](figures/fig6_snr_fidelity.png).

The Phase 2 noise vector puts 78% of its variance into 8 dimensions, the attention-sink dimensions of the release adapter's scale calibration. That control mostly measured sink-scale mismatch. Scaling it by alpha traces how no-CoT verbatim accuracy and no-CoT meaning fall together for the clean loop bridges (Figure 6, 3 noise seeds per point). At the brain's verbatim level of 15 to 23, the clean k = 1 bridge still answers 45 to 49 meaning questions (alpha 0.46 to 0.50) and the clean k = 0 bridge 34 to 35. The brain k = 1 loop, at verbatim 15, answers 24 (paired against clean k = 1 at alpha 0.5: p = 0.0003, 0.0008 and 0.002 for the three noise seeds). The difference is visible even on trials whose no-CoT transcript is exact: noisy clean slots answer 53 to 58% of those correctly, the brain slots 5 of 23 (release) and 2 of 15 (k = 1 loop). Brain slots thus let Qwen generate the sentence, but the question tokens cannot read its meaning from them, which isotropic noise of matched lexical damage does not reproduce. Removing the 8 sink dimensions from the noise (alpha 1) gives verbatim 5 and meaning 33 for clean k = 1. The Procrustes calibration is not informative: a rotation fitted on trial-mean vectors leaves a held-out residual (SD 0.56 per dimension) larger than the spread of the clean trial means themselves (0.18), and adding it changes clean k = 1 only from 87 to 83. C is a clean-text oracle on held-out recordings, and 21 fit trials share a sentence with the test set.

### Gate 1 conclusions

1. The early-layer meaning failure is context poisoning, not missing information: removing the slots from the context after transcription raises corrected layers 6 and 10 to 64 to 74 of 100, above the layer-18 adapters.
2. The CoT benefit does not need hard tokens, but it needs near-one-hot inputs. Expected embeddings under Qwen's own distribution lose 17 points.
3. Without CoT, brain slots fail in a way matched Gaussian noise does not. Readers trained only to transcribe cannot get their meaning even when the words are recoverable. Gate 2 asks whether a reader trained for meaning can.

## Gate 2: a bridge trained for meaning

Scripts: scripts/gate2_build_qa.py (training data), exp_d_xattn_bridge.py (training and test), exp_d_checks.py (robustness checks), gate2_report.py (tables and Figure 7). Outputs are in results/gate2 and results/runs/gate2. The pre-registered training rule is in [PREREGISTRATION.md](PREREGISTRATION.md).

### Setup

Phase 2 trained its bridges only to transcribe. Gate 2 adds a meaning loss. That needs meaning questions for training sentences, and none may touch a test sentence. Of the 706 unique training sentences, 18 match a test sentence after normalization and are removed, with an assertion. The other 688 are split 90/10 by normalized sentence into 619 for fitting and 69 for validation. After the filter below, 605 and 64 of them keep a description and have recordings (862 fit and 89 validation trials). Frozen Qwen writes three short descriptions of each sentence's intent. The first uses the upstream gist prompt, so training options look like test options. A text-only filter keeps a description only if Qwen, reading the plain sentence, picks it out of four options in all four answer positions. 1,689 of 2,064 descriptions pass, and a fresh check with new foils gives 96.6% on the fit split and 96.7% on validation. Training questions draw three foils at random from other fit sentences on every step, with a random answer letter.

Qwen and the released layer-18 adapter stay frozen. The bridge reads the slot states at hidden_states[24], maps them to layer-0 embeddings rescaled to Qwen's per-dimension token statistics, and the question follows the bridged slots with no transcript. Two bridges are compared. The MLP bridge is the Phase 2 pointwise map with a residual MLP (39M parameters). The cross-attention bridge reads all 40 slots with 16 learned queries through two decoder layers (41M parameters), so it can reorder and pool. The joint loss is half transcription cross-entropy and half 4-way cross-entropy over the letter scores. The checkpoint is selected on validation loss, and the test questions are never used in training or selection.

| Condition | Source | Bridge | Loss | Seeds |
|---|---|---|---|---|
| D0 | Qwen's clean layer-18 states | cross-attention | joint | 1, tested clean and with half-size Phase 2 noise |
| D1 | brain | cross-attention | transcription only | 2 |
| D2 | brain | MLP | joint | 5 |
| D3 | brain | cross-attention | joint | 5 |

D2 and D3 started with two seeds. One of them failed in both architectures, so three more seeds were run for each. Before any extra seed finished, a run was defined as trained if its final validation QA accuracy is at least 0.50 ([PREREGISTRATION.md](PREREGISTRATION.md)). D4, end-to-end adapter training, was planned for the case that D3 stayed at chance while D0 succeeded. That did not happen, so D4 was not run.

### Results

The primary metric is no-CoT meaning on the 81 test trials whose sentence never occurs in training. Figure 7 ([figures/fig7_gate2.png](figures/fig7_gate2.png)) shows every run. [results/gate2/gate2_tables.md](results/gate2/gate2_tables.md) has the full table, with intervals, paired tests and all controls.

| Condition | Unseen /81 | All 100 | Swapped, all 100 | Validation QA |
|---|---|---|---|---|
| Phase 2 brain loop, k = 1 | 18 | 24 | 23 | not trained |
| D0, clean | 74 | 93 | 38 | 0.87 |
| D0, clean with noise (3 seeds) | 46, 38, 41 | 58, 50, 51 | 32 | |
| D1, 2 seeds | 22, 23 | 29, 31 | 26, 26 | 0.38, 0.25 |
| D2, trained seeds (2 of 5) | 59, 55 | 70, 69 | 32, 29 | 0.72, 0.75 |
| D2, failed seeds (3 of 5) | 23, 20, 18 | 27, 31, 23 | 25, 21, 29 | 0.24 to 0.28 |
| D3, trained seeds (3 of 5) | 52, 42, 43 | 66, 53, 54 | 29, 35, 35 | 0.60 to 0.78 |
| D3, failed seeds (2 of 5) | 15, 23 | 21, 25 | 30, 27 | 0.24, 0.29 |
| D3 seed 20261206, first attempt (failed) | not saved | 27 | 29 | 0.26 |

Chance is 20 of 81. Every trained run beats it (p from 2e-7 to 2e-19) and beats the Phase 2 brain loop on the same trials (paired p from 4e-5 to 6e-11). Averaged over all five seeds, both architectures reach 35 of 81 (43%). Over trained runs only, D2 reaches 57 of 81 and D3 46 of 81. With two or three trained runs each, this difference between the bridges is not established. The pointwise MLP bridge works at least as well as cross-attention, so the reader does not need to reorder or pool slots. D1 stays at chance with both seeds, so the meaning loss is what matters. On the 79 unseen trials outside the upstream calibration text, every count drops by at most 2.

The trained bridges score in the range of the CoT path. The release adapter with a written transcript answers 63 of 100 (48 of 81 unseen). Trained bridges answer 53 to 70 without one (42 to 59 of 81 unseen). No paired difference is significant after correction for five comparisons (smallest p = 0.043, D2 seed 20261205 on unseen trials). This does not establish equivalence. The comparison also does not isolate the transcript, because the bridges practiced four-way selection on descriptions in the style of the test gists and the CoT adapter was trained only to transcribe. The bridges hardly transcribe: no-CoT verbatim accuracy is 3 to 18 of 100. D2 seed 20261205 answers 62 of the 90 trials whose transcript is wrong, and 49 of the 64 unseen trials whose true gist appears in neither the fit nor the validation descriptions (49 of 67 when only fit descriptions are excluded). Its meaning does not pass through a correct transcript.

In trained runs, validation QA accuracy falls to 0.20 to 0.32 when every slot is replaced by its mean over fit trials. On test, zeroing the layer-18 slots gives 16 to 21 of 81 and mean slots 20 to 22. The answer therefore depends on the matched recording, not on a prior over options.

### Robustness checks

After the first two trained runs, a methodological review named three shortcuts that the main swap control does not rule out: the option layout, a swap permutation that happens to favor some targets, and a single salient word that selects the right gist without the rest of the sentence. exp_d_checks.py tests each one on all five trained runs, with one failed run as a reference. Counts are out of 100, p values are paired exact McNemar tests.

| Check | D2 s05 | D2 s06 | D3 s05 | D3 s06 | D3 s07 | D2 s04 (failed) |
|---|---|---|---|---|---|---|
| Correct in the majority of the 24 option orders | 67 | 70 | 66 | 51 | 56 | 2 |
| Correct in all 24 orders | 40 | 37 | 39 | 26 | 19 | 0 |
| Identity pairing | 69 | 70 | 66 | 54 | 56 | 30 |
| 20 random swaps, mean [range] | 24 [18, 30] | 25 [20, 37] | 24 [18, 33] | 25 [18, 29] | 24 [19, 34] | 25 [18, 32] |
| Swap of recordings with neighboring lengths | 21 | 23 | 26 | 34 | 27 | 27 |
| Same-topic foils, matched / swapped recording | 53 / 29 | 54 / 24 | 47 / 32 | 37 / 30 | 39 / 27 | 23 / 23 |
| p, matched against swapped | 0.0004 | 3e-6 | 0.02 | 0.28 | 0.03 | 1.0 |
| Same-topic foils, unseen trials, matched / swapped | 44 / 24 | 45 / 19 | 38 / 24 | 27 / 23 | 31 / 19 | 20 / 18 |

In every trained run, the answers follow the gist when its letter moves, and identity beats all 20 random swaps, whose mean sits at chance. The swap of the main table (29 to 35 for trained runs, above 25 and flagged) is therefore at the high end of the swap distribution, not evidence of a recording-independent cue. Recording length does not carry the answer. The length-matched swap of D3 seed 20261206 scores 34, above 25 and flagged, against 54 for identity (p = 0.002). Same-topic foils are drawn from the test sentences sharing the most content words with the true one (1.1 shared content words per foil on average). They lower accuracy by 16 to 19 points in each trained run. In four of the five, the matched recording still beats the swapped one. In the weakest trained run, D3 seed 20261206, it does not (37 against 30, p = 0.28). Word overlap alone cannot separate topic, single words and sentence-level meaning, so these foils show only that the signal of four runs is not limited to the words the foils share. Scoring one question at a time changes the identity count by at most two trials for the trained runs (three for the failed one) relative to the batched main run.

### Seeds

Five of eleven completed joint runs trained (four of the ten first attempts, plus one rerun). The cluster's job scheduler requeued D3 seed 20261206 after its first run had already finished. That first run failed (validation QA 0.26, 27 of 100 on test), and the rerun with the same seed trained (0.61, 53 of 100). The rerun overwrote the per-trial test file, so only the first attempt's totals survive, in its training log. The same code and seed can therefore end either way. The cause is unresolved. Nondeterministic GPU arithmetic is a candidate, and the GPU type shows no pattern (both trained and failed runs on L40S and on A100 GPUs). Outcomes agree between the two architectures for four of five seeds, which is not unusual when each run succeeds about half the time (p = 0.19 under independence), so the seeds give no evidence of a shared cause.

The failures are not overfitting. In failed runs, QA accuracy on training sentences never exceeds 34% in 20 epochs, while transcription loss falls as in the trained runs. Trained runs pass 40% validation QA between epochs 3 and 12. The meaning loss has to find the brain signal early, and in about half of the runs it does not. Validation QA accuracy defines success under the registered rule. The test scores confirm the split independently: every trained run scores 53 or more of 100, every failed run 31 or less. All runs used a fixed 20 epochs, a learning rate of 3e-4 and a 50/50 loss weight. A curriculum or a QA warm start may make training reliable, and this was not tried.

### Gate 2 conclusions

1. A bridge trained on gist questions selects the gist of brain-conditioned slots without any written transcript. On sentences never seen in training, trained runs answer 42 to 59 of 81 four-way questions against 20 by chance, 18 for the Phase 2 loop and 22 to 23 for the Gate 2 transcription-only bridge.
2. When training succeeds, no-CoT meaning is in the range of the CoT path (53 to 70 of 100 against 63), with no corrected paired difference. The comparison does not isolate the transcript, because the two readers had different supervision.
3. All five trained runs pass option reordering, 20 random swaps and a length-matched swap. Foils that share content words with the true sentence lower accuracy by 16 to 19 points, and the matched recording still beats a swapped one in four of the five runs.
4. Training succeeds in five of eleven completed runs, and one seed produced both outcomes. Validation QA flags successful runs without test data, but a recipe that trains reliably is still open.

## Open items

The k = 3 brain loop finished at chance (no CoT 28, CoT 31). The loop runs all use the upstream-calibrated release adapter. Five seeds at corrected layer 6 put its no-CoT meaning at chance, so a brain loop on a corrected early-layer adapter is no longer motivated. Seed-to-seed spread is large at every layer with several seeds (about 10 to 40 points on CoT meaning), so single-seed differences between layers in both sweeps should be read as rough. With n = 100 and one seed, a difference of about 15 to 20 points is needed for paired significance at moderate accuracies.

Gate 2 leaves four open items.
- Reliability. Five of eleven joint runs trained, with a fixed recipe. A QA warm start, a curriculum from easy foils to hard ones, or a loss weight schedule may fix this. None was tried.
- End-to-end training. D4, an adapter trained from the recordings with the meaning loss, was not triggered and not run.
- Depth of understanding. The same-topic foils share about one content word with the true sentence. Foils that keep the salient words and change the action, agent or negation would test sentence-level meaning more strictly.
- Scope. All results come from one participant (T12), one 100-trial test set and one LLM.

Scripts for Phases 0 to 2: scripts/eval_ext.py (scoring, swapped controls, per-trial logs), scripts/rep_diagnostics.py (CKA, cosine, retrieval, norms), scripts/run_latent_loop.py, scripts/train_fixedcalib.py, scripts/evaluate_all.py (tables, Figures 1 to 3, paired tests). Per-trial JSON is under results/runs.
