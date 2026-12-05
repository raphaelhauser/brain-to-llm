# Does brain-to-LLM merging require a discrete language bottleneck?

Can a language model use the meaning of a person's brain activity directly, or does that meaning first have to pass through written words? I test this on one public brain recording dataset and one language model.

The question matters in two places. For brain-computer interfaces, a link that feeds brain signals straight into a model's internal representations would not have to go through a slow word-by-word transcript. For AI interpretability and safety, the same setup tests when a model has to put something into words before it can act on it. Reasoning models often write their reasoning out as text first, a chain of thought (CoT). RuxyTrace, who built the original system, point out that whatever a model can use without writing it out stays hidden from anyone who reads that text.

## Setup

[pioborgelt/thought-transfer](https://github.com/pioborgelt/thought-transfer) uses public recordings from tiny electrodes implanted in the speech motor cortex of a volunteer with paralysis (participant T12, Kunz et al., *Cell* 2025). The volunteer silently imagined saying short sentences such as *"I need my glasses."* A small neural network, the adapter, turns each recording into 40 vectors. These replace the model's internal state at 40 placeholder positions of the prompt, at layer 18 of the 28 layers of `Qwen2.5-7B-Instruct`. The model itself stays frozen (its weights are never changed), and no text is produced in this step. Qwen is then asked which of four short descriptions matches the imagined sentence, for example *"Need visual assistance"* against three descriptions of other sentences. Random guessing gets 25 of the 100 test sentences right.

If Qwen first writes out the sentence it decodes, it picks the right description for 63 of the 100 test sentences. If it has to answer right away without writing anything, it gets 26, which is chance.

```text
recording -> adapter -> 40 vectors in layer 18 -> Qwen writes the sentence -> picks a description   63 of 100
recording -> adapter -> 40 vectors in layer 18 -> Qwen picks a description right away              26 of 100
```

The full report is [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md). Two issues in the upstream evaluation and calibration are described in [UPSTREAM_BUG_NOTE.md](UPSTREAM_BUG_NOTE.md).

## What I found

1. **Two bugs in the original code changed the picture.** One control asks each question with another sentence's recording. That recording always belonged to the sentence behind one of the three wrong descriptions, so the control scored below chance (15 of 100). A swap that avoids the answer options scores 31, which is consistent with chance. A scaling bug let Qwen's very large activations at the first token, called the attention sink, set the size of the injected vectors. This made injection into early layers look much worse than it is.
2. **Early layers transcribe well once the scaling is fixed, but the injected vectors then disturb the answer.** With corrected scaling, adapters at layers 6 and 10 write a similar number of exact sentences as adapters at layer 18 (16 to 35 of 100 across seven early adapters, against 28 and 34). Four of the five early adapters tested still answer the meaning question at chance (28 to 31 of 100), even when their written sentence is exact. The injected vectors stay in the model's context while it answers. Hiding them from Qwen's attention once the sentence is written raises these four to 64 to 74 of 100. The layer-18 adapters score 62 to 65.
3. **The written sentence does not have to consist of discrete words, but it has to stay sharp.** While writing, Qwen feeds each chosen token back in as input. A soft token feeds back a weighted blend of likely tokens instead. It works as well as a single token when the blend is narrow (temperature τ up to 0.5, or only the top 2 tokens). Feeding back Qwen's full distribution (τ = 1) loses about 17 points, because the written sentence drifts.
4. **Noise of matched strength does not reproduce the failure without writing.** As a comparison, I computed Qwen's own internal states for the true text of each sentence and added random noise. The noise was tuned until Qwen reproduced sentences about as rarely as from the brain vectors (15 to 23 of 100). These noisy states still answer 45 to 49 meaning questions without writing, against 24 for the brain-driven version. The original adapter was trained only to transcribe. Its vectors let Qwen produce the words, but Qwen does not read their meaning without writing the sentence first.
5. **A small network trained for meaning lets Qwen answer without writing, when its training succeeds.** The bridge (39 to 41 million parameters) takes Qwen's internal states at the injected positions and feeds them back in at Qwen's first layer. I trained it to pick the right description, only on sentences outside the test set. Of the 100 test sentences, 81 never occur in training. On those 81, trained bridges pick the right description for 42 to 59 without writing a word, against 20 by chance and 48 when Qwen writes the sentence first. Over all 100 they score 53 to 70, against 63 with writing, and none of these differences is significant after correcting for multiple comparisons. Under one fixed recipe, training succeeds in only 5 of 11 runs. One seed, the number that fixes the random starting point, produced both a successful and a failed run.

### Summary by experiment

The table uses the stage names of the full report: Phase 1 varies the injection layer, Gate 1 tests why answers fail without writing, and Gate 2 trains for meaning. All counts are out of the 100 held-out T12 test trials unless marked "of 81", which means the 81 test trials whose sentence never occurs in training. Chance on the 4-way meaning question is 25 (20 of 81).

| Step | Result |
|---|---|
| Upstream audit | The released adapter reproduces (meaning with transcript 63, without 26, verbatim 20). Two upstream issues: the swapped-recording control shares its offset with the first wrong option, so it scores below chance by construction (15, against 31 for a random derangement), and the projector's scale calibration is dominated by the attention-sink position. See [UPSTREAM_BUG_NOTE.md](UPSTREAM_BUG_NOTE.md). |
| Phase 1 and Gate 1A: context poisoning | With corrected calibration, early-layer adapters transcribe well, but four of the five tested answer the meaning question at chance even when the transcript is exact. Masking the slots after the transcript is written raises corrected layers 6 and 10 from 28 to 31 to 64 to 74, at or above the layer-18 adapters (62 to 65). |
| Gate 1B: soft-token CoT | Feeding back expected embeddings instead of sampled tokens works when the distribution is sharp (temperature τ up to 0.5, or the top 2 tokens): no loss against hard tokens. At Qwen's own distribution (τ = 1) meaning drops by about 17 points, through drift of the rollout. |
| Gate 1C: matched-noise control | At the brain's verbatim accuracy, clean text states with added noise still answer 45 to 49 meaning questions without a transcript, and the brain-driven loop answers 24. Under transcription-only training, brain slots let Qwen produce the words but not read their meaning. A noise level alone does not explain the failure. |
| Gate 2 (Experiment D): meaning-trained bridge | Five of 11 joint runs trained. They score 42 to 59 of 81 on unseen sentences without a transcript (all 100: 53 to 70, against 63 for the transcript path, with no corrected paired difference). In all five, the chosen answer follows the true gist when the four options are reordered (all 24 orders tested), and the matched recording beats 20 random recording swaps and a length-matched swap. Four of five also beat a swapped recording when the wrong options share words with the true sentence. Why training fails in the other runs is open. |

**Figure 4.** Early-layer adapters answer the meaning question once the injected brain vectors are hidden after the sentence is written. The left panel shows meaning on trials with an exact transcript, with the vectors visible, hidden from the question, hidden from everything after the transcript, or with the transcript replayed alone.

![Figure 4](figures/fig4_poisoning.png)

**Figure 7.** Meaning without writing, on the 81 test sentences never seen in training, for every Gate 2 run. The five bridges that trained (dark blue) sit well above chance (dotted line). Bars show 95% bootstrap intervals, and circles the swapped-recording control.

![Figure 7](figures/fig7_gate2.png)

All figures: [1a](figures/fig1_depth_tradeoff_upstream_calib.png) and [1b](figures/fig1_depth_tradeoff_corrected_calib.png) depth sweep (upstream and corrected calibration), [2](figures/fig2_latent_loop.png) latent loop, [3a](figures/fig3_alignment_upstream_calib.png) and [3b](figures/fig3_alignment_corrected_calib.png) representational alignment, [4](figures/fig4_poisoning.png) context poisoning, [5](figures/fig5_soft_cot.png) soft-token CoT, [6](figures/fig6_snr_fidelity.png) verbatim fidelity against meaning, [7](figures/fig7_gate2.png) Gate 2. Each is also available as SVG.

## Scope and limits

One participant (T12), one 100-trial test set, a 50-word vocabulary and one LLM. The Gate 2 bridges practiced four-way selection on descriptions written in the style of the test options, while the transcript adapter was trained only to transcribe, so the comparison with the transcript path does not isolate the effect of writing a transcript. The rule that defines a trained run was fixed after the first four runs and before the remaining six finished ([PREREGISTRATION.md](PREREGISTRATION.md)).

## Repository layout

| Path | Contents |
|---|---|
| `EXPERIMENT_REPORT.md` | Full report: audit, Phase 1 depth sweep, Phase 2 latent loop, Gate 1 (Experiments A to C), Gate 2 (Experiment D) |
| `UPSTREAM_BUG_NOTE.md` | Note on the two upstream issues |
| `PREREGISTRATION.md` | The Gate 2 training rule and when it was fixed |
| `scripts/` | Evaluation, training, experiment and report scripts. Each starts with a docstring that says what it does. |
| `figures/` | Figures 1 to 7, PNG and SVG |
| `results/runs/` | Per-run, per-trial JSON: decoded text, options, option scores and correctness for every test trial and control arm |
| `results/phase0/` | Data audit, asset manifest with pinned revisions and sha256 checksums, release reproduction |
| `results/phase1/` | Depth sweep table (upstream calibration) and the Phase 2 loop table |
| `results/phase1_fixcal/` | Depth sweep table (corrected calibration) and the pooled layer-6 seeds |
| `results/gate1/`, `results/gate2/` | Gate 1 and Gate 2 tables. `results/gate2/synthetic_qa_manifest.json` holds the training-only QA data. |

Model checkpoints and raw recordings are not included.

## Reproduce

### Fast audit, no GPU

Rebuilds every summary table and all figures from the per-trial JSON in `results/` in a few seconds. Needs Python 3 with numpy and matplotlib.

```bash
pip install numpy matplotlib
bash scripts/reproduce_tables.sh
```

The tables land in `results/` and the figures in `figures/`. Running it on a fresh clone reproduces the committed tables byte for byte.

### Full reproduction, GPU

1. Environment: Python 3.12, a CUDA 12.4 driver and one GPU with at least 40 GB of memory (all original runs used 40 GB or larger).

   ```bash
   pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124
   pip install -r requirements.txt
   python -c "import nltk; [nltk.download(p) for p in ('cmudict', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"
   ```

2. Upstream code at the audited commit:

   ```bash
   git clone https://github.com/pioborgelt/thought-transfer
   git -C thought-transfer checkout 56b0d0a9e30e2932a4c2c3ae4ee3095956562e45
   ```

3. Assets. `scripts/fetch_assets.py` downloads Qwen/Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28`, the seven T12 `.mat` files from a Hugging Face mirror of the Dryad deposit pinned to one commit, and the released adapter (Hugging Face `Pioborgelt/thought-transfer`, revision `c723bc0`). It records sha256 checksums. The values from our run are in `results/phase0/asset_manifest.json`. The Dryad deposit itself is [doi:10.5061/dryad.gf1vhhn1j](https://doi.org/10.5061/dryad.gf1vhhn1j). Its download API needs an account token, so a byte-level check of the mirror against Dryad has not been done.

4. Run the stages in order. Each stage writes to `runs_new/` unless `RUNS_DIR` is set, so the committed results stay untouched.

   ```bash
   export DATA_DIR=$PWD/data/kunz2025 WEIGHTS_DIR=$PWD/weights UPSTREAM=$PWD/thought-transfer
   bash scripts/run_full_pipeline.sh assets
   bash scripts/run_full_pipeline.sh phase0            # data audit, release reproduction
   bash scripts/run_full_pipeline.sh phase1            # depth sweep, upstream recipe (8 trainings)
   bash scripts/run_full_pipeline.sh phase1_corrected  # depth sweep, corrected calibration (14 trainings)
   bash scripts/run_full_pipeline.sh sinktest          # attention-sink rescale
   bash scripts/run_full_pipeline.sh phase2            # latent loop (11 bridges)
   bash scripts/run_full_pipeline.sh gate1             # Experiments A, B, C
   bash scripts/run_full_pipeline.sh gate2             # synthetic QA, then D0 to D3 (13 bridges)
   bash scripts/run_full_pipeline.sh gate2_checks      # robustness checks
   ```

   The original runs were separate cluster jobs, one per training run, on single GPUs of several types (A40, L40S, A100, H100, H200). `run_full_pipeline.sh` runs the same Python commands in sequence. It has not been run end to end in this sequential form. Greedy decoding differs slightly between GPU types, so per-trial outputs can differ in a few trials. One adapter training takes about 35 minutes on an A100.

5. To rebuild the tables from new runs, point the report scripts at `runs_new/` instead of `results/runs/` (see `scripts/reproduce_tables.sh` for the calls).

## Attribution

- **thought-transfer** by Pio Borgelt / RuxyTrace: code, released adapter and the evaluation this work extends. [github.com/pioborgelt/thought-transfer](https://github.com/pioborgelt/thought-transfer), MIT license. `scripts/eval_ext.py` copies the upstream scoring, `scripts/train_fixedcalib.py` wraps the upstream training script, and several scripts import upstream modules at run time. The upstream notice is in [LICENSE](LICENSE).
- **Recordings**: Kunz, E. M., et al. Inner speech in motor cortex and implications for speech neuroprostheses. *Cell* (2025). Data on Dryad, [doi:10.5061/dryad.gf1vhhn1j](https://doi.org/10.5061/dryad.gf1vhhn1j), CC0.
- **Card, N. S., et al.** An accurate and rapidly calibrating speech neuroprosthesis. *New England Journal of Medicine* 391, 609 to 618 (2024). Cited by the upstream work for its participant T15 data. Not used here.
- **Qwen2.5**: Qwen Team. Qwen2.5 technical report. arXiv:2412.15115 (2024). Model `Qwen/Qwen2.5-7B-Instruct`.

## License

MIT, see [LICENSE](LICENSE). The recordings are not redistributed here.
