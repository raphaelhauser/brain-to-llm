# Two issues in thought-transfer's evaluation and calibration

Repository: github.com/pioborgelt/thought-transfer, commit 56b0d0a (December 3, 2026). Model: Qwen2.5-7B-Instruct at revision a09a354, bf16. All numbers are hits out of the 100 held-out T12 imagined-speech test trials, using the released checkpoint unless stated otherwise.

Thank you for releasing the code, data pipeline and checkpoint. The release reproduces closely on our hardware (CoT meaning 63 against the published 60, verbatim 20 against 20, no-CoT meaning 26 against 25). While extending it, we found two issues that affect how some numbers should be read. Both have small fixes.

## 1. The swapped-recording control shares its offset with the first foil

In `eval.py`, `eval_arm` sets `foil_offset = max(1, N // 2)` (line 274). The shuffled-null arm pairs trial i with recording i + foil_offset (lines 275 to 279), and the first foil option of trial i is the gist of sentence i + foil_offset (line 328). So in the swapped arm, the recording Qwen decodes belongs to the very sentence whose gist is offered as a foil. When decoding works, the model picks that foil, and the control falls below chance by construction instead of measuring chance.

Reproduction: the shuffled null scores 15 of 100 with CoT, against a chance level of 25. With a seeded random derangement that avoids all three foil offsets (N/2, N/3, 2N/3), the same checkpoint scores 31 [22, 40], which is consistent with chance. The published 13 is therefore an artifact of the foil collision rather than evidence that an unrelated recording pulls accuracy below chance.

Suggested fix: draw the swap from a seeded derangement that excludes the foil offsets, or draw foils independently of the swap.

## 2. The projector's scale calibration is dominated by the attention-sink position

In `is5_core.py`, the projector's output scale is set from three calibration texts (lines 876 to 889). It takes `hidden_states[inject_layer + 1]` and averages over every position: `l_mu = hl_c.mean(dim=(0, 1))`, `l_sd = hl_c.std(dim=(0, 1))`. There are three problems.

- The slots are written into the input of layer L, which is `hidden_states[L]`, so the statistics come from one layer later than the injection site.
- Position 0 is included. In Qwen it is the attention-sink token, with massive activations in a few dimensions.
- Right-padding positions of the shorter texts are also included.

Reproduction on the released checkpoint: 97% of the summed l_sd squared lies in 8 of 3584 dimensions (458, 2570, 2718, 2730, 3206, 3281, 1427, 1803), with l_sd up to about 1560 against a median of 1.2. Every injected slot then carries sink-sized values in those dimensions. Mean slot norms are 161 at layer 18 against 81 for Qwen's own sentence tokens, and 256 against 34 at layer 6.

Measuring l_mu and l_sd at `hidden_states[L]` over attention-masked positions 1 to end, with no other change, gives these results:
- The top-8 share falls to 6 to 9%.
- Slot norms come close to native ones (80 against 81 at layer 18, 46 against 34 at layer 6).
- Layer 6 transcribes much better: exact transcripts rise from 3 to between 16 and 35 across five training seeds.

The fix matters most for injection layers before 18, so the upstream depth sweep understates early injection.

Suggested fix: compute the statistics at `hidden_states[inject_layer]`, mask padding with the attention mask, and drop position 0.

We are happy to share the scripts, per-trial outputs and a patch for either change.
