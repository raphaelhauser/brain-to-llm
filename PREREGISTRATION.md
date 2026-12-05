# Gate 2 training rule (fixed before the extra seeds finished)

This file records the one rule that was fixed in advance for Experiment D (Gate 2). [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) refers to it.

## Rule

A joint D2 or D3 run (brain source, joint transcription and 4-way meaning loss) counts as **trained** if its final validation QA accuracy is at least 0.50. This is `final_val[3]` in the run's `test_eval.json`, measured on the 89 trials of the 64 QA-validation sentences that have a kept description. These sentences share no normalized sentence with the bridge's training sentences or with the test set.

Every seed is reported. The mean over all seeds and the mean over trained runs are reported separately.

## When it was fixed, and what was known

- Known before the rule: the first two seeds of D2 and D3 (20261204 and 20261205). Seed 20261204 failed in both architectures (validation QA 0.236) and seed 20261205 trained in both (0.719 and 0.775). The 0.50 threshold was set with these four outcomes in view.
- Not known: any result from the six extra runs (D2 and D3, seeds 20261206, 20261207 and 20261208). The rule was written down on December 5, 2026, before 09:14 CET. The first extra run finished at 09:22 CET.

## Outcome

Five of eleven completed joint runs met the rule: D2 seeds 20261205 and 20261206, and D3 seeds 20261205, 20261206 and 20261207. D3 seed 20261206 completed twice because the scheduler requeued it after it had finished. Its first attempt failed (0.258) and the rerun trained (0.607). Both attempts are reported. Per-run values are in [results/gate2/gate2_tables.md](results/gate2/gate2_tables.md).
