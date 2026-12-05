#!/usr/bin/env python3
"""CPU audit of the T12 data splits used by thought-transfer: trial counts, how many held-out
test sentences also occur in training, sentence repeats inside the test set, and whether the
4-way options ever repeat (which would change the chance level)."""
import collections, json, os, sys

up, data_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, up)
import is5_core as core
core.SMOKE = False
TRAIN = [("sentenceData/t12.2023.11.28_attempted_50words.mat", "attempted", 0),
         ("sentenceData/t12.2023.11.28_imagined_50words.mat", "imagined", 0),
         ("chittychittybangbang/t12.2024.12.06_chittychittybangbang_50words.mat", "imagined", 1),
         ("chittychittybangbang/t12.2024.12.17_chittychittybangbang_50words.mat", "imagined", 2),
         ("chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words.mat", "imagined", 3)]
EV = "sentenceData/t12.2023.11.28_imagined_50words_eval.mat"
res = {"train_files": {}}
train_sents = collections.Counter()
for rel, mode, sid in TRAIN:
    tr = core.extract_kunz_mat(os.path.join(data_dir, rel), mode, sid)
    res["train_files"][rel] = {"n_trials": len(tr), "n_unique_sentences": len({t["clean_text"] for t in tr})}
    train_sents.update(t["clean_text"] for t in tr)
ev = core.extract_kunz_mat(os.path.join(data_dir, EV), "imagined", 0)
N = len(ev)
ev_s = [t["clean_text"] for t in ev]
c = collections.Counter(ev_s)
in_train = [s in train_sents for s in ev_s]
# inner_val split used for model selection: every 10th trial of the concatenated training list
res.update({
    "n_train_trials": sum(v["n_trials"] for v in res["train_files"].values()),
    "n_test_trials": N,
    "n_test_unique_sentences": len(c),
    "test_sentence_max_repeats": max(c.values()),
    "test_trials_whose_sentence_is_in_training": int(sum(in_train)),
    "test_unique_sentences_in_training": int(sum(s in train_sents for s in c)),
    "test_sentences_in_training_list": sorted(s for s in c if s in train_sents),
    "foil_offsets": [N // 2, max(2, N // 3), max(3, 2 * N // 3)],
    "trials_where_a_foil_sentence_equals_true_sentence": int(sum(
        any(ev_s[(i + o) % N] == ev_s[i] for o in (N // 2, max(2, N // 3), max(3, 2 * N // 3))) for i in range(N))),
    "swap7_same_sentence": int(sum(ev_s[(i + 7) % N] == ev_s[i] for i in range(N))),
    "swap50_same_sentence": int(sum(ev_s[(i + N // 2) % N] == ev_s[i] for i in range(N))),
    "test_has_keyword_trials": int(sum(t["has_keyword"] for t in ev)),
})
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
