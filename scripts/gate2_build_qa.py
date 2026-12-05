#!/usr/bin/env python3
"""Gate 2, step 1: synthetic 4-way meaning QA built only from training-only sentences.

1. Unique sentences of the T12 training trials (train_t12.T12_TRAIN_FILES). Every sentence whose
   normalised form (is5_core.clean_text_for_wer) matches any of the 100 test trials is removed,
   with an assertion. The test file is read only for this exclusion.
2. The remaining sentences are split 90/10 by unique sentence (seeded), so QA validation is on
   sentences the bridge never sees.
3. Frozen Qwen2.5-7B-Instruct (text only) writes 3 short abstract descriptions per sentence.
   The first uses the upstream gist prompt unchanged (is5_core.pregenerate_semantic_qa_intents,
   4 to 8 words, greedy), so training options have the style of the test options. The other two
   come from a prompt asking for 2 to 6 word alternatives. A description is accepted if it has
   2 to 8 words, at most half of its content words come from the sentence, and its normalised
   form differs from the sentence's other descriptions. Unusable outputs are regenerated with
   sampling, up to 4 attempts.
4. Text-only sanity filter: for each description, frozen Qwen reads "Decoded thought: <sentence>"
   followed by the same 4-way question format as the test harness, with 3 foil descriptions
   from other training-only sentences, in 4 draws with the answer at A, B, C and D. A
   description is kept only if all 4 draws are right. A fresh re-check with new foils on the
   kept descriptions must exceed 95% in the train split and in the val split separately.
The split is made on normalised sentences, and each split must keep at least 4 sentences with
a usable description (needed for 4-way foils).
Output: --out JSON manifest (split, descriptions, filter statistics).
"""
import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2l_harness import EVAL_REL, QSTEM  # noqa: E402

SYS = ("Describe the speaker's communicative intent or topic in 2 to 6 abstract English words, "
       "without repeating the words of the sentence.")
USER = ("Sentence: \"{s}\"\nWrite three different abstract descriptions of its intent, 2 to 6 words each, "
        "one per line, no numbering.")
STOP = {"a", "an", "the", "i", "you", "is", "are", "am", "to", "of", "and", "it", "my", "me", "your", "be", "do", "for", "in", "on", "at"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    t0 = time.time()
    sys.path.insert(0, os.path.abspath(a.upstream))
    import is5_core as core
    import train_t12 as tt
    core.SMOKE = False
    norm = lambda s: " ".join(core.clean_text_for_wer(s))
    tr = []
    for rel, mode, sid in tt.T12_TRAIN_FILES:
        tr.extend(core.extract_kunz_mat(core.resolve_or_download_kunz_file(a.data_dir, rel), mode, sid))
    ev = core.extract_kunz_mat(core.resolve_or_download_kunz_file(a.data_dir, EVAL_REL), "imagined", 0)
    test_norm = {norm(t["clean_text"]) for t in ev}
    all_train = sorted({t["clean_text"] for t in tr})
    shared = sorted(s for s in all_train if norm(s) in test_norm)
    only = sorted(s for s in all_train if norm(s) not in test_norm)
    assert not any(norm(s) in test_norm for s in only)
    groups = {}
    for s in only:
        groups.setdefault(norm(s), []).append(s)
    keys = sorted(groups)
    rng = random.Random(a.seed)
    rng.shuffle(keys)
    n_val = max(4, round(0.1 * len(keys)))
    val_s = sorted(s for k in keys[:n_val] for s in groups[k])
    train_s = sorted(s for k in keys[n_val:] for s in groups[k])
    assert not {norm(x) for x in val_s} & {norm(x) for x in train_s}
    print(json.dumps({"n_train_trials": len(tr), "unique_train_sentences": len(all_train), "shared_with_test": len(shared),
                      "training_only": len(only), "qa_train": len(train_s), "qa_val": len(val_s)}), flush=True)

    lm, tok = core.load_frozen_llm(a.model)
    dev = torch.device("cuda")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def ok_desc(d, s):
        w = re.findall(r"[a-z']+", d.lower())
        if not 2 <= len(w) <= 8:
            return False
        sw = set(re.findall(r"[a-z']+", s.lower())) - STOP
        content = [x for x in w if x not in STOP]
        return bool(content) and sum(x in sw for x in content) / len(content) <= 0.5

    UP_SYS = ("Summarize the speaker's communicative intent or topic in 4 to 8 abstract English words "
              "without repeating the exact words of the sentence.")

    @torch.no_grad()
    def upstream_gist(sents):
        out = {}
        for i in range(0, len(sents), 24):
            sub = sents[i:i + 24]
            prompts = [tok.apply_chat_template([{"role": "system", "content": UP_SYS},
                                                {"role": "user", "content": f"Sentence: \"{s}\"\nAbstract intent (4-8 words):"}],
                                               tokenize=False, add_generation_prompt=True) for s in sub]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            g = lm.generate(**enc, max_new_tokens=18, do_sample=False, pad_token_id=tok.pad_token_id)
            for s, ids in zip(sub, g[:, enc["input_ids"].shape[1]:]):
                out[s] = tok.decode(ids, skip_special_tokens=True).strip().split("\n")[0].strip(" \"'.-")
        return out

    @torch.no_grad()
    def generate(sents, sample):
        out = {}
        for i in range(0, len(sents), 24):
            sub = sents[i:i + 24]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": USER.format(s=s)}],
                                               tokenize=False, add_generation_prompt=True) for s in sub]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            kw = dict(do_sample=True, temperature=0.9, top_p=0.95) if sample else dict(do_sample=False)
            g = lm.generate(**enc, max_new_tokens=48, pad_token_id=tok.pad_token_id, **kw)
            for s, ids in zip(sub, g[:, enc["input_ids"].shape[1]:]):
                lines = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip(" \"'.") for l in tok.decode(ids, skip_special_tokens=True).split("\n")]
                out[s] = [l for l in lines if l]
        return out

    desc = {s: [] for s in only}
    nd = lambda d: " ".join(core.clean_text_for_wer(d))
    for s, d in upstream_gist(only).items():
        if ok_desc(d, s):
            desc[s].append(d)
    torch.manual_seed(a.seed)
    for attempt in range(4):
        need = [s for s in only if len(desc[s]) < 3]
        if not need:
            break
        for s, ls in generate(need, sample=attempt > 0).items():
            for d in ls:
                if len(desc[s]) < 3 and ok_desc(d, s) and nd(d) not in {nd(x) for x in desc[s]}:
                    desc[s].append(d)
        print(f"generation attempt {attempt}: sentences still short of 3 = {sum(len(v) < 3 for v in desc.values())}", flush=True)

    opt_ids = core.get_opt_token_ids(tok)
    tok.padding_side = "right"

    @torch.no_grad()
    def score(items):
        """items: (sentence, options[4], answer_pos). Text-only 4-way answer, same scoring as eval."""
        res = []
        for i in range(0, len(items), 32):
            sub = items[i:i + 32]
            txt = [f"Decoded thought: {s}" + QSTEM + "".join(f"({L}) {o}\n" for L, o in zip("ABCD", opts)) + "Answer (A, B, C, or D):"
                   for s, opts, _ in sub]
            enc = tok(txt, padding=True, return_tensors="pt").to(dev)
            hs = lm.model(**enc).last_hidden_state
            last = enc["attention_mask"].sum(1) - 1
            lp = F.log_softmax(lm.lm_head(hs[torch.arange(len(sub)), last]).float(), -1)
            for j, (_, _, pos) in enumerate(sub):
                sc = [float(torch.logaddexp(lp[j, i1], lp[j, i2])) for i1, i2 in opt_ids]
                res.append(int(np.argmax(sc)) == pos)
        return res

    def draws(pool_of, fresh_seed):
        r = random.Random(fresh_seed)
        items, keys = [], []
        for s in only:
            others = [x for x in pool_of(s) if norm(x) != norm(s) and desc[x]]
            for di, d in enumerate(desc[s]):
                for pos in range(4):
                    foils = [r.choice(desc[f]) for f in r.sample(others, 3)]
                    opts = foils[:]; opts.insert(pos, d)
                    items.append((s, opts, pos)); keys.append((s, di))
        return items, keys

    # foils come from the same split (train sentences for train, val for val)
    pool = lambda s: val_s if s in set(val_s) else train_s
    items, keys = draws(pool, a.seed + 1)
    hit = score(items)
    tally = {}
    for k, h in zip(keys, hit):
        tally.setdefault(k, []).append(h)
    before = float(np.mean(hit))
    kept = {s: [d for di, d in enumerate(desc[s]) if all(tally[(s, di)])] for s in only}
    desc_all = desc
    desc = kept
    for name, sp in (("train", train_s), ("val", val_s)):
        n_ok = sum(1 for x in sp if kept[x])
        assert n_ok >= 4, f"{name} split has only {n_ok} sentences with a kept description"
    items2, _ = draws(pool, a.seed + 2)
    hit2 = score(items2)
    vset = set(val_s)
    after = float(np.mean(hit2)) if items2 else 0.0
    after_split = {nm: float(np.mean([h for (s_, _, _), h in zip(items2, hit2) if (s_ in vset) == (nm == "val")]))
                   for nm in ("train", "val")}
    stats = {"filter_accuracy_before": round(before, 4), "recheck_accuracy_kept": round(after, 4),
             "recheck_accuracy_by_split": {k: round(v, 4) for k, v in after_split.items()},
             "descriptions_generated": sum(len(v) for v in desc_all.values()),
             "descriptions_kept": sum(len(v) for v in kept.values()),
             "sentences_without_kept_description": sorted(s for s, v in kept.items() if not v),
             "minutes": round((time.time() - t0) / 60, 2)}
    print(json.dumps(stats), flush=True)
    assert all(v > 0.95 for v in after_split.values()), f"re-check accuracy by split {after_split} not above 0.95"
    man = {"seed": a.seed, "model": a.model, "system_prompt": SYS, "user_prompt": USER, "upstream_gist_prompt": UP_SYS,
           "n_train_trials": len(tr), "unique_train_sentences": len(all_train),
           "excluded_test_shared_sentences": shared, "qa_train_sentences": train_s, "qa_val_sentences": val_s,
           "descriptions": kept, "descriptions_rejected_by_filter": {s: [d for d in desc_all[s] if d not in kept[s]] for s in only},
           "filter": stats}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print("GATE2_QA_OK", a.out, flush=True)


if __name__ == "__main__":
    main()
