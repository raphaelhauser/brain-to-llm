#!/usr/bin/env python3
"""Download pinned assets for Phase 0: Qwen2.5-7B-Instruct, the 7 Kunz T12 .mat files
(public HF mirror of Dryad doi:10.5061/dryad.gf1vhhn1j), and the released adapter weights.
Writes a sha256 manifest so every later number can be traced to exact bytes."""
import hashlib, json, os, sys, time
from huggingface_hub import snapshot_download, hf_hub_download, HfApi

QWEN = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
MIRROR = ("raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses", "3f4006d62f8781c59c50b9cda0d6474ec39161e1")
WEIGHTS = ("Pioborgelt/thought-transfer", "c723bc0ce4b7439b75f3bed0a1d96f058c37a84d")
T12_FILES = [
    "sentenceData/t12.2023.11.28_attempted_50words.mat",
    "sentenceData/t12.2023.11.28_imagined_50words.mat",
    "sentenceData/t12.2023.11.28_imagined_50words_eval.mat",
    "chittychittybangbang/t12.2024.12.06_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.17_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words.mat",
    "chittychittybangbang/t12.2024.12.19_chittychittybangbang_50words_eval.mat",
    "DRYAD_README.md",
]
CKPTS = ["is5_ckpt_Qwen25_7B_T12.pt", "is5_ckpt_Qwen25_7B_T12_bf16.pt", "README.md"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    data_dir, weights_dir, manifest_path = sys.argv[1], sys.argv[2], sys.argv[3]
    api = HfApi()
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "qwen": {}, "data": {}, "weights": {}}

    t = time.time()
    qdir = snapshot_download(QWEN[0], revision=QWEN[1], allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"])
    man["qwen"] = {"repo": QWEN[0], "revision": QWEN[1], "path": qdir, "minutes": round((time.time() - t) / 60, 1)}
    print("qwen ok", qdir, flush=True)

    info = {s.rfilename: s for s in api.dataset_info(MIRROR[0], revision=MIRROR[1], files_metadata=True).siblings}
    for rel in T12_FILES:
        p = hf_hub_download(MIRROR[0], rel, repo_type="dataset", revision=MIRROR[1], local_dir=data_dir)
        d = sha256(p)
        lfs = info[rel].lfs.sha256 if info[rel].lfs else None
        if lfs and lfs != d:
            raise SystemExit(f"sha mismatch {rel}: {d} vs {lfs}")
        man["data"][rel] = {"sha256": d, "bytes": os.path.getsize(p), "lfs_sha256_match": bool(lfs)}
        print("data ok", rel, d[:12], flush=True)
    man["data_source"] = {"repo": MIRROR[0], "revision": MIRROR[1], "note": "HF mirror; Dryad API requires a bearer token"}

    winfo = {s.rfilename: s for s in api.model_info(WEIGHTS[0], revision=WEIGHTS[1], files_metadata=True).siblings}
    for fn in CKPTS:
        p = hf_hub_download(WEIGHTS[0], fn, revision=WEIGHTS[1], local_dir=weights_dir)
        d = sha256(p)
        lfs = winfo[fn].lfs.sha256 if winfo[fn].lfs else None
        if lfs and lfs != d:
            raise SystemExit(f"sha mismatch {fn}")
        man["weights"][fn] = {"sha256": d, "bytes": os.path.getsize(p)}
        print("weights ok", fn, d[:12], flush=True)
    man["weights_source"] = {"repo": WEIGHTS[0], "revision": WEIGHTS[1]}

    with open(manifest_path, "w") as f:
        json.dump(man, f, indent=2)
    print("FETCH_OK", flush=True)


if __name__ == "__main__":
    main()
