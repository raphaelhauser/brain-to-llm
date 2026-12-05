"""Shared harness for the Gate 1 experiments (exp_a_poisoning, exp_b_soft_cot, exp_c_noise_curve).

It rebuilds exactly the eval_ext.py pipeline: the same checkpoint loading, the same brain
prefixes (computed once in the upstream batch order, bs=16), the same prompt layout
[BOS, sep, 40 slots, sep, cue], the same greedy decoding with stop strings, and the same
3-prompt padded QA batch (2-way, 2-way flipped, 4-way) whose 4-way row is the reported answer.

The QA forward takes an explicit 4D additive attention mask, so one code path serves every
masking condition. With mask mode "none" that mask equals what transformers builds from the
2D padding mask in eval_ext.py, so the standard condition must reproduce eval_ext.py; each
experiment checks this against the checkpoint's evalext.json.

Mask modes (slot positions are 2 .. 2+K-1; they hold the learned placeholder below the
injection layer and the brain vectors from the injection layer on):
  none  every position may attend to the slots (eval_ext.py behaviour)
  qa    the question tokens (everything after the cue and the generated transcript) may not
        attend to the slots. The transcript tokens still see them, as they did during
        generation, so their keys and values carry whatever they read from the slots.
  post  the closing separator and every later token (cue, transcript, question) may not
        attend to the slots, so no path from the slots reaches the answer except through the
        slot positions themselves (which nothing after them reads). The transcript is re-read
        as if the slots were invisible.
Masks apply at every layer. Below the injection layer the slot positions hold the same learned
placeholder in every trial, so blocking them there removes no brain information.
Each mask mode is scored in its own 3-row batch, the same batch shape as eval_ext.py.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

EVAL_REL = "sentenceData/t12.2023.11.28_imagined_50words_eval.mat"
QSTEM = "\nQuestion: Which communicative intent matches the person's thought above?\n"


def _fp32_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention computed in float32 (transformers' own eager path rounds the bf16 logits,
    which is too coarse next to Qwen's large attention-sink logits). Returns the probabilities."""
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv
    k = repeat_kv(key, module.num_key_value_groups).float()
    v = repeat_kv(value, module.num_key_value_groups).float()
    w = torch.matmul(query.float(), k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, : k.shape[-2]].float()
    w = torch.softmax(w, dim=-1)
    out = torch.matmul(w, v).to(query.dtype).transpose(1, 2).contiguous()
    return out, w


def _register_fp32_attention():
    from transformers import modeling_utils
    modeling_utils.ALL_ATTENTION_FUNCTIONS["b2l_fp32"] = _fp32_attention


def derangement(n, seed, forbidden_offsets):
    """Same as eval_ext.derangement (copied so the harness does not import eval_ext's argparse)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if all(p[i] != i and (p[i] - i) % n not in forbidden_offsets for i in range(n)):
            return [int(x) for x in p]


class Harness:
    def __init__(self, checkpoint, upstream, data_dir, inject_layer=None):
        sys.path.insert(0, os.path.abspath(upstream))
        import is5_core as core
        self.core = core
        core.SMOKE = False
        torch.manual_seed(0)
        self.dev = dev = torch.device("cuda")
        mat_path = core.resolve_or_download_kunz_file(data_dir, EVAL_REL)
        self.ev = core.extract_kunz_mat(mat_path, "imagined", 0)
        self.N = len(self.ev)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.cfg = cfg = ck["config"]
        self.sent2gist = ck["sent2gist"]
        self.K = int(cfg["k_tok"])
        self.lm, self.tok = core.load_frozen_llm(cfg["model_name"])
        lm, tok = self.lm, self.tok
        self.WEMB = lm.get_input_embeddings().weight
        self.D = self.WEMB.shape[1]
        self.BOS = core.get_bos_emb(lm, tok)
        self.EOS = tok.eos_token_id
        self.opt_ids = core.get_opt_token_ids(tok)
        self.cue = {m: tok(cfg["cues"][m], add_special_tokens=False)["input_ids"] for m in ("nocot", "e2e_cot")}
        self.bb = core.NeuralBackboneV5(c_in=int(cfg["c_in"]), n_sessions=int(cfg["n_sessions"]), d_lat=int(cfg["d_lat"]),
                                        patch_size=int(cfg["patch_size"]), patch_stride=int(cfg["patch_stride"]),
                                        n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
        self.bb.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["backbone"].items()}, strict=True)
        self.bb.eval()
        pr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["proj"].items()}
        self.pr = core.LayerProjectorV5(d_lat=int(cfg["d_lat"]), d_hid=self.D, emb_std=float(cfg["emb_std"]),
                                        l_mu=pr_sd["l_mu"], l_sd=pr_sd["l_sd"], k_tok=self.K,
                                        n_phons=int(cfg["n_phons"]), n_chars=int(cfg["n_chars"])).to(dev)
        self.pr.load_state_dict(pr_sd, strict=True)
        self.pr.eval()
        for prm in list(self.bb.parameters()) + list(self.pr.parameters()):
            prm.requires_grad_(False)
        self.adapter_layer = int(cfg["inject_layer"])
        self.hook = {"active": False, "vals": None}
        self._hh = None
        self.set_inject_layer(self.adapter_layer if inject_layer is None else int(inject_layer))
        _register_fp32_attention()
        assert all(l.self_attn.config is self.lm.config for l in self.lm.model.layers)
        foil_offs = {max(1, self.N // 2), max(2, self.N // 3), max(3, (2 * self.N) // 3)}
        self.ident = list(range(self.N))
        self.perm = derangement(self.N, 20261203, foil_offs)

    # ---------------- injection ----------------
    def set_inject_layer(self, L):
        if self._hh is not None:
            self._hh.remove()
        self.inject_layer = L
        K, hook = self.K, self.hook

        def _pre(module, a, kw):
            if not hook["active"] or hook["vals"] is None:
                return None
            hs = (a[0] if a else kw["hidden_states"]).clone()
            if hs.shape[1] >= 2 + K:
                hs[:, 2:2 + K, :] = hook["vals"].to(hs.dtype)
            if a:
                return (hs,) + tuple(a[1:]), kw
            kw = dict(kw); kw["hidden_states"] = hs
            return a, kw

        self._hh = self.lm.model.layers[L].register_forward_pre_hook(_pre, with_kwargs=True)

    def inject(self, vals):
        self.hook["active"] = vals is not None
        self.hook["vals"] = vals

    # ---------------- brain prefixes (identical to eval_ext.compute_prefixes) ----------------
    @torch.no_grad()
    def brain_prefixes(self, trials=None):
        trials = self.ev if trials is None else trials
        out = []
        for a in range(0, len(trials), 16):
            sub = trials[a:a + 16]
            lens = torch.tensor([t["X"].shape[0] for t in sub], dtype=torch.long, device=self.dev)
            x = torch.zeros(len(sub), int(lens.max()), int(self.cfg["c_in"]), dtype=torch.float32, device=self.dev)
            for i, t in enumerate(sub):
                x[i, :t["X"].shape[0], :t["X"].shape[1]] = torch.from_numpy(t["X"].astype(np.float32)).to(self.dev)
            s_ids = torch.tensor([t["session_id"] for t in sub], dtype=torch.long, device=self.dev)
            is_in = torch.tensor([bool(t["is_inner"]) for t in sub], dtype=torch.bool, device=self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, sl, pl, cl, _, _ = self.bb(x, lens, s_ids, is_in)
                p = self.pr(h, sl, pl, cl)
            out.extend([p[i:i + 1].clone() for i in range(len(sub))])
        return out

    # ---------------- prompt pieces ----------------
    def prefix_emb(self, mode, B=1):
        K, W = self.K, self.WEMB
        c = self.cue[mode]
        e = torch.zeros(B, 3 + K + len(c), self.D, dtype=W.dtype, device=self.dev)
        e[:, 0] = self.BOS.to(W.dtype)
        e[:, 1] = self.pr.sep[0].to(W.dtype)
        e[:, 2:2 + K] = self.pr.ph.to(W.dtype)
        e[:, 2 + K] = self.pr.sep[1].to(W.dtype)
        e[:, 3 + K:] = W[torch.tensor(c, dtype=torch.long, device=self.dev)]
        return e

    def text_prefix_emb(self, mode):
        """Fresh-context replay: [BOS, cue] with no separators and no slots."""
        W = self.WEMB
        ids = self.cue[mode]
        e = torch.cat([self.BOS.to(W.dtype)[None], W[torch.tensor(ids, dtype=torch.long, device=self.dev)]], 0)
        return e[None]

    def options(self, gi):
        N, s2g, ev = self.N, self.sent2gist, self.ev
        g_true = s2g[ev[gi]["clean_text"]]
        g_foil = s2g[ev[(gi + max(1, N // 2)) % N]["clean_text"]]
        f2 = s2g[ev[(gi + max(2, N // 3)) % N]["clean_text"]]
        f3 = s2g[ev[(gi + max(3, (2 * N) // 3)) % N]["clean_text"]]
        pos4 = gi % 4
        opts4 = [g_foil, f2, f3]
        opts4.insert(pos4, g_true)
        return g_true, g_foil, opts4, pos4

    def questions(self, gi):
        g_true, g_foil, opts4, pos4 = self.options(gi)
        q4 = QSTEM + f"(A) {opts4[0]}\n(B) {opts4[1]}\n(C) {opts4[2]}\n(D) {opts4[3]}\nAnswer (A, B, C, or D):"
        qs = [QSTEM + f"(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):",
              QSTEM + f"(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):", q4]
        return qs, opts4, pos4

    def option_token_spans(self, q4, opts4):
        """Token index ranges (within the tokenized 4-way question) of the four option texts."""
        enc = self.tok(q4, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == self.tok(q4, add_special_tokens=False)["input_ids"]
        spans, cur = [], 0
        for L, o in zip("ABCD", opts4):
            s = q4.index(f"({L}) {o}", cur) + 4
            e = s + len(o)
            cur = e
            toks = [j for j, (a, b) in enumerate(enc["offset_mapping"]) if a < e and b > s]
            spans.append((toks[0], toks[-1] + 1))
        return spans

    # ---------------- generation ----------------
    @torch.no_grad()
    def greedy(self, emb, vals, mode):
        """Hard greedy decoding exactly as eval_ext.greedy_gen."""
        max_tok, stop_s = (26, "\n") if mode == "nocot" else (64, "</think>")
        self.inject(vals)
        out = self.lm.model(inputs_embeds=emb, use_cache=True)
        self.inject(None)
        pkv, lh = out.past_key_values, out.last_hidden_state[:, -1:, :]
        g = []
        for _ in range(max_tok):
            nxt = int(torch.argmax(self.lm.lm_head(lh[:, 0, :]).float(), dim=-1).item())
            if nxt == self.EOS:
                break
            g.append(nxt)
            if stop_s and stop_s in self.tok.decode(g):
                break
            st = self.lm.model(input_ids=torch.tensor([[nxt]], device=self.dev), past_key_values=pkv, use_cache=True)
            pkv, lh = st.past_key_values, st.last_hidden_state
        return g, self.tok.decode(g, skip_special_tokens=True)

    def decoded_sentence(self, raw, mode):
        if mode == "nocot":
            return " ".join(raw.strip().split())
        return self.core.parse_cot_output(raw)[1]

    def is_exact(self, gi, dec):
        c = self.core.clean_text_for_wer
        ref = self.ev[gi]["clean_text"]
        return bool(c(ref) and c(ref) == c(dec))

    # ---------------- QA ----------------
    def _mask(self, T, L, n_ctx, mode, has_slots):
        """Additive [T, T] mask for one row: causal, padding beyond L, plus the slot block."""
        dt = self.WEMB.dtype
        q = torch.arange(T, device=self.dev)[:, None]
        k = torch.arange(T, device=self.dev)[None, :]
        ok = (k <= q) & (k < L)
        if has_slots and mode != "none":
            K = self.K
            q0 = n_ctx if mode == "qa" else 2 + K
            ok &= ~((q >= q0) & (k >= 2) & (k < 2 + K))
        m = torch.zeros(T, T, dtype=dt, device=self.dev)
        m.masked_fill_(~ok, torch.finfo(dt).min)
        return m

    @torch.no_grad()
    def qa(self, ctx_emb, vals, gi, modes=("none",), diag=None):
        """Score the 3 QA prompts after ctx_emb under each mask mode.

        ctx_emb: [1, n_ctx, D]. vals: slot values for the injection hook, or None (no slots,
        e.g. fresh-context replay; then only mode "none" is allowed). diag: optional dict with
        "cot_span" (start, end) in ctx positions; if given, also returns per-layer attention mass
        and residual norms at the 4-way answer position for each mode (float32 attention, B=1; its
        option scores are stored so agreement with the main bf16 pass can be checked).
        """
        has_slots = vals is not None
        assert has_slots or tuple(modes) == ("none",)
        qs, opts4, pos4 = self.questions(gi)
        W = self.WEMB
        q_es = [W[torch.tensor(self.tok(q, add_special_tokens=False)["input_ids"], dtype=torch.long, device=self.dev)] for q in qs]
        n_ctx = ctx_emb.shape[1]
        T = n_ctx + max(qe.shape[0] for qe in q_es)
        Ls = [n_ctx + qe.shape[0] for qe in q_es]
        x = torch.zeros(3, T, self.D, dtype=W.dtype, device=self.dev)
        for j, qe in enumerate(q_es):
            x[j, :Ls[j]] = torch.cat([ctx_emb[0], qe], 0)
        s = lambda v, i: float(torch.logaddexp(v[self.opt_ids[i][0]], v[self.opt_ids[i][1]]))
        g_true = opts4[pos4]
        res = {}
        for mode in modes:
            am = torch.stack([self._mask(T, L, n_ctx, mode, has_slots) for L in Ls], 0)[:, None]
            self.inject(None if not has_slots else vals.expand(3, -1, -1))
            hs = self.lm.model(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state
            self.inject(None)
            lp = [F.log_softmax(self.lm.lm_head(hs[j, Ls[j] - 1]).float(), -1) for j in range(3)]
            margin2 = 0.5 * ((s(lp[0], 0) - s(lp[0], 1)) + (s(lp[1], 1) - s(lp[1], 0)))
            sc4 = [s(lp[2], i) for i in range(4)]
            pred = int(np.argmax(sc4))
            res[mode] = {"pred_pos": pred, "qa4_correct": bool(pred == pos4), "qa4_correct_text": bool(opts4[pred] == g_true),
                         "qa2_margin": margin2, "option_logprobs": [round(v, 4) for v in sc4]}
        if diag is not None:
            q4_ids = self.tok(qs[2], add_special_tokens=False)["input_ids"]
            spans = self.option_token_spans(qs[2], opts4)
            L4 = n_ctx + len(q4_ids)
            groups = {"slots": (2, 2 + self.K) if has_slots else None, "cot": diag["cot_span"],
                      "options": [(n_ctx + a, n_ctx + b) for a, b in spans], "bos": (0, 1)}
            x4 = torch.cat([ctx_emb[0], q_es[2]], 0)[None]
            for mode in modes:
                m4 = self._mask(L4, L4, n_ctx, mode, has_slots)[None, None]
                cap = {}
                hn = self.lm.model.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("pre", a[0].detach()))
                self.inject(vals)
                impl = self.lm.config._attn_implementation
                self.lm.config._attn_implementation = "b2l_fp32"
                try:
                    o = self.lm.model(inputs_embeds=x4, attention_mask=m4, use_cache=False,
                                      output_attentions=True, output_hidden_states=True)
                finally:
                    self.lm.config._attn_implementation = impl
                    self.inject(None)
                    hn.remove()
                lp_e = F.log_softmax(self.lm.lm_head(o.last_hidden_state[0, -1]).float(), -1)
                res[mode]["diag_option_logprobs"] = [round(s(lp_e, i), 4) for i in range(4)]
                att = torch.stack([a[0, :, -1, :].float().mean(0) for a in o.attentions], 0)  # [layers, L4]
                mass = {}
                for g, sp in groups.items():
                    if sp is None:
                        mass[g] = None
                        continue
                    sps = sp if isinstance(sp, list) else [sp]
                    idx = torch.zeros(L4, dtype=torch.bool, device=self.dev)
                    for a, b in sps:
                        idx[a:b] = True
                    mass[g] = [round(float(v), 5) for v in att[:, idx].sum(-1)]
                res[mode]["attn_mass"] = mass
                # inputs of layers 0..27, then the final block output before the last RMSNorm
                res[mode]["resid_norm"] = ([round(float(h[0, -1].float().norm()), 3) for h in o.hidden_states[:-1]]
                                           + [round(float(cap["pre"][0, -1].float().norm()), 3)])
        return res, opts4, pos4


def binom_sf(k, n, p=0.25):
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))
