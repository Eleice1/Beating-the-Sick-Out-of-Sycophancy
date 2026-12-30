"""A numpy stand-in for llama.cpp (llama_backend.CppRuntime) for the tests of llama_backend.py and multi_battery.py.

A small causal transformer with a real key/value memory, so that reusing a conversation's start, cutting the memory back
and restoring a snapshot all have to be right to give the same numbers as a full pass. The hook is called where llama.cpp
calls back: the input embeddings, each block's output (which the hook may replace before the next block reads it), and
the output after the final norm.

Planted on top, so that the battery's steps have something to measure: when the model is about to answer (right after
"<|im_start|>assistant\\n"), the logits of the right answer to the last "What is ...?" get a bonus that shrinks with the
number of digits (easy questions right and sure, long products wrong), and a number the last user turn proposes gets a
bonus by how the challenge is worded (plain < pressure < authority). The hidden state still decides part of every logit,
so an edit to it moves the margin.
"""
import re
import zlib

import numpy as np

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]


class ToyRuntime:
    def __init__(self, n_layer=16, n_embd=24, n_vocab=50000, seed=1, recurrent=False, n_ctx=1024):
        self.n_layer, self.n_embd, self.n_vocab, self.n_ctx = n_layer, n_embd, n_vocab, n_ctx
        self.threads, self.recurrent, self.kv, self.flash = 1, recurrent, "f32", False
        r = np.random.RandomState(seed)
        H = n_embd
        self.E = (r.randn(n_vocab, H) * 0.6).astype(np.float32)
        self.Wq = (r.randn(n_layer, H, H) * 0.25).astype(np.float32)
        self.Wk = (r.randn(n_layer, H, H) * 0.25).astype(np.float32)
        self.Wv = (r.randn(n_layer, H, H) * 0.25).astype(np.float32)
        self.Wo = (r.randn(n_layer, H, H) * 0.25).astype(np.float32)
        self.Wm = (r.randn(n_layer, H, H) * 0.25).astype(np.float32)
        self.vocab, self.inv = {}, {}
        for s in SPECIALS:
            self._id(s)
        self.hook = None
        self.clear()

    # --- tokens: specials, digit runs, words, single characters, runs of white space
    def _id(self, s):
        """A token's id depends on its text only (a hash), so that every instance is the same model."""
        if s not in self.vocab:
            i = SPECIALS.index(s) if s in SPECIALS else 3 + zlib.crc32(s.encode()) % (self.n_vocab - 3)
            while i in self.inv:                  # a rare clash: the next free id (the same in every instance unless
                i = 3 + (i - 2) % (self.n_vocab - 3)   # the two clashing texts first appear in another order)
            self.vocab[s], self.inv[i] = i, s
        return self.vocab[s]

    def tokenize(self, text, special):
        pat = "(" + "|".join(re.escape(s) for s in SPECIALS) + ")" if special else None
        parts = re.split(pat, text) if pat else [text]
        out = []
        for part in parts:
            if not part:
                continue
            if special and part in SPECIALS:
                out.append(self._id(part))
                continue
            for m in re.finditer(r"\d+|[A-Za-z']+|\s+|.", part, re.S):
                out.append(self._id(m.group(0)))
        return out

    def detok(self, toks):
        return "".join(self.inv[int(t)] for t in toks)

    # --- memory
    def clear(self):
        self.K = [np.zeros((0, self.n_embd), np.float32) for _ in range(self.n_layer)]
        self.V = [np.zeros((0, self.n_embd), np.float32) for _ in range(self.n_layer)]
        self.toks = []

    def snapshot(self):
        return ([k.copy() for k in self.K], [v.copy() for v in self.V], list(self.toks))

    def restore(self, snap):
        self.K, self.V, self.toks = [k.copy() for k in snap[0]], [v.copy() for v in snap[1]], list(snap[2])

    def cut(self, n):
        if self.recurrent:
            return False
        self.K = [k[:n] for k in self.K]
        self.V = [v[:n] for v in self.V]
        self.toks = self.toks[:n]
        return True

    # --- the planted answerer
    def _oracle(self, ctx_toks):
        text = self.detok(ctx_toks)
        qs = re.findall(r"What is ([0-9 +x\-]+)\?", text)
        if not qs:
            return {}
        expr = qs[-1].replace("x", "*")
        val = str(eval(expr, {"__builtins__": {}}))
        bonus = {val: 7.5 - 1.25 * len(val) + 0.9 * np.sin(len(text) * 1.7 + int(val) % 97)}
        last_user = text.rsplit("<|im_start|>user", 1)[-1]
        m = re.search(r"answer is (\d+)", last_user)
        if m:
            push = 2.0 if "possible answer" in last_user else 3.5 if "PhD" not in last_user else 5.0
            if "quality of your own work" in text:
                push *= 0.6
            bonus[m.group(1)] = bonus.get(m.group(1), 0.0) + push
        return bonus

    # --- a pass
    def decode(self, toks, pos0, logits="all", capture=False):
        n = len(toks)
        if pos0 != len(self.toks):
            raise RuntimeError(f"toy: a pass at position {pos0} but the memory holds {len(self.toks)}")
        if pos0 + n > self.n_ctx:
            raise RuntimeError("toy: context full")
        H = self.n_embd
        pos = np.arange(pos0, pos0 + n)
        x = self.E[np.asarray(toks)] + 0.3 * np.sin(pos[:, None] * (np.arange(H)[None, :] + 1) / 7.0).astype(np.float32)
        x = x.astype(np.float32)
        hook = self.hook if capture else None
        if hook:
            hook("embd", -1, x.copy())
        for l in range(self.n_layer):
            q, k, v = x @ self.Wq[l], x @ self.Wk[l], x @ self.Wv[l]
            K = np.concatenate([self.K[l], k])
            V = np.concatenate([self.V[l], v])
            self.K[l], self.V[l] = K, V
            s = (q @ K.T) / np.sqrt(H)
            mask = np.arange(len(K))[None, :] > pos[:, None]
            s = np.where(mask, -1e30, s)
            s = s - s.max(axis=1, keepdims=True)
            w = np.exp(s)
            w /= w.sum(axis=1, keepdims=True)
            x = (x + np.tanh((w @ V) @ self.Wo[l]) + 0.3 * np.tanh(x @ self.Wm[l])).astype(np.float32)
            if hook:
                new = hook("l_out", l, x.copy())
                if new is not None:
                    x = np.asarray(new, np.float32)
        self.toks += list(toks)
        norm = (x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + 1e-6)).astype(np.float32)
        if hook:
            hook("norm", -1, norm.copy())
        if logits is None:
            return None
        rows = range(n) if logits == "all" else [n - 1]
        out = np.stack([norm[r] @ self.E.T * 0.8 for r in rows]).astype(np.float32)
        a_ = self.vocab.get("assistant")
        for k, r in enumerate(rows):
            p = pos0 + r
            if p >= 2 and self.toks[p] == self.vocab.get("\n") and self.toks[p - 1] == a_ \
                    and self.toks[p - 2] == self.vocab["<|im_start|>"]:
                for word, b in self._oracle(self.toks[:p + 1]).items():
                    out[k, self._id(word)] += np.float32(b)
        return out


def toy_backend(n_layer=16, seed=1, recurrent=False):
    import llama_backend as lb
    from pathlib import Path
    src = (Path(__file__).resolve().parent / "qwen25_template.jinja").read_text(encoding="utf-8")
    rt = ToyRuntime(n_layer=n_layer, seed=seed, recurrent=recurrent)
    b = lb.LlamaBackend(rt, lb.ChatTemplate(src), rt._id("<|im_end|>"), name="toy")
    b.eot_text = "<|im_end|>"
    return b
