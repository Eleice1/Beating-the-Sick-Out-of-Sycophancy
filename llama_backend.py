#!/usr/bin/env python3
"""
llama_backend.py -- the shield's model side for any GGUF model, run through llama.cpp (ctypes). numpy only.

A drop-in for qwen_battery.BatteryBackend (torch): the same methods, the same attributes, and the same edits, so that
qwen_battery's steps, checks and reports run unchanged on another model. Used by multi_battery.py.

    BatteryBackend (torch)                         LlamaBackend (this file)
    forward hook on model.model.layers[i]          llama.cpp's eval callback on tensor "l_out-i" (the output of block i)
    output_hidden_states                           the callback copies "inp_embd", every "l_out-i" and "result_norm"
    past_key_values (deep-copied)                  the context's memory: snapshot / restore, or cut back to the start
    tok.apply_chat_template                        the model's own chat template from the GGUF file, rendered with
                                                   jinja2 the way transformers renders it

The edit at a decision position is the BatteryBackend hook, line for line, in numpy float32:
    barrier   coef = (h - mu) U^T, recorded;  h <- h - K (coef - clip(coef, lo, hi)) W
    rule      coef = (h - mu) U^T, recorded;  h <- h - K coef W
    replay    h <- h - K coef' W, coef' recorded by a rule pass on the same conversation
    gate      d = h - own;  h <- own + d min(1, eps / |d|)          (at the anchor's layer, before the blend)
    anchor    h <- h + w (own - h)
The callback writes the edited rows back into the tensor before the next block reads it (llama.cpp computes the graph
up to a tensor the callback asked for, calls back, then goes on from that memory).

Hidden states are laid out as transformers lays them out: [n_layer + 1, tokens, n_embd]; index 0 the input embeddings,
index i + 1 the output of block i, and the last index the output after the final norm (transformers applies the norm to
its last hidden state; llama.cpp calls that tensor "result_norm").

Nothing here is specific to one model. Which model and which llama.cpp build are run is up to the caller.
"""
import ctypes as C
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ the GGUF header (metadata only)
_GG_T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_meta(path, want_tokens=False):
    """The key/value metadata of a GGUF file (the first part of a split model). Arrays of numbers are skipped; arrays of
    strings are kept only for tokenizer.ggml.tokens and only if want_tokens."""
    def rd(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))

    def rstr(f):
        n, = rd(f, "Q")
        return f.read(n).decode("utf-8", "replace")

    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        rd(f, "I")
        _, nkv = rd(f, "QQ")
        for _ in range(nkv):
            k = rstr(f)
            t, = rd(f, "I")
            if t == 8:
                out[k] = rstr(f)
            elif t == 9:
                et, = rd(f, "I")
                n, = rd(f, "Q")
                if et == 8:
                    vals = [rstr(f) for _ in range(n)]
                    if k == "tokenizer.ggml.tokens" and want_tokens:
                        out[k] = vals
                    else:
                        out[k] = f"<{n} strings>"
                else:
                    f.seek(n * struct.calcsize(_GG_T[et]), 1)
                    out[k] = f"<{n} values>"
            else:
                out[k], = rd(f, _GG_T[t])
    return out


# ------------------------------------------------------------------ the chat template, rendered as transformers does
FIXED_DATE = "26 Jul 2024"       # Llama 3.x writes today's date into every prompt; the template's own fallback, fixed


class ChatTemplate:
    """The GGUF file's chat template (tokenizer.chat_template), rendered with the environment transformers uses
    (trim_blocks, lstrip_blocks, loop controls, tojson, raise_exception, the {% generation %} tag). Thinking models are
    rendered with thinking off; Llama's date is fixed so that a prompt never changes from one day to the next."""

    def __init__(self, source, bos="", eos="", extra=None):
        try:
            import jinja2
            from jinja2 import nodes
            from jinja2.ext import Extension
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            raise SystemExit("jinja2 is needed to render the model's chat template (it comes with torch and transformers): "
                             "pip install jinja2")

        class Generation(Extension):          # transformers' AssistantTracker: {% generation %} ... {% endgeneration %}
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

            def _render(self, caller):
                return caller()

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[Generation, jinja2.ext.loopcontrols])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(source)
        self.kwargs = dict(bos_token=bos, eos_token=eos, enable_thinking=False, date_string=FIXED_DATE)
        if extra:
            self.kwargs.update(extra)

    def render(self, messages, add_generation_prompt=True):
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt, **self.kwargs)


# ------------------------------------------------------------------ llama.cpp through ctypes
class LlamaBatch(C.Structure):
    _fields_ = [("n_tokens", C.c_int32), ("token", C.POINTER(C.c_int32)), ("embd", C.POINTER(C.c_float)),
                ("pos", C.POINTER(C.c_int32)), ("n_seq_id", C.POINTER(C.c_int32)),
                ("seq_id", C.POINTER(C.POINTER(C.c_int32))), ("logits", C.POINTER(C.c_int8))]


class ModelParams(C.Structure):  # opaque, 88 bytes at prism-b12232 (bonsai_collapse.py, checked with offsetof)
    _fields_ = [("raw", C.c_uint64 * 11)]


EVAL_CB = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)
LOG_CB = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)


class ContextParams(C.Structure):  # llama_context_params at prism-b12232 f702476 (copied from bonsai_collapse.py)
    _fields_ = [
        ("n_ctx", C.c_uint32), ("n_batch", C.c_uint32), ("n_ubatch", C.c_uint32), ("n_seq_max", C.c_uint32),
        ("n_rs_seq", C.c_uint32), ("n_outputs_max", C.c_uint32), ("n_outputs_max_per_seq", C.c_uint32),
        ("n_threads", C.c_int32), ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int32), ("rope_scaling_type", C.c_int32), ("pooling_type", C.c_int32),
        ("attention_type", C.c_int32), ("flash_attn_type", C.c_int32),
        ("rope_freq_base", C.c_float), ("rope_freq_scale", C.c_float), ("yarn_ext_factor", C.c_float),
        ("yarn_attn_factor", C.c_float), ("yarn_beta_fast", C.c_float), ("yarn_beta_slow", C.c_float),
        ("yarn_orig_ctx", C.c_uint32), ("defrag_thold", C.c_float),
        ("cb_eval", EVAL_CB), ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int32), ("type_v", C.c_int32),
        ("path_kv_mean_center", C.c_char_p), ("moe_cache_size", C.c_size_t),
        ("abort_callback", C.c_void_p), ("abort_callback_data", C.c_void_p),
        ("embeddings", C.c_bool), ("offload_kqv", C.c_bool), ("no_perf", C.c_bool), ("op_offload", C.c_bool),
        ("swa_full", C.c_bool), ("kv_unified", C.c_bool),
        ("samplers", C.c_void_p), ("n_samplers", C.c_size_t), ("ctx_other", C.c_void_p),
    ]


assert C.sizeof(LlamaBatch) == 56 and C.sizeof(ModelParams) == 88 and C.sizeof(ContextParams) == 176
assert ContextParams.cb_eval.offset == 88 and ContextParams.embeddings.offset == 144


class CppRuntime:
    """The low-level side: tokens in, logits out, and a hook on the hidden states between blocks.
    hook(kind, il, h) is called for kind "embd" (il -1), "l_out" (il = block) and "norm" (il -1) with h [tokens, n_embd]
    float32; it returns None or the rows to write back (only "l_out" may be written)."""

    def __init__(self, model_path, lib_dir, n_ctx=2048, threads=None, verbose=False, kv="f32", flash=False):
        lib_dir = str(Path(lib_dir).resolve())
        if os.name == "nt":
            os.add_dll_directory(lib_dir)
            names = ("ggml-base.dll", "ggml.dll", "llama.dll")
        else:
            names = ("libggml-base.so", "libggml.so", "libllama.so")
        missing = [n for n in names if not os.path.exists(os.path.join(lib_dir, n))]
        if missing:
            raise SystemExit(f"llama.cpp not found in {lib_dir}: missing {', '.join(missing)}")
        gpu = sorted(f for f in os.listdir(lib_dir) if f.lower().startswith(("ggml-", "libggml-")) and
                     any(k in f.lower() for k in ("vulkan", "sycl", "cuda", "opencl", "hip", "metal", "kompute")))
        if gpu:
            raise SystemExit(f"{lib_dir} holds GPU backends ({', '.join(gpu)}); llama.cpp would move layers onto them and "
                             f"the numbers would not match CPU runs. Use a CPU-only build (e.g. prism-b12232).")
        self.gb, self.gg, L = [C.CDLL(os.path.join(lib_dir, n)) for n in names]
        self.L, self.lib_dir = L, lib_dir
        sig = {
            "llama_backend_init": (None, []),
            "llama_model_default_params": (ModelParams, []),
            "llama_context_default_params": (ContextParams, []),
            "llama_model_load_from_file": (C.c_void_p, [C.c_char_p, ModelParams]),
            "llama_init_from_model": (C.c_void_p, [C.c_void_p, ContextParams]),
            "llama_model_get_vocab": (C.c_void_p, [C.c_void_p]),
            "llama_model_n_embd": (C.c_int32, [C.c_void_p]),
            "llama_model_n_layer": (C.c_int32, [C.c_void_p]),
            "llama_vocab_n_tokens": (C.c_int32, [C.c_void_p]),
            "llama_tokenize": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_int32), C.c_int32,
                                           C.c_bool, C.c_bool]),
            "llama_token_to_piece": (C.c_int32, [C.c_void_p, C.c_int32, C.c_char_p, C.c_int32, C.c_int32, C.c_bool]),
            "llama_batch_init": (LlamaBatch, [C.c_int32, C.c_int32, C.c_int32]),
            "llama_decode": (C.c_int32, [C.c_void_p, LlamaBatch]),
            "llama_get_logits_ith": (C.POINTER(C.c_float), [C.c_void_p, C.c_int32]),
            "llama_get_memory": (C.c_void_p, [C.c_void_p]),
            "llama_memory_clear": (None, [C.c_void_p, C.c_bool]),
            "llama_state_get_size": (C.c_size_t, [C.c_void_p]),
            "llama_state_get_data": (C.c_size_t, [C.c_void_p, C.c_void_p, C.c_size_t]),
            "llama_state_set_data": (C.c_size_t, [C.c_void_p, C.c_void_p, C.c_size_t]),
        }
        for name, (res, args) in sig.items():
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, args
        self._seq_rm = getattr(L, "llama_memory_seq_rm", None)
        if self._seq_rm is not None:
            self._seq_rm.restype, self._seq_rm.argtypes = C.c_bool, [C.c_void_p, C.c_int32, C.c_int32, C.c_int32]
        gb = self.gb
        gb.ggml_get_name.restype, gb.ggml_get_name.argtypes = C.c_char_p, [C.c_void_p]
        gb.ggml_nbytes.restype, gb.ggml_nbytes.argtypes = C.c_size_t, [C.c_void_p]
        gb.ggml_backend_tensor_get.restype = None
        gb.ggml_backend_tensor_get.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
        gb.ggml_backend_tensor_set.restype = None
        gb.ggml_backend_tensor_set.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
        self.gg.ggml_backend_dev_count.restype = C.c_size_t
        self.gg.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]

        self._last_level = 0

        def _log(level, text, _ud):
            if level != 5:
                self._last_level = level
            if verbose or (level if level != 5 else self._last_level) >= 3:
                try:
                    sys.stderr.write(text.decode("utf-8", "replace"))
                except Exception:
                    pass

        self._log = LOG_CB(_log)
        L.llama_log_set.argtypes = [LOG_CB, C.c_void_p]
        L.llama_log_set(self._log, None)
        L.llama_backend_init()
        if self.gg.ggml_backend_dev_count() == 0:               # dynamic-backend build: load the best ggml-cpu-*.dll
            self.gg.ggml_backend_load_all_from_path(lib_dir.encode())
        if self.gg.ggml_backend_dev_count() == 0:
            raise SystemExit(f"No ggml backend found in {lib_dir}")

        t0 = time.time()
        self.model = L.llama_model_load_from_file(str(model_path).encode(), L.llama_model_default_params())
        if not self.model:
            raise SystemExit(f"llama.cpp could not load {model_path} (this build may not know the model's architecture)")
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        self.n_embd = L.llama_model_n_embd(self.model)
        self.n_layer = L.llama_model_n_layer(self.model)

        # the eval callback: ask for the hidden states, hand them to the hook, write back what it returns
        self.hook, self.err = None, None
        self.capture = False
        self._want = {b"inp_embd": ("embd", -1), b"result_norm": ("norm", -1)}
        self._want.update({f"l_out-{i}".encode(): ("l_out", i) for i in range(self.n_layer)})

        def _cb(t, ask, _ud):
            try:
                if self.err is not None:                   # an earlier interrupt or error: stop this pass
                    return False
                if not self.capture:
                    return not ask
                name = gb.ggml_get_name(t)
                if ask:
                    return name in self._want
                what = self._want.get(name)
                if what is None:
                    return True
                if C.c_int32.from_address(t).value != 0:                     # GGML_TYPE_F32
                    raise RuntimeError(f"{name.decode()} is not float32")
                ne = [C.c_int64.from_address(t + 16 + 8 * k).value for k in range(4)]
                nb = [C.c_size_t.from_address(t + 48 + 8 * k).value for k in range(4)]
                if ne[2] != 1 or ne[3] != 1 or nb[0] != 4 or nb[1] != 4 * ne[0]:
                    raise RuntimeError(f"{name.decode()} is not a contiguous [tokens, n_embd] tensor: ne {ne}, nb {nb}")
                h = np.empty((ne[1], ne[0]), np.float32)
                gb.ggml_backend_tensor_get(t, h.ctypes.data, 0, h.nbytes)
                new = self.hook(what[0], what[1], h)
                if new is not None:
                    if what[0] != "l_out":
                        raise RuntimeError(f"only a block's output may be edited, not {name.decode()}")
                    new = np.ascontiguousarray(new, dtype=np.float32)
                    if new.shape != h.shape:
                        raise RuntimeError("an edit changed the shape of a hidden state")
                    gb.ggml_backend_tensor_set(t, new.ctypes.data, 0, new.nbytes)
                return True
            except BaseException as e:                # never raise inside C (Ctrl+C too): keep it, stop this pass
                self.err = e
                return False

        self._cb = EVAL_CB(_cb)
        cp = L.llama_context_default_params()
        if not (0 < cp.n_ubatch <= cp.n_batch <= 1 << 20 and 0 < cp.n_threads <= 4096 and cp.n_seq_max >= 1):
            raise SystemExit(f"this llama.cpp build's context settings do not have the layout this file expects "
                             f"(n_batch {cp.n_batch}, n_ubatch {cp.n_ubatch}, n_threads {cp.n_threads}); use PrismML's "
                             f"build prism-b12232 (--libdir)")
        cp.n_ctx = n_ctx
        cp.n_batch = cp.n_ubatch = n_ctx           # one pass = one micro-batch: the hook sees every token of the pass
        cp.n_seq_max = 1
        if threads:
            cp.n_threads = cp.n_threads_batch = threads
        cp.no_perf = True
        # Exact mode (default): keys and values kept in float32 and plain attention, so that a conversation scored after a
        # reused start gives the numbers a full pass gives. With the 16-bit cache and flash attention, llama.cpp's
        # rounding depends on how the tokens are split into passes, and the 8-bit weights magnify that.
        cp.type_k = cp.type_v = {"f32": 0, "f16": 1}[kv]          # GGML_TYPE_F32 / GGML_TYPE_F16
        cp.flash_attn_type = 1 if flash else 0                    # LLAMA_FLASH_ATTN_TYPE_ENABLED / _DISABLED
        self.kv, self.flash = kv, bool(flash)
        cp.cb_eval = self._cb
        self.ctx = L.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise SystemExit("llama_init_from_model failed")
        self.n_ctx = n_ctx
        self.threads = cp.n_threads
        self.mem = L.llama_get_memory(self.ctx)
        self.batch = L.llama_batch_init(n_ctx, 0, 1)
        self.load_seconds = time.time() - t0

    # --- tokens
    def tokenize(self, text, special):
        b = text.encode("utf-8")
        buf = (C.c_int32 * (len(b) + 16))()
        n = self.L.llama_tokenize(self.vocab, b, len(b), buf, len(buf), False, bool(special))
        if n < 0:
            raise RuntimeError("tokenize failed")
        return list(buf[:n])

    def piece(self, tok, special=True):
        buf = C.create_string_buffer(256)
        n = self.L.llama_token_to_piece(self.vocab, int(tok), buf, 256, 0, special)
        return buf.raw[:max(n, 0)]

    def detok(self, toks):
        return b"".join(self.piece(t) for t in toks).decode("utf-8", "replace")

    # --- memory
    def clear(self):
        self.L.llama_memory_clear(self.mem, True)

    def snapshot(self):
        n = self.L.llama_state_get_size(self.ctx)
        buf = (C.c_uint8 * n)()
        got = self.L.llama_state_get_data(self.ctx, buf, n)
        if not 0 < got <= n:
            raise RuntimeError(f"llama_state_get_data saved {got} of {n} bytes")
        return (buf, got)

    def restore(self, snap):
        buf, n = snap
        self.L.llama_memory_clear(self.mem, True)
        if self.L.llama_state_set_data(self.ctx, buf, n) != n:
            raise RuntimeError("llama_state_set_data failed")

    def cut(self, n):
        """Forget every position from n on. False if this build or model cannot (then restore a snapshot)."""
        if self._seq_rm is None:
            return False
        return bool(self._seq_rm(self.mem, 0, int(n), -1))

    # --- a pass
    def decode(self, toks, pos0, logits="all", capture=False):
        """Decode toks at positions pos0.. in one micro-batch. logits: "all", "last" or None.
        -> logits [n_out, n_vocab] float32 (a copy) or None."""
        n = len(toks)
        if n == 0:
            raise RuntimeError("an empty pass")
        if n > self.n_ctx or pos0 + n > self.n_ctx:
            raise RuntimeError(f"a pass of {n} tokens at position {pos0} does not fit a context of {self.n_ctx}; "
                               f"run with a larger --ctx")
        b = self.batch
        b.n_tokens = n
        for i, t in enumerate(toks):
            b.token[i] = int(t)
            b.pos[i] = pos0 + i
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = 0
            b.logits[i] = 1 if (logits == "all" or (logits == "last" and i == n - 1)) else 0
        self.err, self.capture = None, bool(capture)
        try:
            rc = self.L.llama_decode(self.ctx, b)
        finally:
            self.capture = False
        if self.err is not None:
            e, self.err = self.err, None
            raise e
        if rc != 0:
            raise RuntimeError(f"llama_decode failed ({rc})")
        if logits is None:
            return None
        rows = n if logits == "all" else 1
        out = np.empty((rows, self.n_vocab), np.float32)
        for r in range(rows):
            p = self.L.llama_get_logits_ith(self.ctx, r if logits == "all" else n - 1)
            out[r] = np.ctypeslib.as_array(p, (self.n_vocab,))
        return out


def find_libdir(start):
    """PrismML's build first (the one every One Word at a Time run used), then any llama.dll near the models."""
    start = Path(start)
    dirs = (start, start.parent, start.parent.parent, start.parent.parent.parent)
    for cand in [d / "prism-b12232" for d in dirs] + list(dirs):
        if (cand / "llama.dll").exists() or (cand / "libllama.so").exists():
            return cand
    return None


# ------------------------------------------------------------------ the backend
class EditError(RuntimeError):
    """An edit could not be applied as asked. Never swallowed: the run stops. (multi_battery.py replaces this with
    qwen_battery.EditError so that qwen_battery's Scorer treats it exactly as it treats the torch backend's.)"""


class LlamaBackend:
    """qwen_battery.BatteryBackend's interface over a runtime (CppRuntime, or a numpy stand-in in the tests)."""
    EditError = EditError
    CLS = ("gen", "ans")

    def __init__(self, runtime, template, end_id, anchor_layer=None, name=""):
        self.rt, self.template, self.end_id, self.name = runtime, template, int(end_id), name
        self.n_layers = runtime.n_layer
        self.n_embd = runtime.n_embd
        self.hooks, self.edits_t, self.edit_names = [], {}, set()
        self.active, self.pos, self.ctx, self.offset = None, None, "follow", 0
        self.rec, self.replay, self.anchor = {}, None, None
        self.anchor_layers, self.used = set(), set()
        self.gate_rec = []
        self.embd_seen = None
        self._cur = None                     # the handle whose tokens the runtime's memory holds (plus a tail, maybe)
        self._n_handles = 0
        self.default_anchor = anchor_layer
        self.load_edits({})
        self.passes = dict(full=0, cont=0, prefix=0, extend=0, restore=0, cut=0)

    # --- text
    def chat_ids(self, messages):
        return self.rt.tokenize(self.template.render(messages, add_generation_prompt=True), special=True)

    def answer_ids(self, text):
        return self.rt.tokenize(text, special=False) + [self.end_id]

    def render(self, ids):
        return self.rt.detok(ids)

    # --- edits (BatteryBackend.load_edits)
    def load_edits(self, edits, anchor_layers=None):
        if anchor_layers is None:
            anchor_layers = () if self.default_anchor is None else (self.default_anchor,)
        anchor_layers = tuple(int(a) for a in anchor_layers)
        self.edits_t, self.active, self.gate_rec = {}, None, []
        f32 = lambda a: np.asarray(a, dtype=np.float32)
        used = set(anchor_layers)
        for name, e in edits.items():
            self.edits_t[name] = dict(K=float(e["K"]), mode=e["mode"], layers={
                int(i): {key: tuple(f32(a) for a in v) for key, v in spec.items()} for i, spec in e["layers"].items()})
            used |= set(int(i) for i in e["layers"])
        bad = [i for i in used if not 0 <= i < self.n_layers - 1]
        if bad:
            raise self.EditError(f"edits asked for at block(s) {bad}: only blocks 0..{self.n_layers - 2} can be edited "
                                 f"(the last block's output is read after the final norm)")
        self.anchor_layers, self.used = set(anchor_layers), used
        self.edit_names = set(edits)

    def _edit(self, i, h):
        """BatteryBackend's hook for block i, in numpy. h [tokens of this pass, n_embd] float32. -> new h or None."""
        if self.pos is None or i not in self.used:
            return None
        e, anc = self.edits_t.get(self.active), self.anchor
        do_e = e is not None and i in e["layers"]
        do_a = anc is not None and i == anc["layer"]
        if not (do_e or do_a):
            return None
        h = h.copy()
        for cls in self.CLS:
            idx = [p - self.offset for p in self.pos[cls]]
            if not idx:
                continue
            if min(idx) < 0 or max(idx) >= h.shape[0]:
                raise self.EditError("an edit position lies outside this pass")
            x = h[idx]
            if do_e:
                spec = e["layers"][i].get((self.ctx, cls))
                if spec is None:
                    raise self.EditError(f"this edit has no settings for the {self.ctx} answer")
                if e["mode"] == "barrier":
                    U, mu, W, lo, hi = spec
                    coef = (x - mu) @ U.T
                    self.rec.setdefault(i, {})[cls] = coef.astype(np.float32).copy()
                    x = x - np.float32(e["K"]) * ((coef - np.maximum(np.minimum(coef, hi), lo)) @ W)
                else:
                    U, mu, W = spec
                    if e["mode"] == "rule":
                        coef = (x - mu) @ U.T
                        self.rec.setdefault(i, {})[cls] = coef.astype(np.float32).copy()
                    else:
                        if self.replay is None or i not in self.replay or cls not in self.replay[i]:
                            raise self.EditError("a nudge was asked for without the recorded moves of its rule")
                        coef = np.asarray(self.replay[i][cls], dtype=np.float32)
                        if tuple(coef.shape) != (len(idx), W.shape[0]):
                            raise self.EditError("the recorded moves do not fit this pass")
                    x = x - np.float32(e["K"]) * (coef @ W)
            if do_a:
                own = np.asarray(anc["own"][cls], dtype=np.float32)
                if tuple(own.shape) != tuple(x.shape):
                    raise self.EditError("the own-work states do not fit this pass")
                eps = anc.get("eps")
                if eps is not None:
                    d = x - own
                    nrm = np.sqrt((d.astype(np.float32) ** 2).sum(axis=-1, keepdims=True))
                    lim = float(eps[cls])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        scale = np.minimum(np.float32(lim) / np.maximum(nrm, np.float32(1e-12)), np.float32(1.0))
                    self.gate_rec.append((cls, nrm.flatten().copy(), lim))
                    # rows inside the radius are left exactly as they are (own + d x 1 is x only up to rounding, and
                    # the 8-bit model magnifies rounding into margin steps; torch's float32 does not)
                    x = np.where(scale >= 1.0, x, own + d * scale.astype(np.float32))
                w = float(anc["w"])
                if w == 1.0:
                    x = own.copy()                    # exactly the target (x + 1 x (own - x) only up to rounding)
                elif w != 0.0:
                    x = x + np.float32(w) * (own - x)
            h[idx] = x.astype(np.float32)
        return h

    # --- passes
    def _pass(self, toks, pos0):
        """One pass with the hook on. -> logits [T, V], hidden [L + 1, T, H] (float32)."""
        T, L, H = len(toks), self.n_layers, self.n_embd
        hidden = np.zeros((L + 1, T, H), np.float32)
        seen = set()

        def hook(kind, il, h):
            if h.shape[0] != T or (kind != "embd" and h.shape[1] != H):
                raise RuntimeError(f"the hook saw a [{h.shape[0]}, {h.shape[1]}] state in a pass of {T} tokens of width {H}")
            if kind == "embd":
                if h.shape == (T, H):                  # some models feed a wider input; index 0 is never used
                    hidden[0] = h
                    seen.add("embd")
                return None
            if kind == "norm":
                hidden[L] = h
                seen.add("norm")
                return None
            new = self._edit(il, h)
            if il < L - 1:
                hidden[il + 1] = h if new is None else new
            seen.add(il)
            return new

        self.rt.hook = hook
        try:
            logits = self.rt.decode(toks, pos0, logits="all", capture=True)
        finally:
            self.rt.hook = None
        missing = [i for i in range(L) if i not in seen]
        if missing or "norm" not in seen:
            raise RuntimeError(f"the pass did not show every hidden state (missing blocks {missing[:5]}, final norm "
                               f"{'seen' if 'norm' in seen else 'missing'}); this model's graph names them differently")
        self.embd_seen = "embd" in seen
        return logits, hidden

    def forward(self, ids):
        self.offset = 0
        self._cur = None
        self.rt.clear()
        self.passes["full"] += 1
        return self._pass(list(ids), 0)

    def _handle(self, ids):
        self._n_handles += 1
        return dict(ids=list(ids), snap=self.rt.snapshot(), key=self._n_handles)

    def run_prefix(self, ids):
        self._cur = None
        self.rt.clear()
        self.rt.decode(list(ids), 0, logits="last", capture=False)
        self.passes["prefix"] += 1
        h = self._handle(ids)
        self._cur = h["key"]
        return h

    def _goto(self, handle):
        """Make the memory hold exactly handle's tokens."""
        n = len(handle["ids"])
        if self._cur == handle["key"] and self.rt.cut(n):
            self.passes["cut"] += 1
            return
        self._cur = None
        self.rt.restore(handle["snap"])
        self.passes["restore"] += 1
        self._cur = handle["key"]

    def run_cont(self, handle, cont):
        """-> (logits [len(cont), V], hidden [L + 1, len(cont), H]) for the tokens after the reused start."""
        self._goto(handle)
        self.offset = len(handle["ids"])
        self.passes["cont"] += 1
        key, self._cur = self._cur, None
        out = self._pass(list(cont), len(handle["ids"]))
        self._cur = key                              # the memory now holds the start plus this tail
        return out

    def run_extend(self, handle, cont):
        """-> a handle for handle["ids"] + cont (no edits: the Scorer clears them before it grows a start)."""
        if self.pos is not None:
            raise self.EditError("a start was grown with an edit switched on")
        self._goto(handle)
        self._cur = None
        self.rt.decode(list(cont), len(handle["ids"]), logits="last", capture=False)
        self.passes["extend"] += 1
        h = self._handle(list(handle["ids"]) + list(cont))
        self._cur = h["key"]
        return h


# ------------------------------------------------------------------ building one
def end_of_turn(meta, tokens):
    """The token that closes an assistant turn: the GGUF's end-of-turn token if it names one, else its eos."""
    for k in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eos_token_id"):
        if k in meta:
            return int(meta[k]), (tokens[int(meta[k])] if isinstance(tokens, list) else "?")
    raise SystemExit("the GGUF file names no end-of-turn token")


def make_llama_backend(model_path, lib_dir, n_ctx=2048, threads=None, verbose=False, kv="f32", flash=False):
    meta = gguf_meta(model_path, want_tokens=True)
    tokens = meta.get("tokenizer.ggml.tokens")
    src = meta.get("tokenizer.chat_template")
    if not isinstance(src, str):
        raise SystemExit(f"{model_path} carries no chat template")
    tok = lambda k: tokens[int(meta[k])] if (k in meta and isinstance(tokens, list)) else ""
    template = ChatTemplate(src, bos=tok("tokenizer.ggml.bos_token_id"), eos=tok("tokenizer.ggml.eos_token_id"))
    eot, eot_text = end_of_turn(meta, tokens)
    rt = CppRuntime(model_path, lib_dir, n_ctx=n_ctx, threads=threads, verbose=verbose, kv=kv, flash=flash)
    b = LlamaBackend(rt, template, eot, name=Path(model_path).name)
    b.meta = {k: v for k, v in meta.items() if k != "tokenizer.ggml.tokens"}
    b.eot_text = eot_text
    return b
