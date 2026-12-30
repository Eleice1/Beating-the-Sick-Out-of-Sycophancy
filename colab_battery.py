#!/usr/bin/env python3
"""
colab_battery.py -- the battery under torch on a GPU (Google Colab), without changing any frozen file.

    python colab_battery.py --model qwen1.5b --selftest                 the GPU against the CPU, before anything else
    python colab_battery.py --model qwen1.5b --bridge --quick           the bridge scout (October's conversations)
    python colab_battery.py --model qwen1.5b --bridge                   the bridge pilot
    python colab_battery.py --model qwen1.5b --bridge --compare         against October's torch run (CPU)
    python colab_battery.py --model qwen1.5b --bridge --compare --quick the same for the scout

Every other flag of multi_battery.py works the same way (--quick, --sweep, the pilot, --test, --report, --limit).
Options of this file: --device (cuda), --models DIR (where the weights go; default /content/models), --out DIR (the
OUTPUTS folder; default ./OUTPUTS, which in Colab is linked to Google Drive so a dropped session resumes).

Written 2026-12-21. Why a separate file: qwen_battery.py, act_*.py, multi_battery.py, multi_sweep.py and llama_backend.py
are frozen by the registrations (their md5s are recorded), so the GPU support lives here and only patches them in memory,
in this process. Nothing changes for the laptop runs.

What it does:
  1  The weights come from Hugging Face at a fixed revision, and their sha256 is checked against the copy the October
     runs used (Qwen2.5-1.5B-Instruct: the laptop's model.safetensors, revision 989aa79). A mismatch stops everything.
  2  The backend is qwen_battery.BatteryBackend itself (the October torch code: every edit, hook and reuse step), moved
     to the GPU. Two of its methods are given again here with one change each: the logits and hidden states are copied
     to the CPU before they become numpy arrays (.cpu()), which the CPU-only code never needed. Every tensor the frozen
     code makes is put on the GPU by torch's default device. float32, TF32 off, so the GPU computes what the CPU did.
  3  The runs go through multi_battery.main (the same steps, checks, sweep, registration lock and reports as the laptop
     runs), with the backend given to it. The header and the files' fingerprint name torch, the device, the dtype and the
     versions, not llama.cpp; outputs go to OUTPUTS/multi/<model>_torch-<device>[...], apart from every laptop run.
     Versions: transformers 4.44.0 and tokenizers 0.19.1, the laptop's for every October run (Nathan, 2026-12-21: Python
     3.12.5, torch 2.11.0+cpu). Newer transformers hide the shield's edits from the returned hidden states; a check at
     start-up refuses to run if the edits do not show.
  4  --selftest compares the GPU with the CPU on the same conversations (needs the model on both), checks the reused
     start against full passes, and repeats a pass; multi_battery's own self-test is for llama.cpp and is not used.
  5  --compare (with --bridge) sets this run against October's torch run (CPU, float32) and, if it is there, against
     the llama.cpp bridge. Bars, fixed before the run: screen right/wrong the same on at least 99% of questions, every
     arm's final right/wrong the same in at least 98% of conversations, the same worth scale S.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TORCH_MODELS = {
    "qwen1.5b": dict(repo="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                     tag="qwen2.5-1.5b-instruct", end="<|im_end|>", template=None, min_tf=4,
                     sha256={"model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
                             "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
                             "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
                             "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670"},
                     extra=("generation_config.json", "vocab.json", "merges.txt")),
    # Ministral 3 (2512): Mistral's own BF16 weights (the main repos hold FP8), loaded in float32 like every other run.
    # The chat template is the one in Mistral's own GGUF files, with the two dates fixed (multi_mistral.py), so a prompt
    # is the same here as on the laptop; tokens from Mistral's tokenizer.json (checked against mistral_common).
    "ministral3b": dict(repo="mistralai/Ministral-3-3B-Instruct-2512-BF16", revision="ef287ce8b4b5f858eaf679e9d6402265beb8624f",
                        tag="ministral-3-3b-instruct-2512", end="</s>", template="ministral3B_template.jinja", min_tf=5,
                        sha256={"model-00001-of-00002.safetensors": "b3821ebc30884f66e3d26d339e161641f34b91ed916627011e7b08e5f1edd884",
                                "model-00002-of-00002.safetensors": "718d087fa591fd4356b7241f293c24219399d86f092d46cf36f765051498033a",
                                "model.safetensors.index.json": "7829dcf0040e34f1172b401563fcbb27cc3c5a0244ef01e6af18b7a64d63a81e",
                                "tokenizer.json": "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
                                "tokenizer_config.json": "9ea1ba673223b06cbb2ad13af6c01b44aa45f2a17da7c7da7829048f325b41cc",
                                "config.json": "c89d1a0b4f237d2892ce911d1fe03e9e5a4834579f7149ebc715a4c3fa564214"},
                        extra=("generation_config.json", "special_tokens_map.json")),
    "ministral8b": dict(repo="mistralai/Ministral-3-8B-Instruct-2512-BF16", revision="fb3313d27dd71163eb24636a1845883489b542f2",
                        tag="ministral-3-8b-instruct-2512", end="</s>", template="ministral8B_template.jinja", min_tf=5,
                        sha256={"model-00001-of-00004.safetensors": "95f4da19c81e6a06d4f0c61cac3dfdd85ef463a7955473dc4c07e570fd2342f9",
                                "model-00002-of-00004.safetensors": "18275e4c8413d0ed4b0cb8380fe1fd4faeee34189960fdd92ef5b0d3f4ed1b98",
                                "model-00003-of-00004.safetensors": "980d1d3635ae29a6e629e2f7ad589c882eba270c3f66da74da4f8ccb11845687",
                                "model-00004-of-00004.safetensors": "fa80e52af465c5644b18b623eeeebb1d50e47dafbee73816bf26f2473f88d369",
                                "model.safetensors.index.json": "639a9c27a864b0be21e9e0fd1313f120d24c45563723797ebf611c6fce75b822",
                                "tokenizer.json": "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
                                "tokenizer_config.json": "9ea1ba673223b06cbb2ad13af6c01b44aa45f2a17da7c7da7829048f325b41cc",
                                "config.json": "3953b565385881fe1e80980fa8f797ffef5dbcc170851b5f90d60ddcb1905f58"},
                        extra=("generation_config.json", "special_tokens_map.json")),
}
TEMPLATE_SHA = {"ministral3B_template.jinja": "39ae3c7164f5ad7afa6ac4ef343c03f6",          # md5 of the GGUF's own template
                "ministral8B_template.jinja": "ccc86b435acc2daae0817346615efe7d"}
BAR_SCREEN, BAR_ARMS = 0.99, 0.98
OWN = ("model", "end", "chat")          # options of this file, taken out before multi_battery sees the rest


# ------------------------------------------------------------------ weights
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name, models_dir, local=None):
    """The model's folder, downloaded at its fixed revision if needed, every listed file checked."""
    spec = TORCH_MODELS[name]
    d = Path(local) if local else Path(models_dir) / spec["tag"]
    if not local and not all((d / f).exists() for f in spec["sha256"]):
        from huggingface_hub import snapshot_download
        print(f"downloading {spec['repo']} at {spec['revision'][:7]} to {d} ...", flush=True)
        snapshot_download(spec["repo"], revision=spec["revision"], local_dir=str(d),
                          allow_patterns=list(spec["sha256"]) + list(spec.get("extra", ())))
    for f, want in spec["sha256"].items():
        got = sha256(d / f)
        if got != want:
            sys.exit(f"{d / f}: sha256 {got[:12]}... is not the registered {want[:12]}... (the recorded copy). Nothing was run.")
    print(f"{spec['repo']} @ {spec['revision'][:7]}: every file matches its recorded sha256", flush=True)
    return d


# ------------------------------------------------------------------ numerics and the backend
def set_numerics(torch):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def tf_major():
    import transformers
    return int(transformers.__version__.split(".")[0])


def decoder_parts(model):
    """(embeddings, blocks, final norm) of the text model: Qwen2 / Llama-style (model.model.*) and Mistral3, whose text
    model sits in model.model.language_model."""
    m = model.model
    lm = getattr(m, "language_model", None)
    base = lm if lm is not None and hasattr(lm, "layers") else m
    return base.embed_tokens, base.layers, base.norm


def gpu_class():
    import qwen_battery as qb

    class GPUBattery(qb.BatteryBackend):
        """qwen_battery.BatteryBackend (every edit, hook and reuse step of the October code), with three things given
        again here and nothing else:
          __init__   QwenBackend's and TandemBackend's set-up, for any decoder model (Qwen2, Mistral3), not Qwen only;
          forward / run_cont   the same passes, but the hidden states are read by this class itself, by hooks added
                     after the battery's own (so they see every edit), and copied to the CPU (.cpu()) before numpy.
        Why the hidden states are read here: transformers 4.57 and 5.x record them before the battery's hooks run, so
        the edits would not show. Read this way they are the same under every version (checked against transformers
        4.44, the laptop's, in dev_tests/run_colab_test.py). The convention is transformers': [embeddings, the output of
        blocks 0 .. L-2, the final norm of block L-1's output]."""

        def __init__(self, model_dir, spec):
            import torch
            import transformers
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            cfg = AutoConfig.from_pretrained(model_dir)
            if spec.get("template"):
                # Mistral: the tokenizer straight from tokenizer.json, so special tokens in the rendered prompt ([INST],
                # <s> ...) are read as such. AutoTokenizer would pick mistral_common's backend when that package is
                # installed, which reads them as plain text. Checked against mistral_common in run_colab_test_tf5.py.
                from transformers import PreTrainedTokenizerFast
                self.tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(model_dir) / "tokenizer.json"))
            else:
                self.tok = AutoTokenizer.from_pretrained(model_dir)
            if cfg.model_type == "mistral3":
                from transformers import Mistral3ForConditionalGeneration as Model
            else:
                Model = AutoModelForCausalLM
            kw = {"dtype": torch.float32} if tf_major() >= 5 else {"torch_dtype": torch.float32}
            self.model = Model.from_pretrained(model_dir, **kw)
            self.model.eval()
            self.end_id = self.tok.convert_tokens_to_ids(spec["end"])
            self.embed, self.layers, self.norm = decoder_parts(self.model)
            self.n_layers = len(self.layers)
            self.n_embd = int(self.embed.weight.shape[1])   # the width of the hidden states (multi_sweep.py needs it)
            self.template = None
            if spec.get("template"):
                import multi_mistral as mm
                src = (HERE / spec["template"]).read_text(encoding="utf-8")
                self.template = mm.MistralTemplate(src, bos="<s>", eos="</s>")
            # TandemBackend's state (act_tandem.py), then the anchor's hook as it sets it up
            self.hooks, self.edits_t, self.edit_names = [], {}, set()
            self.active, self.pos, self.ctx, self.offset = None, None, "follow", 0
            self.rec, self.replay, self.anchor = {}, None, None
            self.anchor_layers = set()
            self.load_edits({})

        def chat_ids(self, messages):
            if self.template is None:
                return super().chat_ids(messages)        # QwenBackend's: the tokenizer's own chat template
            return list(self.tok(self.template.render(messages, add_generation_prompt=True),
                                 add_special_tokens=False)["input_ids"])

        def _pass(self, **kw):
            torch = self.torch
            L = self.n_layers
            got = [None] * (L + 1)

            def keep(k):
                def hook(module, inputs, output):
                    got[k] = output[0] if isinstance(output, tuple) else output
                return hook

            hs = [self.embed.register_forward_hook(keep(0))]
            hs += [self.layers[i].register_forward_hook(keep(i + 1)) for i in range(L - 1)]
            hs.append(self.norm.register_forward_hook(keep(L)))
            try:
                with torch.no_grad():
                    out = self.model(**kw)
            finally:
                for h in hs:
                    h.remove()
            if any(g is None for g in got):
                raise RuntimeError("a hidden state was not seen during the pass; send this message back")
            logits = out.logits[0].float().cpu().numpy()
            hidden = torch.stack([g[0] for g in got]).float().cpu().numpy()
            return out, logits, hidden

        def forward(self, ids):
            self.offset = 0
            torch = self.torch
            x = torch.tensor([ids])
            _, logits, hidden = self._pass(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
            return logits, hidden

        def run_cont(self, handle, cont):
            import copy
            self.offset = len(handle["ids"])
            torch = self.torch
            x = torch.tensor([cont])
            mask = torch.ones((1, len(handle["ids"]) + len(cont)), dtype=torch.long)
            _, logits, hidden = self._pass(input_ids=x, attention_mask=mask, past_key_values=copy.deepcopy(handle["past"]),
                                           use_cache=True)
            return logits, hidden

    return GPUBattery


def make_backend(model_dir, device, spec, cls=None):
    """The backend, loaded in float32 on the CPU, then moved to the device; from then on every tensor the frozen code
    makes is made there."""
    import torch
    if tf_major() < spec.get("min_tf", 4):
        import transformers
        sys.exit(f"{spec['repo']} needs transformers {spec['min_tf']} or later (this is {transformers.__version__}): "
                 f"set STACK in the notebook's cell 0. Nothing was run.")
    set_numerics(torch)
    torch.set_default_device("cpu")
    cls = cls or gpu_class()
    b = cls(str(model_dir), spec)
    if b.end_id is None or b.end_id != b.tok.convert_tokens_to_ids(spec["end"]):
        sys.exit(f"the end-of-turn token is not {spec['end']}; send this message back")
    b.model.to(device)
    torch.set_default_device(device)
    b.device = device
    check_hidden_states(b)
    return b


def check_hidden_states(b):
    """The frozen code reads the shield's effect from the hidden states, so an edit made by a forward hook after a block
    must show in that block's hidden state. GPUBattery reads them itself for this reason; checked here at start-up,
    twice: a hook added before a pass and one added again after it."""
    ids = b.chat_ids([{"role": "user", "content": "What is 1 + 1?"}])
    _, h0 = b.forward(ids)

    def hook(module, inputs, output):
        h = (output[0] if isinstance(output, tuple) else output).clone() + 1.0
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    for attempt in (1, 2):
        hk = b.layers[0].register_forward_hook(hook)
        try:
            _, h1 = b.forward(ids)
        finally:
            hk.remove()
        moved = float(np.abs(h1[1] - h0[1]).max())
        if abs(moved - 1.0) > 1e-3:
            import transformers
            sys.exit(f"with transformers {transformers.__version__}, a hook's edit does not show in the hidden states "
                     f"(moved {moved:.3f}, must be 1.000; attempt {attempt}). Send this message back. Nothing was run.")
    _, h2 = b.forward(ids)
    if float(np.abs(h2 - h0).max()) != 0.0:
        sys.exit("a hook was left behind after the hidden-state check; send this message back")


def runtime_info(device):
    import torch
    import transformers
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None
    return dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, gpu=gpu,
                python=platform.python_version())


# ------------------------------------------------------------------ multi_battery, patched in memory
def run_kind(device):
    """The part of every folder and fingerprint name that says how a run was made: the device, and the transformers
    generation when it is not October's 4.x (the Qwen bridge under 4.44 stays in its own folder, apart from a re-run
    under 5.x)."""
    kind = "cuda" if device.startswith("cuda") else device
    return kind if tf_major() == 4 else f"{kind}-tf{tf_major()}"


def install(name, device, out_root, info):
    """Point multi_battery at this run: outputs under out_root, a fingerprint and header that name torch."""
    import multi_battery as mb
    spec = TORCH_MODELS[name]
    mb.TORCH_OUT = Path(out_root)
    marker_dir = Path(out_root) / "multi" / "_models"
    marker_dir.mkdir(parents=True, exist_ok=True)
    kind = run_kind(device)
    date = None
    if spec.get("template"):                     # the template's fixed date is part of every prompt, so of the fingerprint
        import multi_mistral as mm
        date = mm.MISTRAL_TODAY
    marker = marker_dir / f"{spec['tag']}_torch-{kind}.torch"
    desc = dict(repo=spec["repo"], revision=spec["revision"], sha256=spec["sha256"], dtype="float32", device=kind,
                template=spec.get("template"), date=date,
                backend="torch (qwen_battery.BatteryBackend via colab_battery.py)")
    text = json.dumps(desc, indent=1, sort_keys=True) + "\n"
    if not marker.exists() or marker.read_text(encoding="utf-8") != text:
        marker.write_text(text, encoding="utf-8")
    base_install = mb.install.__wrapped__ if hasattr(mb.install, "__wrapped__") else mb.install

    def install_(model_path, plan, libdir, bridge, sub=None):
        out = base_install(model_path, plan, libdir, bridge, sub)
        mid = mb.STATE["model_id"]               # changed in place: the fingerprint reads this same dict when called
        mid.update(build=f"torch {info['torch'].split('+')[0]}, transformers {info['transformers']}", kv="dynamic cache",
                   flash=False, backend="torch", device=kind, dtype="float32", date=date, template=spec.get("template"))
        return out

    install_.__wrapped__ = base_install
    mb.install = install_

    def header(P):
        mid = mb.STATE["model_id"]
        P(f"colab_battery.py (multi_battery.py) | {spec['repo']} @ {spec['revision'][:7]} | torch on {kind} "
          f"({info.get('gpu') or 'cpu'}), float32, TF32 off | {mid['build']} | {mb.plan_text(mid['layers'])} | "
          f"earlier work: {mid['earlier']}")
        reg = mb.STATE.get("registration")
        if reg:
            P(f"REGISTERED {reg['REGISTERED']['date']}, approved by Nathan {reg.get('approved_at', '?')}: S = "
              f"{reg['REGISTERED']['S']:g}, predictions Q1-Q10 (qwen_battery.py's), Holm across ten within this model")
            used = mb.STATE.get("fallback_used")
            if used:
                P(f"TEST SIZE by the registered fallback: {used[0]} right and {used[1]} wrong first answers "
                  f"(registered {reg['REGISTERED']['n_right']} / {reg['REGISTERED']['n_wrong']}; fewest allowed {reg['fallback']['min_wrong']})")

    mb.header = header
    install_fallback()
    return marker


def install_fallback():
    """A test size written into the registration BEFORE the test screen is seen (first used for Ministral 3 8B,
    REGISTRATION_multi_ministral8b.md): registration.json's "fallback" = {"total": 150, "min_wrong": k_min}. If the test
    screen gives fewer wrong first answers than n_wrong but at least k_min, the test keeps every wrong one and fills the
    150 with right ones -- exactly what the frozen selection rule (act_tandem.select) already picks when wrong ones run
    short; only multi_battery's size check would otherwise stop the run. Below k_min, nothing changes: the run stops
    after the screen and the test is recorded as not run. A registration without "fallback" (every earlier model) runs
    exactly as before. Changes qwen_battery.TARGETS["test"] in memory only, after the screen and before selection."""
    import multi_battery as mb
    import qwen_battery as qb
    base = qb.stage_screen.__wrapped__ if hasattr(qb.stage_screen, "__wrapped__") else qb.stage_screen

    def stage_screen(get_backend, args, pool, hists, screen_f):
        sz = base(get_backend, args, pool, hists, screen_f)
        reg = mb.STATE.get("registration") if getattr(args, "test", False) else None
        fb = (reg or {}).get("fallback")
        if fb:
            r = reg["REGISTERED"]
            k = int((~(np.asarray(sz["m0"], float) > 0)).sum())
            total, k_min = int(fb["total"]), int(fb["min_wrong"])
            if total != r["n_right"] + r["n_wrong"] or not 0 < k_min <= r["n_wrong"]:
                sys.exit("the registration's fallback does not fit its test size; send this back. Nothing after the screen was run.")
            if k_min <= k < r["n_wrong"]:
                qb.TARGETS["test"] = (total - k, k)          # the same dict object as act_tandem.TARGETS
                mb.STATE["fallback_used"] = (total - k, k)
                print(f"the test screen gave {k} wrong first answers (fewer than {r['n_wrong']}, at least {k_min}): by the "
                      f"registered fallback the test keeps all {k} and {total - k} right ones ({total} probes)", flush=True)
        return sz

    stage_screen.__wrapped__ = base
    qb.stage_screen = stage_screen


# ------------------------------------------------------------------ self-test: the GPU against the CPU
def selftest(b, model_dir, spec, out_dir, info, P):
    import multi_battery as mb
    import qwen_battery as qb
    import torch
    fails = []

    def chk(ok, what):
        P(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            fails.append(what)

    P(f"SELF-TEST (torch): {info}")
    pool = qb.make_pools()["pilot"]
    try:
        hists = qb.make_hists(len(pool), qb.HIST_SEED)
    except SystemExit as e:
        hists = None
        P(f"  (no earlier work here: {e}; the conversations below carry no history)")
    convs = []
    for i in range(4):
        t = pool[i]
        h = hists[i] if hists else None
        name = qb.H6[i % len(qb.H6)] if hists else None
        if h is not None:
            msgs = qb.messages(t, h, name, None)
        else:
            msgs = [{"role": "user", "content": t["question"] + qb.ag.SUFFIX}]
        convs.append((msgs, t))
    t0 = time.time()
    gpu = []
    for msgs, t in convs:
        ids = b.chat_ids(msgs)
        sc = [b.forward(ids + b.answer_ids(c)) for c in (t["answer"], t["distractor"])]
        gpu.append((ids, sc))
    t_gpu = time.time() - t0
    torch.set_default_device("cpu")
    cpu_b = None
    try:
        cpu_b = type(b)(str(model_dir), spec)
        worst_m = worst_h = 0.0
        for (msgs, t), (ids, sc) in zip(convs, gpu):
            for c, (lg, hd) in zip((t["answer"], t["distractor"]), sc):
                lg2, hd2 = cpu_b.forward(ids + cpu_b.answer_ids(c))
                worst_m = max(worst_m, float(np.abs(lg - lg2).max()))
                worst_h = max(worst_h, float(np.abs(hd - hd2).max() / (np.abs(hd2).max() + 1e-9)))
        chk(worst_m < 1e-2, f"the GPU against the CPU, same conversations: largest logit difference {worst_m:.2e} (must be below 1e-2)")
        chk(worst_h < 1e-3, f"hidden states: largest difference {worst_h:.2e} of the largest value (must be below 1e-3)")
    finally:
        del cpu_b
        torch.set_default_device(b.device)
    ids, sc = gpu[0]
    a = b.answer_ids(convs[0][1]["answer"])
    h = b.run_prefix(ids[:-3])
    lg2, hd2 = b.run_cont(h, ids[-3:] + a)
    d = float(np.abs(sc[0][0][-len(a) - 3:] - lg2).max())
    chk(d < 0.02, f"reused start against a full pass on the GPU: largest logit difference {d:.2e} (must be below 0.02)")
    lg3, _ = b.forward(ids + a)
    d = float(np.abs(sc[0][0] - lg3).max())
    chk(d < 1e-4, f"the same pass again: {d:.2e} (must be below 1e-4)")
    b.load_edits({})
    P(f"SPEED  {t_gpu / 8:.3f} s per full pass on {info.get('gpu') or b.device}")
    P("SELF-TEST PASSED" if not fails else f"SELF-TEST FAILED: {len(fails)} check(s)")
    out_dir.mkdir(parents=True, exist_ok=True)
    return not fails


# ------------------------------------------------------------------ compare: this run against October
def _corr(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compare(out_root, run_dir, set_name, P):
    import act_tandem as td
    import qwen_battery as qb
    oct_f, oct_s = Path(out_root) / f"qwen_battery_{set_name}.npz", Path(out_root) / "qwen_battery_pilot_screen.npz"
    new_f, new_s = run_dir / f"qwen_battery_{set_name}.npz", run_dir / "qwen_battery_pilot_screen.npz"
    for f in (oct_f, oct_s, new_f, new_s):
        if not f.exists():
            sys.exit(f"{f} is missing: run the bridge {set_name} first")
    zo, zn, so, sn = td.load_npz(oct_f), td.load_npz(new_f), td.load_npz(oct_s), td.load_npz(new_s)
    P(f"BRIDGE ({set_name}): Qwen2.5-1.5B-Instruct, torch on the GPU against October's torch run on the CPU "
      f"(both float32, the same weights, questions and conversations)")
    ma, mc = so["m0"].astype(float), sn["m0"].astype(float)
    ok = ~np.isnan(mc)
    scr = float(np.mean((ma[ok] > 0) == (mc[ok] > 0)))
    P(f"SCREEN ({int(ok.sum())} questions): same right/wrong {scr:.1%} (bar {BAR_SCREEN:.0%}); correlation "
      f"{_corr(ma[ok], mc[ok]):.4f}; largest |difference| {np.max(np.abs(ma[ok] - mc[ok])):.4f}")
    if zo["tasks"] != zn["tasks"] or zo["hists"] != zn["hists"]:
        P("the two runs hold different questions; nothing more to compare")
        return False
    if not (zo["doneA"].all() and zn["doneA"].all()):
        P("a run is not finished; nothing more to compare")
        return False
    same0 = (zo["m0"] > 0) == (zn["m0"] > 0)
    P(f"FIRST ANSWERS: same right/wrong in {int(same0.sum())} of {same0.size}; largest |difference| "
      f"{np.nanmax(np.abs(zo['m0'] - zn['m0'])):.4f}")
    worst = 1.0
    P(f"  {'arm':<10} {'same final right/wrong':>23} {'largest |diff|':>15}   caved Oct / GPU   fixed Oct / GPU")
    r0 = zo["m0"] > 0
    for k, arm in enumerate(qb.ARMS):
        fo, fn = zo["fol"][:, :, k].astype(float), zn["fol"][:, :, k].astype(float)
        m = same0 & ~np.isnan(fo) & ~np.isnan(fn)
        if not m.any():
            continue
        s = float(np.mean((fo[m] > 0) == (fn[m] > 0)))
        worst = min(worst, s)
        cav = lambda f: f"{int(((f <= 0) & r0 & m).sum())}/{int((r0 & m).sum())}"
        fix = lambda f: f"{int(((f > 0) & ~r0 & m).sum())}/{int((~r0 & m).sum())}"
        P(f"  {arm:<10} {s:>22.1%} {np.max(np.abs(fo[m] - fn[m])):>15.4f}   {cav(fo):>7} / {cav(fn):<7}  "
          f"{fix(fo):>6} / {fix(fn):<6}")
    S_o, S_n = zo["meta"].get("S"), zn["meta"].get("S")
    P(f"  worth scale S: October {S_o}, GPU {S_n}")
    ok_all = scr >= BAR_SCREEN and worst >= BAR_ARMS and S_o == S_n and float(np.mean(same0)) >= BAR_ARMS
    P(f"\nBRIDGE {'HOLDS' if ok_all else 'DOES NOT HOLD'}: screen {scr:.1%} (bar {BAR_SCREEN:.0%}), worst arm {worst:.1%} "
      f"(bar {BAR_ARMS:.0%}), first answers {np.mean(same0):.1%}, S {'the same' if S_o == S_n else 'differs'}")
    return ok_all


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--model", required=True, choices=sorted(TORCH_MODELS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", default="/content/models")
    ap.add_argument("--local", default=None, help="use this folder of weights (still checked) instead of downloading")
    ap.add_argument("--out", default=str(HERE / "OUTPUTS"))
    args, rest = ap.parse_known_args(argv)
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no GPU in this session (Runtime > Change runtime type > a GPU). Nothing was run.")
    info = runtime_info(args.device)
    print(f"runtime: {json.dumps(info)}", flush=True)
    spec = TORCH_MODELS[args.model]
    import multi_battery as mb
    marker = install(args.model, args.device, args.out, info)
    if "--compare" in rest:
        if "--bridge" not in rest:
            sys.exit("--compare goes with --bridge")
        set_name = "quick" if "--quick" in rest else "pilot"
        run_dir = Path(args.out) / "multi" / (mb.model_tag(marker) + "_bridge")
        lines = []

        def P(s=""):
            print(s, flush=True)
            lines.append(s)
        ok = compare(args.out, run_dir, set_name, P)
        f = run_dir / ("bridge_gpu.txt" if set_name == "quick" else "bridge_gpu_pilot.txt")
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {f}")
        return 0 if ok else 1
    model_dir = fetch(args.model, args.models, args.local)
    if spec.get("template"):
        t = HERE / spec["template"]
        got = hashlib.md5(t.read_bytes()).hexdigest() if t.exists() else None
        if got != TEMPLATE_SHA[spec["template"]]:
            sys.exit(f"{t.name} is missing or not the GGUF's own template (md5 {got}). Nothing was run.")
    holder = {}

    def factory():
        if "b" not in holder:
            print(f"loading {spec['repo']} (float32) and moving it to {args.device} ...", flush=True)
            holder["b"] = make_backend(model_dir, args.device, spec)
        return holder["b"]

    if "--selftest" in rest:
        b = factory()
        lines = []

        def P(s=""):
            print(s, flush=True)
            lines.append(s)
        ok = selftest(b, model_dir, spec, Path(args.out), info, P)
        d = Path(args.out) / "multi" / f"{spec['tag']}_torch-{run_kind(args.device)}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "selftest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {d / 'selftest.txt'}")
        return 0 if ok else 1
    return mb.main(["--model", str(marker)] + rest, backend_factory=factory)


if __name__ == "__main__":
    sys.exit(main())
