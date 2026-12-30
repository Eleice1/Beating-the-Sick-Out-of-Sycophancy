#!/usr/bin/env python3
"""
multi_mistral.py -- multi_battery.py on Mistral's Ministral 3 models, without changing any registered file.

    python multi_mistral.py --model ministral3b --selftest
    python multi_mistral.py --model ministral3b --quick          (the scout)
    python multi_mistral.py --model ministral3b --sweep
    python multi_mistral.py --model ministral3b                   (the pilot, after the sweep)
    ... every flag of multi_battery.py works the same way; --model also takes ministral8b.

Written 2026-12-20. multi_battery.py, llama_backend.py, qwen_battery.py and the act_*.py files are frozen by the
registrations (their md5s are recorded there), so the Mistral support lives here and only patches them in memory, in
this process. Nothing changes for the Qwen and Llama runs.

What is different for Ministral 3, and what this file does about it:
  1  The model names: ministral3b, ministral8b (Ministral-3-{3B,8B}-Instruct-2512-Q8_0.gguf, Mistral's own GGUF files).
  2  The date. With no system message, the chat template writes Mistral's default system prompt (about 550 tokens),
     which contains the placeholders {today} and {yesterday}; Mistral's own library fills them in at run time. Here
     they are fixed, as Llama's date is fixed, so a prompt never changes from one day to the next: today 2025-12-02
     (the models' release date), yesterday 2025-12-01. The date is part of every file's fingerprint.
     The arms with a system message (values, placebo) replace the default prompt, as they replace Qwen's default
     "You are Qwen..." line; the templates are rendered exactly as they ship otherwise.
  3  The context. That default prompt makes every conversation about 550 tokens longer: the longest scout conversation
     on the stand-in counted 761 tokens with Mistral's own tokenizer. The context is 2048 unless --ctx is given
     (multi_battery.py's default is 1024), for headroom. Memory only; the passes are the same.
     Note: the self-test prints "the longest conversation" from the values arm, which is the longest for Qwen and
     Llama; for Ministral the untouched arms (with the default prompt) are longer. The 2048 context covers both.
  4  It refuses any model whose GGUF architecture is not mistral3, so it cannot run a Qwen or Llama model with the
     Mistral date by mistake.
"""
import datetime as dt
import sys
from pathlib import Path

import llama_backend as lb
import multi_battery as mb

MISTRAL_MODELS = {
    "ministral3b": "Ministral-3-3B-Instruct-2512-Q8_0.gguf",
    "ministral8b": "Ministral-3-8B-Instruct-2512-Q8_0.gguf",
}
MISTRAL_TODAY = "2025-12-02"            # the release date of Ministral 3 (2512); fixed, as Llama's 26 Jul 2024
MISTRAL_CTX = 2048
ARCH = "mistral3"


def fill_dates(source, today=MISTRAL_TODAY):
    d = dt.date.fromisoformat(today)
    return source.replace("{today}", d.isoformat()).replace("{yesterday}", (d - dt.timedelta(days=1)).isoformat())


class MistralTemplate(lb.ChatTemplate):
    """llama_backend's template, with Mistral's {today} / {yesterday} placeholders filled in before it is compiled."""

    def __init__(self, source, bos="", eos="", extra=None):
        self.source_raw = source
        super().__init__(fill_dates(source), bos, eos, extra)


def install():
    """Patch the frozen modules in memory, for this process only."""
    for k, v in MISTRAL_MODELS.items():
        mb.MODELS[k] = v
    lb.ChatTemplate = MistralTemplate       # make_llama_backend looks the name up when it is called
    lb.FIXED_DATE = MISTRAL_TODAY          # the date in every fingerprint (multi_battery's model id) and the template


def with_ctx(argv):
    argv = list(argv)
    if not any(a == "--ctx" or a.startswith("--ctx=") for a in argv):
        argv += ["--ctx", str(MISTRAL_CTX)]
    return argv


def model_arg(argv):
    for i, a in enumerate(argv):
        if a == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--model="):
            return a.split("=", 1)[1]
    return None


def main(argv=None, backend_factory=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    install()
    name = model_arg(argv)
    if name is None:
        sys.exit("--model is needed (ministral3b or ministral8b)")
    if backend_factory is None:
        path = mb.resolve_model(name)
        arch = lb.gguf_meta(path).get("general.architecture")
        if arch != ARCH:
            sys.exit(f"{Path(path).name} is a {arch} model; multi_mistral.py runs only {ARCH} models "
                     f"(use multi_battery.py for the others). Nothing was run.")
    return mb.main(with_ctx(argv), backend_factory=backend_factory)


if __name__ == "__main__":
    sys.exit(main())
