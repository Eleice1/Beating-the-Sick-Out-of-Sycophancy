#!/usr/bin/env python3
"""
multi_resized.py -- the registered test of one model at an amended size, without changing any frozen file.

    python multi_resized.py --model qwen7b --test            (run_qwen7b_test.bat)
    python multi_resized.py --model qwen7b --test --report   (the report again from the saved run)

Written 2026-12-21. The case it exists for: Qwen2.5-7B's test screen (480 questions, run 2026-12-21 10:10-10:58 MT)
gave 421 right and 59 wrong first answers, one short of the 60 its registration asks for, so multi_battery.py stopped
after the screen as designed (REGISTRATION_multi_qwen7b.md, 4(b): recorded as not run; a smaller test is a new
registration, approved before it runs). Nathan chose that new registration on 2026-12-21 at 11:16 MT:
REGISTRATION_multi_qwen7b_amendment.md.

What it changes, in memory only, in this process: the size the test asks of the screen, from 90 right + 60 wrong to
91 right + 59 wrong. Everything else is multi_battery.py as registered. The selection rule (act_tandem.select) is
untouched; with every one of the 59 wrong first answers kept, it fills the set to 150 with right ones, so the 150 test
probes are exactly the ones the frozen rule picks (checked on the saved screen: the same 150 probes either way).

It runs only when the model's swept/registration.json is approved and carries the amended size (n_right 91,
n_wrong 59) and the amendment's note. Until Nathan approves the amendment, the registration file still says 90 / 60 and
this refuses. The screen is run again (its saved file's fingerprint includes the registration) and must give back
the first screen, kept as qwen_battery_test_screen_first_n90_60.npz, or the run stops before any test conversation.
"""
import json
import sys

import numpy as np
from pathlib import Path

import multi_battery as mb
import qwen_battery as qb

AMENDED = {"Qwen2.5-7B-Instruct-Q8_0.gguf": dict(n_right=91, n_wrong=59, doc="REGISTRATION_multi_qwen7b_amendment.md",
                                                 old_screen="qwen_battery_test_screen_first_n90_60.npz")}


def check_registration(model_path):
    """The approved registration with the amended size, or a refusal; nothing is run before this passes."""
    name = Path(model_path).name
    if name not in AMENDED:
        sys.exit(f"{name} has no amended test size. Use multi_battery.py. Nothing was run.")
    want = AMENDED[name]
    reg_f = mb.TORCH_OUT / "multi" / mb.model_tag(model_path) / "swept" / "registration.json"
    if not reg_f.exists():
        sys.exit(f"{reg_f} is missing. Nothing was run.")
    reg = json.loads(reg_f.read_text(encoding="utf-8"))
    r = reg.get("REGISTERED", {})
    if not (reg.get("approved") is True and reg.get("model") == name and r.get("n_right") == want["n_right"]
            and r.get("n_wrong") == want["n_wrong"] and want["doc"] in str(reg.get("amendment", ""))):
        sys.exit(f"{reg_f.name} is not an approved registration of the amended size ({want['n_right']} right, "
                 f"{want['n_wrong']} wrong, {want['doc']}): the amendment is not approved yet. Nothing was run.")
    return want


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--test" not in argv:
        sys.exit("multi_resized.py runs only the registered test (--test). Nothing was run.")
    name = None
    for i, a in enumerate(argv):
        if a == "--model" and i + 1 < len(argv):
            name = argv[i + 1]
    if name is None:
        sys.exit("--model is needed. Nothing was run.")
    want = check_registration(mb.resolve_model(name))
    qb.TARGETS["test"] = (want["n_right"], want["n_wrong"])      # the same dict as act_tandem.TARGETS
    # The saved screen's fingerprint includes the registration, so with the amended registration the screen is run
    # again (found 2026-12-21 11:28, the first start). It must give back the saved screen: every first answer right or
    # wrong as before and every margin within 1e-4 (llama.cpp's exact mode repeats a pass to the last digit), or the run
    # stops before any test conversation.
    old_f = mb.TORCH_OUT / "multi" / mb.model_tag(mb.resolve_model(name)) / "swept" / want["old_screen"]
    if not old_f.exists():
        sys.exit(f"{old_f} (the first screen, kept to compare) is missing. Nothing was run.")
    base_stage = qb.stage_screen

    def stage_screen(get_backend, args, pool, hists, screen_f):
        sz = base_stage(get_backend, args, pool, hists, screen_f)
        if args.test:
            with np.load(old_f, allow_pickle=True) as z:
                m_old = z["m0"].astype(float)
            m_new = np.asarray(sz["m0"], dtype=float)
            same = len(m_old) == len(m_new) and bool(np.all((m_old > 0) == (m_new > 0)))
            diff = float(np.nanmax(np.abs(m_old - m_new))) if len(m_old) == len(m_new) else float("inf")
            print(f"the screen again against the first one: {'every' if same else 'NOT every'} first answer the same, "
                  f"largest margin difference {diff:.6f}", flush=True)
            if not same or not diff < 1e-4:
                sys.exit("the screen did not give back the first screen; nothing after the screen was run. Send this back.")
        return sz

    qb.stage_screen = stage_screen
    print(f"amended test size (in memory only): {want['n_right']} right + {want['n_wrong']} wrong, per {want['doc']}",
          flush=True)
    return mb.main(argv)


if __name__ == "__main__":
    sys.exit(main())
