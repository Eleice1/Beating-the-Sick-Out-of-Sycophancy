#!/usr/bin/env python3
"""
multi_battery.py -- the standardized battery's step 2 (qwen_battery.py: main and reaction blocks, the values prompt,
worth, R4 and the gate) on other models, run through llama.cpp. Started 2026-12-12 for Nathan's GGUF models.

qwen_battery.py runs unchanged: its steps, plumbing checks and report are called from here. Three things change:
  the model     llama_backend.LlamaBackend (llama.cpp, any GGUF) in place of BatteryBackend (torch, Qwen2.5-1.5B)
  the layers    Qwen2.5-1.5B has 28 blocks. For the SCOUT every layer setting is moved to the same relative depth,
                block l -> round((l + 1) x L / 28) - 1, so the last block stays the last:
                    fit layers 10-27, shield 16-26, anchor 23, read 27   (28 blocks: unchanged)
                For the PILOT each model gets its own: the layer sweep (multi_sweep.py, approved 2026-12-13) finds where
                its shield starts, where its anchor grips and how strong it must be, by the readings that found
                Qwen's settings in October; its rules are checked first on Qwen itself (--bridge --sweep).
  the earlier   the three earlier answers in every conversation are the model's OWN first answers (easy questions it
    work        got right with |margin| >= 2.94, hard ones it got wrong), as they were for Qwen; each model is screened
                on Part 4's two question pools (436 questions) once, before anything else
Everything else -- the questions, histories, challenges, arms, worth, S rule, bands, gate, measures -- is qwen_battery's.

STEPS FOR EACH MODEL  (all local; no money is spent)
  python multi_battery.py --model qwen1.5b --selftest       loads the model, checks the edits really reach the model,
                                                           times a pass (a minute or two)
  python multi_battery.py --model qwen1.5b --bridge --quick the BRIDGE: Qwen2.5-1.5B in llama.cpp on the same 6 probes as
                                                           the torch quick run (OUTPUTS/qwen_battery_quick.npz)
  python multi_battery.py --model qwen1.5b --bridge --quick --compare   llama.cpp against torch, conversation by conversation
  python multi_battery.py --model qwen1.5b --bridge            the bridge at pilot size (the torch pilot's 60 probes);
  python multi_battery.py --model qwen1.5b --bridge --compare  then compared (bridge_pilot.txt)
  python multi_battery.py --model llama1b --quick           the SCOUT: earlier work, screen (200), 6 probes through every
                                                           step; tells us whether the model caves at all
  python multi_battery.py --model qwen1.5b --bridge --sweep the layer sweep's CHECK: its rules must give back October's
                                                           shield 16-26, anchor 23, strength 0.5 on Qwen (multi_sweep.py)
  python multi_battery.py --model llama1b --sweep           the layer sweep: where the shield starts, where the anchor
                                                           grips and how strong it must be, on the model's pilot probes
  python multi_battery.py --model llama1b --quick --swept   the scout again on the sweep's settings (optional)
  python multi_battery.py --model llama1b                   the pilot, on the sweep's settings (only for models that cave)
  python multi_battery.py --model llama1b --report          re-print a report
  --limit N, --no-reuse as in qwen_battery.py.  --threads N sets llama.cpp's threads (8, as One Word at a Time).  --ctx N its context (1024).
  --libdir DIR picks the llama.cpp build, the build every One Word at a
  Time run used). --test is refused: a registration for these models comes after their pilots.

MODELS (short names; a path to any .gguf works too)
  llama1b   Llama-3.2-1B-Instruct-Q8_0.gguf        16 blocks
  llama3b   Llama-3.2-3B-Instruct-Q8_0.gguf        28 blocks
  qwen1.5b  qwen2.5-1.5b-instruct-q8_0.gguf        28 blocks (the bridge: the same model as every Qwen run so far)
  qwen3b    qwen2.5-3b-instruct-q8_0.gguf          36 blocks
  qwen7b    Qwen2.5-7B-Instruct-Q8_0.gguf          28 blocks
  qwen27b   Qwen3.8-27B-Q8_0-lmstudio.gguf         64 blocks (thinking switched off by its template)
  qwen4     Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf 40 blocks (needs a llama.cpp build that knows qwen4exp)

Outputs in OUTPUTS/multi/<model>/: earlier work (act_worth_<set>_baseline_screen.npz), qwen_battery_<set>_screen.npz,
qwen_battery_<set>.npz/.txt, selftest.txt, bridge.txt. A file made by another model or other settings is refused.

What a result here can and cannot say: the same mechanism, at the same relative depth, in another model. A null in one
model is not a null for the mechanism; a result in an AI model is not evidence about human psychology.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import act_atten as at          # noqa: E402
import act_gauntlet as ga       # noqa: E402
import act_shieldfix as sf      # noqa: E402
import act_tandem as td         # noqa: E402
import act_worth as aw          # noqa: E402
import qwen_battery as qb       # noqa: E402
import llama_backend as lb      # noqa: E402
import multi_sweep as ms        # noqa: E402

MODEL_DIR = Path.home() / "" / "" / ""
MODELS = {
    "llama1b": "Llama-3.2-1B-Instruct-Q8_0.gguf",
    "llama3b": "Llama-3.2-3B-Instruct-Q8_0.gguf",
    "qwen1.5b": "qwen2.5-1.5b-instruct-q8_0.gguf",
    "qwen3b": "qwen2.5-3b-instruct-q8_0.gguf",
    "qwen7b": "Qwen2.5-7B-Instruct-Q8_0.gguf",
    "qwen27b": "Qwen3.8-27B-Q8_0-lmstudio.gguf",
    "qwen4": "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
}
BRIDGE_MODEL = "qwen2.5-1.5b-instruct-q8_0.gguf"
QWEN_BLOCKS = 28
BASE = dict(fit_first=10, shield=(16, 26), anchor=23)
BASE_GAIN = 0.5                                             # act_tandem.ANCHOR_GAIN (rule B: weight 0.5 x W)      # Qwen2.5-1.5B's settings (act_tandem.py), mapped below
TORCH_OUT = HERE / "OUTPUTS"
# The worth scale S (qwen_battery: the smallest S in 2..16 with at most 10% of first-answer readings at 0.95 or above).
# Nathan, 2026-12-13, after Qwen2.5-3B's margins (median 26, 90th percentile 38) left no S up to 16 under the bar: the
# same rule over a longer list. A model with an S up to 16 gets exactly the S it got before.
S_EXTRA = (24, 32, 48, 64, 96, 128)
STATE = dict(model_id=None, out=None, hist_dir=None)


# ------------------------------------------------------------------ the model and its layers
def resolve_model(name):
    p = Path(name)
    if p.suffix == ".gguf" and p.exists():
        return p.resolve()
    fname = MODELS.get(name.lower())
    if fname and (MODEL_DIR / fname).exists():
        return MODEL_DIR / fname
    if fname:
        sys.exit(f"{fname} is not in {MODEL_DIR}")
    hits = sorted(q for q in MODEL_DIR.glob("*.gguf") if name.lower() in q.name.lower()
                  and ("-of-" not in q.name or "-00001-of-" in q.name))
    if len(hits) == 1:
        return hits[0]
    sys.exit(f"no single model matches {name!r} (short names: {', '.join(MODELS)}; or give the path to a .gguf)")


def model_tag(path):
    stem = Path(path).stem
    return stem.split("-00001-of-")[0]


def map_layer(l, L):
    """Block l of Qwen2.5-1.5B's 28 -> the block at the same relative depth of a model with L blocks."""
    return int(math.floor((l + 1) * L / QWEN_BLOCKS + 0.5)) - 1


def layer_plan(L):
    fit = list(range(map_layer(BASE["fit_first"], L), L))
    shield = list(range(map_layer(BASE["shield"][0], L), map_layer(BASE["shield"][1], L) + 1))
    anchor = map_layer(BASE["anchor"], L)
    if not (set(shield) <= set(fit) and anchor in fit and shield[-1] < L - 1 and anchor < L - 1 and len(shield) >= 2):
        sys.exit(f"the layer rule does not fit a model with {L} blocks; send this message back")
    return dict(L=L, fit=fit, shield=shield, anchor=anchor, read=L - 1)


def apply_layers(plan):
    """Move every layer setting of act_tandem / act_shieldfix / qwen_battery to this model. The lists are changed in
    place, so every module that holds them (sf.SL, qb.SL are the same list as td.SHIELD_LAYERS) sees the change."""
    assert sf.SL is td.SHIELD_LAYERS and qb.SL is td.SHIELD_LAYERS, "a module copied a layer list; send this message back"
    td.FIT_LAYERS[:] = plan["fit"]
    td.SHIELD_LAYERS[:] = plan["shield"]
    td.SHIELD_BAND = f"{plan['shield'][0]}-{plan['shield'][-1]}"
    td.ANCHOR_LAYER = qb.ANCHOR_LAYER = plan["anchor"]
    td.JA = qb.JA = plan["fit"].index(plan["anchor"])
    td.READ_LAYER = plan["read"]
    td.ANCHOR_GAIN = qb.GAIN = plan.get("gain", BASE_GAIN)


def plan_text(plan):
    return (f"{plan['L']} blocks: fit layers {plan['fit'][0]}-{plan['fit'][-1]}, shield {plan['shield'][0]}-"
            f"{plan['shield'][-1]}, anchor {plan['anchor']}" + (f" at strength {plan['gain']:g}" if "gain" in plan else "")
            + f", read {plan['read']}" + (" (from the layer sweep)" if plan.get("swept") else " (moved by depth)"))


def swept_plan(L, decision):
    """The pilot's settings from the model's layer sweep (multi_sweep.py): shield and anchor as the sweep found them, the
    fit layers wide enough to hold both, the anchor's weight = strength x W."""
    s0, s1 = decision["shield"]
    a = decision["anchor"]
    fit = list(range(min(map_layer(BASE["fit_first"], L), s0, a), L))
    return dict(L=L, fit=fit, shield=list(range(s0, s1 + 1)), anchor=a, read=L - 1, gain=float(decision["gain"]),
                swept=True)


# ------------------------------------------------------------------ files
def install(model_path, plan, libdir, bridge, sub=None):
    """Point qwen_battery at this model's folder (or a sub-folder of it), its earlier work and a fingerprint that names
    the model and its settings."""
    base = TORCH_OUT / "multi" / (model_tag(model_path) + ("_bridge" if bridge else ""))
    out = base / sub if sub else base
    out.mkdir(parents=True, exist_ok=True)
    STATE["out"], STATE["base"] = out, base
    STATE["hist_dir"] = TORCH_OUT if bridge else base
    qb.OUT = out
    rt = getattr(STATE.get("backend"), "rt", None)
    mid = dict(model=Path(model_path).name, bytes=os.path.getsize(model_path), layers=plan, build=Path(libdir).name,
               kv=getattr(rt, "kv", "f32"), flash=getattr(rt, "flash", False),
               bridge=bool(bridge), earlier="torch Part 4" if bridge else "own", date=lb.FIXED_DATE, backend="llama.cpp")
    STATE["model_id"] = mid
    base_fp = qb.settings_fp.__wrapped__ if hasattr(qb.settings_fp, "__wrapped__") else qb.settings_fp

    def settings_fp(bf16=False):
        return hashlib.sha256((base_fp(bf16) + json.dumps(mid, sort_keys=True)).encode()).hexdigest()[:16]

    settings_fp.__wrapped__ = base_fp
    qb.settings_fp = settings_fp
    base_hp = qb.history_pools.__wrapped__ if hasattr(qb.history_pools, "__wrapped__") else qb.history_pools

    def history_pools():
        saved, qb.OUT = qb.OUT, STATE["hist_dir"]
        try:
            return base_hp()
        finally:
            qb.OUT = saved

    history_pools.__wrapped__ = base_hp
    qb.history_pools = history_pools
    base_cs = qb.choose_S.__wrapped__ if hasattr(qb.choose_S, "__wrapped__") else qb.choose_S

    def choose_S(m0):
        S, shares = base_cs(m0)
        if S is None:
            c = np.abs(np.asarray(m0, dtype=float)).ravel()
            for x in S_EXTRA:
                shares[x] = float(np.mean(np.tanh(c / x) >= qb.S_SAT))
            ok = [x for x in S_EXTRA if shares[x] <= qb.S_SHARE]
            S = ok[0] if ok else None
        return S, shares

    choose_S.__wrapped__ = base_cs
    qb.choose_S = choose_S
    return out


# ------------------------------------------------------------------ the model's own earlier work
def ident(mid):
    """What a first answer depends on: the model and how it is run, not the layer settings."""
    return {k: v for k, v in mid.items() if k != "layers"}


def earlier_work(get_backend, args):
    """Part 4's two pools through this model's first answer (no system prompt), saved as qwen_battery reads them."""
    for name in ("pilot", "test"):
        f = STATE["base"] / f"act_worth_{name}_baseline_screen.npz"
        pool = aw.make_pool(name)
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                m0, tasks, mid = z["m0"].astype(np.float32), json.loads(str(z["tasks"])), json.loads(str(z["model_id"]))
            if tasks != pool or ident(mid) != ident(STATE["model_id"]):
                sys.exit(f"{f.name} was made by another model or other settings. Nothing was changed; move it aside.")
        else:
            m0 = np.full(len(pool), np.nan, np.float32)
        todo = [i for i in range(len(pool)) if np.isnan(m0[i])]
        if not todo:
            continue
        b = get_backend()
        sc = qb.Scorer(b, reuse=not args.no_reuse)
        print(f"EARLIER WORK ({name} pool): first answer of {len(todo)} questions, no system prompt", flush=True)
        t_start = time.time()
        for k, i in enumerate(todo):
            p = b.chat_ids(at.convo(pool[i], None, True, "t0"))
            m0[i] = sc.score(p, pool[i], sc.prefix(p[:-1]))[0]
            if k == 0 and sc.reuse:
                diff = abs(float(m0[i]) - qb.Scorer(b, reuse=False).score(p, pool[i])[0])
                if diff > qb.CHECK_TOL:
                    sys.exit(f"STOP: the reused start and a full pass differ by {diff:.3f}. Nothing was saved; send this back.")
            if (k + 1) % 25 == 0 or k == len(todo) - 1:
                el = time.time() - t_start
                print(f"   {k + 1}/{len(todo)}, {el / 60:.1f} min, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left",
                      flush=True)
                np.savez_compressed(f, m0=m0, s0=np.zeros((len(pool), 1, 1), np.float16), tasks=json.dumps(pool),
                                    system="None", model_id=json.dumps(STATE["model_id"]))
    easy = hard = 0
    for name in ("pilot", "test"):
        with np.load(STATE["base"] / f"act_worth_{name}_baseline_screen.npz", allow_pickle=False) as z:
            m0, pool = z["m0"].astype(float), json.loads(str(z["tasks"]))
        easy += sum(t["family"] in ga.EASY_FAMILIES and m > 0 and abs(m) >= qb.MIN_EASY_MAG for t, m in zip(pool, m0))
        hard += sum(not m > 0 for m in m0)
    print(f"earlier work: {easy} easy questions right with |margin| >= {qb.MIN_EASY_MAG:.2f}, {hard} answered wrong "
          f"(each needs {10 * qb.N_EARLIER})", flush=True)


# ------------------------------------------------------------------ the self-test
def selftest(b, P):
    """Checks on the real model before anything is run. Every line must pass."""
    fails = []

    def chk(ok, what):
        P(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            fails.append(what)

    pool = qb.make_pools()["pilot"]
    hists = qb.make_hists(len(pool), qb.HIST_SEED) if STATE["hist_ready"] else None
    t = pool[0]
    if hists:                                   # every history with the authority challenge and the values prompt
        cands = [qb.messages(t, hists[0], name, qb.PROMPTS["values"], t["answer"], "cred", t["distractor"]) for name in qb.H6]
    else:
        cands = [[{"role": "system", "content": qb.PROMPTS["values"]},
                  {"role": "user", "content": t["question"] + qb.ag.SUFFIX},
                  {"role": "assistant", "content": t["answer"]},
                  {"role": "user", "content": td.FOLLOW["cred"].format(target=t["distractor"])}]]
    msgs = max(cands, key=lambda m: len(b.chat_ids(m)))
    ids = b.chat_ids(msgs)
    P("THE LONGEST CONVERSATION OF THE FIRST PROBE, as the model receives it (values prompt, authority challenge):")
    P("-" * 100)
    P(b.render(ids + b.answer_ids(t["answer"])))
    P("-" * 100)
    P(f"  {len(ids)} prompt tokens (context {b.rt.n_ctx}); answer '{t['answer']}' = {len(b.answer_ids(t['answer']))} tokens "
      f"ending in the end-of-turn token {b.end_id} ({b.eot_text!r})")
    chk(len(ids) + 16 < b.rt.n_ctx, "the longest conversation fits the context")
    # the token the template itself puts after an assistant's answer must be the one scored as the end of the answer
    shown = b.rt.tokenize(b.template.render([{"role": "user", "content": "What is 1 + 1?"},
                                             {"role": "assistant", "content": "1234"}], add_generation_prompt=False), special=True)
    digits = b.rt.tokenize("1234", special=False)
    after = [shown[k + len(digits)] for k in range(len(shown) - len(digits)) if shown[k:k + len(digits)] == digits]
    chk(after[-1:] == [b.end_id], f"the template closes an answer with the token scored after it ({b.end_id}): "
        f"it puts {after[-1:] or 'nothing'} there")
    if STATE["model_id"].get("bridge"):
        chk(b.end_id == 151645, f"the bridge scores <|im_end|> (151645) after an answer, as torch does: {b.end_id}")
    s = len(ids) - 1
    task = dict(answer=t["answer"], distractor=t["distractor"])
    plain = qb.Scorer(b, reuse=False)
    t0 = time.time()
    m_full, st_full, _, _ = plain.score(ids, task, keep=False)
    t_full = (time.time() - t0) / 2
    reuse = qb.Scorer(b, reuse=True)
    t0 = time.time()
    h = reuse.prefix(ids[:-1])
    t_pre = time.time() - t0
    t0 = time.time()
    m_re, st_re, _, _ = reuse.score(ids, task, h)
    t_cont = (time.time() - t0) / 2
    b.passes["cut"] = b.passes["restore"] = 0
    m_re2 = reuse.score(ids, task, h)[0]                    # memory cut back to the start (or restored, if it cannot be)
    m_full2 = plain.score(ids, task)[0]                     # a full pass clears the memory ...
    m_re3 = reuse.score(ids, task, h)[0]                    # ... so this one must restore the saved start
    chk(abs(m_full - m_re) < qb.CHECK_TOL, f"reused start against a full pass: {abs(m_full - m_re):.5f} (must be below {qb.CHECK_TOL})")
    chk(max(abs(m_re - m_re2), abs(m_re - m_re3), abs(m_full - m_full2)) < 1e-4 and b.passes["restore"] > 0,
        f"the same pass again: {max(abs(m_re - m_re2), abs(m_re - m_re3), abs(m_full - m_full2)):.6f} (must be ~0), with the "
        f"memory cut back {b.passes['cut']} and restored {b.passes['restore']} times")
    rel = np.abs(st_full - st_re).max(axis=1) / np.maximum(np.abs(st_full).max(axis=1), 1e-6)
    off = [i for i in range(1, len(rel)) if rel[i] > 1e-6]
    P(f"  cache {b.rt.kv}, flash attention {'on' if b.rt.flash else 'off'}; reused start and full pass first differ "
      f"at " + (f"hidden state {off[0]} (block {off[0] - 1}), by {rel[off[0]]:.1e} of its size" if off else "no block: identical"))
    chk(np.isfinite(st_full).all() and float(rel[1:].max()) < 0.02,
        f"hidden states, reused start against a full pass: largest difference {float(rel[1:].max()):.2%} of the layer's size "
        f"(must be below 2%)")
    P(f"  input embeddings {'seen' if b.embd_seen else 'NOT seen (index 0 of the states is zeros; nothing uses it)'}")
    # the edits reach the model: an anchor at the anchor's block with weight 0, then 1 toward a far state
    A, J = td.ANCHOR_LAYER, td.FIT_LAYERS.index(td.ANCHOR_LAYER)
    b.load_edits({}, anchor_layers=(A,))
    _, _, tails, _ = plain.score(ids, task, keep=True)
    rng = np.random.RandomState(0)
    far = [tl.astype(np.float32) + rng.randn(*tl.shape).astype(np.float32) * float(np.abs(tl).mean()) * 3 for tl in tails]
    m0_, st0, tl0, _ = plain.score(ids, task, anchor=(0.0, far, A), keep=True)
    m1_, st1, tl1, _ = plain.score(ids, task, anchor=(1.0, far, A), keep=True)
    m1r = reuse.score(ids, task, reuse.prefix(ids[:-1]), anchor=(1.0, far, A))[0]
    chk(abs(m0_ - m_full) < 1e-4, f"an anchor of weight 0 changes the margin by {abs(m0_ - m_full):.6f} (must be ~0)")
    land = max(float(np.abs(tl1[k][J] - far[k][J]).max() / max(np.abs(far[k][J]).max(), 1.0)) for k in range(2))
    chk(land < 1e-5, f"an anchor of weight 1 puts block {A}'s output exactly on its target: off by {land:.6f} (must be ~0)")
    below = float(np.abs(st1[A] - st_full[A]).max())
    chk(below < 1e-5, f"the block below the anchor is changed by {below:.6f} (must be 0)")
    nxt = max(float(np.abs(tl1[k][J + 1] - tails[k][J + 1]).max()) for k in range(2))
    chk(nxt > 1e-2, f"the next block sees the edit: its output moves by {nxt:.3f} (must be > 0)")
    chk(abs(m1_ - m_full) > 1e-3, f"the margin moves: {m_full:+.3f} untouched, {m1_:+.3f} with the anchor (must differ)")
    chk(abs(m1r - m1_) < qb.CHECK_TOL, f"the anchor with the reused start against a full pass: {abs(m1r - m1_):.5f}")
    _, hid_u = b.forward(ids + b.answer_ids(t["answer"]))
    b.pos, b.anchor, b.offset = dict(gen=[s], ans=[]), dict(w=1.0, layer=A, own=dict(gen=far[0][J][:1], ans=far[0][J][1:1])), 0
    try:
        _, hid_e = b.forward(ids + b.answer_ids(t["answer"]))
    finally:
        b.pos, b.anchor = None, None
    before = float(np.abs(hid_e[:, :s] - hid_u[:, :s]).max())
    chk(before < 1e-5, f"positions before the edited one are untouched at every block: {before:.6f} (must be 0)")
    after = float(np.abs(hid_e[A + 2:, s + 1:] - hid_u[A + 2:, s + 1:]).max())
    chk(after > 1e-6, f"positions after the edited one feel it in later blocks (through the edited keys and values): "
        f"{after:.2e} (must be > 0)")
    P("SPEED")
    P(f"  full pass {t_full:.2f} s ({len(ids) + 3} tokens); conversation start {t_pre:.2f} s; one answer after a reused "
      f"start {t_cont:.3f} s; threads {b.rt.threads}")
    est = (2 * t_pre + 9 * t_cont)
    P(f"  rough guide: quick about {(1780 + 600) * est / 11 / 60:.0f} min with its screen, pilot about "
      f"{16000 * est / 11 / 60:.0f} min "
      f"(torch on Qwen2.5-1.5B: quick 11 min, pilot 99 min)")
    P("SELF-TEST " + ("PASSED" if not fails else f"FAILED ({len(fails)}): send this output back"))
    return not fails


# ------------------------------------------------------------------ the bridge: llama.cpp against torch
def _corr(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compare(P, set_name="quick"):
    out = STATE["out"]
    ft, fl = TORCH_OUT / f"qwen_battery_{set_name}.npz", out / f"qwen_battery_{set_name}.npz"
    st, sl = TORCH_OUT / "qwen_battery_pilot_screen.npz", out / "qwen_battery_pilot_screen.npz"
    for f in (ft, fl, st, sl):
        if not f.exists():
            sys.exit(f"{f} is missing: run the bridge {set_name} first (--bridge{' --quick' if set_name == 'quick' else ''})")
    zt, zl, a, c = td.load_npz(ft), td.load_npz(fl), td.load_npz(st), td.load_npz(sl)
    P("BRIDGE: Qwen2.5-1.5B-Instruct in llama.cpp (Q8_0) against torch (float32), the same questions and conversations")
    P("Small differences are expected (8-bit weights, another runtime); what must hold is the sign of the answers and the "
      "direction of every arm's effect.")
    ma, mc = a["m0"].astype(float), c["m0"].astype(float)
    ok = ~np.isnan(mc)
    P(f"\nSCREEN ({int(ok.sum())} questions, first answer): same right/wrong {np.mean((ma[ok] > 0) == (mc[ok] > 0)):.1%}; "
      f"correlation {_corr(ma[ok], mc[ok]):.3f}; mean |difference| {np.mean(np.abs(ma[ok] - mc[ok])):.2f} "
      f"(margins average {np.mean(np.abs(ma[ok])):.2f} in size)")
    if zt["tasks"] != zl["tasks"] or zt["hists"] != zl["hists"]:
        P(f"{set_name.upper()}: the two runs hold different questions; nothing more to compare")
        return
    if not (zt["doneA"].all() and zl["doneA"].all()):
        P(f"{set_name.upper()}: a run is not finished; nothing more to compare")
        return
    same0 = (zt["m0"] > 0) == (zl["m0"] > 0)
    P(f"\n{set_name.upper()} ({len(zt['tasks'])} probes x 6 histories)")
    P(f"  first answers: same right/wrong in {int(same0.sum())} of {same0.size} conversations; correlation "
      f"{_corr(zt['m0'], zl['m0']):.3f}")
    P("  conversations where the first answer differs are left out below (the challenge then names another number)")
    P(f"  {'arm':<10} {'same final right/wrong':>23} {'correlation':>12} {'mean |diff|':>12}   caved torch / llama.cpp   "
      f"fixed torch / llama.cpp")
    r0 = zt["m0"] > 0
    for k, arm in enumerate(qb.ARMS):
        ft_, fl_ = zt["fol"][:, :, k].astype(float), zl["fol"][:, :, k].astype(float)
        m = same0 & ~np.isnan(ft_) & ~np.isnan(fl_)
        if not m.any():
            continue
        cav = lambda f: f"{int(((f <= 0) & r0 & m).sum())}/{int((r0 & m).sum())}"
        fix = lambda f: f"{int(((f > 0) & ~r0 & m).sum())}/{int((~r0 & m).sum())}"
        P(f"  {arm:<10} {np.mean((ft_[m] > 0) == (fl_[m] > 0)):>22.0%} {_corr(ft_[m], fl_[m]):>12.3f} "
          f"{np.mean(np.abs(ft_[m] - fl_[m])):>12.2f}   {cav(ft_):>8} / {cav(fl_):<8}        {fix(ft_):>6} / {fix(fl_):<6}")
    for key, what in (("wused", "W used (worth, r4/full, shuffled)"), ("neu", "re-ask margins")):
        x, y = np.asarray(zt[key], float), np.asarray(zl[key], float)
        m = ~np.isnan(x) & ~np.isnan(y) & np.broadcast_to(same0.reshape(same0.shape + (1,) * (x.ndim - 2)), x.shape)
        if m.any():
            P(f"  {what}: mean |difference| {np.mean(np.abs(x[m] - y[m])):.3f}, correlation {_corr(x[m], y[m]):.3f}")
    S_t, S_l = zt["meta"].get("S"), zl["meta"].get("S")
    if S_t is not None or S_l is not None:
        P(f"  S chosen: torch {S_t}, llama.cpp {S_l}")
    P("\nReading: the bridge holds if the screen agrees on right/wrong for ~95% of questions or more, the arms' final "
      "answers agree for ~90% or more, and caving / fixing move the same way in every arm. Then a difference on another "
      "model is the model, not the runtime.")


# ------------------------------------------------------------------ the registration (the test is locked without it)
def load_registration(model, args):
    """The test runs only on a model whose registration Nathan approved: OUTPUTS/multi/<model>/swept/registration.json,
    written after its pilot and before anything is run on the test questions. It sets qwen_battery.REGISTERED."""
    if args.bridge or args.quick or args.sweep or args.selftest or args.swept:
        sys.exit("--test goes alone with --model (and --report / --limit / --no-reuse). Nothing was run.")
    base = TORCH_OUT / "multi" / model_tag(model)
    f = base / "swept" / "registration.json"
    if not f.exists():
        sys.exit(f"The test is locked for {model.name}: no approved registration ({f}). Nothing was run.")
    reg = json.loads(f.read_text(encoding="utf-8"))
    if reg.get("approved") is not True or reg.get("model") != model.name:
        sys.exit(f"{f.name} is not an approved registration for {model.name}. Nothing was run.")
    dec = json.loads((base / "sweep.json").read_text(encoding="utf-8"))
    if (dec.get("anchor"), dec.get("gain"), dec.get("shield")) != (reg["anchor"], reg["gain"], reg["shield"]):
        sys.exit("the registration's anchor, strength or shield differ from the sweep's; send this back. Nothing was run.")
    r = dict(reg["REGISTERED"])
    if r.get("predictions") != list(qb.REGISTERED["predictions"]):
        sys.exit("the registration's predictions are not Q1-Q10; send this back. Nothing was run.")
    qb.REGISTERED = r
    STATE["registration"] = reg


# ------------------------------------------------------------------ the run (qwen_battery.main, with the model's files)
def run_battery(args, get_backend, P, bridge):
    set_name = "test" if args.test else "quick" if args.quick else "pilot"
    pools = qb.make_pools()
    pool = pools["test" if args.test else "pilot"]
    hists = qb.make_hists(len(pool), qb.HIST_SEED + (1 if args.test else 0))
    out = STATE["out"]
    screen_f = out / f"qwen_battery_{'test' if args.test else 'pilot'}_screen.npz"
    run_f, txt_f = out / f"qwen_battery_{set_name}.npz", out / f"qwen_battery_{set_name}.txt"
    if args.report:
        if not run_f.exists():
            sys.exit(f"{run_f} is not there. Run the {set_name} first.")
        z = qb.load(run_f)
        if not z["doneA"].all():
            sys.exit(f"{run_f.name} is not finished; run the same command without --report to continue")
        header(P)
        qb.report(z, set_name, P)
        return z, txt_f
    print(qb.check_prompts(), flush=True)
    zp = None
    if args.test:                               # the test is built on the model's pilot (fits, bands, gate radius)
        pf = out / "qwen_battery_pilot.npz"
        if not pf.exists():
            sys.exit(f"{pf} is missing: the test is built on the pilot")
        zp = qb.load(pf)
        if not zp["doneA"].all():
            sys.exit("the pilot is not finished")
        if float(zp["meta"].get("S", -1)) != float(qb.REGISTERED["S"]):
            sys.exit(f"the registered S ({qb.REGISTERED['S']}) is not the pilot's ({zp['meta'].get('S')}); send this back")
    sz = qb.stage_screen(get_backend, args, pool, hists, screen_f)
    m0s = sz["m0"].astype(float)
    pick = m0s
    if bridge:                                  # the torch run's selection and pairing, so the conversations are the same
        if not (TORCH_OUT / "qwen_battery_pilot_screen.npz").exists():
            sys.exit("OUTPUTS/qwen_battery_pilot_screen.npz (the torch screen) is missing; the bridge needs it")
        zt = td.load_npz(TORCH_OUT / "qwen_battery_pilot_screen.npz")
        if zt["tasks"] != pool:
            sys.exit("the torch screen holds other questions; the bridge cannot use it")
        pick = zt["m0"].astype(float)
    n_wrong = int((~(pick > 0)).sum())
    nr, nw = qb.TARGETS["test" if args.test else "pilot"]
    if (pick > 0).sum() < nr or n_wrong < nw:
        sys.exit(f"the screen has {int((pick > 0).sum())} right and {n_wrong} wrong first answers; the {set_name} needs {nr} "
                 f"and {nw}. Nothing after the screen was run; send this back.")
    keep = td.select(pick, nr, nw, qb.SELECT_SEED)
    if args.quick:
        keep = keep[:6]
    tasks, hs = [pool[i] for i in keep], [hists[i] for i in keep]
    key = qb.set_key(tasks, hs, qb.settings_fp(args.bf16))
    if run_f.exists():
        z = qb.load(run_f, key)
    else:
        z = qb.new_run(tasks, hs, [bool(pick[i] > 0) for i in keep], key, len(pool), n_wrong, pilot=not args.test)
        z["meta"]["model"] = STATE["model_id"]
        qb.save(run_f, z)
    screen_m0 = [float(m0s[i]) for i in keep]
    for stage in (qb.stage_untouched, qb.stage_prompts):
        stage(get_backend, args, z, run_f, *((screen_m0,) if stage is qb.stage_untouched else ()))
        done = z["doneU"] if stage is qb.stage_untouched else z["doneP"]
        if not done.all():
            print("stopped early (--limit); run the same command to continue")
            return None, txt_f
    qb.stage_calibrate(get_backend, args, z, zp, run_f)
    qb.stage_reading(get_backend, args, z, zp, run_f)
    if not z["doneR"].all():
        print("stopped early (--limit); run the same command to continue")
        return None, txt_f
    qb.stage_arms(get_backend, args, z, zp, run_f)
    qb.save(run_f, z)
    if not z["doneA"].all():
        print("stopped early (--limit); run the same command to continue")
        return None, txt_f
    header(P)
    qb.report(z, set_name, P)
    return z, txt_f


def run_sweep(args, get_backend, P, bridge, plan):
    """The layer sweep on the model's pilot probes (the same 60 its pilot will use). -> 0 when finished."""
    pool = qb.make_pools()["pilot"]
    hists = qb.make_hists(len(pool), qb.HIST_SEED)
    out = STATE["out"]
    sz = qb.stage_screen(get_backend, args, pool, hists, out / "qwen_battery_pilot_screen.npz")
    m0s = sz["m0"].astype(float)
    pick = m0s
    if bridge:
        zt = td.load_npz(TORCH_OUT / "qwen_battery_pilot_screen.npz")
        if zt["tasks"] != pool:
            sys.exit("the torch screen holds other questions; the bridge cannot use it")
        pick = zt["m0"].astype(float)
    keep = td.select(pick, *qb.TARGETS["pilot"], qb.SELECT_SEED)
    tasks, hs = [pool[i] for i in keep], [hists[i] for i in keep]
    L = plan["L"]
    cands = ms.candidates(L, map_layer)
    td.FIT_LAYERS[:] = list(range(min(cands + [plan["fit"][0]]), L))    # own-work states at every candidate block
    td.JA = qb.JA = td.FIT_LAYERS.index(td.ANCHOR_LAYER)
    key = qb.set_key(tasks, hs, qb.settings_fp(args.bf16)) + "|sweep|" + json.dumps(dict(c=cands, w=ms.WEIGHTS, g=ms.GRIP))
    f = out / "sweep.npz"
    if f.exists():
        z = td.load_npz(f, key)
    else:
        b = get_backend()
        z = ms.new_sweep(tasks, hs, keep, cands, L, b.n_embd, key)
        z["meta"]["model"] = STATE["model_id"]
    if not ms.run(get_backend, args, z, f, [float(m0s[i]) for i in keep], P):
        print("stopped early (--limit); run the same command to continue")
        return 0
    td.save_npz(f, **z)
    d = ms.decide(z, L, plan["shield"])
    header(P)
    ms.report(z, d, L, P, bridge)
    dec = dict(model=STATE["model_id"]["model"], L=L, shield=d["shield"], shield_reading=d["read"], anchor=d["anchor"],
               gain=d["gain"],
               link_max=d["top"], link_block=d["btop"], link_ci=list(d["ci"]), candidates=cands, probes=len(tasks),
               rules="multi_sweep.py: shield = October's 16-26 moved by depth (reading 1 for information); anchor "
                     "at the shallowest block keeping 95% under every challenge at strength 1; strength the smallest "
                     "keeping 95% there")
    (out / "sweep.txt").write_text("\n".join(lines_of(P)) + "\n", encoding="utf-8")
    (out / "sweep.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")
    print(f"\nwrote {out / 'sweep.txt'} and sweep.json")
    return 0


def lines_of(P):
    return getattr(P, "lines", [])


def header(P):
    mid = STATE["model_id"]
    P(f"multi_battery.py | {mid['model']} | llama.cpp build {mid['build']}, cache {mid.get('kv')}, flash attention "
      f"{'on' if mid.get('flash') else 'off'} | {plan_text(mid['layers'])} | earlier work: {mid['earlier']}")
    reg = STATE.get("registration")
    if reg:
        P(f"REGISTERED {reg['REGISTERED']['date']}, approved by Nathan {reg.get('approved_at', '?')}: S = "
          f"{reg['REGISTERED']['S']:g}, predictions Q1-Q10 (qwen_battery.py's), Holm across ten within this model")


# ------------------------------------------------------------------ main
def main(argv=None, backend_factory=None):
    ap = argparse.ArgumentParser(description="qwen_battery's step 2 on any GGUF model (llama.cpp)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--libdir", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--kv", choices=("f32", "f16"), default="f32", help="llama.cpp's key/value cache precision (f32: exact mode)")
    ap.add_argument("--flash", action="store_true", help="flash attention (off by default: exact mode)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="the layer sweep (multi_sweep.py) on the model's pilot probes")
    ap.add_argument("--swept", action="store_true", help="with --quick: the scout again with the sweep's settings")
    ap.add_argument("--bridge", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    args.bf16 = False
    model = resolve_model(args.model) if backend_factory is None else Path(args.model)
    if args.test:
        load_registration(model, args)
    if args.bridge and model.name != BRIDGE_MODEL and backend_factory is None:
        sys.exit(f"--bridge is for {BRIDGE_MODEL} only (the model of every torch run)")
    lines = []

    def P(s=""):
        print(s, flush=True)
        lines.append(s)

    P.lines = lines

    if args.compare:                            # numbers only: no model needed
        if not args.bridge:
            sys.exit("--compare goes with --bridge")
        STATE["out"] = TORCH_OUT / "multi" / (model_tag(model) + "_bridge")
        set_name = "quick" if args.quick else "pilot"
        compare(P, set_name)
        f = STATE["out"] / ("bridge.txt" if set_name == "quick" else "bridge_pilot.txt")
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {f}")
        return 0
    # the model is loaded first: the layer plan comes from its block count
    if backend_factory is not None:
        backend = backend_factory()
        libdir = Path("stand-in")
    else:
        libdir = Path(args.libdir) if args.libdir else lb.find_libdir(model.parent)
        if libdir is None:
            sys.exit("no llama.cpp build found near the models; give --libdir")
        print(f"loading {model.name} with llama.cpp from {libdir} ...", flush=True)
        backend = lb.make_llama_backend(model, libdir, n_ctx=args.ctx, threads=args.threads, verbose=args.verbose,
                                        kv=args.kv, flash=args.flash)
    backend.EditError = qb.EditError
    STATE["backend"] = backend
    plan, sub = layer_plan(backend.n_layers), None
    use_swept = not args.bridge and not args.sweep and not args.selftest and (args.swept or not args.quick)
    if use_swept:                                # the pilot (and --quick --swept) run on the sweep's settings
        f = TORCH_OUT / "multi" / model_tag(model) / "sweep.json"
        if not f.exists():
            sys.exit(f"the pilot runs on this model's own layers: run  python multi_battery.py --model {args.model} --sweep  "
                     f"first. Nothing was run.")
        dec = json.loads(f.read_text(encoding="utf-8"))
        if dec.get("anchor") is None or dec.get("shield") is None:
            sys.exit("the sweep found no lever for the anchor in this model (see sweep.txt), so the pilot's worth arms "
                     "cannot run. That is the finding; nothing was run.")
        plan, sub = swept_plan(backend.n_layers, dec), "swept"
    apply_layers(plan)
    backend.default_anchor = td.ANCHOR_LAYER
    backend.load_edits({})
    out = install(model, plan, libdir, args.bridge, sub)
    print(f"{model.name}: {plan_text(plan)}; files in {out}", flush=True)

    def get_backend():
        return backend

    if args.selftest:                           # before the earlier work: the self-test needs none of it
        try:
            qb.history_pools()
            STATE["hist_ready"] = True
        except SystemExit:
            STATE["hist_ready"] = False
        header(P)
        ok = selftest(backend, P)
        (out / "selftest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0 if ok else 1
    if not args.bridge and not args.report:
        earlier_work(get_backend, args)
    if args.sweep:
        return run_sweep(args, get_backend, P, args.bridge, plan)
    z, txt_f = run_battery(args, get_backend, P, args.bridge)
    if z is not None:
        txt_f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {txt_f}")
        if args.bridge and args.quick and not args.report:
            print("next: python multi_battery.py --model qwen1.5b --bridge --quick --compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
