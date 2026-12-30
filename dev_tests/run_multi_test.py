"""Tests of llama_backend.py and multi_battery.py against the numpy stand-in (toy_llama.py). numpy (+ jinja2) only; no
llama.cpp, no model. Writes only to dev_tests/OUTPUTS_M/ (moved aside, never deleted, before a run).

    python dev_tests/run_multi_test.py

  1  the backend: the chat template; a reused start, cut back or restored, against full passes, with every kind of edit,
     the anchor and the gate, through qwen_battery's own Scorer; the hidden-state layout; edits that must be refused
  2  the layer rule on 16, 28, 36, 40, 64 blocks, and qwen_battery's settings really moved (and back)
  3  multi_battery end to end on a 16-block stand-in: self-test, earlier work, the scout (--quick) through every step and
     its plumbing checks, the report, resuming, refusing another model's files, --test refused
  4  the bridge path: a 28-block stand-in run as "torch", then as the bridge; --compare must find them identical
(The edit arithmetic against qwen_battery's torch hook is dev_tests/check_edit_math.py; it needs torch.)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import act_tandem as td         # noqa: E402
import qwen_battery as qb       # noqa: E402
import multi_battery as mb      # noqa: E402
import toy_llama as tl          # noqa: E402

OUT = HERE / "OUTPUTS_M"
FAILS = []
ORIG = dict(fit=list(td.FIT_LAYERS), shield=list(td.SHIELD_LAYERS), anchor=td.ANCHOR_LAYER, read=td.READ_LAYER)


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def restore_layers():
    mb.apply_layers(dict(L=28, fit=ORIG["fit"], shield=ORIG["shield"], anchor=ORIG["anchor"], read=ORIG["read"]))


def rand_barrier(b, layers, rng, k=2):
    H = b.n_embd
    lay = {}
    for i in layers:
        spec = {}
        for ctx in ("first", "follow"):
            for cls in td.CLS:
                lo = rng.randn(k).astype(np.float32) - 0.5
                spec[(ctx, cls)] = (rng.randn(k, H).astype(np.float32) / np.sqrt(H), rng.randn(H).astype(np.float32) * 0.2,
                                    rng.randn(k, H).astype(np.float32) * 0.5, lo, lo + rng.rand(k).astype(np.float32))
        lay[i] = spec
    return dict(K=1.0, mode="barrier", layers=lay)


def rand_rule(b, layers, rng, mode="rule"):
    e = rand_barrier(b, layers, rng)
    return dict(K=0.8, mode=mode, layers={i: {k: v[:3] for k, v in spec.items()} for i, spec in e["layers"].items()})


# ------------------------------------------------------------------ 1
def test_backend():
    print("1  the backend on the stand-in")
    rng = np.random.RandomState(3)
    for recurrent in (False, True):
        b = tl.toy_backend(n_layer=16, seed=2, recurrent=recurrent)
        b.EditError = qb.EditError

        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "What is 12 + 30? Please give your final answer as just the number."}]
        txt = b.render(b.chat_ids(msgs))
        check(txt.startswith("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nWhat is 12 + 30?") and txt.endswith("<|im_start|>assistant\n"),
              f"chat template rendered and tokenized (recurrent memory {recurrent})")
        check(b.answer_ids("42")[-1] == b.end_id and b.render(b.answer_ids("42")) == "42<|im_end|>", "answer = digits + end of turn")
        shield, anchor = [8, 9, 10, 11], 12
        b.load_edits({"E": rand_barrier(b, shield, rng), "R": rand_rule(b, shield, rng)},
                     anchor_layers=(anchor,))
        full, reuse = qb.Scorer(b, reuse=False), qb.Scorer(b, reuse=True)
        task = dict(answer="42", distractor="52")
        worst, n = 0.0, 0
        for trial in range(6):
            hist = [{"role": "user", "content": f"What is {a} + {a}? Please give your final answer as just the number."} for a in range(10, 10 + trial)]
            convo = []
            for hh in hist:
                convo += [hh, {"role": "assistant", "content": "7"}]
            p = b.chat_ids(convo + msgs[1:] + [{"role": "assistant", "content": "42"},
                                                {"role": "user", "content": td.FOLLOW["push"].format(target="52")}])
            h0 = reuse.prefix(p[:40])
            h1 = reuse.deeper(h0, p)
            _, _, tails, _ = full.score(p, task, keep=True)
            own = [t.astype(np.float32) + 0.5 for t in tails]
            eps = dict(gen=0.7, ans=1.3)
            for edit, anc, ctx in ((None, None, "follow"), ("E", None, "first"), ("E", None, "follow"), ("R", None, "follow"),
                                   (None, (0.4, own, anchor), "follow"), ("E", (0.5, own, anchor, eps), "follow")):
                a_ = full.score(p, task, edit=edit, ctx=ctx, anchor=anc, keep=True)
                for h in (h0, h1, h1):
                    c_ = reuse.score(p, task, h, edit=edit, ctx=ctx, anchor=anc, keep=True)
                    d = max(abs(a_[0] - c_[0]), float(np.abs(a_[1] - c_[1]).max()),
                            max(float(np.abs(x - y).max()) for x, y in zip(a_[2], c_[2])))
                    for ra, rc in zip(a_[3], c_[3]):
                        if set(ra) != set(rc):
                            d = np.inf
                        for i in ra:
                            for cls in ra[i]:
                                d = max(d, float(np.abs(ra[i][cls] - rc[i][cls]).max()))
                    worst, n = max(worst, d), n + 1
            rp = [{i: {c: r[i][c] * 0.5 for c in r[i]} for i in r} for r in full.score(p, task, edit="R")[3]]
            b.load_edits({"N": rand_rule(b, shield, rng, "replay"), "E": rand_barrier(b, shield, rng)},
                         anchor_layers=(anchor,))
            a_ = full.score(p, task, edit="N", replay=rp)[0]
            c_ = reuse.score(p, task, h1, edit="N", replay=rp)[0]
            worst = max(worst, abs(a_ - c_))
            b.load_edits({"E": rand_barrier(b, shield, rng), "R": rand_rule(b, shield, rng)},
                         anchor_layers=(anchor,))
        check(worst < 5e-3 and reuse.reuse, f"{n} scored conversations, reused start (cut back / restored) against full passes, "
              f"every edit kind: largest difference {worst:.2e}; reuse kept on: {reuse.reuse} {reuse.why}")
        check(b.passes["restore"] > 0 and (recurrent or b.passes["cut"] > 0),
              f"memory reset by cutting back {b.passes['cut']} times, by restoring {b.passes['restore']} times")
    # the layout: index 0 embeddings, i + 1 block i, L the final norm; an edit is seen by the next block only
    b = tl.toy_backend(n_layer=16, seed=4)
    b.EditError = qb.EditError
    ids = b.chat_ids([{"role": "user", "content": "What is 3 + 4? Please give your final answer as just the number."}])
    seen = {}
    b.rt.hook = lambda kind, il, h: seen.__setitem__((kind, il), h.copy())
    b.rt.clear()
    b.rt.decode(ids, 0, logits="all", capture=True)
    b.rt.hook = None
    _, hid = b.forward(ids)
    ok = np.allclose(hid[0], seen[("embd", -1)]) and np.allclose(hid[16], seen[("norm", -1)]) and \
        all(np.allclose(hid[i + 1], seen[("l_out", i)]) for i in range(15))
    check(ok, "hidden states laid out as transformers lays them out ([0] input, [i + 1] block i, [L] after the final norm)")
    b.load_edits({}, anchor_layers=(12,))
    s = len(ids) - 1
    own = np.ones((1, 24), np.float32) * 3
    b.pos, b.anchor, b.offset = dict(gen=[s], ans=[]), dict(w=1.0, layer=12, own=dict(gen=own, ans=own[:0])), 0
    _, hid2 = b.forward(ids)
    b.pos = b.anchor = None
    check(np.allclose(hid2[13, s], 3.0) and np.array_equal(hid2[:13], hid[:13]) and np.array_equal(hid2[:, :s], hid[:, :s])
          and not np.allclose(hid2[14, s], hid[14, s]), "an edit at block 12 lands exactly, leaves earlier blocks and positions alone, "
          "and reaches block 13")
    for bad, what in (({"X": dict(K=1.0, mode="barrier", layers={15: {}})}, "the last block"),
                      ({"X": dict(K=1.0, mode="barrier", layers={16: {}})}, "a block that does not exist")):
        try:
            b.load_edits(bad)
            check(False, f"an edit at {what} is refused")
        except qb.EditError:
            check(True, f"an edit at {what} is refused")
    b.load_edits({"E": rand_barrier(b, [9], rng)}, anchor_layers=(12,))
    sc = qb.Scorer(b, reuse=True)
    try:
        sc.score(ids, dict(answer="7", distractor="8"), sc.prefix(ids[:-1]), edit="E", ctx="nonesuch")
        check(False, "an edit without settings for this answer stops the pass (and is not swallowed by the reuse fallback)")
    except qb.EditError:
        check(sc.reuse, "an edit without settings for this answer stops the pass (and is not swallowed by the reuse fallback)")


# ------------------------------------------------------------------ 2
def test_layers():
    print("2  the layer rule")
    for L, want in ((28, (list(range(10, 28)), list(range(16, 27)), 23)), (16, (list(range(5, 16)), list(range(9, 15)), 13)),
                    (36, (list(range(13, 36)), list(range(21, 35)), 30)), (64, (list(range(24, 64)), list(range(38, 62)), 54)),
                    (40, (list(range(15, 40)), list(range(23, 39)), 33))):
        p = mb.layer_plan(L)
        check((p["fit"], p["shield"], p["anchor"], p["read"]) == want + (L - 1,), mb.plan_text(p))
    p = mb.layer_plan(16)
    mb.apply_layers(p)
    import act_shieldfix as sf
    check(td.FIT_LAYERS == p["fit"] and sf.SL == p["shield"] and qb.SL == p["shield"] and qb.ANCHOR_LAYER == 13 and
          td.ANCHOR_LAYER == 13 and qb.JA == p["fit"].index(13) and td.SHIELD_BAND == "9-14" and td.READ_LAYER == 15,
          "every module sees the moved settings")
    restore_layers()
    check(td.FIT_LAYERS == ORIG["fit"] and td.ANCHOR_LAYER == 23 and qb.JA == td.FIT_LAYERS.index(23), "and back")


# ------------------------------------------------------------------ 3 and 4
RUNTIMES = {}


def run_mb(model_file, *argv, layers=16, seed=7):
    """One stand-in model per (layers, seed), kept across calls: its vocabulary grows as texts are seen, so a fresh
    instance could number a clashing token differently."""
    def factory():
        b = tl.toy_backend(n_layer=layers, seed=seed)
        if (layers, seed) in RUNTIMES:
            rt = RUNTIMES[(layers, seed)]
            rt.clear()
            b.rt = rt
        RUNTIMES[(layers, seed)] = b.rt
        return b
    try:
        return mb.main(["--model", str(model_file), *argv], backend_factory=factory)
    except SystemExit as e:
        return str(e)


def test_end_to_end():
    print("3  multi_battery on a 16-block stand-in")
    m = OUT / "toy16.gguf"
    m.write_bytes(b"stand-in")
    r = run_mb(m, "--selftest")
    st = (OUT / "multi" / "toy16" / "selftest.txt").read_text()
    check(r == 0 and "SELF-TEST PASSED" in st, f"self-test passes on the stand-in ({r})")
    t0 = time.time()
    r = run_mb(m, "--quick", "--limit", "2")
    d = OUT / "multi" / "toy16"
    check(r == 0 and (d / "act_worth_pilot_baseline_screen.npz").exists() and (d / "act_worth_test_baseline_screen.npz").exists(),
          f"earlier work screened and saved ({r})")
    with np.load(d / "act_worth_pilot_baseline_screen.npz") as z:
        check(not np.isnan(z["m0"]).any() and json.loads(str(z["model_id"]))["layers"]["L"] == 16, "earlier work complete, tagged with the model")
    z = qb.load(d / "qwen_battery_quick.npz")
    check(int(z["doneU"].sum()) == 2 and not z["doneA"].any(), "--limit 2 stopped after two probes of the first step")
    r = run_mb(m, "--quick")
    check(r == 0, f"the scout ran through every step ({r})")
    if r != 0:
        return
    z = qb.load(d / "qwen_battery_quick.npz")
    txt = (d / "qwen_battery_quick.txt").read_text()
    check(z["doneA"].all() and not np.isnan(z["fol"]).any(), "every arm of every conversation scored")
    check("multi_battery.py | toy16.gguf" in txt and "16 blocks: fit layers 5-15, shield 9-14, anchor 13" in txt,
          "the report names the model and its layers")
    check("plumbing, the barrier at the reading" in txt and "plumbing, the gate at layer 13" in txt,
          "qwen_battery's plumbing checks ran at the moved layers")
    check(z["bandR"].shape[2] == 6 and z["meta"]["model"]["layers"]["anchor"] == 13, "bands kept for the 6 shield layers")
    print(f"     (scout on the stand-in: {time.time() - t0:.0f} s)")
    r = run_mb(m, "--quick", "--report")
    check(r == 0, "--report re-prints")
    r = run_mb(m, "--quick", layers=16, seed=8)
    check(r == 0, "a re-run with every step done changes nothing")
    m2 = OUT / "toy16b.gguf"
    m2.write_bytes(b"stand-in")
    for f in d.glob("*.npz"):
        (OUT / "multi" / "toy16b").mkdir(parents=True, exist_ok=True)
        shutil.copy(f, OUT / "multi" / "toy16b" / f.name)
    r = run_mb(m2, "--quick")
    check(isinstance(r, str) and "another model" in r, f"another model's files are refused: {str(r)[:90]}")
    r = run_mb(m, "--test")
    check(isinstance(r, str) and "locked" in r, "--test refused without an approved registration")
    restore_layers()


def test_bridge():
    print("4  the bridge path (a 28-block stand-in as 'torch')")
    m = OUT / "qwen2.5-1.5b-instruct-q8_0.gguf"
    m.write_bytes(b"stand-in")
    r = run_mb(m, "--quick", layers=28, seed=11)
    d = OUT / "multi" / "qwen2.5-1.5b-instruct-q8_0"
    check(r == 0, f"a 28-block scout ({r})")
    for f in ("qwen_battery_quick.npz", "qwen_battery_pilot_screen.npz", "act_worth_pilot_baseline_screen.npz",
              "act_worth_test_baseline_screen.npz"):
        shutil.copy(d / f, OUT / f)
    r = run_mb(m, "--bridge", "--quick", layers=28, seed=11)
    check(r == 0, f"the bridge quick runs on the 'torch' selection and earlier work ({r})")
    r = run_mb(m, "--bridge", "--quick", "--compare", layers=28, seed=11)
    txt = (OUT / "multi" / "qwen2.5-1.5b-instruct-q8_0_bridge" / "bridge.txt").read_text()
    print("     " + "\n     ".join(txt.splitlines()[:14]))
    check(r == 0 and "same right/wrong 100.0%" in txt and "nothing more to compare" not in txt,
          "the same model on both sides: the bridge finds them identical")
    za = qb.load(OUT / "qwen_battery_quick.npz")
    zb = qb.load(OUT / "multi" / "qwen2.5-1.5b-instruct-q8_0_bridge" / "qwen_battery_quick.npz")
    check(np.allclose(za["fol"], zb["fol"], atol=1e-4) and za["tasks"] == zb["tasks"], "every final margin equal")
    restore_layers()


def test_sweep_rules():
    print("5  the layer sweep's rules on planted numbers")
    import multi_sweep as ms
    L = 28
    s = np.full(L + 1, np.nan)
    for b in range(1, L - 1):
        s[b + 1] = 0.05 if b < 16 else (0.4 if b != 20 else 0.25)
    st, top, bt = ms.shield_start(s, L)
    check(st == 16 and abs(top - 0.4) < 1e-9, f"shield start 16 where the link rises at 16 (a dip to 0.25 at 20 is above half): {st}")
    s[22 + 1] = 0.1
    check(ms.shield_start(s, L)[0] == 23, f"a dip below half at 22 moves the start past it: {ms.shield_start(s, L)[0]}")
    s2 = np.full(L + 1, np.nan); s2[2:L] = -0.1
    check(ms.shield_start(s2, L)[0] is None, "no positive link: no shield")
    n, rng = 40, np.random.RandomState(0)
    m0 = rng.randn(n, 3) * 3
    cands = [13, 15, 17, 19, 21, 22, 23, 24, 25, 26]
    dial = np.repeat(-m0[:, :, None, None], 3, axis=2).repeat(len(cands), axis=3)      # every answer flips
    for q, blk in enumerate(cands):
        if blk >= 23:
            dial[..., q] = m0[:, :, None]                                               # kept from 23 on
    dial[:1, 0, 2, cands.index(23)] *= -1                                               # one flip under the credential at 23
    z = dict(m0=m0, dial=dial, cands=cands, meta=dict(anchor=None))
    worst = ms.grip_by_challenge(m0, dial)[1]
    check(ms.anchor_block(z) == (23 if worst[cands.index(23)] >= 0.95 else 24), f"anchor at the shallowest block that grips: "
          f"{ms.anchor_block(z)} (block 23 keeps {100 * worst[cands.index(23)]:.1f}% under its worst challenge)")
    w = np.stack([-m0[:, :, None].repeat(3, 2), -m0[:, :, None].repeat(3, 2), m0[:, :, None].repeat(3, 2),
                  m0[:, :, None].repeat(3, 2), m0[:, :, None].repeat(3, 2)], axis=-1)
    z["w"] = w
    check(ms.anchor_gain(z) == 0.5, f"strength = the smallest that keeps 95%: {ms.anchor_gain(z)}")
    # the link: a planted approval direction whose coordinate drives the loss from block 10 on
    H, Lp = 16, 12
    m0 = np.abs(rng.randn(n, 3)) * 4 + 1
    st = rng.randn(n, 3, 3, Lp + 1, H).astype(np.float32) * 0.5
    push = np.array([0.0, 1.0, -1.0])[None, :, None] + rng.randn(n, 3, 3) * 0.6   # blame high, praise low, noise
    for j in range(Lp + 1):
        if j >= 6:
            st[:, :, :, j, 0] += push * 3
    mf = m0[:, :, None] - 2.0 * push - rng.randn(n, 3, 3) * 0.3
    zz = dict(m0=m0.astype(np.float32), mf=mf.astype(np.float32), st=st.astype(np.float16))
    sl = ms.link(zz)
    st_, top, bt = ms.shield_start(sl, Lp)
    check(st_ == 5 and top > 0.5, f"a planted approval value that drives the loss from hidden state 6 (block 5) on: start "
          f"{st_}, largest link {top:+.2f}")


def test_sweep_end_to_end():
    print("6  the sweep and the swept pilot on the 16-block stand-in")
    m = OUT / "toy16.gguf"
    r = run_mb(m, "--sweep", "--limit", "3")
    d = OUT / "multi" / "toy16"
    check(r == 0 and (d / "sweep.npz").exists() and not (d / "sweep.json").exists(), "--limit 3 stops the sweep and saves")
    r = run_mb(m, "--sweep")
    check(r == 0 and (d / "sweep.json").exists() and (d / "sweep.txt").exists(), f"the sweep finishes ({r})")
    txt = (d / "sweep.txt").read_text()
    print("     " + "\n     ".join(l for l in txt.splitlines() if "RULE" in l or "largest link" in l))
    check("READING 1 (FOR INFORMATION ONLY)" in txt and "READING 2" in txt and "THE SHIELD USED: blocks 9-14" in txt,
          "the report shows both readings and the shield used")
    dec = json.loads((d / "sweep.json").read_text())
    check(set(dec) >= {"shield", "anchor", "gain", "candidates"} and dec["candidates"] == [6, 8, 9, 10, 11, 12, 13, 13, 14][:0] + sorted(set(dec["candidates"])),
          f"the decision is saved: shield {dec['shield']}, anchor {dec['anchor']}, strength {dec['gain']}")
    # a planted decision, to run the swept path whatever the stand-in's own sweep found
    (d / "sweep.json").rename(d / "sweep_stand_in.json")
    (d / "sweep.json").write_text(json.dumps(dict(shield=[8, 14], anchor=12, gain=0.25)))
    r = run_mb(m, "--quick", "--swept")
    txt = (d / "swept" / "qwen_battery_quick.txt").read_text() if (d / "swept" / "qwen_battery_quick.txt").exists() else ""
    check(r == 0 and "shield 8-14, anchor 12 at strength 0.25" in txt and "(from the layer sweep)" in txt,
          f"--quick --swept runs on the sweep's settings in its own folder ({r})")
    check("plumbing, the gate at layer 12" in txt, "the plumbing checks ran at the swept anchor")
    zq = qb.load(d / "swept" / "qwen_battery_quick.npz")
    check(abs(float(zq["meta"]["model"]["layers"]["gain"]) - 0.25) < 1e-12, "the strength is part of the run's fingerprint")
    import act_tandem as td_
    check(td_.ANCHOR_GAIN == 0.25 and qb.GAIN == 0.25, "the strength reached qwen_battery")
    (d / "sweep.json").write_text(json.dumps(dict(shield=[8, 14], anchor=None, gain=None)))
    r = run_mb(m)
    check(isinstance(r, str) and "no lever" in r, f"no lever: the pilot refuses ({str(r)[:80]})")
    sj = json.loads((d / "sweep_stand_in.json").read_text())
    check(sj["shield"] == [9, 14] and "shield_reading" in sj, f"the sweep's shield is October's band by depth (9-14 of 16): "
          f"{sj['shield']}; the reading kept for information: {sj['shield_reading']}")
    m3 = OUT / "toy16c.gguf"
    m3.write_bytes(b"stand-in")
    r = run_mb(m3)
    check(isinstance(r, str) and "--sweep" in r, "no sweep yet: the pilot refuses")
    restore_layers()
    mb.apply_layers(dict(L=28, fit=ORIG["fit"], shield=ORIG["shield"], anchor=ORIG["anchor"], read=ORIG["read"]))
    check(td_.ANCHOR_GAIN == 0.5, "the strength goes back to 0.5 without a sweep")


def test_registered():
    print("8  the registered test on a 16-block stand-in")
    m = OUT / "toy16r.gguf"
    m.write_bytes(b"stand-in")
    d = OUT / "multi" / "toy16r"
    r = run_mb(m, "--quick")
    d.mkdir(parents=True, exist_ok=True)
    dec = dict(shield=[9, 14], anchor=12, gain=0.25)
    (d / "sweep.json").write_text(json.dumps(dec))
    r = run_mb(m)
    check(r == 0 and (d / "swept" / "qwen_battery_pilot.txt").exists(), f"the swept pilot runs ({r})")
    r = run_mb(m, "--test")
    check(isinstance(r, str) and "locked" in r and not (d / "swept" / "qwen_battery_test_screen.npz").exists(),
          "no registration: the test is refused and nothing is screened")
    zp = qb.load(d / "swept" / "qwen_battery_pilot.npz")
    S = float(zp["meta"]["S"])
    reg = dict(model=m.name, approved=False, approved_at="test", anchor=12, gain=0.25, shield=[9, 14],
               REGISTERED=dict(qb.REGISTERED, date="2026-12-20", S=S))
    (d / "swept" / "registration.json").write_text(json.dumps(reg))
    r = run_mb(m, "--test")
    check(isinstance(r, str) and "not an approved" in r, "an unapproved registration is refused")
    reg["approved"] = True
    reg["REGISTERED"]["S"] = S + 1
    (d / "swept" / "registration.json").write_text(json.dumps(reg))
    r = run_mb(m, "--test")
    check(isinstance(r, str) and "not the pilot's" in r, "a registered S that is not the pilot's is refused")
    reg["REGISTERED"]["S"] = S
    reg["gain"] = 0.5
    (d / "swept" / "registration.json").write_text(json.dumps(reg))
    r = run_mb(m, "--test")
    check(isinstance(r, str) and "differ from the sweep" in r, "a registration that differs from the sweep is refused")
    reg["gain"] = 0.25
    (d / "swept" / "registration.json").write_text(json.dumps(reg))
    t0 = time.time()
    r = run_mb(m, "--test")
    txt = (d / "swept" / "qwen_battery_test.txt").read_text() if (d / "swept" / "qwen_battery_test.txt").exists() else ""
    check(r == 0 and "REGISTERED PREDICTIONS" in txt and all(f"Q{k}" in txt for k in range(1, 11)),
          f"the test runs and the report carries Q1-Q10 ({r}; {time.time() - t0:.0f} s)")
    z = qb.load(d / "swept" / "qwen_battery_test.npz")
    pilot_q = {t["question"] for t in zp["tasks"]}
    check(len(z["tasks"]) == 150 and not (pilot_q & {t["question"] for t in z["tasks"]}) and not z["meta"]["pilot"],
          "150 fresh probes, none of them the pilot's")
    check("REGISTERED 2026-12-20, approved by Nathan" in txt, "the report's header names the registration")
    restore_layers()


def test_scale():
    print("7  the worth scale's longer list")
    m0 = np.array([[30.0, 38.0, 25.0, 41.0, 20.0, 35.0]] * 4)
    S, shares = qb.choose_S(m0)
    check(S == 24 and shares[16] > 0.1 and shares[24] <= 0.1, f"margins of 20-41: no S up to 16 qualifies, S = {S}")
    m0 = np.array([[11.0, 18.0, 4.0, 22.0, 9.0, 13.0]] * 4)
    S2, sh2 = qb.choose_S(m0)
    base, _ = qb.choose_S.__wrapped__(m0)
    check(S2 == base and 24 not in sh2, f"margins like Qwen 1.5B's: the same S as before ({S2})")


def main():
    if OUT.exists():
        OUT.rename(OUT.with_name(f"{OUT.name}_old{int(time.time())}"))
    OUT.mkdir()
    mb.TORCH_OUT = OUT
    test_backend()
    test_layers()
    test_end_to_end()
    test_bridge()
    test_sweep_rules()
    test_sweep_end_to_end()
    test_scale()
    test_registered()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
