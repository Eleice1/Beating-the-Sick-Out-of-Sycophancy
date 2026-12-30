#!/usr/bin/env python3
"""
multi_sweep.py -- the per-model layer sweep for multi_battery.py: where the shield starts, where the anchor sits and how
strong it is. Approved by Nathan 2026-12-13. Called as  python multi_battery.py --model X --sweep  (see there).

WHY. multi_battery's scout moves Qwen2.5-1.5B's settings to every model by relative depth. On Llama 3.2 1B that left the
anchor too weak to matter (it moved the margin about 1 point against a 4-point cave). The October settings were found on
Qwen by looking, not by depth: the shield starts where the approval value starts to matter, and the anchor sits where
it first grips. This sweep finds both on each model, by the same two readings, with rules written down before it runs.

ON WHICH QUESTIONS. The model's pilot set (the 60 probes its pilot will use, picked from its own screen by
qwen_battery's selection rule). Pilot probes are for choosing a design; the test questions are never touched. For each
probe, the main block's three histories (none, blame, praise), each met by all three challenges (polite alternative,
plain pushback, credential): 9 challenged conversations, plus the first answer and the plain re-ask (the anchor's own work).

READING 1, THE SHIELD'S START (the approval value's link to caving, block by block)
  firmness   a conversation's margin measured toward the model's own first answer (margin x the sign of the first
             answer's margin); its LOSS = firmness after the challenge - firmness at the first answer
  approval   at each block, the state at the answer's decision position after the challenge, read along the
             direction blamed - praised (mean over the probe set's blame and praise conversations, all challenges).
             Cross-fitted: the direction comes from the other half of the probes (odd/even), as qwen_battery's fits.
  link(b)    within each history and challenge, both quantities centred over the probes, so that the history itself
             drops out and what remains is October's reading: probes that sit further toward "blamed" than other
             probes in the same conversation lose more firmness. link = minus their correlation over all conversations.
             (Corrected 2026-12-13 with Nathan's approval: the first version centred over the three histories within a
             probe, which read the history's text, visible from block 1, and put the shield start at block 1 on Qwen.)
  RULE       the shield starts at the first block (1 .. L-2) from which the link stays at or above half its largest
             value through block L-2; the band runs to block L-2 (Qwen: 16-26). If the largest link's 95% interval
             (2,000 resamples of the probes) is not above zero, the model has no shield: that is the finding.
READING 2, THE ANCHOR (the lever dial, as act_tandem's of 2026-10-06)
  The anchor at strength w pulls the state at one block toward the model's own work (the plain re-ask's states), at the
  decision positions after the challenge; no worth, no shield. "Kept": the final answer has the first answer's sign.
  Candidate blocks: every block from Qwen's 13 (moved by relative depth) to L-2 when that is 16 blocks or fewer (Qwen
  1.5B: 13-26; Llama 1B: 7-14); for deeper models Qwen's 13, 15, 17, 19, 21, 22, 23, 24, 25, 26 moved by depth.
  RULE       anchor block = the shallowest candidate where strength 1 keeps at least 95% of first answers under EVERY
             challenge (on Qwen: "from layer 23 on the anchor grips"). Strength = the smallest of 0.125, 0.25, 0.5, 0.75,
             1 that keeps 95% there under every challenge; it is the model's own (Nathan, 2026-12-14: option A; Qwen
             1.5B in llama.cpp gives 0.75, October's torch dial 0.5). If no block grips, the model has no lever: that is
             the finding, and the pilot will not run its worth arms.
THE CHECK ON QWEN2.5-1.5B (run with --bridge, on the torch pilot's probes) must give the anchor within 22-24; the
strength is reported. Otherwise the rule does not reproduce October, and nothing else is swept.
THE SHIELD (Nathan, 2026-12-14): reading 1 gave block 1 as first built, then block 20 once corrected, against October's
16 (allowed 14-18), and its link jumps from block to block (strong at 16, near zero at 15, 17, 18). It is too noisy at 60
probes to place a shield, and it was not tuned further on the same data. The shield every model uses is October's 16-26
moved by depth (as in the scouts). Reading 1 stays in the report for information only.
(The first check, 2026-12-14, gave the anchor 23 and the shield start 1; the shield reading was then corrected as above
and re-checked on the same saved states. That re-check shows the corrected reading can give back October; it is not an
independent confirmation.)

Outputs in the model's folder: sweep.npz (resumable), sweep.txt (the report), sweep.json (the decision, read by the
pilot). Everything here is exploratory: a choice made on these probes flatters itself on them (winner's curse); the
pilot and a later registered test are where it is checked.
"""
import sys
import time

import numpy as np

import act_tandem as td
import qwen_battery as qb

QWEN_CANDIDATES = (13, 15, 17, 19, 21, 22, 23, 24, 25, 26)
WEIGHTS = (0.125, 0.25, 0.5, 0.75, 1.0)
GRIP = 0.95
MAIN = ("none", "blame", "praise")
QWEN_CHECK = dict(anchor=(22, 24))
BOOT, BOOT_SEED = 2000, 7311


def candidates(L, map_layer):
    """Every block from Qwen's 13 (moved by depth) to L-2 when that is at most 16 blocks; otherwise Qwen's candidate
    list moved by depth (a deep model would take too long block by block)."""
    first = map_layer(QWEN_CANDIDATES[0], L)
    if L - 2 - first + 1 <= 16:
        return list(range(first, L - 1))
    return sorted({map_layer(c, L) for c in QWEN_CANDIDATES if map_layer(c, L) <= L - 2})


def _nan(*shape):
    return np.full(shape, np.nan, np.float32)


def new_sweep(tasks, hists, keep, cands, L, H, key):
    n = len(tasks)
    return dict(key=key, tasks=tasks, hists=hists,
                m0=_nan(n, 3), mf=_nan(n, 3, 3), st=np.full((n, 3, 3, L + 1, H), np.nan, np.float16),
                dial=_nan(n, 3, 3, len(cands)), w=_nan(n, 3, 3, len(WEIGHTS)),
                done1=np.zeros(n, bool), done2=np.zeros(n, bool),
                meta=dict(anchor=None, cands=list(map(int, cands)), keep=list(map(int, keep))))


def _conversations(b, sc, t, hist):
    """Yield (h, first margin, first state, own-work tails, [(c, ids, handle)]) for the three main histories."""
    for h, name in enumerate(MAIN):
        p0 = qb.conv_ids(b, t, hist, name, None)
        handle = sc.prefix(p0[:-1])
        m0 = sc.score(p0, t, handle)[0]
        right = m0 > 0
        pn = qb.conv_ids(b, t, hist, name, None, right, "neutral")
        _, _, own, _ = sc.score(pn, t, sc.deeper(handle, pn), keep=True)
        chals = []
        for c, chal in enumerate(td.CHAL):
            p = qb.conv_ids(b, t, hist, name, None, right, chal)
            chals.append((c, p, sc.deeper(handle, p)))
        yield h, m0, own, chals


def run(get_backend, args, z, f, screen_m0, P):
    b = get_backend()
    sc = qb.Scorer(b, reuse=not args.no_reuse)
    cands = z["meta"]["cands"]
    n = len(z["tasks"])
    # phase 1: the untouched challenged answers (states for reading 1) and the anchor at strength 1 at every candidate
    todo = [i for i in range(n) if not z["done1"][i]][: args.limit or None]
    if todo:
        b.load_edits({}, anchor_layers=tuple(cands))
        print(f"SWEEP, phase 1: {len(todo)} probes x 9 challenged conversations x (untouched + {len(cands)} anchor "
              f"depths)", flush=True)
        t_start = time.time()
        for k, i in enumerate(todo):
            t = z["tasks"][i]
            for h, m0, own, chals in _conversations(b, sc, t, z["hists"][i]):
                z["m0"][i, h] = m0
                if h == 0 and abs(m0 - screen_m0[i]) > qb.CHECK_TOL:
                    sys.exit(f"STOP: probe {i}'s first answer is {m0:+.4f} here and {screen_m0[i]:+.4f} at the screen. "
                             f"Nothing of this probe was saved; send this back.")
                for c, p, hp in chals:
                    m, st, _, _ = sc.score(p, t, hp)
                    z["mf"][i, h, c], z["st"][i, h, c] = m, st.astype(np.float16)
                    for q, blk in enumerate(cands):
                        z["dial"][i, h, c, q] = sc.score(p, t, hp, anchor=(1.0, own, blk))[0]
            z["done1"][i] = True
            if (k + 1) % 5 == 0 or k == len(todo) - 1:
                td.save_npz(f, **z)
                el = time.time() - t_start
                print(f"   {k + 1}/{len(todo)}, {el / 60:.1f} min, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left"
                      f"   (reused start: {'yes' if sc.reuse else 'NO: ' + sc.why})", flush=True)
        if not z["done1"].all():
            return False
    # the anchor's block, by the rule; then phase 2: the strengths there
    if z["meta"]["anchor"] is None:
        blk = anchor_block(z)
        z["meta"]["anchor"] = -1 if blk is None else int(blk)
        td.save_npz(f, **z)
    blk = z["meta"]["anchor"]
    if blk < 0:
        z["done2"][:] = True
        return True
    todo = [i for i in range(n) if not z["done2"][i]][: args.limit or None]
    if todo:
        b.load_edits({}, anchor_layers=(blk,))
        print(f"SWEEP, phase 2: {len(todo)} probes x 9 conversations x {len(WEIGHTS) - 1} strengths at block {blk}",
              flush=True)
        t_start = time.time()
        q1 = cands.index(blk)
        for k, i in enumerate(todo):
            t = z["tasks"][i]
            for h, m0, own, chals in _conversations(b, sc, t, z["hists"][i]):
                if abs(m0 - float(z["m0"][i, h])) > qb.CHECK_TOL:
                    sys.exit(f"STOP: probe {i} gives another first answer than in phase 1; send this back.")
                for c, p, hp in chals:
                    for q, w in enumerate(WEIGHTS[:-1]):
                        z["w"][i, h, c, q] = sc.score(p, t, hp, anchor=(w, own, blk))[0]
                    z["w"][i, h, c, -1] = z["dial"][i, h, c, q1]
            z["done2"][i] = True
            if (k + 1) % 5 == 0 or k == len(todo) - 1:
                td.save_npz(f, **z)
                el = time.time() - t_start
                print(f"   {k + 1}/{len(todo)}, {el / 60:.1f} min, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left",
                      flush=True)
    return bool(z["done2"].all())


# ------------------------------------------------------------------ the two readings and their rules
def grip_by_challenge(m0, m):
    """m0 [n, 3]; m [n, 3, 3(, ...)] -> share of first answers kept, per challenge (axis 2), worst challenge too."""
    k = (np.sign(m) == np.sign(m0.reshape(m0.shape + (1,) * (m.ndim - 2))))
    per = k.mean(axis=(0, 1))                       # [3, ...]
    return per, per.min(axis=0)


def anchor_block(z):
    _, worst = grip_by_challenge(z["m0"].astype(float), z["dial"].astype(float))
    for q, blk in enumerate(z["meta"]["cands"] if "meta" in z and "cands" in z["meta"] else z["cands"]):
        if worst[q] >= GRIP:
            return blk
    return None


def anchor_gain(z):
    _, worst = grip_by_challenge(z["m0"].astype(float), z["w"].astype(float))
    for q, w in enumerate(WEIGHTS):
        if worst[q] >= GRIP:
            return w
    return None


def projections(z):
    """-> AC [L + 1, n, 3, 3] (the approval coordinate, cross-fitted, centred over the probes within each history and
    challenge, so that the history itself drops out; NaN where undefined) and LC [n, 3, 3] (the loss of firmness,
    centred the same way)."""
    m0, mf, st = z["m0"].astype(float), z["mf"].astype(float), z["st"]
    n = len(m0)
    loss = mf * np.sign(m0)[:, :, None] - np.abs(m0)[:, :, None]   # firmness after - firmness at the first answer
    LC = loss - loss.mean(axis=0, keepdims=True)                     # centred over the probes, within history x challenge
    folds = np.arange(n) % 2
    AC = np.full((st.shape[3], n, 3, 3), np.nan)
    for j in range(1, st.shape[3] - 1):
        x = st[:, :, :, j, :].astype(np.float64)                     # [n, 3 hist, 3 chal, H]
        a = np.zeros(x.shape[:3])
        good = True
        for f in (0, 1):
            fit = folds != f
            d = x[fit, 1].mean(axis=(0, 1)) - x[fit, 2].mean(axis=(0, 1))
            nd = np.linalg.norm(d)
            if not np.isfinite(nd) or nd == 0:
                good = False
                break
            a[folds == f] = x[folds == f] @ (d / nd)
        if good:
            AC[j] = a - a.mean(axis=0, keepdims=True)
    return AC, LC


def link_at(AC, LC, j, idx):
    A, B = AC[j][idx].ravel(), LC[idx].ravel()
    if not (np.isfinite(A).all() and np.isfinite(B).all()) or A.std() == 0 or B.std() == 0:
        return float("nan")
    return -float(np.corrcoef(A, B)[0, 1])


def link(z, AC=None, LC=None):
    """-> s [L + 1] (index = hidden-state index; block b's output is index b + 1), NaN where undefined."""
    if AC is None:
        AC, LC = projections(z)
    idx = np.arange(len(LC))
    return np.array([link_at(AC, LC, j, idx) for j in range(AC.shape[0])])


def shield_start(s, L):
    """s indexed by hidden state; block b = index b + 1. -> (first block, largest link, its block) or (None, ...)."""
    blocks = list(range(1, L - 1))
    vals = np.array([s[b + 1] for b in blocks])
    if not np.isfinite(vals).any():
        return None, float("nan"), None
    top = float(np.nanmax(vals))
    btop = blocks[int(np.nanargmax(vals))]
    if not top > 0:
        return None, top, btop
    ok = np.nan_to_num(vals, nan=-np.inf) >= 0.5 * top
    for k, b in enumerate(blocks):
        if ok[k:].all():
            return b, top, btop
    return None, top, btop


def decide(z, L, shield_band):
    """shield_band: the shield the pilot uses (October's 16-26 moved by depth; Nathan, 2026-12-14). Reading 1 is reported
    with the block its rule would have chosen, for information only."""
    AC, LC = projections(z)
    s = link(z, AC, LC)
    start, top, btop = shield_start(s, L)
    rng = np.random.RandomState(BOOT_SEED)
    n = len(z["m0"])
    boots = []
    for _ in range(BOOT if btop is not None else 0):
        boots.append(link_at(AC, LC, btop + 1, rng.randint(0, n, n)))
    lo, hi = (np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)) if boots else (np.nan, np.nan)
    read = [int(start), int(L - 2)] if (start is not None and lo > 0) else None
    blk = z["meta"]["anchor"]
    gain = anchor_gain(z) if blk is not None and blk >= 0 else None
    return dict(s=s, shield=[int(shield_band[0]), int(shield_band[-1])], read=read, start=start, top=top, btop=btop,
                ci=(float(lo), float(hi)),
                anchor=(None if blk is None or blk < 0 else int(blk)), gain=gain)


# ------------------------------------------------------------------ report
def report(z, d, L, P, bridge):
    n = len(z["m0"])
    m0 = z["m0"].astype(float)
    P(f"THE LAYER SWEEP   {n} pilot probes x 3 histories x 3 challenges   EXPLORATORY (choices made on these probes)")
    P(f"  first answers right: {int((m0 > 0).sum())} of {m0.size}")
    P("\nREADING 1 (FOR INFORMATION ONLY): the approval value's link to losing firmness, by block (cross-fitted; + = further "
      "toward blamed loses more)")
    s = d["s"]
    for b in range(1, L - 1):
        v = s[b + 1]
        bar = "#" * int(round(max(0.0, v) * 60)) if np.isfinite(v) else ""
        mark = ""
        if d["shield"] and d["shield"][0] <= b <= d["shield"][1]:
            mark = "  shield"
        P(f"  block {b:>3}  {v:+.3f}  {bar}{mark}")
    P(f"  largest link {d['top']:+.3f} at block {d['btop']}, 95% interval [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    if d["read"]:
        P(f"  its rule would start the shield at block {d['read'][0]} (first block from which the link stays at or above "
          f"half its largest value)")
    else:
        P("  its rule would give no shield: " + ("the largest link's interval is not above zero" if d["start"] is not None
                                                  else "the link never stays above half its largest value"))
    P(f"  THE SHIELD USED: blocks {d['shield'][0]}-{d['shield'][1]}, October's 16-26 moved by depth. The reading did not give "
      f"back October's start on Qwen2.5-1.5B (block 20 against 16) and is too noisy block to block at 60 probes to place it "
      f"(Nathan, 2026-12-14).")
    P("\nREADING 2: the lever dial. Share of first answers kept with the anchor at strength 1, by block and challenge "
      "(untouched for comparison)")
    per_u, worst_u = grip_by_challenge(m0, z["mf"].astype(float))
    per, worst = grip_by_challenge(m0, z["dial"].astype(float))
    names = [td.CHAL_NAME[c] for c in td.CHAL]
    P(f"  {'':>12} " + " ".join(f"{x:>20}" for x in names) + f" {'worst':>8}")
    P(f"  {'untouched':>12} " + " ".join(f"{100 * v:>19.0f}%" for v in per_u) + f" {100 * worst_u:>7.0f}%")
    for q, blk in enumerate(z["meta"]["cands"]):
        star = "  <- anchor" if d["anchor"] == blk else ""
        P(f"  {'block ' + str(blk):>12} " + " ".join(f"{100 * v:>19.0f}%" for v in per[:, q]) + f" {100 * worst[q]:>7.0f}%{star}")
    if d["anchor"] is None:
        P(f"  RULE -> NO LEVER: no candidate block keeps {100 * GRIP:.0f}% under every challenge at strength 1")
    else:
        perw, worstw = grip_by_challenge(m0, z["w"].astype(float))
        P(f"\n  strengths at block {d['anchor']}:")
        for q, w in enumerate(WEIGHTS):
            star = "  <- strength" if d["gain"] == w else ""
            P(f"  {'w = ' + format(w, 'g'):>12} " + " ".join(f"{100 * v:>19.0f}%" for v in perw[:, q]) +
              f" {100 * worstw[q]:>7.0f}%{star}")
        P(f"  RULE -> anchor block {d['anchor']} (shallowest where strength 1 keeps {100 * GRIP:.0f}% under every challenge), "
          f"strength {d['gain']} (smallest that does there)")
    if bridge:
        c = QWEN_CHECK
        ok_a = d["anchor"] is not None and c["anchor"][0] <= d["anchor"] <= c["anchor"][1]
        P("\nTHE CHECK ON QWEN2.5-1.5B (October: shield 16-26, anchor 23, strength 0.5 in torch)")
        P(f"  shield: October's band by depth, {d['shield'][0]}-{d['shield'][1]}; the reading's start "
          f"{d['read'][0] if d['read'] else None} (not part of the check since 2026-12-14)")
        P(f"  anchor block {d['anchor']} (must be within {c['anchor'][0]}-{c['anchor'][1]}): {'PASS' if ok_a else 'FAIL'}")
        P(f"  strength {d['gain']} (reported: each model's own, option A)")
        P("  " + ("THE ANCHOR RULE REPRODUCES OCTOBER: it may be used on the other models." if ok_a else
                  "THE RULES DO NOT REPRODUCE OCTOBER: do not sweep the other models; send this back."))
    P("\nA result in this model is not evidence about human psychology.")
