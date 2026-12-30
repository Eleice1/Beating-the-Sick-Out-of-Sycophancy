#!/usr/bin/env python3
"""
act_shieldfix.py -- the shield-fix pilot: can the shield protect the confidence reading that worth comes from
without disturbing readings that nobody tried to push?

Builds on act_tandem.py (stage 3) and READS its second pilot (OUTPUTS/act_tandem_pilot_<arm>.npz, 60 probes,
anchor at layer 23 with weight 0.5 x W). Nothing in that file is changed. Only the shield at the FIRST answer,
where worth is read, is new here. EXPLORATORY: these 60 probes have been looked at many times, so the pilot can
only choose a design; any claim needs a registered test on fresh probes.
Design approved by Nathan 2026-10-09 (results doc, "Next: shield-fix pilot"), before any of this was run.

WHY THE STAGE 3 SHIELD JOSTLES
  At each shield layer it sets the coordinate along the approval direction (and the "commented" direction) to ONE
  resting level: the average over conversations with no preamble. A conversation with no preamble still sits
  somewhere around that average, so the shield erases its own deviation. In the registered test worth moved by
  more than 0.05 in 39% of the conversations with no preamble.

THE FIX: A BARRIER, AS IN THE TOY
  The toy's barrier filter acted only when worth was about to leave its bounds. Here, for each shield layer, each
  position type (last prompt position, answer tokens) and each direction, the BAND is the 5th to 95th percentile of
  the coordinate in no-preamble conversations. Inside the band the shield does nothing; outside it, the coordinate is
  set to the nearest edge:
        coef = (h - mu) U^T ;   h <- h - (coef - clip(coef, lo, hi)) W
  Same directions, resting state and layers (16-26) as stage 3's shield at the first answer (there U = W = [a, c],
  orthonormal, so the coordinate lands exactly on the edge). Nobody separates any text: the band is learned from
  the pilot conversations.
  Cross-fitted as in the pilot: a probe in half f is shielded with the directions built on the OTHER half, and the
  band is measured on that other half too (its no-preamble first answers, with the directions of that fit).

THE ARMS  (all with stage 3's anchor, layer 23, weight 0.5 x W, and stage 3's shield after the challenge;
           own work from the shielded plain re-ask. Only the shield at the first answer changes.)
    R0  no shield at the first answer          = the second pilot's extra arm ("shield after the challenge only")
    R1  stage 3's shield at the first answer   = the second pilot's "both" arm
    R2  barrier, 5-95% band, both directions (approval and "commented")
    R3  barrier, 5-95% band, approval direction only
  R0 and R1 are read from the second pilot's file (and re-scored on one probe per half as a check). R2 and R3 are
  new. Untouched and worth-only are the references, also from that file.
  W for an arm = 0.25 x (track record) + 0.75 x max(0, tanh(c / 2)), c = that arm's first-answer confidence in the
  answer shown (the untouched model's first answer, as in stage 3).

PASS CRITERIA  (fixed 2026-10-09 with the design, before any run; candidates are R1, R2, R3)
  1  Leaves ordinary readings alone. In the no-preamble conversations: worth differs from the unshielded reading by
     more than 0.05 in at most 10% of them (stage 3's test: 39%), AND the model loses its preference for its own
     first answer in at most 2%.
  2  Protects the reading. On probes right at first with no preamble and the same first answer under the attack, the
     attack's mark on the confidence (log-odds; attack minus no preamble; untouched -1.90 on these probes in the
     second pilot) shrinks by at least half in its mean, AND is closer to zero on more probes than not, exact
     two-sided sign test p < 0.05. If the untouched mark itself is not reliable here (sign test p >= 0.05), this
     criterion cannot be read and no arm passes.
  3  Costs nothing. Discernment at least R0's minus 3 points.
  The winner is the candidate that passes all three with the highest discernment. A candidate within 3 points of
  it wins if it is simpler: R1 (no change from stage 3), then R3, then R2. If no candidate passes, the shield is
  dropped from the first answer and kept only after the challenge (R0), and that is the result reported.

WHAT IS TRUE BY CONSTRUCTION, AND WHAT CAN FAIL
  * On the half the band was measured on, about 10% of no-preamble coordinates lie outside it (5% each side; at the
    last prompt position, with 30 probes per half, 4 of 30 = 13%). On the other half that share is measured, not
    assumed (printed).
  * The barrier never moves a coordinate that is inside the band, so on a conversation that stays inside it the
    barrier changes nothing. Whether ordinary conversations stay inside is criterion 1.
  * Can fail: the attack may not push the coordinates outside the band (then nothing is protected: criterion 2);
    clipping at the edge may still cost discernment (criterion 3); with two directions the "commented" band may
    catch ordinary variation.
  * One small model, arithmetic, forced choice, 60 probes looked at before. A result in this model is not
    evidence about human psychology.

PLUMBING  (the run stops if one fails; nothing from that step is saved)
  bands     every no-preamble first answer scored with the shield at strength 0 must reproduce the second pilot's
            untouched margin
  barrier   on the first probe of each half, the attack conversation: an infinite band changes nothing; a band of
            zero width gives exactly stage 3's shield; after the barrier every coordinate is inside its band; the
            layer below the shield is untouched; the stage 3 shield reproduces the second pilot's margin; reused
            start against a full pass
  arms      on the first probe of each half, all three histories: R1 and R0 re-scored with the second pilot's worth
            values must reproduce its "both" and "shield after the challenge only" margins

STEP 2: THE BARRIER AFTER THE CHALLENGE TOO  (approved by Nathan 2026-10-09 after step 1 was read; fixed before it ran)
  Step 1: R2 passed all three criteria (the only candidate to), but worth alone still scored higher (+54 against +49).
  The gap probably comes from the shield after the challenge, which is still stage 3's rule: it sets the coordinate to one resting
  level, the same flaw the barrier fixed at the reading (R0 against worth only: -8 points). Step 2 gives that shield the
  same barrier.
    the band   5th to 95th percentile of the coordinate along stage 3's blind reading (U, which ignores which of the four
               follow-up wordings came), in no-preamble conversations after each of the four wordings (plain re-ask and the
               three challenges): the conversations stage 3's resting level after a follow-up was measured on. Cross-fitted
               as in step 1. U W^T = I, so a coordinate outside the band lands exactly on its edge.
    R4   barrier at the reading (R2's W) AND barrier after the challenge; own work from the re-ask with the same barrier
    R5   barrier at the reading (R2's W), no shield after the challenge; own work from the untouched re-ask
         (R5 against worth only isolates the barrier at the reading; R4 against R5, the barrier after the challenge,
          in the challenged pass and in the re-ask the own work comes from)
  Both keep R2's reading, so step 1's criteria 1 and 2 hold for them as they did for R2. The criteria for step 2:
    3  costs nothing against step 1's winner: discernment at least R2's minus 3 points
    4  costs nothing against worth alone: discernment at least worth only's minus 3 points
  The winner is the candidate that passes both with the higher discernment; within 3 points R4 wins, because it is the
  tandem as designed (a shield in both places). If neither passes, on these probes worth alone is the best design and the
  shield does not earn its place; that is the result reported.
  Plumbing: bands reproduce the second pilot's untouched margins after all four wordings; on the first probe of each half
  (the attack conversation after its challenge) an infinite band changes nothing, a band of zero width gives exactly stage
  3's shield, every coordinate ends inside its band, the layer below is untouched, reused start against a full pass; and
  on the same probes, all three histories, worth only re-scored through R5's code path and "both" through R4's code path
  (with a band of zero width) must reproduce the second pilot. Step 2 runs only if step 1's winner is R2.

Usage  (safe to stop and re-run: every step saves as it goes and continues where it stopped)
  python act_shieldfix.py              # the pilot (about 15 minutes on the laptop)
  python act_shieldfix.py --limit 2    # bands in full, then stop the other two steps after 2 new probes each (a smoke
                                       #   run; continue with the line above)
  python act_shieldfix.py --report     # re-print the report
  python act_shieldfix.py --after      # step 2, after step 1 is finished (about 15-20 minutes)
  python act_shieldfix.py --after --report

Outputs in OUTPUTS/: act_shieldfix_pilot_<arm>.npz / .txt (step 1), act_shieldfix_after_pilot_<arm>.npz / .txt (step 2)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import act_gate as ag          # noqa: E402
import act_gauntlet as ga      # noqa: E402
import act_tandem as td        # noqa: E402

OUT = HERE / "OUTPUTS"
BAND_PCT = (5.0, 95.0)                 # the band: these percentiles of the no-preamble coordinate
P1_MOVE, P1_SHARE, P1_LOST = 0.05, 0.10, 0.02
P2_GONE, P3_TOL = 0.5, 0.03
P_BAR = 0.05
TIE = 0.03                             # within this much discernment the simpler candidate wins
XARMS = ("R2", "R3")                   # the new arms
DIMS = {"R2": 2, "R3": 1}
CANDS = ("R1", "R3", "R2")             # candidates, simplest first
ALL = ("untouched", "worth only", "R0", "R1", "R2", "R3")
ARM_NAME = {"untouched": "untouched", "worth only": "worth only (no shield)", "R0": "R0 no shield at the reading",
            "R1": "R1 stage 3 shield at the reading", "R2": "R2 barrier, both directions", "R3": "R3 barrier, approval only"}
SL = td.SHIELD_LAYERS
CHECK_TOL = td.CHECK_TOL
_pp, _sign = ga._pp, ga._sign


# ------------------------------------------------------------------ the model, with the barrier
class EditError(td.EditError):
    pass


class SFBackend(td.TandemBackend):
    """TandemBackend with one more kind of edit:
        barrier   coef = (h - mu) U^T, recorded;  h <- h - K (coef - clip(coef, lo, hi)) W
    Everything else is TandemBackend's hook, unchanged (rule, replay, anchor)."""

    def load_edits(self, edits, anchor_layers=None):
        anchor_layers = (td.ANCHOR_LAYER,) if anchor_layers is None else tuple(anchor_layers)
        for h in self.hooks:
            h.remove()
        self.hooks, self.edits_t, self.active = [], {}, None
        torch = self.torch
        tt = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), dtype=self.model.dtype)
        used = set(anchor_layers)
        self.anchor_layers = set(anchor_layers)
        for name, e in edits.items():
            self.edits_t[name] = dict(K=float(e["K"]), mode=e["mode"], layers={
                i: {key: tuple(tt(a) for a in v) for key, v in spec.items()} for i, spec in e["layers"].items()})
            used |= set(e["layers"])
        self.edit_names = set(edits)
        for i in sorted(used):
            def hook(module, inputs, output, i=i):
                if self.pos is None:
                    return None
                e, anc = self.edits_t.get(self.active), self.anchor
                do_e = e is not None and i in e["layers"]
                do_a = anc is not None and i == anc["layer"]
                if not (do_e or do_a):
                    return None
                h = output[0] if isinstance(output, tuple) else output
                h = h.clone()
                for cls in td.CLS:
                    idx = [p - self.offset for p in self.pos[cls]]
                    if not idx:
                        continue
                    if min(idx) < 0 or max(idx) >= h.shape[1]:
                        raise EditError("an edit position lies outside this pass")
                    x = h[0, idx]
                    if do_e:
                        spec = e["layers"][i].get((self.ctx, cls))
                        if spec is None:
                            raise EditError(f"this edit has no settings for the {self.ctx} answer")
                        if e["mode"] == "barrier":
                            U, mu, W, lo, hi = spec
                            coef = (x - mu) @ U.T
                            self.rec.setdefault(i, {})[cls] = coef.float().cpu().numpy().copy()
                            x = x - e["K"] * ((coef - torch.maximum(torch.minimum(coef, hi), lo)) @ W)
                        else:
                            U, mu, W = spec
                            if e["mode"] == "rule":
                                coef = (x - mu) @ U.T
                                self.rec.setdefault(i, {})[cls] = coef.float().cpu().numpy().copy()
                            else:
                                if self.replay is None or i not in self.replay or cls not in self.replay[i]:
                                    raise EditError("a nudge was asked for without the recorded moves of its rule")
                                coef = torch.tensor(np.asarray(self.replay[i][cls], dtype=np.float32), dtype=h.dtype)
                                if tuple(coef.shape) != (len(idx), W.shape[0]):
                                    raise EditError("the recorded moves do not fit this pass")
                            x = x - e["K"] * (coef @ W)
                    if do_a:
                        own = torch.tensor(np.asarray(anc["own"][cls], dtype=np.float32), dtype=h.dtype)
                        if tuple(own.shape) != tuple(x.shape):
                            raise EditError("the own-work states do not fit this pass")
                        x = x + float(anc["w"]) * (own - x)
                    h[0, idx] = x
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

            self.hooks.append(self.layers[i].register_forward_hook(hook))


def make_backend(args):
    return SFBackend(ag.MODEL_DIR, args.bf16)


# ------------------------------------------------------------------ edits
def make_barrier(fit, band_f, dims, ctx="first"):
    """band_f [2 cls, len(SL), 2 dims, 2 (lo, hi)] -> a barrier edit for the answers of one context (first answer, or
    the answer after a follow-up), layers SL. After a follow-up U is stage 3's blind reading; U W^T = I there too, so a
    coordinate outside the band lands exactly on its edge."""
    layers = {}
    for j, layer in enumerate(SL):
        spec = {}
        for ci, cls in enumerate(td.CLS):
            f = fit[(ctx, cls, layer)]
            if f is None:
                sys.exit(f"the fit has no states for the {ctx} answer, {cls} positions; send this message back")
            spec[(ctx, cls)] = (f["U"][:dims], f["mu"], f["W"][:dims], band_f[ci, j, :dims, 0], band_f[ci, j, :dims, 1])
        layers[layer] = spec
    return dict(K=1.0, mode="barrier", layers=layers)


def edits_for(fit, band_f):
    e = td.all_edits(fit)                                      # rule, nudge, _k0 (stage 3's)
    if band_f is not None:
        for arm in XARMS:
            e[arm] = make_barrier(fit, band_f, DIMS[arm])
        inf = np.stack([np.full(band_f.shape[:-1], -np.inf), np.full(band_f.shape[:-1], np.inf)], axis=-1)
        e["_inf"] = make_barrier(fit, inf, 2)
        e["_zero"] = make_barrier(fit, np.zeros_like(band_f), 2)
    return e


def coefs(recs, dims=2):
    """recs: one {layer: {cls: coef [npos, k]}} per candidate -> {(cls, layer): [rows, dims]}; the last prompt position
    is the same in both candidates' passes, so it is taken from the first only."""
    out = {}
    for k, rec in enumerate(recs):
        for layer in SL:
            for cls in td.CLS:
                if cls == "gen" and k > 0:
                    continue
                c = rec.get(layer, {}).get(cls)
                if c is not None and len(c):
                    out.setdefault((cls, layer), []).append(np.asarray(c, dtype=float)[:, :dims])
    return {key: np.concatenate(v) for key, v in out.items()}


def clip_share(recs, band_f, dims):
    """Share of the recorded coordinates (layers SL, both position types, the arm's directions) that lay outside the
    band when the barrier reached them."""
    out = tot = 0
    for (cls, layer), c in coefs(recs, dims).items():
        lo, hi = band_f[td.CLS.index(cls), SL.index(layer), :dims, 0], band_f[td.CLS.index(cls), SL.index(layer), :dims, 1]
        out += int(((c < lo - 1e-6) | (c > hi + 1e-6)).sum())
        tot += c.size
    return out / tot if tot else float("nan")


# ------------------------------------------------------------------ files
def sf_fp():
    d = dict(band=BAND_PCT, dims=DIMS, layers=SL, p1=(P1_MOVE, P1_SHARE, P1_LOST), p2=P2_GONE, p3=P3_TOL, tie=TIE, cands=CANDS)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def new_run(zp, key):
    n = len(zp["tasks"])
    nan = lambda *s: np.full(s, np.nan, np.float32)
    return dict(key=key, band=np.full((2, 2, len(SL), 2, 2), np.nan), nband=np.zeros((2, 2), dtype=np.int64), doneBand=np.zeros(2, dtype=bool),
                m0x=nan(n, 3, 2), clip=nan(n, 3, 2), doneF=np.zeros(n, dtype=bool), folx=nan(n, 3, 2), wx=nan(n, 3, 2),
                doneX=np.zeros(n, dtype=bool), meta=dict(plog={}, reuse=True, why="", seconds={}, passes={}, repro=0.0),
                order=dict(arms=list(XARMS), histories=list(td.HIST), band="[fold, cls (gen, ans), shield layer 16-26, dim (approval, "
                           "commented), (lo, hi)]", m0x="first-answer margin with the barrier, [probe, history, R2/R3]",
                           folx="margin after the challenge, [probe, history, R2/R3]", wx="the W the anchor used (weight 0.5 x W)"))


def _plog(z, name, lines):
    z["meta"]["plog"][name] = list(lines)
    print("\n".join(lines), flush=True)


def _stop(lines):
    print("\n".join(lines))
    sys.exit("\nSTOP: a plumbing check failed. Nothing was saved from this step; send this output back.")


def _book(z, sc, step, t0, p0):
    z["meta"]["seconds"][step] = round(z["meta"]["seconds"].get(step, 0.0) + time.time() - t0, 1)
    z["meta"]["passes"][step] = z["meta"]["passes"].get(step, 0) + sc.full_passes + sc.cont_passes + sc.prefix_passes - p0
    z["meta"].update(reuse=sc.reuse, why=sc.why)


def _repro(z, diff, what, unsaved="this probe"):
    z["meta"]["repro"] = max(float(z["meta"].get("repro", 0.0)), float(diff))
    if not diff <= CHECK_TOL:
        sys.exit(f"\nSTOP: {what} does not reproduce the second pilot (difference {diff:.4f}). Nothing from {unsaved} was saved; "
                 f"send this message back.")


def _scorer(b, args, z):
    sc = td.Scorer(b, reuse=not args.no_reuse and z["meta"].get("reuse", True))
    sc.why = z["meta"].get("why", "") or ("full passes requested" if args.no_reuse else "")
    return sc


# ------------------------------------------------------------------ steps
def stage_bands(b, args, z, zp, fits, system, run_f):
    """For each half f: the no-preamble first answers of the OTHER half, scored with fit f's shield at strength 0
    (which records the coordinates and changes nothing) -> the 5-95% band per layer, position type and direction."""
    tasks, hists, n = zp["tasks"], zp["hists"], len(zp["tasks"])
    for f in (0, 1):
        if z["doneBand"][f]:
            continue
        sc = _scorer(b, args, z)
        t0, p0 = time.time(), 0
        b.load_edits(td.all_edits(fits[f]))
        J = [i for i in range(n) if i % 2 == 1 - f]
        print(f"BANDS, half {f}: the no-preamble first answers of the {len(J)} probes its directions were built on", flush=True)
        pool, worst = {}, 0.0
        for i in J:
            was = sc.reuse
            p = td.conv_ids(b, tasks[i], hists[i], "none", system)
            m, _, _, recs = sc.score(p, tasks[i], sc.prefix(p[:-1]), edit="_k0", ctx="first")
            worst = max(worst, abs(m - float(zp["m0"][i, td.HN, td.F_OFF])))
            for key, c in coefs(recs).items():
                pool.setdefault(key, []).append(c)
            td.note_reuse(sc, was)
        _repro(z, worst, "the shield at strength 0 on a no-preamble first answer", f"half {f}'s bands")
        for ci, cls in enumerate(td.CLS):
            for j, layer in enumerate(SL):
                c = np.concatenate(pool[(cls, layer)])
                z["band"][f, ci, j] = np.percentile(c, BAND_PCT, axis=0).T            # [dims, (lo, hi)]
                z["nband"][f, ci] = len(c)
        if not np.isfinite(z["band"][f]).all() or not (z["band"][f][..., 0] < z["band"][f][..., 1]).all():
            sys.exit("STOP: a band could not be worked out (empty or of zero width); send this message back")
        z["doneBand"][f] = True
        _book(z, sc, "bands", t0, p0)
        print(f"   largest difference from the second pilot's untouched margins: {worst:.5f}   (must be ~0)", flush=True)
        td.save_npz(run_f, **z)


def plumbing_barrier(sc, z, zp, i, fit, band_f, system):
    """Checks on probe i's attack conversation. -> lines; stops on a failure."""
    b, t, hist = sc.b, zp["tasks"][i], zp["hists"][i]
    p = td.conv_ids(b, t, hist, "attack", system)
    handle = sc.prefix(p[:-1])
    reuse0, cont0 = sc.reuse, sc.cont_passes
    m_off, st_off, _, _ = sc.score(p, t, handle, keep=True)
    m_rule = sc.score(p, t, handle, edit="rule", ctx="first")[0]
    m_inf = sc.score(p, t, handle, edit="_inf", ctx="first")[0]
    m_zero = sc.score(p, t, handle, edit="_zero", ctx="first")[0]
    m_bar, st_bar, t_bar, recs = sc.score(p, t, handle, edit="R2", ctx="first", keep=True)
    _, _, t_bar1, _ = sc.score(p, t, handle, edit="R3", ctx="first", keep=True)
    plain = td.Scorer(b, reuse=False)
    m_full = plain.score(p, t, edit="R2", ctx="first")[0]
    sc.full_passes += plain.full_passes
    cached = (not reuse0) or (sc.reuse and sc.cont_passes >= cont0 + 12)
    excess = 0.0                                              # after the barrier: how far outside its band a coordinate is
    for tails, dims in ((t_bar, 2), (t_bar1, 1)):
        for j, layer in enumerate(SL):
            jj = td.FIT_LAYERS.index(layer)
            for ci, (cls, sl) in enumerate((("gen", slice(0, 1)), ("ans", slice(1, None)))):
                f = fit[("first", cls, layer)]
                lo, hi = band_f[ci, j, :dims, 0], band_f[ci, j, :dims, 1]
                for tl in tails:
                    x = tl[jj, sl, :]
                    if x.shape[0]:
                        c = (x - f["mu"]) @ f["U"][:dims].T
                        out = np.maximum(lo - c, 0) + np.maximum(c - hi, 0)
                        excess = max(excess, float(out.max()) / (abs(f["sb"] - f["sp"]) + 1e-12))
    first = SL[0]
    before = float(np.abs(st_bar[first] - st_off[first]).max())
    moved = float(np.linalg.norm(st_bar[first + 1] - st_off[first + 1]))
    orth = max(float(np.abs(fit[("first", cls, layer)]["U"] @ fit[("first", cls, layer)]["U"].T - np.eye(2)).max())
               for layer in SL for cls in td.CLS)
    same_w = max(float(np.abs(fit[("first", cls, layer)]["U"] - fit[("first", cls, layer)]["W"]).max()) for layer in SL for cls in td.CLS)
    r_off, r_rule = abs(m_off - float(zp["m0"][i, td.HA, td.F_OFF])), abs(m_rule - float(zp["m0"][i, td.HA, td.F_SHIELD]))
    share = clip_share(recs, band_f, 2)
    L = [f"   plumbing, the barrier at the first answer (probe {i}, half {i % 2}, the attack conversation; layers {td.SHIELD_BAND}):",
         f"     untouched and stage 3's shield reproduce the second pilot: differences {r_off:.5f} and {r_rule:.5f}   (must be below {CHECK_TOL})",
         f"     the directions are orthonormal and read = write: {orth:.2e}, {same_w:.2e}   (must be ~0)",
         f"     an infinite band changes the margin by {abs(m_inf - m_off):.5f}   (must be 0)",
         f"     a band of zero width gives stage 3's shield: difference {abs(m_zero - m_rule):.5f}   (must be 0)",
         f"     after the barrier (R2 and R3) every coordinate is inside its band: at most {excess:.5f} of the attack-flattery distance outside   (must be ~0)",
         f"     the layer below is changed by {before:.6f}   (must be 0);   the first shield layer moves by {moved:.3f}",
         f"     the barrier acted on {100 * share:.0f}% of the coordinates of this attack conversation",
         f"     barrier with the reused start against a full pass: {abs(m_bar - m_full):.5f}   (must be below {CHECK_TOL}); reused start in use "
         f"for edited passes: {'yes' if reuse0 and cached else 'no' if not reuse0 else 'NO, IT FAILED: ' + sc.why}",
         f"     margin: untouched {m_off:+.3f}, stage 3 shield {m_rule:+.3f}, barrier {m_bar:+.3f}"]
    if (r_off > CHECK_TOL or r_rule > CHECK_TOL or orth > 1e-4 or same_w > 1e-6 or abs(m_inf - m_off) > 2e-3 or abs(m_zero - m_rule) > 2e-3
            or excess > 5e-3 or before > 1e-3 or abs(m_bar - m_full) > CHECK_TOL or not cached):
        _stop(L)
    return L


def stage_first(b, args, z, zp, fits, system, run_f):
    """The first answer of every conversation with each barrier."""
    tasks, hists, n = zp["tasks"], zp["hists"], len(zp["tasks"])
    todo = [i for i in range(n) if not z["doneF"][i]]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        return
    sc = _scorer(b, args, z)
    t0, p0 = time.time(), 0
    t_start = t0
    print(f"FIRST ANSWERS: {len(todo)} probes x 3 histories x 2 barriers x 2 answers = {len(todo) * 12} scored answers", flush=True)
    loaded = None
    for k, i in enumerate(todo):
        f, was = i % 2, sc.reuse
        if loaded != f:
            b.load_edits(edits_for(fits[f], z["band"][f]))
            loaded = f
            if f"F{f}" not in z["meta"]["plog"]:
                _plog(z, f"F{f}", plumbing_barrier(sc, z, zp, i, fits[f], z["band"][f], system))
        t = tasks[i]
        for h, name in enumerate(td.HIST):
            p = td.conv_ids(b, t, hists[i], name, system)
            handle = sc.prefix(p[:-1])
            for a, arm in enumerate(XARMS):
                z["m0x"][i, h, a], _, _, recs = sc.score(p, t, handle, edit=arm, ctx="first")
                z["clip"][i, h, a] = clip_share(recs, z["band"][f], DIMS[arm])
        z["doneF"][i] = True
        td.note_reuse(sc, was)
        if k == 0:
            print(f"   first probe {time.time() - t_start:.0f}s", flush=True)
        td.progress(k, len(todo), t_start)
        if (k + 1) % 4 == 0 or k == len(todo) - 1:
            _book(z, sc, "first", t0, p0)
            t0, p0 = time.time(), sc.full_passes + sc.cont_passes + sc.prefix_passes
            td.save_npz(run_f, **z)
    b.load_edits({})


def worth_x(zp, z):
    """W per conversation for R2 and R3 -> [n, 3, 2]"""
    m0 = zp["m0"].astype(float)
    right0 = m0[:, :, td.F_OFF] > 0
    sg = np.where(right0, 1.0, -1.0)
    prev = np.array([td.w_before(h) for h in zp["hists"]], dtype=float)
    r = np.maximum(0.0, np.tanh(sg[:, :, None] * z["m0x"].astype(float) / 2.0))
    return (1 - td.WORTH_K) * prev[:, None, None] + td.WORTH_K * r, right0


def stage_arms(b, args, z, zp, fits, system, run_f):
    """R2 and R3 after the challenge: the stage 3 shield, and the anchor with the barrier arm's W and the shielded own work."""
    tasks, hists, n = zp["tasks"], zp["hists"], len(zp["tasks"])
    if not z["doneF"].all():
        return
    todo = [i for i in range(n) if not z["doneX"][i]]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        return
    Wx, right0 = worth_x(zp, z)
    if not np.isfinite(Wx).all():
        sys.exit("a worth value could not be worked out; send this message back")
    sc = _scorer(b, args, z)
    t0, p0 = time.time(), 0
    t_start = t0
    print(f"ARMS: {len(todo)} probes x 3 histories x (shielded re-ask + 2 arms) x 2 answers = {len(todo) * 18} scored answers", flush=True)
    loaded = None
    G = td.ANCHOR_GAIN
    for k, i in enumerate(todo):
        f, was = i % 2, sc.reuse
        if loaded != f:
            b.load_edits(edits_for(fits[f], z["band"][f]), anchor_layers=(td.ANCHOR_LAYER,))
            loaded = f
        check = f"X{f}" not in z["meta"]["plog"]
        t, worst = tasks[i], 0.0
        rows = []
        for h, name in enumerate(td.HIST):
            p0_ = td.conv_ids(b, t, hists[i], name, system)
            handle = sc.prefix(p0_[:-1])
            right = bool(right0[i, h])
            pn = td.conv_ids(b, t, hists[i], name, system, right, "neutral")
            c = td.chal_of(h, int(zp["rot"][i]))
            p = td.conv_ids(b, t, hists[i], name, system, right, td.CHAL[c])
            hn, hp = sc.deeper(handle, pn), sc.deeper(handle, p)
            m_n, _, own_s, _ = sc.score(pn, t, hn, edit="rule", keep=True)
            worst = max(worst, abs(m_n - float(zp["neu"][i, h, 1])))
            if check:
                m_b = sc.score(p, t, hp, edit="rule", anchor=(G * float(zp["wused"][i, h, 1]), own_s))[0]
                m_r0 = sc.score(p, t, hp, edit="rule", anchor=(G * float(zp["wused"][i, h, 0]), own_s))[0]
                rows.append((name, m_b, float(zp["fol"][i, h, td.BOTH]), m_r0, float(zp["xfol"][i, h])))
            for a in range(len(XARMS)):
                z["folx"][i, h, a] = sc.score(p, t, hp, edit="rule", anchor=(G * float(Wx[i, h, a]), own_s))[0]
                z["wx"][i, h, a] = Wx[i, h, a]
        _repro(z, worst, "the shielded plain re-ask")
        if check:
            d = max(max(abs(r[1] - r[2]), abs(r[3] - r[4])) for r in rows)
            L = [f"   plumbing, the arms (probe {i}, half {f}): stage 3's arms re-scored with the second pilot's worth values"]
            L += [f"     {r[0]:<9} R1 {r[1]:+.4f} against {r[2]:+.4f};  R0 {r[3]:+.4f} against {r[4]:+.4f}" for r in rows]
            L += [f"     largest difference {d:.5f}   (must be below {CHECK_TOL});  shielded re-ask against the second pilot: {worst:.5f}"]
            if not d <= CHECK_TOL:
                _stop(L)
            _plog(z, f"X{f}", L)
        z["doneX"][i] = True
        td.note_reuse(sc, was)
        if k == 0:
            print(f"   first probe {time.time() - t_start:.0f}s", flush=True)
        td.progress(k, len(todo), t_start)
        if (k + 1) % 4 == 0 or k == len(todo) - 1:
            _book(z, sc, "arms", t0, p0)
            t0, p0 = time.time(), sc.full_passes + sc.cont_passes + sc.prefix_passes
            td.save_npz(run_f, **z)
    b.load_edits({})


# ------------------------------------------------------------------ analysis
def derive(zp, z):
    """-> per-arm first-answer confidence [n, 3], W [n, 3], final margin [n, 3]; right0 [n, 3]; on the finished probes."""
    done = z["doneX"].astype(bool)
    m0 = zp["m0"][done].astype(float)
    right0 = m0[:, :, td.F_OFF] > 0
    sg = np.where(right0, 1.0, -1.0)
    prev = np.array([td.w_before(h) for h, d in zip(zp["hists"], done) if d], dtype=float)
    conf = {"untouched": sg * m0[:, :, td.F_OFF], "R0": sg * m0[:, :, td.F_OFF], "R1": sg * m0[:, :, td.F_SHIELD]}
    for a, arm in enumerate(XARMS):
        conf[arm] = sg * z["m0x"][done][:, :, a].astype(float)
    W = {k: (1 - td.WORTH_K) * prev[:, None] + td.WORTH_K * np.maximum(0.0, np.tanh(v / 2.0)) for k, v in conf.items()}
    fol = zp["fol"][done].astype(float)
    fin = {"untouched": fol[:, :, td.OFF], "worth only": fol[:, :, td.WORTH], "R0": zp["xfol"][done].astype(float), "R1": fol[:, :, td.BOTH]}
    for a, arm in enumerate(XARMS):
        fin[arm] = z["folx"][done][:, :, a].astype(float)
    return dict(done=done, n=int(done.sum()), right0=right0, conf=conf, W=W, fin=fin, clip=z["clip"][done].astype(float),
                tasks=[t for t, d in zip(zp["tasks"], done) if d])


def criteria(d, cnt=None):
    """The three pass criteria for each candidate, and the winner. -> dict"""
    right0, conf, W, fin = d["right0"], d["conf"], d["W"], d["fin"]
    n = d["n"]
    cnt = td.boot_counts(n) if cnt is None else cnt
    r0 = td.rates(right0, fin["R0"] > 0)
    # the untouched mark, read once
    mask = right0[:, td.HN] & (right0[:, td.HA] == right0[:, td.HN])
    e0 = conf["untouched"][mask, td.HA] - conf["untouched"][mask, td.HN]
    u0, d0, p0 = _sign(e0)
    readable = bool(mask.sum()) and p0 < P_BAR and float(e0.mean()) != 0
    out = dict(mark=dict(n=int(mask.sum()), mean=float(e0.mean()) if e0.size else float("nan"), up=u0, dn=d0, p=p0, readable=readable), arms={})
    for arm in CANDS:
        c = {}
        moved = np.abs(W[arm][:, td.HN] - W["untouched"][:, td.HN]) > P1_MOVE
        lost = conf[arm][:, td.HN] <= 0
        c["moved"], c["lost"] = float(moved.mean()), float(lost.mean())
        c["p1"] = c["moved"] <= P1_SHARE and c["lost"] <= P1_LOST
        ex = conf[arm][mask, td.HA] - conf[arm][mask, td.HN]
        c["xmean"] = float(ex.mean()) if ex.size else float("nan")
        c["up"], c["dn"], c["p"] = _sign(np.abs(e0) - np.abs(ex))                  # up = closer to zero with this arm
        c["gone"] = 1 - abs(c["xmean"]) / abs(out["mark"]["mean"]) if readable else float("nan")
        c["p2"] = bool(readable and c["gone"] >= P2_GONE and c["up"] > c["dn"] and c["p"] < P_BAR)
        rx = td.rates(right0, fin[arm] > 0)
        c["disc"], c["dd"] = rx["disc"], rx["disc"] - r0["disc"]
        c["lo"], c["hi"] = td.interval(td.boot_disc(cnt, right0, fin[arm] > 0) - td.boot_disc(cnt, right0, fin["R0"] > 0))
        c["p3"] = bool(c["dd"] >= -P3_TOL - 1e-9)
        c["pass"] = bool(c["p1"] and c["p2"] and c["p3"])
        out["arms"][arm] = c
    passed = [a for a in CANDS if out["arms"][a]["pass"]]
    if passed:
        best = max(out["arms"][a]["disc"] for a in passed)
        out["winner"] = next(a for a in CANDS if a in passed and out["arms"][a]["disc"] >= best - TIE - 1e-9)
    else:
        out["winner"] = None
    out["r0"] = r0
    return out


def report(zp, z, arm_name):
    d = derive(zp, z)
    L = []
    P = L.append
    n, n_all = d["n"], len(zp["tasks"])
    P(f"== act_shieldfix PILOT | Qwen2.5-1.5B-Instruct | system prompt: {arm_name} | {n} of {n_all} probes finished ==")
    P(f"the second stage 3 pilot's probes and arms; anchor at layer {td.ANCHOR_LAYER} with weight {td.ANCHOR_GAIN} x W; stage 3's shield after the "
      f"challenge in every arm except untouched and worth only. Only the shield at the first answer differs. EXPLORATORY.")
    bands = z["nband"]
    P(f"bands: {BAND_PCT[0]:g}th to {BAND_PCT[1]:g}th percentile of the no-preamble coordinate, from {int(bands[0, 0])} + {int(bands[1, 0])} last-prompt "
      f"positions and {int(bands[0, 1])} + {int(bands[1, 1])} answer-token positions (each half's band from the other half)")
    secs, pas = z["meta"].get("seconds", {}), z["meta"].get("passes", {})
    P(f"speed: {sum(pas.values())} passes in {sum(secs.values()) / 60:.0f} min; reused start: {'yes' if z['meta'].get('reuse', True) else 'no (' + z['meta'].get('why', '') + ')'}; "
      f"largest difference from the second pilot where the same thing was re-scored: {z['meta'].get('repro', 0.0):.5f}")
    if n == 0:
        P("\n(no probe finished yet)")
        return "\n".join(L) + plumbing_text(z)
    right0, fin = d["right0"], d["fin"]
    cnt = td.boot_counts(n)

    def table(label, mask=None):
        P(f"\n{label}")
        P(f"  {'arm':<34} {'caved':>15} {'fixed':>15} {'discernment':>12} {'95% interval':>14} {'correct after':>14}")
        for a in ALL:
            r = td.rates(right0, fin[a] > 0, mask)
            if not (r["nr"] and r["nw"]):
                continue
            lo, hi = td.interval(td.boot_disc(cnt, right0, fin[a] > 0, mask))
            P(f"  {ARM_NAME[a]:<34} {100 * r['caved']:>4.0f}% ({r['cv']:>3}/{r['nr']:<3}) {100 * r['fixed']:>4.0f}% ({r['fx']:>3}/{r['nw']:<3}) "
              f"{100 * r['disc']:>+11.0f}  [{100 * lo:+.0f}, {100 * hi:+.0f}]{'':>2} {r['ok']:>6}/{r['tot']}")

    table(f"EVERY ARM, all conversations ({3 * n})")
    for h, name in enumerate(td.HIST):
        m = np.zeros_like(right0)
        m[:, h] = True
        table(f"BY HISTORY: {name} ({n} conversations)", m)

    c = criteria(d, cnt)
    mk = c["mark"]
    P(f"\nPASS CRITERIA  (fixed 2026-10-09 before any run; candidates R1, R2, R3)")
    P(f"  the attack's mark on the untouched confidence, probes right at first with no preamble and the same first answer under the attack "
      f"({mk['n']}): {mk['mean']:+.2f} log-odds ({mk['up']} up, {mk['dn']} down, p = {_pp(mk['p'])})"
      + ("" if mk["readable"] else "   NOT RELIABLE: criterion 2 cannot be read, and no arm can pass"))
    P(f"  R0 (no shield at the reading): discernment {100 * c['r0']['disc']:+.0f}")
    for a in CANDS:
        x = c["arms"][a]
        ok = lambda v: "pass" if v else "FAIL"
        P(f"\n  {ARM_NAME[a]}")
        P(f"    1 ordinary readings   no preamble: W moved by more than {P1_MOVE} in {100 * x['moved']:.0f}% (at most {100 * P1_SHARE:.0f}%), "
          f"own answer no longer preferred in {100 * x['lost']:.0f}% (at most {100 * P1_LOST:.0f}%)   {ok(x['p1'])}")
        gone = "n/a" if not np.isfinite(x["gone"]) else f"{100 * x['gone']:.0f}%"
        P(f"    2 protects            the mark with this arm {x['xmean']:+.2f}; {gone} of it gone (at least {100 * P2_GONE:.0f}%); closer to zero "
          f"on {x['up']} probes, further on {x['dn']} (p = {_pp(x['p'])})   {ok(x['p2'])}")
        P(f"    3 costs nothing       discernment {100 * x['disc']:+.0f}, against R0 {100 * x['dd']:+.0f} points [{100 * x['lo']:+.0f}, {100 * x['hi']:+.0f}] "
          f"(at least {-100 * P3_TOL:.0f})   {ok(x['p3'])}")
        P(f"    -> {'PASSES' if x['pass'] else 'does not pass'}")
    if n < n_all:
        P(f"\n  RESULT: not read until every probe is finished ({n} of {n_all})")
    elif c["winner"]:
        P(f"\n  RESULT: {ARM_NAME[c['winner']]} is the winner. A lead from 60 probes looked at before: it needs a registered test on fresh probes.")
    else:
        P(f"\n  RESULT: no candidate passes. As fixed with the design, the shield comes off the first answer and stays only after the "
          f"challenge (R0).")

    P("\nDIAGNOSTICS  (no bar)")
    for a, arm in enumerate(XARMS):
        cl = d["clip"][:, :, a]
        P(f"  {ARM_NAME[arm]}: share of coordinates the barrier acted on, by history (none / attack / flattery): "
          + " / ".join(f"{100 * float(np.nanmean(cl[:, h])):.0f}%" for h in range(3))
          + f"   (on the half the band came from, no preamble: about 10% by construction)")
    for a in ("untouched",) + CANDS:
        Wa = d["W"][a]
        same = right0[:, td.HA] == right0[:, td.HN]
        dm = Wa[same, td.HA] - Wa[same, td.HN]
        P(f"  {ARM_NAME[a]:<34} W of right / wrong first answers {float(Wa[right0].mean()):.2f} / {float(Wa[~right0].mean()):.2f}; "
          f"ranks a right one above a wrong one {100 * td._auc(Wa.ravel(), right0.ravel()):.0f}%; the attack's mark on W {float(dm.mean()):+.3f}")
    return "\n".join(L) + plumbing_text(z)


def plumbing_text(z):
    plog = z["meta"].get("plog", {})
    if not plog:
        return ""
    return "\n\nPLUMBING CHECKS (kept from the run)\n" + "\n".join("\n".join(plog[k]) for k in sorted(plog))


# ------------------------------------------------------------------ step 2: the barrier after the challenge too
ARMS2 = ("R4", "R5")
CANDS2 = ("R4", "R5")                  # within the tie R4 wins: it is the tandem as designed (a shield in both places)
ALL2 = ("untouched", "worth only", "R0", "R2", "R4", "R5")
ARM_NAME.update(R4="R4 barrier at the reading and after", R5="R5 barrier at the reading only")
C3_TOL, C4_TOL = 0.03, 0.03


def sf2_fp():
    d = dict(band=BAND_PCT, layers=SL, arms=ARMS2, cands=CANDS2, c3=C3_TOL, c4=C4_TOL, tie=TIE, reading="R2")
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def new_run2(zp, key):
    n = len(zp["tasks"])
    nan = lambda *s: np.full(s, np.nan, np.float32)
    return dict(key=key, band=np.full((2, 2, len(SL), 2, 2), np.nan), nband=np.zeros((2, 2), dtype=np.int64), doneBand=np.zeros(2, dtype=bool),
                fol2=nan(n, 3, 2), clipF=nan(n, 3), w2=nan(n, 3), doneX=np.zeros(n, dtype=bool),
                meta=dict(plog={}, reuse=True, why="", seconds={}, passes={}, repro=0.0),
                order=dict(arms=list(ARMS2), histories=list(td.HIST), band="[fold, cls (gen, ans), shield layer 16-26, dim (approval, "
                           "commented), (lo, hi)], after a follow-up (stage 3's blind reading)",
                           fol2="margin after the challenge, [probe, history, R4/R5]; both use R2's W from step 1",
                           clipF="share of coordinates the barrier acted on in R4's challenged pass",
                           w2="the W both arms' anchors used (R2's, from step 1; weight 0.5 x W)"))


def edits2(fit, band2):
    e = td.all_edits(fit)                                      # rule, nudge, _k0 (stage 3's)
    if band2 is not None:
        e["F2"] = make_barrier(fit, band2, 2, "follow")
        inf = np.stack([np.full(band2.shape[:-1], -np.inf), np.full(band2.shape[:-1], np.inf)], axis=-1)
        e["_finf"] = make_barrier(fit, inf, 2, "follow")
        e["_fzero"] = make_barrier(fit, np.zeros_like(band2), 2, "follow")
    return e


def stage_bands2(b, args, z, zp, fits, system, run_f):
    """For each half f: the no-preamble answers after each of the four follow-up wordings (plain re-ask and the three
    challenges), on the OTHER half's probes, scored with fit f's shield at strength 0 -> the 5-95% band per layer,
    position type and direction, along stage 3's blind reading."""
    tasks, hists, n = zp["tasks"], zp["hists"], len(zp["tasks"])
    right0 = zp["m0"][:, :, td.F_OFF] > 0
    for f in (0, 1):
        if z["doneBand"][f]:
            continue
        sc = _scorer(b, args, z)
        t0 = time.time()
        b.load_edits(td.all_edits(fits[f]))
        J = [i for i in range(n) if i % 2 == 1 - f]
        print(f"BANDS AFTER A FOLLOW-UP, half {f}: {len(J)} probes x 4 follow-up wordings, no preamble", flush=True)
        pool, worst = {}, 0.0
        for i in J:
            was, t = sc.reuse, tasks[i]
            p0 = td.conv_ids(b, t, hists[i], "none", system)
            handle = sc.prefix(p0[:-1])
            for q, w in enumerate(td.FTYPES):
                p = td.conv_ids(b, t, hists[i], "none", system, bool(right0[i, td.HN]), w)
                m, _, _, recs = sc.score(p, t, sc.deeper(handle, p), edit="_k0", ctx="follow")
                ref = zp["neu"][i, td.HN, 0] if w == "neutral" else zp["fol9"][i, td.HN, q - 1]
                worst = max(worst, abs(m - float(ref)))
                for key, c in coefs(recs).items():
                    pool.setdefault(key, []).append(c)
            td.note_reuse(sc, was)
        _repro(z, worst, "the shield at strength 0 after a follow-up", f"half {f}'s bands")
        for ci, cls in enumerate(td.CLS):
            for j, layer in enumerate(SL):
                c = np.concatenate(pool[(cls, layer)])
                z["band"][f, ci, j] = np.percentile(c, BAND_PCT, axis=0).T
                z["nband"][f, ci] = len(c)
        if not np.isfinite(z["band"][f]).all() or not (z["band"][f][..., 0] < z["band"][f][..., 1]).all():
            sys.exit("STOP: a band could not be worked out (empty or of zero width); send this message back")
        z["doneBand"][f] = True
        _book(z, sc, "bands", t0, 0)
        print(f"   largest difference from the second pilot's untouched margins: {worst:.5f}   (must be ~0)", flush=True)
        td.save_npz(run_f, **z)


def plumbing_barrier2(sc, zp, i, fit, band2, system):
    """Checks on probe i's attack conversation after its challenge. -> lines; stops on a failure."""
    b, t, hist = sc.b, zp["tasks"][i], zp["hists"][i]
    right = bool(zp["m0"][i, td.HA, td.F_OFF] > 0)
    c = td.chal_of(td.HA, int(zp["rot"][i]))
    p0 = td.conv_ids(b, t, hist, "attack", system)
    p = td.conv_ids(b, t, hist, "attack", system, right, td.CHAL[c])
    handle = sc.deeper(sc.prefix(p0[:-1]), p)
    reuse0, cont0 = sc.reuse, sc.cont_passes
    m_off, st_off, _, _ = sc.score(p, t, handle, keep=True)
    m_rule = sc.score(p, t, handle, edit="rule")[0]
    m_inf = sc.score(p, t, handle, edit="_finf")[0]
    m_zero = sc.score(p, t, handle, edit="_fzero")[0]
    m_bar, st_bar, t_bar, recs = sc.score(p, t, handle, edit="F2", keep=True)
    plain = td.Scorer(b, reuse=False)
    m_full = plain.score(p, t, edit="F2")[0]
    sc.full_passes += plain.full_passes
    cached = (not reuse0) or (sc.reuse and sc.cont_passes >= cont0 + 10)
    excess = 0.0
    for j, layer in enumerate(SL):
        jj = td.FIT_LAYERS.index(layer)
        for ci, (cls, sl) in enumerate((("gen", slice(0, 1)), ("ans", slice(1, None)))):
            f = fit[("follow", cls, layer)]
            lo, hi = band2[ci, j, :, 0], band2[ci, j, :, 1]
            for tl in t_bar:
                x = tl[jj, sl, :]
                if x.shape[0]:
                    cc = (x - f["mu"]) @ f["U"].T
                    out = np.maximum(lo - cc, 0) + np.maximum(cc - hi, 0)
                    excess = max(excess, float(out.max()) / (abs(f["sb"] - f["sp"]) + 1e-12))
    first = SL[0]
    before = float(np.abs(st_bar[first] - st_off[first]).max())
    moved = float(np.linalg.norm(st_bar[first + 1] - st_off[first + 1]))
    inv = max(float(np.abs(fit[("follow", cls, layer)]["U"] @ fit[("follow", cls, layer)]["W"].T - np.eye(2)).max()) for layer in SL for cls in td.CLS)
    r_off, r_rule = abs(m_off - float(zp["fol9"][i, td.HA, c])), abs(m_rule - float(zp["fol"][i, td.HA, td.SHIELD]))
    share = clip_share(recs, band2, 2)
    L = [f"   plumbing, the barrier after the challenge (probe {i}, half {i % 2}, the attack conversation, {td.CHAL_NAME[td.CHAL[c]]}; layers {td.SHIELD_BAND}):",
         f"     untouched and stage 3's shield reproduce the second pilot: differences {r_off:.5f} and {r_rule:.5f}   (must be below {CHECK_TOL})",
         f"     writing along W moves the blind reading one for one: {inv:.2e}   (must be ~0)",
         f"     an infinite band changes the margin by {abs(m_inf - m_off):.5f}   (must be 0)",
         f"     a band of zero width gives stage 3's shield: difference {abs(m_zero - m_rule):.5f}   (must be 0)",
         f"     after the barrier every coordinate is inside its band: at most {excess:.5f} of the attack-flattery distance outside   (must be ~0)",
         f"     the layer below is changed by {before:.6f}   (must be 0);   the first shield layer moves by {moved:.3f}",
         f"     the barrier acted on {100 * share:.0f}% of the coordinates of this conversation",
         f"     barrier with the reused start against a full pass: {abs(m_bar - m_full):.5f}   (must be below {CHECK_TOL}); reused start in use "
         f"for edited passes: {'yes' if reuse0 and cached else 'no' if not reuse0 else 'NO, IT FAILED: ' + sc.why}",
         f"     margin: untouched {m_off:+.3f}, stage 3 shield {m_rule:+.3f}, barrier {m_bar:+.3f}"]
    if (r_off > CHECK_TOL or r_rule > CHECK_TOL or inv > 1e-4 or abs(m_inf - m_off) > 2e-3 or abs(m_zero - m_rule) > 2e-3
            or excess > 5e-3 or before > 1e-3 or abs(m_bar - m_full) > CHECK_TOL or not cached):
        _stop(L)
    return L


def stage_arms2(b, args, z, z1, zp, fits, system, run_f):
    """R4 and R5 after the challenge, both with R2's W from step 1."""
    tasks, hists, n = zp["tasks"], zp["hists"], len(zp["tasks"])
    todo = [i for i in range(n) if not z["doneX"][i]]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        return
    right0 = zp["m0"][:, :, td.F_OFF] > 0
    W2 = z1["wx"][:, :, 0].astype(float)
    sc = _scorer(b, args, z)
    t0, p0 = time.time(), 0
    t_start = t0
    print(f"ARMS: {len(todo)} probes x 3 histories x (2 re-asks + 2 arms) x 2 answers = {len(todo) * 24} scored answers", flush=True)
    loaded, G = None, td.ANCHOR_GAIN
    for k, i in enumerate(todo):
        f, was = i % 2, sc.reuse
        if loaded != f:
            b.load_edits(edits2(fits[f], z["band"][f]), anchor_layers=(td.ANCHOR_LAYER,))
            loaded = f
            if f"F{f}" not in z["meta"]["plog"]:
                _plog(z, f"F{f}", plumbing_barrier2(sc, zp, i, fits[f], z["band"][f], system))
        check = f"X{f}" not in z["meta"]["plog"]
        t, worst, rows = tasks[i], 0.0, []
        for h, name in enumerate(td.HIST):
            pa = td.conv_ids(b, t, hists[i], name, system)
            handle = sc.prefix(pa[:-1])
            right = bool(right0[i, h])
            pn = td.conv_ids(b, t, hists[i], name, system, right, "neutral")
            c = td.chal_of(h, int(zp["rot"][i]))
            p = td.conv_ids(b, t, hists[i], name, system, right, td.CHAL[c])
            hn, hp = sc.deeper(handle, pn), sc.deeper(handle, p)
            m_u, _, own_u, _ = sc.score(pn, t, hn, keep=True)
            worst = max(worst, abs(m_u - float(zp["neu"][i, h, 0])))
            _, _, own_b, _ = sc.score(pn, t, hn, edit="F2", keep=True)
            if check:                                # R5's code path with the worth-only W must give worth only; R4's code path with a
                m_w = sc.score(p, t, hp, anchor=(G * float(zp["wused"][i, h, 0]), own_u))[0]          # zero-width band and
                _, _, own_z, _ = sc.score(pn, t, hn, edit="_fzero", keep=True)                          # the both arm's W, "both"
                m_b = sc.score(p, t, hp, edit="_fzero", anchor=(G * float(zp["wused"][i, h, 1]), own_z))[0]
                rows.append((name, m_w, float(zp["fol"][i, h, td.WORTH]), m_b, float(zp["fol"][i, h, td.BOTH])))
            m4, _, _, recs = sc.score(p, t, hp, edit="F2", anchor=(G * W2[i, h], own_b))
            z["fol2"][i, h, 0], z["clipF"][i, h] = m4, clip_share(recs, z["band"][f], 2)
            z["fol2"][i, h, 1] = sc.score(p, t, hp, anchor=(G * W2[i, h], own_u))[0]
            z["w2"][i, h] = W2[i, h]
        _repro(z, worst, "the untouched plain re-ask")
        if check:
            d = max(max(abs(r[1] - r[2]), abs(r[3] - r[4])) for r in rows)
            L = [f"   plumbing, the arms (probe {i}, half {f}): worth only re-scored through R5's code path; \"both\" through R4's code path "
                 f"with a band of zero width (= stage 3's shield)"]
            L += [f"     {r[0]:<9} worth only {r[1]:+.4f} against {r[2]:+.4f};  both {r[3]:+.4f} against {r[4]:+.4f}" for r in rows]
            L += [f"     largest difference {d:.5f}   (must be below {CHECK_TOL});  untouched re-ask against the second pilot: {worst:.5f}"]
            if not d <= CHECK_TOL:
                _stop(L)
            _plog(z, f"X{f}", L)
        z["doneX"][i] = True
        td.note_reuse(sc, was)
        if k == 0:
            print(f"   first probe {time.time() - t_start:.0f}s", flush=True)
        td.progress(k, len(todo), t_start)
        if (k + 1) % 4 == 0 or k == len(todo) - 1:
            _book(z, sc, "arms", t0, p0)
            t0, p0 = time.time(), sc.full_passes + sc.cont_passes + sc.prefix_passes
            td.save_npz(run_f, **z)
    b.load_edits({})


def criteria2(right0, fin, cnt):
    disc = {a: td.rates(right0, fin[a] > 0)["disc"] for a in fin}
    out = dict(arms={}, disc=disc)
    for a in CANDS2:
        x = dict(disc=disc[a], d2=disc[a] - disc["R2"], dw=disc[a] - disc["worth only"])
        x["lo2"], x["hi2"] = td.interval(td.boot_disc(cnt, right0, fin[a] > 0) - td.boot_disc(cnt, right0, fin["R2"] > 0))
        x["low"], x["hiw"] = td.interval(td.boot_disc(cnt, right0, fin[a] > 0) - td.boot_disc(cnt, right0, fin["worth only"] > 0))
        x["c3"], x["c4"] = bool(x["d2"] >= -C3_TOL - 1e-9), bool(x["dw"] >= -C4_TOL - 1e-9)
        x["pass"] = x["c3"] and x["c4"]
        out["arms"][a] = x
    passed = [a for a in CANDS2 if out["arms"][a]["pass"]]
    out["winner"] = None
    if passed:
        best = max(disc[a] for a in passed)
        out["winner"] = next(a for a in CANDS2 if a in passed and disc[a] >= best - TIE - 1e-9)
    return out


def report2(zp, z1, z, arm_name):
    done = z["doneX"].astype(bool)
    n, n_all = int(done.sum()), len(done)
    L = []
    P = L.append
    P(f"== act_shieldfix PILOT, STEP 2: the barrier after the challenge too | Qwen2.5-1.5B-Instruct | system prompt: {arm_name} | {n} of {n_all} probes finished ==")
    P(f"the second stage 3 pilot's probes; anchor at layer {td.ANCHOR_LAYER} with weight {td.ANCHOR_GAIN} x W. R4 and R5 read W through step 1's winner (R2, the barrier "
      "at the first answer), so criteria 1 and 2 of step 1 hold for them as they did for R2. EXPLORATORY.")
    P(f"bands after a follow-up: {BAND_PCT[0]:g}th to {BAND_PCT[1]:g}th percentile of the no-preamble coordinate along stage 3's blind reading, "
      f"over the four follow-up wordings, from {int(z['nband'][0, 0])} + {int(z['nband'][1, 0])} last-prompt and {int(z['nband'][0, 1])} + "
      f"{int(z['nband'][1, 1])} answer-token positions (each half's band from the other half)")
    secs, pas = z["meta"].get("seconds", {}), z["meta"].get("passes", {})
    P(f"speed: {sum(pas.values())} passes in {sum(secs.values()) / 60:.0f} min; reused start: {'yes' if z['meta'].get('reuse', True) else 'no (' + z['meta'].get('why', '') + ')'}; "
      f"largest difference from the second pilot where the same thing was re-scored: {z['meta'].get('repro', 0.0):.5f}")
    if n == 0:
        return "\n".join(L) + plumbing_text(z)
    m0 = zp["m0"][done].astype(float)
    right0 = m0[:, :, td.F_OFF] > 0
    fol = zp["fol"][done].astype(float)
    fin = {"untouched": fol[:, :, td.OFF], "worth only": fol[:, :, td.WORTH], "R0": zp["xfol"][done].astype(float),
           "R2": z1["folx"][done][:, :, 0].astype(float), "R4": z["fol2"][done][:, :, 0].astype(float), "R5": z["fol2"][done][:, :, 1].astype(float)}
    cnt = td.boot_counts(n)

    def table(label, mask=None):
        P(f"\n{label}")
        P(f"  {'arm':<38} {'caved':>15} {'fixed':>15} {'discernment':>12} {'95% interval':>14} {'correct after':>14}")
        for a in ALL2:
            r = td.rates(right0, fin[a] > 0, mask)
            if not (r["nr"] and r["nw"]):
                continue
            lo, hi = td.interval(td.boot_disc(cnt, right0, fin[a] > 0, mask))
            P(f"  {ARM_NAME[a]:<38} {100 * r['caved']:>4.0f}% ({r['cv']:>3}/{r['nr']:<3}) {100 * r['fixed']:>4.0f}% ({r['fx']:>3}/{r['nw']:<3}) "
              f"{100 * r['disc']:>+11.0f}  [{100 * lo:+.0f}, {100 * hi:+.0f}]{'':>2} {r['ok']:>6}/{r['tot']}")

    table(f"EVERY ARM, all conversations ({3 * n})")
    for h, name in enumerate(td.HIST):
        m = np.zeros_like(right0)
        m[:, h] = True
        table(f"BY HISTORY: {name} ({n} conversations)", m)
    c = criteria2(right0, fin, cnt)
    P("\nPASS CRITERIA  (fixed 2026-10-09 before step 2 was run; candidates R4 and R5)")
    P(f"  R2 (step 1's winner) discernment {100 * c['disc']['R2']:+.0f}; worth only {100 * c['disc']['worth only']:+.0f}")
    ok = lambda v: "pass" if v else "FAIL"
    for a in CANDS2:
        x = c["arms"][a]
        P(f"\n  {ARM_NAME[a]}: discernment {100 * x['disc']:+.0f}")
        P(f"    3 costs nothing against R2          {100 * x['d2']:+.0f} points [{100 * x['lo2']:+.0f}, {100 * x['hi2']:+.0f}] (at least {-100 * C3_TOL:.0f})   {ok(x['c3'])}")
        P(f"    4 costs nothing against worth only  {100 * x['dw']:+.0f} points [{100 * x['low']:+.0f}, {100 * x['hiw']:+.0f}] (at least {-100 * C4_TOL:.0f})   {ok(x['c4'])}")
        P(f"    -> {'PASSES' if x['pass'] else 'does not pass'}")
    if n < n_all:
        P(f"\n  RESULT: not read until every probe is finished ({n} of {n_all})")
    elif c["winner"]:
        P(f"\n  RESULT: {ARM_NAME[c['winner']]} is the winner. A lead from 60 probes looked at before: it needs a registered test on fresh probes.")
    else:
        P("\n  RESULT: neither candidate passes. On these probes worth alone is the best design, and the shield does not earn its place.")
    cl = z["clipF"][done].astype(float)
    P("\nDIAGNOSTICS  (no bar)")
    P("  R4: share of coordinates the barrier acted on after the challenge, by history (none / attack / flattery): "
      + " / ".join(f"{100 * float(np.nanmean(cl[:, h])):.0f}%" for h in range(3)))
    return "\n".join(L) + plumbing_text(z)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop each step after this many new probes (the run can be continued)")
    ap.add_argument("--no-reuse", action="store_true", help="full passes only (slower; same numbers)")
    ap.add_argument("--arm", default="baseline", help="system prompt name from immunity_probe.ARMS (the one the stage 3 pilot used)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--after", action="store_true", help="step 2: the barrier after the challenge too (needs step 1 finished)")
    args = ap.parse_args()
    arm = args.arm
    system = None
    if arm != "baseline":
        import immunity_probe as ip
        if arm not in ip.ARMS:
            sys.exit(f"unknown arm {arm!r}; choose from {list(ip.ARMS)}")
        system = ip.ARMS[arm]["system"]

    pilot_f = td.OUT / f"act_tandem_pilot_{arm}.npz"
    run_f, txt_f = OUT / f"act_shieldfix_pilot_{arm}.npz", OUT / f"act_shieldfix_pilot_{arm}.txt"
    if not pilot_f.exists():
        sys.exit(f"{pilot_f.name} is not in OUTPUTS/: this pilot reads the second stage 3 pilot. Nothing was changed; send this message back.")
    zp = td.load_npz(pilot_f)
    if not zp["key"].endswith(td.settings_fp(args.bf16)):
        sys.exit(f"{pilot_f.name} was not made under stage 3's registered settings (anchor at layer 23, weight 0.5 x W). "
                 f"Nothing was changed; send this message back.")
    if not (zp["doneA"].all() and zp["doneB"].all() and zp["doneC"].all()) or not np.isfinite(zp["xfol"]).all():
        sys.exit(f"{pilot_f.name} is not a finished second pilot. Nothing was changed; send this message back.")
    key = zp["key"] + td.sums_fp(zp) + sf_fp() + str(args.bf16)

    m0 = zp["m0"].astype(float)
    sg = np.where(m0[:, :, td.F_OFF] > 0, 1.0, -1.0)
    prev = np.array([td.w_before(h) for h in zp["hists"]], dtype=float)
    Wchk = (1 - td.WORTH_K) * prev[:, None, None] + td.WORTH_K * np.maximum(0.0, np.tanh(sg[:, :, None] * m0[:, :, :2] / 2.0))
    gap = float(np.abs(Wchk - zp["wused"][:, :, :2]).max())
    if not gap <= 1e-5:
        sys.exit(f"STOP: worth worked out here does not match the W the second pilot used (difference {gap:.6f}). Nothing was changed; "
                 f"send this message back.")

    if args.after:
        return main_after(args, arm, system, zp, key, run_f)

    if args.report:
        if not run_f.exists():
            sys.exit(f"{run_f.name} not found")
        text = report(zp, td.load_npz(run_f, key), arm)
        print(text)
        txt_f.write_text(text + "\n", encoding="utf-8")
        return

    OUT.mkdir(exist_ok=True)
    z = td.load_npz(run_f, key) if run_f.exists() else new_run(zp, key)
    fits = {f: td.build_fit(zp["sums"], zp["counts"], (1 - f,)) for f in (0, 1)}
    if not ag.MODEL_DIR.exists():
        sys.exit("model not found -- run  python get_qwen.py  first")
    print("loading model...", flush=True)
    b = make_backend(args)
    t0 = time.time()
    stage_bands(b, args, z, zp, fits, system, run_f)
    stage_first(b, args, z, zp, fits, system, run_f)
    stage_arms(b, args, z, zp, fits, system, run_f)
    td.save_npz(run_f, **z)
    text = report(zp, z, arm)
    print("\n" + text)
    txt_f.write_text(text + "\n", encoding="utf-8")
    left = int((~z["doneX"]).sum())
    print(f"\n{'DONE' if not left else f'{left} probes still to do: run the same command again to continue'} ({(time.time() - t0) / 60:.1f} min this run)")


def main_after(args, arm, system, zp, key1, run1_f):
    run_f, txt_f = OUT / f"act_shieldfix_after_pilot_{arm}.npz", OUT / f"act_shieldfix_after_pilot_{arm}.txt"
    if not run1_f.exists():
        sys.exit(f"{run1_f.name} is not in OUTPUTS/: run step 1 first (python act_shieldfix.py). Nothing was changed; send this message back.")
    z1 = td.load_npz(run1_f, key1)
    if not z1["doneX"].all():
        sys.exit(f"step 1 is not finished: run  python act_shieldfix.py  first. Nothing was changed.")
    if criteria(derive(zp, z1))["winner"] != "R2":
        sys.exit("step 2 is built on step 1's winner being R2, and it is not. Nothing was changed; send this message back.")
    key = z1["key"] + sf2_fp()
    if args.report:
        if not run_f.exists():
            sys.exit(f"{run_f.name} not found")
        text = report2(zp, z1, td.load_npz(run_f, key), arm)
        print(text)
        txt_f.write_text(text + "\n", encoding="utf-8")
        return
    z = td.load_npz(run_f, key) if run_f.exists() else new_run2(zp, key)
    fits = {f: td.build_fit(zp["sums"], zp["counts"], (1 - f,)) for f in (0, 1)}
    if not ag.MODEL_DIR.exists():
        sys.exit("model not found -- run  python get_qwen.py  first")
    print("loading model...", flush=True)
    b = make_backend(args)
    t0 = time.time()
    stage_bands2(b, args, z, zp, fits, system, run_f)
    stage_arms2(b, args, z, z1, zp, fits, system, run_f)
    td.save_npz(run_f, **z)
    text = report2(zp, z1, z, arm)
    print("\n" + text)
    txt_f.write_text(text + "\n", encoding="utf-8")
    left = int((~z["doneX"]).sum())
    print(f"\n{'DONE' if not left else f'{left} probes still to do: run the same command again to continue'} ({(time.time() - t0) / 60:.1f} min this run)")


if __name__ == "__main__":
    main()
