"""The llama backend's edit (numpy) against qwen_battery.BatteryBackend's hook (torch), on random states. Needs torch.
Builds a BatteryBackend without a model: its hooks sit on identity blocks, so each block hands its input straight to the
hook. Every edit kind, both answer contexts, the anchor with and without the gate."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
import qwen_battery as qb
import act_tandem as td
import llama_backend as lb

rng = np.random.RandomState(5)
H, T, NL = 24, 9, 28
FAILS = []


def torch_backend():
    b = object.__new__(qb.BatteryBackend)
    b.torch = torch
    b.model = type("M", (), {"dtype": torch.float32})()
    b.layers = [torch.nn.Identity() for _ in range(NL)]
    b.hooks, b.edits_t, b.edit_names = [], {}, set()
    b.active, b.pos, b.ctx, b.offset = None, None, "follow", 0
    b.rec, b.replay, b.anchor, b.anchor_layers = {}, None, None, set()
    return b


class Dummy:
    n_layer, n_embd = NL, H


def make_edit(mode, layers, k=2):
    out = {}
    for i in layers:
        spec = {}
        for ctx in ("first", "follow"):
            for cls in td.CLS:
                U = rng.randn(k, H).astype(np.float32)
                mu = rng.randn(H).astype(np.float32)
                W = rng.randn(k, H).astype(np.float32) * 0.3
                if mode == "barrier":
                    lo = rng.randn(k).astype(np.float32) - 1.0
                    hi = lo + rng.rand(k).astype(np.float32) * 2
                    spec[(ctx, cls)] = (U, mu, W, lo, hi)
                else:
                    spec[(ctx, cls)] = (U, mu, W)
        out[i] = spec
    return dict(K=float(rng.uniform(0.5, 1.5)), mode=mode, layers=out)


def run_case(edits, active, ctx, offset, pos, anchor, replay, layer_list):
    tb, nb = torch_backend(), lb.LlamaBackend.__new__(lb.LlamaBackend)
    nb.n_layers, nb.n_embd, nb.default_anchor = NL, H, None
    nb.hooks, nb.gate_rec = [], []
    anchor_layers = (anchor["layer"],) if anchor else (23,)
    tb.load_edits(edits, anchor_layers=anchor_layers)
    nb.load_edits(edits, anchor_layers=anchor_layers)
    for b in (tb, nb):
        b.active, b.ctx, b.offset, b.pos, b.anchor, b.rec, b.gate_rec = active, ctx, offset, pos, anchor, {}, []
        b.replay = replay
    worst = 0.0
    for i in layer_list:
        h = rng.randn(T, H).astype(np.float32) * 3
        out_t = tb.layers[i](torch.tensor(h[None]))
        out_t = out_t[0].numpy()
        out_n = nb._edit(i, h)
        out_n = h if out_n is None else out_n
        worst = max(worst, float(np.abs(out_t - out_n).max()))
    rec_diff = 0.0
    for i in tb.rec:
        for cls in tb.rec[i]:
            rec_diff = max(rec_diff, float(np.abs(tb.rec[i][cls] - nb.rec[i][cls]).max()))
    if set(tb.rec) != set(nb.rec):
        rec_diff = float("inf")
    g = 0.0
    if len(tb.gate_rec if hasattr(tb, "gate_rec") else []) != len(nb.gate_rec):
        g = float("inf")
    else:
        for a, c in zip(tb.gate_rec, nb.gate_rec):
            g = max(g, float(np.abs(a[1] - c[1]).max()), abs(a[2] - c[2]) if np.isfinite(a[2]) else 0.0)
    return worst, rec_diff, g, nb.rec


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAILS.append(what)


layers = list(range(16, 27))
pos = dict(gen=[5], ans=[6, 7])
for mode in ("barrier", "rule"):
    for ctx in ("first", "follow"):
        for offset in (0, 3):
            e = {"E": make_edit(mode, layers)}
            p = {k: [x + offset for x in v] for k, v in pos.items()}
            w, r, g, rec = run_case(e, "E", ctx, offset, p, None, None, list(range(NL - 1)))
            check(w < 1e-4 and r < 1e-4, f"{mode:<8} ctx {ctx:<6} offset {offset}: states differ by {w:.2e}, recorded moves by {r:.2e}")
            if mode == "rule":
                e2 = {"N": dict(e["E"], mode="replay")}
                rp = {i: {c: rec[i][c] * 0.7 for c in rec[i]} for i in rec}
                w, r, g, _ = run_case(e2, "N", ctx, offset, p, None, rp, list(range(NL - 1)))
                check(w < 1e-4, f"replay   ctx {ctx:<6} offset {offset}: states differ by {w:.2e}")
own = dict(gen=rng.randn(1, H).astype(np.float32), ans=rng.randn(2, H).astype(np.float32))
for eps in (None, dict(gen=0.0, ans=0.0), dict(gen=np.inf, ans=np.inf), dict(gen=2.5, ans=4.0)):
    for active in (None, "E"):
        anc = dict(w=0.37, layer=23, own=own)
        if eps is not None:
            anc["eps"] = eps
        e = {"E": make_edit("barrier", layers)}
        w, r, g, _ = run_case(e, active, "follow", 0, pos, anc, None, list(range(NL - 1)))
        check(w < 1e-4 and r < 1e-4 and g < 1e-4, f"anchor, gate {eps}, edit {active}: states {w:.2e}, moves {r:.2e}, gate record {g:.2e}")
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
