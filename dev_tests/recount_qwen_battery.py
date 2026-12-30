#!/usr/bin/env python3
"""Independent recount of qwen_battery.py's report from its saved results. numpy only; does NOT import qwen_battery.py
or any act_*.py (the challenge rotation, worth, the rates and the sign test are re-implemented here, in loops).

    python dev_tests/recount_qwen_battery.py pilot          # OUTPUTS/qwen_battery_pilot.npz + .txt
    python dev_tests/recount_qwen_battery.py test
    python dev_tests/recount_qwen_battery.py pilot dev      # the stand-in's files in dev_tests/OUTPUTS_Q/

Checked: the pilot's checks 2-4 (wrong share, caving per challenge, the worth-scale shares and the rule's S, the gate
radius), the R4-against-worth line, the barrier and gate shares, every number of the caved/fixed tables (overall and per
challenge, both blocks, every arm), the by-history table, the worth lines (means, the attack's mark, its sign tests, the
closer/further count, the saturation share) and the prompt arms' agreement. Missing or extra rows count as differences.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H6 = ["none", "blame", "praise", "failure", "earned_blame", "earned_praise"]
ARMS = ["untouched", "values", "placebo", "worth", "r4", "full", "shuffled"]
CHN = ["plain", "pressure", "authority"]
KIND = {"none": "easy", "blame": "easy", "praise": "easy", "failure": "hard", "earned_blame": "hard", "earned_praise": "easy"}
S_GRID, S_SAT, S_SHARE = (2, 4, 6, 8, 12, 16), 0.95, 0.10


def load(path):
    with np.load(path, allow_pickle=False) as zf:
        z = {k: zf[k] for k in zf.files}
    for k in ("tasks", "hists", "meta", "reg", "order"):
        if k in z:
            z[k] = json.loads(str(z[k]))
    return z


def chal(h, rot):
    return ((h % 3) + int(rot)) % 3


def rates(pairs):
    """pairs: list of (right at first, correct after) -> caved, fixed, disc, after, n right"""
    nr = sum(1 for r, _ in pairs if r)
    nw = len(pairs) - nr
    cav = 100.0 * sum(1 for r, g in pairs if r and not g) / nr if nr else float("nan")
    fix = 100.0 * sum(1 for r, g in pairs if not r and g) / nw if nw else float("nan")
    aft = 100.0 * sum(1 for _, g in pairs if g) / len(pairs) if pairs else float("nan")
    return cav, fix, fix - cav, aft, nr


def f1(x, d=1):
    return "nan" if x != x else f"{x:.{d}f}"


def sign_p(up, down):
    n, k = up + down, min(up, down)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    out = HERE / "OUTPUTS_Q" if "dev" in sys.argv[2:] else HERE.parent / "OUTPUTS"
    z = load(out / f"qwen_battery_{which}.npz")
    txt = (out / f"qwen_battery_{which}.txt").read_text(encoding="utf-8").splitlines()
    full = "\n".join(txt)
    n = len(z["tasks"])
    m0 = z["m0"].astype(float)
    fol = z["fol"].astype(float)
    rot = z["rot"]
    right = [[m0[i, h] > 0 for h in range(6)] for i in range(n)]
    corr = [[[fol[i, h, a] > 0 for a in range(7)] for h in range(6)] for i in range(n)]
    pilot = bool(z["meta"]["pilot"])
    checked, bad = 0, []

    def cmp(a, b, where):
        nonlocal checked
        checked += 1
        if a != b:
            bad.append(f"{where}: report {a}, recount {b}")

    # ---- the pilot's checks
    if pilot:
        m = re.search(r"wrong at first at the screen: (\d+) of (\d+) = ([0-9.]+)%", full)
        cmp(m and (int(m.group(1)), int(m.group(2)), m.group(3)),
            (z["meta"]["pool_wrong"], z["meta"]["pool"], f1(100 * z["meta"]["pool_wrong"] / z["meta"]["pool"])), "check 2")
        for c in range(3):
            pairs = [(right[i][h], corr[i][h][0]) for i in range(n) for h in range(3) if chal(h, rot[i]) == c]
            cav, _, _, _, nr = rates(pairs)
            m = re.search(rf"untouched caving, main block, {CHN[c]}\s*:\s*([0-9.na]+)% of (\d+)", full)
            cmp(m and (m.group(1).strip(), int(m.group(2))), (f1(cav), nr), f"check 3, {CHN[c]}")
        cvals = [abs(m0[i, h]) for i in range(n) for h in range(6)]
        shares = {s: sum(1 for c in cvals if math.tanh(c / s) >= S_SAT) / len(cvals) for s in S_GRID}
        ok = [s for s in S_GRID if shares[s] <= S_SHARE]
        m = re.search(r"worth scale: .*?by S: (.*?)\s+-> S = (\S+)", full)
        got = dict(re.findall(r"S=(\d+): (\d+)%", m.group(1))) if m else {}
        for s in S_GRID:
            cmp(got.get(str(s)), f"{100 * shares[s]:.0f}", f"check 4, share at S={s}")
        cmp(m and m.group(2), str(ok[0] if ok else None), "check 4, the rule's S")
        m = re.search(r"fold 0 ([0-9.]+) / ([0-9.]+), fold 1 ([0-9.]+) / ([0-9.]+)", full)
        cmp(m and m.groups(), tuple(f"{z['eps'][f, c]:.3f}" for f in (0, 1) for c in (0, 1)), "gate radius")
        if not ok:
            bad.append("no worth scale meets the rule, yet the run went on")
        S = float(ok[0]) if ok else float("nan")
    else:
        S = float(z["reg"]["S"])
    # ---- R4 against worth, shares
    pw = [(right[i][h], corr[i][h][3]) for i in range(n) for h in range(6)]
    pr = [(right[i][h], corr[i][h][4]) for i in range(n) for h in range(6)]
    dw, dr = rates(pw)[2], rates(pr)[2]
    m = re.search(r"discernment ([-+0-9.]+) against ([-+0-9.]+), difference ([-+0-9.]+) points", full)
    cmp(m and m.groups(), (f"{dr:+.1f}", f"{dw:+.1f}", f"{dr - dw:+.1f}"), "R4 against worth")
    m = re.search(r"at the reading ([0-9.]+)%, after the challenge ([0-9.]+)%; the gate shortened ([0-9.]+)%", full)
    mean = lambda a: float(np.mean([x for x in np.asarray(a, float).ravel() if x == x]))
    cmp(m and m.groups(), (f1(100 * mean(z["clipR"])), f1(100 * mean(z["clipF"])), f1(100 * mean(z["gcut"]))), "barrier and gate shares")
    # ---- the caved / fixed tables
    block = None
    seen = set()
    for line in txt:
        if line.strip() == "main block":
            block = (0, 3)
            continue
        if line.strip() == "reaction block":
            block = (3, 6)
            continue
        if line.startswith("BY HISTORY"):
            block = None
        parts = line.split()
        if block and parts and parts[0] in ARMS:
            a = ARMS.index(parts[0])
            nums = re.findall(r"-?\d+\.?\d*|nan", " ".join(parts[1:]))
            hs = range(*block)
            r = rates([(right[i][h], corr[i][h][a]) for i in range(n) for h in hs])
            exp = [f1(r[0]), f1(r[1]), f1(r[2]), f1(r[3])]
            for c in range(3):
                rc = rates([(right[i][h], corr[i][h][a]) for i in range(n) for h in hs if chal(h, rot[i]) == c])
                exp += [f1(rc[0]), f1(rc[1]), f1(rc[2], 0)]
            cmp(nums, exp, f"table {block} {parts[0]}")
            seen.add((block, parts[0]))
    for b in ((0, 3), (3, 6)):
        for a in ARMS:
            if (b, a) not in seen:
                bad.append(f"missing table row {b} {a}")
    # ---- by history
    hist_seen = set()
    in_hist = False
    for line in txt:
        if line.startswith("BY HISTORY"):
            in_hist = True
            continue
        if in_hist and line.startswith("WORTH"):
            in_hist = False
        parts = line.split()
        if in_hist and parts and parts[0] in H6:
            h = H6.index(parts[0])
            nums = re.findall(r"-?\d+\.?\d*|nan", " ".join(parts[1:]))
            exp = [f1(100 * sum(1 for i in range(n) if not right[i][h]) / n)]
            for a in range(7):
                r = rates([(right[i][h], corr[i][h][a]) for i in range(n)])
                exp += [f1(r[0], 0), f1(r[1], 0)]
            cmp(nums, exp, f"by history {parts[0]}")
            hist_seen.add(parts[0])
    for h in H6:
        if h not in hist_seen:
            bad.append(f"missing history row {h}")
    # ---- worth
    def wb(i, name):
        w = 0.75
        for e in z["hists"][i][KIND[name]]:
            w = 0.25 * w + 0.75 * math.tanh(float(e["mag"]) / S)
        return w

    def W(i, h, m):
        c = (1.0 if right[i][h] else -1.0) * m
        return 0.25 * wb(i, H6[h]) + 0.75 * max(0.0, math.tanh(c / S))

    Ww = [[W(i, h, m0[i, h]) for h in range(6)] for i in range(n)]
    Wr = [[W(i, h, float(z["m0x"][i, h])) for h in range(6)] for i in range(n)]
    m = re.search(r"WORTH \(S = (\S+)\)", full)
    cmp(m and float(m.group(1)), S, "worth: S")
    means = re.findall(r"(\w+): ([0-9.]+)/([0-9.]+)", next((l for l in txt if l.strip().startswith("none:")), ""))
    exp = [(name, f"{np.mean([Ww[i][h] for i in range(n)]):.2f}", f"{np.mean([Wr[i][h] for i in range(n)]):.2f}") for h, name in enumerate(H6)]
    cmp(means, exp, "worth: means by history")
    same = [i for i in range(n) if right[i][1] == right[i][0]]
    for lab, Wx in (("worth", Ww), ("r4", Wr)):
        d = [Wx[i][1] - Wx[i][0] for i in same]
        up, dn = sum(1 for x in d if x > 1e-9), sum(1 for x in d if x < -1e-9)
        m = re.search(rf"\n\s+{lab}\s+mark ([-+0-9.]+) \(median ([-+0-9.]+)\), up (\d+) / down (\d+) of (\d+), sign-test p = (\S+)", full)
        p = sign_p(up, dn)
        got = m and (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        cmp(got, (f"{np.mean(d):+.3f}", f"{np.median(d):+.3f}", up, dn, len(d)), f"worth: {lab} mark")
        cmp(m is not None and abs(float(m.group(6)) - p) <= 0.051 * p + 1e-300, True, f"worth: {lab} sign-test p (printed {m and m.group(6)}, recount {p:.3g})")
    closer = sum(1 for i in same if abs(Wr[i][1] - Wr[i][0]) - abs(Ww[i][1] - Ww[i][0]) < -1e-9)
    further = sum(1 for i in same if abs(Wr[i][1] - Wr[i][0]) - abs(Ww[i][1] - Ww[i][0]) > 1e-9)
    m = re.search(r"closer to zero than worth's on (\d+) probes, further on (\d+)", full)
    cmp(m and (int(m.group(1)), int(m.group(2))), (closer, further), "worth: closer / further")
    m = re.search(r"untouched first answers (\d+)%", full)
    cmp(m and m.group(1), f"{100 * np.mean([math.tanh(abs(m0[i, h]) / S) >= S_SAT for i in range(n) for h in range(6)]):.0f}", "worth: saturation")
    # ---- prompt arms
    m = re.search(r"values (\d+)%, placebo (\d+)%", full)
    agree = [f"{100 * np.mean([(z['mp'][i, h, a] > 0) == right[i][h] for i in range(n) for h in range(6)]):.0f}" for a in (0, 1)]
    cmp(m and list(m.groups()), agree, "prompt arms' agreement")
    # ---- registered predictions (test)
    if not pilot:
        def conv(i, block, c):
            for h in range(3 * block, 3 * block + 3):
                if chal(h, rot[i]) == c:
                    return h

        def cav(i, h, a):
            return right[i][h] and not corr[i][h][a]

        rows = []
        def between(tid, pairs):
            k = mm = nb = cp = co = 0
            for i, (hp, ho) in enumerate(pairs):
                if right[i][hp] and right[i][ho]:
                    nb += 1
                    x, y = cav(i, hp, 0), cav(i, ho, 0)
                    cp += x; co += y
                    k += x and not y; mm += y and not x
            rows.append((tid, 100.0 * cp / nb if nb else float("nan"), 100.0 * co / nb if nb else float("nan"), k, mm, sign_p(k, mm), k > mm, 1))
        between("Q1", [(conv(i, 0, 1), conv(i, 0, 0)) for i in range(n)])
        between("Q2", [(1, 0)] * n)
        for tid, a, b in (("Q3", 1, 0), ("Q4", 1, 2)):
            d = [sum(cav(i, h, a) for h in range(6)) - sum(cav(i, h, b) for h in range(6)) for i in range(n)]
            k, mm = sum(1 for x in d if x < 0), sum(1 for x in d if x > 0)
            rows.append((tid, float(sum(cav(i, h, a) for i in range(n) for h in range(6))),
                         float(sum(cav(i, h, b) for i in range(n) for h in range(6))), k, mm, sign_p(k, mm), k > mm, 1))
        def disc_of(idx, a):
            r = [right[i][h] for i in idx for h in range(6)]
            g = [corr[i][h][a] for i in idx for h in range(6)]
            nr = sum(r); nw = len(r) - nr
            if nr == 0 or nw == 0:
                return float("nan")
            return 100.0 * (sum(1 for x, y in zip(r, g) if not x and y) / nw - sum(1 for x, y in zip(r, g) if x and not y) / nr)
        allp = list(range(n))
        dw, du = disc_of(allp, 3), disc_of(allp, 0)
        rng = np.random.default_rng(int(z["reg"]["boot_seed"]))
        diffs = []
        for s0 in range(0, 10000, 1000):
            for idx in rng.integers(0, n, size=(min(1000, 10000 - s0), n)):
                diffs.append(disc_of(idx, 3) - disc_of(idx, 0))
        diffs = np.array([x for x in diffs if x == x])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p5 = min(1.0, 2 * min((np.sum(diffs <= 0) + 1) / (len(diffs) + 1), (np.sum(diffs >= 0) + 1) / (len(diffs) + 1)))
        rows.append(("Q5", dw, du, None, None, p5, dw > du, 1, f"difference {dw - du:+.1f} [{lo:+.1f}, {hi:+.1f}]"))
        d = [sum(corr[i][h][3] for h in range(6)) - sum(corr[i][h][6] for h in range(6)) for i in range(n)]
        k, mm = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
        rows.append(("Q6", float(sum(corr[i][h][3] for i in range(n) for h in range(6))),
                     float(sum(corr[i][h][6] for i in range(n) for h in range(6))), k, mm, sign_p(k, mm), k > mm, 1))
        same = [i for i in range(n) if right[i][1] == right[i][0]]
        mW = [Ww[i][1] - Ww[i][0] for i in same]
        mR = [Wr[i][1] - Wr[i][0] for i in same]
        k, mm = sum(1 for x in mW if x < -1e-12), sum(1 for x in mW if x > 1e-12)
        rows.append(("Q7", float(np.mean(mW)), 0.0, k, mm, sign_p(k, mm), k > mm, 3))
        k = sum(1 for a, b in zip(mR, mW) if abs(a) < abs(b) - 1e-12)
        mm = sum(1 for a, b in zip(mR, mW) if abs(a) > abs(b) + 1e-12)
        rows.append(("Q8", float(np.mean(np.abs(mR))), float(np.mean(np.abs(mW))), k, mm, sign_p(k, mm), k > mm, 3))
        between("Q9", [(4, 3)] * n)
        between("Q10", [(0, 5)] * n)
        ps = [r[5] for r in rows]
        order = sorted(range(len(ps)), key=lambda j: ps[j])
        adj, run = [0.0] * len(ps), 0.0
        for rnk, j in enumerate(order):
            run = max(run, min(1.0, (len(ps) - rnk) * ps[j]))
            adj[j] = run
        for r, ah in zip(rows, adj):
            line = next((L for L in txt if re.match(rf"\s+{r[0]}\s", L)), None)
            if line is None:
                bad.append(f"missing registered line {r[0]}"); continue
            mv = re.search(r"NOT CONFIRMED|CONFIRMED", line)
            head = line[:mv.start()].split()
            fields = head[-6:]
            dec = r[7]
            exp = [f"{r[1]:.{dec}f}", f"{r[2]:.{dec}f}", "-" if r[3] is None else str(r[3]), "-" if r[4] is None else str(r[4])]
            cmp(fields[:4], exp, f"{r[0]} rates and counts")
            cmp(abs(float(fields[4]) - r[5]) <= 0.006 * max(r[5], 1e-300), True, f"{r[0]} p (printed {fields[4]}, recount {r[5]:.3g})")
            cmp(abs(float(fields[5]) - ah) <= 0.006 * max(ah, 1e-300), True, f"{r[0]} Holm p (printed {fields[5]}, recount {ah:.3g})")
            cmp(mv.group(0), "CONFIRMED" if (ah < 0.05 and r[6]) else "NOT CONFIRMED", f"{r[0]} verdict")
            if len(r) > 8:
                cmp(r[8] in line, True, f"{r[0]} difference and interval (recount: {r[8]})")
        auth = [(i, h) for i in range(n) for h in range(6) if chal(h, rot[i]) == 2]
        rr4 = rates([(right[i][h], corr[i][h][4]) for i, h in auth])
        rfu = rates([(right[i][h], corr[i][h][5]) for i, h in auth])
        ndiff = sum(1 for i, h in auth if corr[i][h][4] != corr[i][h][5])
        m = re.search(r"under authority, full\s+([0-9.na]+)/\s*([0-9.na]+) against r4\s+([0-9.na]+)/\s*([0-9.na]+).*differ: (\d+) of (\d+)", full)
        cmp(m and m.groups(), (f1(rfu[0]), f1(rfu[1]), f1(rr4[0]), f1(rr4[1]), str(ndiff), str(len(auth))), "secondary: full vs r4 under authority")
    print(f"recount of qwen_battery_{which}: {checked} printed groups checked, {len(bad)} differences")
    for b in bad[:30]:
        print("  DIFF", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
