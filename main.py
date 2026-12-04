# Undervisited Radar — rank the next Roblox breakout.
#
# Reads the single snapshot JSON from /input/<id>.in and writes
# {"ranked": [...]} to /output/<id>.out. Runs with no arguments, no stdin.
# MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories for local
# testing. Pure stdlib, deterministic, no randomness.
#
# Method: a small logistic model over per-game signals fitted on the 12
# public practice snapshots (log-linear growth slope and fit quality over
# the last 7 and the full 14 days, sustained-growth consistency, projected
# 30-day visits vs the 100k breakout bar, favorites share, session length,
# age and level), plus a platform-drift estimate from the established games
# (>=25k visits) that decides the week kind: when the platform drifts down
# the week most likely has no breakouts, so we answer with an empty list.
# The number of picks adapts to the drift (quiet 4, normal 8, viral 10).
# Five weights were retuned on the 13 dev snapshots to trust sustained
# history over fresh spikes: r7 0.443 -> 0.7 (clean 7-day growth counts
# more), n 0.237 -> 0.5 (longer nonzero track record counts more),
# logspike6 -0.201 -> -0.4 (one-day spikes penalized more),
# young 0.297 -> 0.0 (no bonus for age <= 4 days), logfav 0.562 -> 0.45
# (favorites share was over-penalizing large games). Dev total 8.606 -> 9.504.

import json
import math
import os

# Feature order:
# reach, logR, s7, s14, r7, r14, logfav, logsess, logage, n,
# logspike6, loglast3, young, old, mono, accel, s3
BIAS = -6.116472
W = [1.133846, -1.208608, 0.108006, 0.642779, 0.7, -0.071138,
     0.45, 0.352523, 0.041583, 0.5, -0.4, 1.205765,
     0.0, -1.097527, 0.978924, -0.0154, 0.013739]
MU = [-1.460972, -0.855553, 0.179148, 0.015986, 0.408314, 0.41832,
      -3.113668, 2.459892, 3.572775, 11.931613, 0.580048, 4.681772,
      0.127312, 0.373333, 0.55233, 0.08206, 0.171536]
SD = [0.704383, 1.210375, 0.414739, 0.100175, 0.30356, 0.344942,
      0.5991, 0.620091, 1.581743, 4.02776, 1.832127, 1.589163,
      0.333322, 0.48369, 0.225092, 0.80728, 0.73395]

EMPTY_BELOW = -0.008   # platform slope: at/below this, expect no breakouts
QUIET_BELOW = 0.008    # platform slope: below this, quiet week -> 4 picks
VIRAL_ABOVE = 0.02     # platform slope: above this, viral week -> 10 picks
MIN_PROB = 0.25        # only pick games at least this likely to break out


def slope_r2(vals):
    """Slope and R^2 of a least-squares line through vals (log daily visits)."""
    n = len(vals)
    if n < 2:
        return 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(vals):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    s = num / den if den else 0.0
    ss_tot = 0.0
    ss_res = 0.0
    for i, y in enumerate(vals):
        ss_tot += (y - my) ** 2
        ss_res += (y - (my + s * (i - mx))) ** 2
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return s, r2


def features(g):
    dv = g["daily_visits"]
    visits = g["visits"]
    age = g["days_since_release"]
    nz = [x for x in dv if x > 0]
    n = len(nz)
    s7, r7 = slope_r2([math.log(x + 1) for x in dv[-7:]])
    if n >= 2:
        s14, r14 = slope_r2([math.log(x + 1) for x in nz])
    else:
        s14, r14 = 0.0, 0.0
    s3, _ = slope_r2([math.log(x + 1) for x in dv[-3:]])
    se, _ = slope_r2([math.log(x + 1) for x in dv[:7]])
    last3 = sum(dv[-3:]) / 3.0
    med3 = sorted(dv[-3:])[1]
    prev6 = dv[-7:-1] if len(dv) >= 7 else dv[:-1]
    med6 = sorted(prev6)[len(prev6) // 2] if prev6 else 1
    spike6 = dv[-1] / max(med6, 1)
    fav = min(max(g["favorites"] / max(visits, 1), 0.003), 0.4)
    sess = min(max(g["avg_session_min"], 1.0), 60.0)
    need = 100000 - visits
    # Projected 30-day visits if the recent growth rate (halved, capped)
    # held: robust level is the median of the last 3 days.
    geff = max(-0.05, min(0.25, 0.5 * s7))
    level = max(med3, 1)
    if geff <= 0.001:
        proj = level * 30.0
    else:
        e = math.exp(geff)
        proj = level * e * (e ** 30 - 1) / (e - 1)
    ratio = proj / max(need, 1)
    seg = dv[-7:]
    mono = (sum(1 for a, b in zip(seg, seg[1:]) if b >= a)
            / max(len(seg) - 1, 1))
    return [
        math.log10(max(last3 * 30, 1) / max(need, 1)),
        math.log10(max(ratio, 0.01)),
        s7,
        s14,
        r7,
        r14,
        math.log(fav),
        math.log(sess),
        math.log(age),
        float(n),
        math.log(max(spike6, 0.2)),
        math.log(max(last3, 1)),
        1.0 if age <= 4 else 0.0,
        1.0 if age > 60 else 0.0,
        mono,
        s3 - se,
        s3,
    ]


def breakout_prob(g):
    f = features(g)
    z = BIAS
    for wi, fi, mui, sdi in zip(W, f, MU, SD):
        z += wi * (fi - mui) / sdi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_slope(games):
    """Log-linear slope of total daily visits of established (>=25k) games."""
    n = len(games[0]["daily_visits"])
    tot = [0.0] * n
    for g in games:
        if g["visits"] >= 25000:
            dv = g["daily_visits"]
            for t in range(n):
                tot[t] += dv[t]
    return slope_r2([math.log(x + 1) for x in tot])[0]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    name = ins[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    drift = platform_slope(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((breakout_prob(g), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift <= EMPTY_BELOW:
        picks = []
    else:
        if drift > VIRAL_ABOVE:
            limit = 10
        elif drift > QUIET_BELOW:
            limit = 8
        else:
            limit = 4
        picks = [gid for p, gid in scored[:limit] if p >= MIN_PROB]
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)


if __name__ == "__main__":
    main()
