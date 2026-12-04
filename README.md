# Undervisited Radar — Rank the Next Roblox Breakout

Single-file Python 3.13 (stdlib only) solver for the make.fun bounty
"Undervisited Radar — Rank the Next Roblox Breakout".

`main.py` reads the single snapshot JSON from `/input/<id>.in` and writes
`{"ranked": [...]}` (max 10 game ids, eligible games only, visits < 25,000)
to `/output/<id>.out`. It runs with no arguments, no stdin, and a 2s/case
time cap. `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` env vars override the
default `/input` / `/output` paths for local testing.

Approach: sustained recent growth (log-regression slope and 3–7 day growth
vs baseline), favorites share and session length as staying-power signals,
age and total visits as priors, plus a platform-drift estimate that decides
whether to pick at all (empty list on likely breakout-free weeks).
