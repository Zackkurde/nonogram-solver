# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Zackkurde/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Zackkurde/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single TypeScript file: exact line solving by dynamic programming, queue-driven propagation to a fixed point, backtracking search, and a CDCL phase (DPLL over cell variables with a line-DP theory propagator, 1-UIP learning, VSIDS, restarts) for puzzles the backtracker cannot finish. Fully deterministic — no clock reads, no randomness — and dependency-free.

Practice score 600,000 / 1,000,000 on the kit practice set (house baseline line-guess 1.0.0 scores 200,000): solves all six puzzles up to the 40–50 tier.

## Run it

```sh
node main.ts
```

It reads every instance under `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (UTF-8, `.` for unknown cells). Requires Node 22.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
