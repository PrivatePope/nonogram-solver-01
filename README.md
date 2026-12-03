# nonogram-solver-01

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty on make.fun. One Node 22 program (`main.ts`, plain JavaScript in a `.ts` file, no dependencies, nothing installed). It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for each of the 10 puzzles, deterministically, inside the 60-second wall budget.

## Approach

1. **Exact line propagation.** Each row/column is solved with a forward-backward DP over a block automaton (gap / in-block states). Placements consistent with the known cells are intersected to fix forced cells; the queue re-checks only lines whose cells changed. On the practice set this alone finishes the small puzzles, but the generator keeps only puzzles line solving cannot finish, so it is just the first layer.
2. **Belief propagation over line placements.** Cavity messages: each line's DP is run with the other direction's messages as soft per-cell weights (the cell's own incoming weight is excluded from its outgoing message, so beliefs do not feed back on themselves). Messages are damped and updated residually — only lines whose inputs moved are re-evaluated. The resulting marginals are well calibrated: on a self-generated 65x65 puzzle, cells believed at 0.99 or better were right 99.5% of the time.
3. **Agreement decimation with a confidence threshold.** Only cells BP is confident about (belief 0.99 or better) are fixed in batches of 32; below the threshold a cell is a branch point, not a safe fix, so at most one most-certain cell is fixed and backtracking can flip it. Fixing a batch of near-0.5 beliefs is a coin flip that poisons the search.
4. **Conflict-directed backjumping.** Decisions are batches. On a contradiction, the contradictory line names the conflict set — the decisions that fixed its cells. The search jumps to the weakest such decision and flips its least-certain not-yet-flipped cell, accumulating flips in that decision (a batch can hold more than one wrong cell). A decision whose whole batch is flipped is popped and backtracking continues chronologically. The search is iterative and deterministic: no randomness, no wall clock — work budgets are node counts, so two runs write identical bytes.

Puzzles are solved smallest-first so the easy wins are banked and the big puzzles cannot eat the budget; a per-puzzle and a whole-set node budget bound the worst case well under 60 seconds. A best-so-far grid is always written.

## Results (practice set)

Practice score **900,000** (9 of 10 puzzles solved, 1,000,000 each; i008 unsolved). Two local executions take 8.4 s / 8.5 s of the 60 s wall budget and reproduce byte for byte.

## Usage

```
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) and writes `$MAKEFUN_OUTPUT_DIR` (default `/output`).

## License

MIT — see [LICENSE](LICENSE).
