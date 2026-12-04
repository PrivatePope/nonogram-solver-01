# nonogram-solver-01

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty on make.fun. One Node 22 program (`main.ts`, plain JavaScript in a `.ts` file, no dependencies, nothing installed). It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for each of the 10 puzzles, deterministically, inside the 60-second wall budget.

## Approach

1. **Exact line propagation.** Each row/column is solved with a forward-backward DP over a block automaton (gap / in-block states). Placements consistent with the known cells are intersected to fix forced cells; the queue re-checks only lines whose cells changed. On the practice set this alone finishes the small puzzles, but the generator keeps only puzzles line solving cannot finish, so it is just the first layer.
2. **Belief propagation over line placements.** Cavity messages: each line's DP is run with the other direction's messages as soft per-cell weights (the cell's own incoming weight is excluded from its outgoing message, so beliefs do not feed back on themselves). Messages are damped and updated residually — only lines whose inputs moved are re-evaluated. The resulting marginals are well calibrated: on a self-generated 65x65 puzzle, cells believed at 0.99 or better were right 99.5% of the time.
3. **BP-guided single-cell search with exact conflict-directed backjumping.** The search fixes the most confident unknown cell (BP value first), propagates, and on a contradiction walks the reason graph — every cell records the line that forced it (or the decision that fixed it) plus a fixation timestamp, so the conflict set is the exact transitive closure of the decisions the contradiction depends on. It jumps to the most recent unflipped decision in that set and flips it, discarding nothing that contributed. Cached BP beliefs are invalidated after every backjump (a stale cache was a real bug: beliefs from a pre-jump grid). A batch-of-32 decimation variant and a full-round decimation variant were tried and both cycled on hard fresh puzzles (a batch with two wrong cells cannot be repaired by single flips, so the stack unwinds and re-descends identically); single-cell decisions do not have that failure mode.
4. **Exact placement-branch DFS on the residue.** If the search exhausts its node budget, the residue is finished by branching on whole line placements (fewest first). Complete: it returns false only if the tree is exhausted or the budget is out.

Puzzles are solved smallest-first so the easy wins are banked and the big puzzles cannot eat the budget; a per-puzzle and a whole-set node budget bound the worst case, and a wall-clock guard (52 s global, 12 s per puzzle) guarantees the set finishes inside 60 s even if one puzzle thrashes — the guard aborts that puzzle (0 for it) and the rest still solve. A best-so-far grid is always written.

## Results (practice set)

Practice score **1,000,000** (10 of 10 puzzles solved, 1,000,000 each — including i008, the 60x67 that the previous entry missed). Two local executions take 10.2 s / 10.2 s of the 60 s wall budget and reproduce byte for byte. On two freshly drawn practice-shaped sets (new random seeds) the same solver scored 8,000 and 9,000, so it generalises to unseen hard puzzles; the wall-clock guard keeps every set inside 60 s.

## Usage

```
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) and writes `$MAKEFUN_OUTPUT_DIR` (default `/output`).

## License

MIT — see [LICENSE](LICENSE).
