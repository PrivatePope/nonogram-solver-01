// Nonogram solver — BP-guided exact solver.
//
// Design: line-DP propagation first (exact forward-backward over each line's
// placements, intersect to fix forced cells, repeat to a fixed point). Then
// loopy belief propagation over line placements (each line factor is a chain,
// so its messages are exact by forward-backward given the cavity messages
// from the perpendicular lines — the cavity exclusion is what keeps BP from
// collapsing into a feedback loop), and a batch-decimation search: fix the
// most-agreed cells as one backtrackable decision, flipping one cell at a
// time when the batch fails; branch on a few-placement line whenever one
// exists. Deterministic throughout: fixed iteration order, no randomness,
// no clock. Work is budgeted by counts (sweeps, search nodes), never by
// time, so two executions write identical bytes.
//
// Deterministic throughout: fixed iteration order, no randomness, no clock.
// Work is budgeted by counts (sweeps, rounds, DFS nodes), never by time, so
// two executions write identical bytes.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output, one solution.txt per instance id).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Tunables (work budgets, not time).
const BP_MAX_SWEEPS_FIRST = 25; // sweeps on the first BP round of a puzzle
const BP_EPS = 1e-3; // stop sweeps when no message moves more than this
const BP_DAMP = 0.5; // damping on message updates
const BATCH_SIZE = 32; // cells fixed per decimation decision
const DFS_NODE_BUDGET = 1200; // search nodes per puzzle (a hard puzzle exhausts before this; the cap only bounds wall time)
const DFS_NODE_GLOBAL = 3500; // search nodes across the whole set (worst case ~40 s, under the 60 s wall)

let NODE_LEFT = DFS_NODE_GLOBAL; // work budget shared by the whole set

// ---------------------------------------------------------------------------
// Line DP: a line of length n with block clues b[0..k-1].
// States at a boundary between cells:
//   gap j (j = 0..k): j blocks placed, in a gap.  state id = j
//   in-block (j, t) (t = 1..b[j]): block j in progress. state id = (k+1) + off[j] + (t-1)
// Transitions consume one cell with value v (0 empty, 1 filled).
// ---------------------------------------------------------------------------
function makeLineDP(clue, n) {
  const k = clue.length;
  const off = new Array(k + 1).fill(0);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clue[j];
  const totalFilled = off[k];
  const S = (k + 1) + totalFilled;
  const gap = (j) => j;
  const inBlock = (j, t) => (k + 1) + off[j] + (t - 1);
  // Flat transition tables (typed arrays, not nested arrays) for speed.
  const trans0 = new Int32Array(S).fill(-1);
  const trans1 = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    trans0[gap(j)] = gap(j);
    if (j < k) trans1[gap(j)] = inBlock(j, 1);
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= clue[j]; t++) {
      if (t < clue[j]) trans1[inBlock(j, t)] = inBlock(j, t + 1);
      else trans0[inBlock(j, t)] = gap(j + 1);
    }
  }
  const accept = new Uint8Array(S);
  accept[gap(k)] = 1;
  if (k > 0) accept[inBlock(k - 1, clue[k - 1])] = 1;
  return { n, k, S, trans0, trans1, accept };
}

// Reusable forward/backward buffers for evalLine (single-threaded, never
// re-entrant). Avoids allocating two Float64Arrays per line evaluation.
let FBUF = new Float64Array(8192);
let BBUF = new Float64Array(8192);
function ensureBuffers(n, S) {
  const need = (n + 1) * S;
  if (need > FBUF.length) {
    FBUF = new Float64Array(need * 2);
    BBUF = new Float64Array(need * 2);
  }
}

// Evaluate one line.
// known: Int8Array n (-1 unknown, 0 empty, 1 filled) — hard constraints.
// weights: Float64Array n of P(filled) from the other direction, or null
//   (uniform). A fixed cell overrides weights.
// Returns { feasible, forced: Int8Array n (-1/0/1), marg: Float64Array n,
//   msg: Float64Array n }.
// marg[i] is P(cell i filled) over placements consistent with known (and
// weighted by weights when given); forced marks cells equal in all of them.
// msg[i] is the factor's message to cell i: the same quantity but WITHOUT
// cell i's own incoming weight (the cavity message). That exclusion is what
// makes belief propagation a message-passing algorithm instead of a
// feedback loop: including the cell's own weight would double-count the
// perpendicular line's opinion and collapse beliefs to extremes.
function evalLine(dp, known, weights) {
  const { n, S, trans0, trans1, accept } = dp;
  ensureBuffers(n, S);
  const F = FBUF;
  const B = BBUF;
  const FZ = (n + 1) * S;
  F.fill(0, 0, FZ);
  B.fill(0, 0, FZ);
  // Precompute per-cell weights (inlined; avoids a closure call per step).
  const w0 = new Float64Array(n);
  const w1 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const kv = known[i];
    if (kv === 0) { w0[i] = 1; w1[i] = 0; }
    else if (kv === 1) { w0[i] = 0; w1[i] = 1; }
    else if (weights) { w1[i] = weights[i]; w0[i] = 1 - weights[i]; }
    else { w0[i] = 1; w1[i] = 1; }
  }
  F[0] = 1; // state gap(0)
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nbase = (i + 1) * S;
    const a0 = w0[i];
    const a1 = w1[i];
    let rowSum = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const t0 = trans0[s];
      if (t0 >= 0 && a0 !== 0) {
        const add = f * a0;
        F[nbase + t0] += add;
        rowSum += add;
      }
      const t1 = trans1[s];
      if (t1 >= 0 && a1 !== 0) {
        const add = f * a1;
        F[nbase + t1] += add;
        rowSum += add;
      }
    }
    if (rowSum === 0) return { feasible: false };
    const inv = 1 / rowSum;
    for (let s = 0; s < S; s++) F[nbase + s] *= inv;
  }
  let accSum = 0;
  for (let s = 0; s < S; s++) if (accept[s]) accSum += F[n * S + s];
  if (accSum === 0) return { feasible: false };
  for (let s = 0; s < S; s++) B[n * S + s] = accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nbase = (i + 1) * S;
    const a0 = w0[i];
    const a1 = w1[i];
    let rowSum = 0;
    for (let s = 0; s < S; s++) {
      let tot = 0;
      const t0 = trans0[s];
      if (t0 >= 0 && a0 !== 0) tot += a0 * B[nbase + t0];
      const t1 = trans1[s];
      if (t1 >= 0 && a1 !== 0) tot += a1 * B[nbase + t1];
      B[base + s] = tot;
      rowSum += tot;
    }
    if (rowSum === 0) return { feasible: false };
    const inv = 1 / rowSum;
    for (let s = 0; s < S; s++) B[base + s] *= inv;
  }
  const forced = new Int8Array(n).fill(-1);
  const marg = new Float64Array(n);
  const msg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nbase = (i + 1) * S;
    const a0 = w0[i];
    const a1 = w1[i];
    let m0 = 0;
    let m1 = 0;
    let q0 = 0;
    let q1 = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const t0 = trans0[s];
      if (t0 >= 0) {
        const b = B[nbase + t0];
        q0 += f * b;
        m0 += f * a0 * b;
      }
      const t1 = trans1[s];
      if (t1 >= 0) {
        const b = B[nbase + t1];
        q1 += f * b;
        m1 += f * a1 * b;
      }
    }
    const tot = m0 + m1;
    if (tot === 0) return { feasible: false };
    const p1 = m1 / tot;
    marg[i] = p1;
    if (p1 < 1e-9) forced[i] = 0;
    else if (p1 > 1 - 1e-9) forced[i] = 1;
    const qtot = q0 + q1;
    msg[i] = qtot === 0 ? p1 : q1 / qtot;
  }
  return { feasible: true, forced, marg, msg };
}

// ---------------------------------------------------------------------------
// Puzzle state
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n').filter((l, idx, arr) => !(idx === arr.length - 1 && l === ''));
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clueOf = (line) => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clueOf(lines[1 + y]));
  const colClues = [];
  for (let x = 0; x < W; x++) colClues.push(clueOf(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

function makeState(puzzle) {
  const { W, H, rowClues, colClues } = puzzle;
  const rowDP = rowClues.map((c) => makeLineDP(c, W));
  const colDP = colClues.map((c) => makeLineDP(c, H));
  return {
    W, H, rowClues, colClues, rowDP, colDP,
    grid: new Int8Array(W * H).fill(-1),
    // messages from line factors to cells: P(filled)
    rowMsg: new Float64Array(W * H).fill(0.5),
    colMsg: new Float64Array(W * H).fill(0.5),
    // Residual BP bookkeeping: last computed message target per cell, and
    // the input weights each line factor last evaluated with (-1 = never).
    rowTgt: new Float64Array(W * H).fill(0.5),
    colTgt: new Float64Array(W * H).fill(0.5),
    rowUsed: new Float64Array(W * H).fill(-1),
    colUsed: new Float64Array(W * H).fill(-1),
    // placement-count cache per line (-1 = stale); invalidated when a cell
    // of the line is fixed.
    rowCnt: new Int32Array(H).fill(-1),
    colCnt: new Int32Array(W).fill(-1),
    // decision round that fixed each cell (-1 = fixed by initial propagation,
    // which blames no decision); used for conflict-directed backjumping.
    fixRound: new Int32Array(W * H).fill(-1),
    round: -1,
    contraLine: null,
    scratch: new Int8Array(Math.max(W, H)),
    dfsNodes: 0,
  };
}

// Snapshot/restore of the search state (grid + placement-count cache +
// fix-round blame).
function snapshot(st) {
  return { grid: Int8Array.from(st.grid), rowCnt: Int32Array.from(st.rowCnt), colCnt: Int32Array.from(st.colCnt), fixRound: Int32Array.from(st.fixRound) };
}
function restore(st, snap) {
  st.grid.set(snap.grid);
  st.rowCnt.set(snap.rowCnt);
  st.colCnt.set(snap.colCnt);
  st.fixRound.set(snap.fixRound);
}

const idx = (st, x, y) => y * st.W + x;

// known cells of row y into scratch; of column x into scratch.
function rowKnown(st, y, out) {
  for (let x = 0; x < st.W; x++) out[x] = st.grid[idx(st, x, y)];
}
function colKnown(st, x, out) {
  for (let y = 0; y < st.H; y++) out[y] = st.grid[idx(st, x, y)];
}

// Check fully-known cells against a clue (fast path: no DP needed).
function lineMatches(clue, cells, n) {
  let b = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
      run = 0;
    }
  }
  if (run > 0) {
    if (b >= clue.length || clue[b] !== run) return false;
    b++;
  }
  return b === clue.length;
}

function lineHasUnknown(cells, n) {
  for (let i = 0; i < n; i++) if (cells[i] < 0) return true;
  return false;
}

// Propagate line solving to a fixed point. seeds (optional) is the list of
// lines whose known cells changed; null means all lines. Only seeded lines
// (and lines dirtied by newly fixed cells) are re-evaluated, so a call after
// a small change is cheap.
// Returns 'solved' | 'stalled' | 'contradiction'.
function propagate(st, seeds) {
  const { W, H } = st;
  const known = new Int8Array(Math.max(W, H));
  const queue = [];
  const inQ = { r: new Uint8Array(H), c: new Uint8Array(W) };
  const seedLine = (type, i) => {
    if (type === 'r') { if (!inQ.r[i]) { inQ.r[i] = 1; queue.push(['r', i]); } }
    else if (!inQ.c[i]) { inQ.c[i] = 1; queue.push(['c', i]); }
  };
  if (seeds) {
    for (const [type, i] of seeds) seedLine(type, i);
  } else {
    for (let y = 0; y < H; y++) seedLine('r', y);
    for (let x = 0; x < W; x++) seedLine('c', x);
  }
  let head = 0;
  while (head < queue.length) {
    const [type, i] = queue[head++];
    if (type === 'r') {
      inQ.r[i] = 0;
      rowKnown(st, i, known);
      if (!lineHasUnknown(known, W)) {
        if (!lineMatches(st.rowClues[i], known, W)) { st.contraLine = ['r', i]; return 'contradiction'; }
        continue;
      }
      const res = evalLine(st.rowDP[i], known.subarray(0, W), null);
      if (!res.feasible) { st.contraLine = ['r', i]; return 'contradiction'; }
      for (let x = 0; x < W; x++) {
        if (res.forced[x] >= 0 && st.grid[idx(st, x, i)] < 0) {
          st.grid[idx(st, x, i)] = res.forced[x];
          st.fixRound[idx(st, x, i)] = st.round;
          st.rowCnt[i] = -1;
          st.colCnt[x] = -1;
          seedLine('c', x);
        }
      }
    } else {
      inQ.c[i] = 0;
      colKnown(st, i, known);
      if (!lineHasUnknown(known, H)) {
        if (!lineMatches(st.colClues[i], known, H)) { st.contraLine = ['c', i]; return 'contradiction'; }
        continue;
      }
      const res = evalLine(st.colDP[i], known.subarray(0, H), null);
      if (!res.feasible) { st.contraLine = ['c', i]; return 'contradiction'; }
      for (let y = 0; y < H; y++) {
        if (res.forced[y] >= 0 && st.grid[idx(st, i, y)] < 0) {
          st.grid[idx(st, i, y)] = res.forced[y];
          st.fixRound[idx(st, i, y)] = st.round;
          st.colCnt[i] = -1;
          st.rowCnt[y] = -1;
          seedLine('r', y);
        }
      }
    }
  }
  for (let i = 0; i < st.grid.length; i++) if (st.grid[i] < 0) return 'stalled';
  return 'solved';
}

// One residual BP pass: re-evaluate only lines whose input weights moved
// since their last evaluation (others damp toward their stored target
// without re-evaluating). Returns { evals, moved } — evals is how many
// lines were re-evaluated, moved how many lines' outgoing messages moved
// more than BP_EPS. A pass with moved == 0 means converged.
function bpPass(st) {
  const { W, H } = st;
  let evals = 0;
  let moved = 0;
  const known = new Int8Array(Math.max(W, H));
  const weights = new Float64Array(Math.max(W, H));
  // Clamp soft weights away from 0/1: a message of exactly 0 or 1 would
  // zero out every placement that disagrees with it and make a feasible
  // line look infeasible. Hard facts travel through `known`, not weights.
  const clampW = (p) => (p < 1e-4 ? 1e-4 : p > 1 - 1e-4 ? 1 - 1e-4 : p);
  for (let y = 0; y < H; y++) {
    rowKnown(st, y, known);
    if (!lineHasUnknown(known, W)) continue; // fixed cells need no message
    let dirty = false;
    for (let x = 0; x < W; x++) {
      const wv = known[x] >= 0 ? (known[x] === 1 ? 1 : 0) : clampW(st.colMsg[idx(st, x, y)]);
      weights[x] = wv;
      if (Math.abs(st.rowUsed[idx(st, x, y)] - wv) > 1e-3) dirty = true;
    }
    let lineMoved = 0;
    if (dirty) {
      const res = evalLine(st.rowDP[y], known.subarray(0, W), weights);
      if (!res.feasible) return { evals: -1, moved: -1 };
      evals++;
      for (let x = 0; x < W; x++) {
        const c = idx(st, x, y);
        st.rowTgt[c] = res.msg[x];
        st.rowUsed[c] = weights[x];
        const nv = BP_DAMP * st.rowMsg[c] + (1 - BP_DAMP) * res.msg[x];
        const d = Math.abs(nv - st.rowMsg[c]);
        if (d > lineMoved) lineMoved = d;
        st.rowMsg[c] = nv;
      }
    } else {
      for (let x = 0; x < W; x++) {
        const c = idx(st, x, y);
        const nv = BP_DAMP * st.rowMsg[c] + (1 - BP_DAMP) * st.rowTgt[c];
        const d = Math.abs(nv - st.rowMsg[c]);
        if (d > lineMoved) lineMoved = d;
        st.rowMsg[c] = nv;
      }
    }
    if (lineMoved > BP_EPS) moved++;
  }
  for (let x = 0; x < W; x++) {
    colKnown(st, x, known);
    if (!lineHasUnknown(known, H)) continue;
    let dirty = false;
    for (let y = 0; y < H; y++) {
      const wv = known[y] >= 0 ? (known[y] === 1 ? 1 : 0) : clampW(st.rowMsg[idx(st, x, y)]);
      weights[y] = wv;
      if (Math.abs(st.colUsed[idx(st, x, y)] - wv) > 1e-3) dirty = true;
    }
    let lineMoved = 0;
    if (dirty) {
      const res = evalLine(st.colDP[x], known.subarray(0, H), weights);
      if (!res.feasible) return { evals: -1, moved: -1 };
      evals++;
      for (let y = 0; y < H; y++) {
        const c = idx(st, x, y);
        st.colTgt[c] = res.msg[y];
        st.colUsed[c] = weights[y];
        const nv = BP_DAMP * st.colMsg[c] + (1 - BP_DAMP) * res.msg[y];
        const d = Math.abs(nv - st.colMsg[c]);
        if (d > lineMoved) lineMoved = d;
        st.colMsg[c] = nv;
      }
    } else {
      for (let y = 0; y < H; y++) {
        const c = idx(st, x, y);
        const nv = BP_DAMP * st.colMsg[c] + (1 - BP_DAMP) * st.colTgt[c];
        const d = Math.abs(nv - st.colMsg[c]);
        if (d > lineMoved) lineMoved = d;
        st.colMsg[c] = nv;
      }
    }
    if (lineMoved > BP_EPS) moved++;
  }
  return { evals, moved };
}

// Run BP until a pass moves nothing or the pass cap is hit. Returns false
// only on a (soft-weight) contradiction, which the weight clamp makes
// near-impossible.
function runBP(st, maxPasses) {
  for (let p = 0; p < maxPasses; p++) {
    const { evals, moved } = bpPass(st);
    if (evals < 0) return false;
    if (moved === 0) break;
  }
  return true;
}

function belief(st, c) {
  if (st.grid[c] >= 0) return st.grid[c];
  const r = Math.min(0.999999, Math.max(0.000001, st.rowMsg[c]));
  const q = Math.min(0.999999, Math.max(0.000001, st.colMsg[c]));
  const a = r * q;
  return a / (a + (1 - r) * (1 - q));
}

// Iterative greedy decimation with conflict-directed backjumping.
// Decisions are batches of the most-certain cells (BP beliefs). On a
// contradiction, the contradictory line names the conflict set (the
// decisions that fixed its cells); we jump to the weakest such decision
// and flip its least-certain not-yet-flipped cell, accumulating flips in
// that decision (a batch may hold more than one wrong cell, so a single
// flip is not enough). A decision whose whole batch is flipped is popped
// and backtracking continues chronologically. Returns true when solved.
function greedySearch(st) {
  const { W, H } = st;
  const decisions = [];
  let firstBP = true;
  const seedsOf = (cells) => {
    const seeds = [];
    const seenR = new Uint8Array(H);
    const seenC = new Uint8Array(W);
    for (const c of cells) {
      const x = c % W;
      const y = (c / W) | 0;
      if (!seenR[y]) { seenR[y] = 1; seeds.push(['r', y]); }
      if (!seenC[x]) { seenC[x] = 1; seeds.push(['c', x]); }
    }
    return seeds;
  };
  const applyBatch = (batch, flippedSet, round) => {
    for (const [, c, b] of batch) {
      const v = flippedSet.has(c) ? (b >= 0.5 ? 0 : 1) : (b >= 0.5 ? 1 : 0);
      st.grid[c] = v;
      st.fixRound[c] = round;
      const x = c % W;
      const y = (c / W) | 0;
      st.rowCnt[y] = -1;
      st.colCnt[x] = -1;
    }
    return seedsOf(batch.map(([, c]) => c));
  };
  // Flip the most recent decision with an untried flip; pop exhausted ones.
  // A flip always targets that decision's least-certain not-yet-flipped cell.
  // Returns the propagate result after the flip, or 'contradiction' when
  // every decision is exhausted.
  const leastCertainUnflipped = (d) => {
    let best = null;
    let bestCert = 2;
    for (const [cert, c] of d.batch) {
      if (!d.flipped.has(c) && cert < bestCert) { bestCert = cert; best = c; }
    }
    return best;
  };
  const applyFlipped = (d, fc) => {
    restore(st, d.snap);
    d.flipped.add(fc);
    const round = decisions.indexOf(d);
    st.round = round;
    return propagate(st, applyBatch(d.batch, d.flipped, round));
  };
  const backtrackOne = () => {
    while (decisions.length > 0) {
      const d = decisions[decisions.length - 1];
      const fc = leastCertainUnflipped(d);
      if (fc !== null) return applyFlipped(d, fc);
      restore(st, d.snap);
      decisions.pop();
    }
    return 'contradiction';
  };
  const step = () => {
    if (NODE_LEFT <= 0 || st.dfsNodes >= DFS_NODE_BUDGET) return false;
    NODE_LEFT--;
    st.dfsNodes++;
    return true;
  };
  let res = propagate(st, null);
  while (res !== 'solved') {
    if (!step()) return false;
    if (res === 'contradiction') {
      // No decision left to backtrack to: the search is exhausted.
      if (decisions.length === 0) return false;
      // Conflict-directed backjump. The contradictory line's fixed cells
      // were fixed by a small set of decisions (their fixRounds) — the
      // conflict set. A merely recent cell is often just the trigger, and a
      // derived cell cannot be flipped directly, so we rank the conflict
      // set's decisions by their weakest not-yet-flipped cell and flip
      // that cell in the weakest decision. If the whole conflict set is
      // exhausted, fall back to chronological backtracking.
      const line = st.contraLine;
      const conflict = new Map(); // round -> {cert, cell} of its weakest unflipped cell
      if (line) {
        const consider = (c) => {
          const fr = st.fixRound[c];
          if (fr < 0 || fr >= decisions.length) return;
          const d = decisions[fr];
          const fc = leastCertainUnflipped(d);
          if (fc === null) return;
          let cert = 2;
          for (const [cc2, cell2] of d.batch) if (cell2 === fc) cert = cc2;
          const cur = conflict.get(fr);
          if (!cur || cert < cur.cert) conflict.set(fr, { cert, cell: fc });
        };
        if (line[0] === 'r') {
          for (let x = 0; x < W; x++) consider(idx(st, x, line[1]));
        } else {
          for (let y = 0; y < H; y++) consider(idx(st, line[1], y));
        }
      }
      let target = null;
      let targetCert = 2;
      for (const [fr, info] of conflict) {
        if (info.cert < targetCert) { targetCert = info.cert; target = { fr, cell: info.cell }; }
      }
      if (target === null) {
        res = backtrackOne();
        continue;
      }
      while (decisions.length > target.fr + 1) {
        restore(st, decisions.pop().snap);
      }
      const d = decisions[target.fr];
      res = applyFlipped(d, target.cell);
      continue;
    }
    // Stalled: greedy batch step.
    runBP(st, firstBP ? BP_MAX_SWEEPS_FIRST : 3);
    firstBP = false;
    const cells = [];
    for (let c = 0; c < st.grid.length; c++) {
      if (st.grid[c] < 0) {
        const b = belief(st, c);
        cells.push([Math.abs(b - 0.5), c, b]);
      }
    }
    if (cells.length === 0) return true;
    cells.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    // Only batch cells BP is confident about. Below the threshold a cell
    // is a branch point, not a safe fix: fixing a whole batch of
    // near-0.5 beliefs is a coin flip that poisons the search (on small
    // puzzles propagation already fixed every certain cell, so the batch
    // would be all uncertain). When nothing clears the threshold, fix a
    // single most-certain cell and let backtracking flip it if wrong.
    const confident = cells.filter(([cert]) => cert >= 0.49);
    const batch = (confident.length > 0 ? confident : cells.slice(0, 1)).slice(0, BATCH_SIZE);
    const snap = snapshot(st);
    const round = decisions.length;
    const seeds = applyBatch(batch, new Set(), round);
    decisions.push({ snap, batch, flipped: new Set() });
    st.round = round;
    res = propagate(st, seeds);
  }
  return true;
}

// Verify a full grid against every clue.
function verify(st) {
  const { W, H } = st;
  const lineOk = (clue, cells) => {
    const blocks = [];
    let run = 0;
    for (const v of cells) {
      if (v === 1) run++;
      else if (run > 0) { blocks.push(run); run = 0; }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clue.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clue[i]) return false;
    return true;
  };
  const row = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) row[x] = st.grid[idx(st, x, y)];
    if (!lineOk(st.rowClues[y], row)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = st.grid[idx(st, x, y)];
    if (!lineOk(st.colClues[x], col)) return false;
  }
  return true;
}

function solvePuzzle(puzzle) {
  const st = makeState(puzzle);
  let res = propagate(st, null);
  if (res !== 'solved' && res !== 'contradiction') {
    if (greedySearch(st)) res = 'solved';
  }
  // Fill anything still unknown with the BP belief (or '.'), so the answer
  // is always in the stated format.
  for (let c = 0; c < st.grid.length; c++) {
    if (st.grid[c] < 0) st.grid[c] = belief(st, c) >= 0.5 ? 1 : 0;
  }
  const ok = res === 'solved' && verify(st);
  return { grid: st.grid, solved: ok, nodes: st.dfsNodes };
}

function gridText(st, grid) {
  const lines = [];
  for (let y = 0; y < st.H; y++) {
    let row = '';
    for (let x = 0; x < st.W; x++) row += grid[y * st.W + x] === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  const puzzles = ids.map((id) => {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    return { id, puzzle };
  });
  // Small puzzles first: bank the easy wins, keep the big ones from eating
  // the wall budget.
  puzzles.sort((a, b) => (a.puzzle.W * a.puzzle.H) - (b.puzzle.W * b.puzzle.H) || (a.id < b.id ? -1 : 1));
  for (const { id, puzzle } of puzzles) {
    const { grid, solved } = solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
    // Progress goes to stderr, never into an answer file.
    console.error(`${id}: ${puzzle.W}x${puzzle.H} ${solved ? 'solved' : 'best-guess'}`);
  }
}

main();
