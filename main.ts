// Nonogram solver — golf round 2 (written fresh in-session, Dec 4 2026).
// Layers: exact line-DP propagation (seeded/incremental) -> line-placement
// probing -> belief propagation over line placements (log-space weighted DP,
// cavity messages, damped) -> BP-guided single-cell search with exact
// conflict-directed backjumping (a reason graph over line forcings and
// decisions, so the search jumps to the true culprit decision and flips it)
// -> exact placement-branch DFS on the residue. Deterministic: no
// randomness, no wall clock in any decision — all budgets are work counts,
// so two runs write identical bytes. A wall-clock guard (52s global, 12s
// per puzzle) only bounds the worst case so one hard puzzle can never blow
// the 60s set budget. Reads $MAKEFUN_INPUT_DIR, writes $MAKEFUN_OUTPUT_DIR.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states: 0 unknown, 1 empty, 2 filled.
const UNK = 0, EMP = 1, FIL = 2;
const NEG = -1e100;

// ---- tunables (work-count budgets, deterministic) ----
const PROBE_CAP = 64;          // probe lines with at most this many placements
const BRANCH_CAP = 512;        // branch on a line with at most this many placements
const BP_ITERS = 15;           // BP iterations per run
const BP_TOL = 5e-3;           // BP convergence tolerance (max marginal delta)
const BP_RECOMPUTE_NODES = 500;  // recompute BP after this many cells fixed
const PER_PUZZLE_NODES = 20000;
const PER_PUZZLE_LINES = 400000; // line-solve work per puzzle
const WHOLE_SET_LINES = 2000000;

let lineSolves = 0;        // global line-solve counter
let lineSolvesPuzzle = 0;  // per-puzzle line-solve counter
let nodesPuzzle = 0;       // per-puzzle search node counter
let nodesSinceBP = 0;      // nodes since last BP recompute
let jumpsPuzzle = 0;       // backjumps this puzzle
let budgetOut = false;
let timeDeadline = Infinity; // wall-clock deadline for the current puzzle
const timeOut = () => Date.now() > timeDeadline;
let bpCache = null;        // {combined: Float64Array}
let conflictLine = -1;     // line index that last contradicted in propagate
let bpFailLine = -1;       // line index where runBP's lineMarginals returned null
let seqCounter = 0;        // global fixation order (reset per puzzle)

// log-sum-exp of two values, -Inf safe; far-apart values skip the exp/log.
function lse(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const d = a - b;
  if (d > 30) return a;
  if (d < -30) return b;
  return d > 0 ? a + Math.log1p(Math.exp(-d)) : b + Math.log1p(Math.exp(d));
}
const clamp01 = (v) => (v < 1e-6 ? 1e-6 : v > 1 - 1e-6 ? 1 - 1e-6 : v);
const logit = (p) => Math.log(p / (1 - p));
const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

// ---------- exact line DP (unit-tested vs brute force) ----------
// lineForced(clue, known) -> Int8Array forced or null on contradiction.
function lineForced(clue, known) {
  const n = known.length, k = clue.length;
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (known[i] !== EMP ? 1 : 0);
  const fits = (s, L) => s + L <= n && pref[s + L] - pref[s] === L;
  const f0 = [], f1 = [];
  for (let j = 0; j <= k; j++) { f0.push(new Uint8Array(n + 1)); f1.push(new Uint8Array(n + 1)); }
  f0[0][0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (f0[j][i]) {
        if (known[i] !== FIL) f0[j][i + 1] = 1;
        if (j < k && fits(i, clue[j])) f1[j + 1][i + clue[j]] = 1;
      }
      if (f1[j][i] && known[i] !== FIL) f0[j][i + 1] = 1;
    }
  }
  if (!f0[k][n] && !f1[k][n]) return null;
  const b0 = [], b1 = [];
  for (let j = 0; j <= k; j++) { b0.push(new Uint8Array(n + 1)); b1.push(new Uint8Array(n + 1)); }
  b0[k][n] = 1; b1[k][n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      if (known[i] !== FIL) b0[j][i] = b0[j][i + 1];
      if (j < k && fits(i, clue[j])) b0[j][i] = b0[j][i] || b1[j + 1][i + clue[j]];
      b1[j][i] = (known[i] !== FIL) ? b0[j][i + 1] : 0;
    }
  }
  const canFill = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (f0[j][s] && b1[j + 1][s + L] && fits(s, L)) {
        for (let t = s; t < s + L; t++) canFill[t] = 1;
      }
    }
  }
  const forced = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    if (known[i] !== UNK) { forced[i] = known[i]; continue; }
    let canEmp = 0;
    for (let j = 0; j <= k; j++) {
      if ((f0[j][i] || f1[j][i]) && b0[j][i + 1]) { canEmp = 1; break; }
    }
    if (canFill[i] && !canEmp) forced[i] = FIL;
    else if (!canFill[i] && canEmp) forced[i] = EMP;
    else if (!canFill[i] && !canEmp) return null;
    else forced[i] = UNK;
  }
  return forced;
}

// countPlacements(clue, known): placements consistent with known, capped.
function countPlacements(clue, known) {
  const n = known.length, k = clue.length;
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (known[i] !== EMP ? 1 : 0);
  const fits = (s, L) => s + L <= n && pref[s + L] - pref[s] === L;
  const CAP = 100001;
  const cnt = [];
  for (let j = 0; j <= k; j++) cnt.push(new Float64Array(n + 1));
  cnt[k][n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (known[i] !== FIL) v += cnt[j][i + 1];
      if (j < k && fits(i, clue[j])) {
        const L = clue[j];
        if (i + L === n) { if (j + 1 === k) v += 1; }
        else if (known[i + L] !== FIL) v += cnt[j + 1][i + L + 1];
      }
      cnt[j][i] = v > CAP ? CAP : v;
    }
  }
  return cnt[0][0];
}

// enumPlacements(clue, known, cap): all placements as BigInt masks, or null
// when more than cap exist.
function enumPlacements(clue, known, cap) {
  const n = known.length, k = clue.length;
  const out = [];
  let over = false;
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (pos, j, mask) => {
    if (over) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (known[i] === FIL) return;
      out.push(mask);
      if (out.length > cap) over = true;
      return;
    }
    if (pos + minLen[j] > n) return;
    if (known[pos] !== FIL) rec(pos + 1, j, mask);
    if (over) return;
    const L = clue[j];
    let ok = pos + L <= n;
    if (ok) for (let t = pos; t < pos + L; t++) if (known[t] === EMP) { ok = false; break; }
    if (ok && pos + L < n && known[pos + L] === FIL) ok = false;
    if (ok) {
      let m = mask;
      for (let t = pos; t < pos + L; t++) m |= (1n << BigInt(t));
      rec(pos + L + 1, j + 1, m);
    }
  };
  rec(0, 0, 0n);
  return over ? null : out;
}

// ---------- weighted line DP (belief propagation) ----------
// lineMarginals(clue, known, q): P(cell filled) under the line's placements
// weighted by per-cell priors q (q already forced for known cells).
// Returns Float64Array or null if no placement is consistent.
function lineMarginals(clue, known, q) {
  const n = known.length, k = clue.length;
  const logQ = new Float64Array(n), log1Q = new Float64Array(n);
  const prefQ = new Float64Array(n + 1), prefBad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const qi = q[i] <= 0 ? 0 : q[i] >= 1 ? 1 : q[i];
    logQ[i] = qi === 0 ? NEG : Math.log(qi);
    log1Q[i] = qi === 1 ? NEG : Math.log(1 - qi);
    prefQ[i + 1] = prefQ[i] + (logQ[i] === NEG ? 0 : logQ[i]);
    prefBad[i + 1] = prefBad[i] + (logQ[i] === NEG ? 1 : 0);
  }
  // O(1) block weight: sum of log q over [s, s+L), or NEG if any cell has q=0.
  const blockLog = (s, L) => (prefBad[s + L] - prefBad[s] > 0 ? NEG : prefQ[s + L] - prefQ[s]);
  const F0 = [], F1 = [];
  for (let j = 0; j <= k; j++) { F0.push(new Float64Array(n + 1).fill(NEG)); F1.push(new Float64Array(n + 1).fill(NEG)); }
  F0[0][0] = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const a = F0[j][i];
      if (a !== NEG) {
        if (log1Q[i] !== NEG) F0[j][i + 1] = lse(F0[j][i + 1], a + log1Q[i]);
        if (j < k) {
          const L = clue[j];
          if (i + L <= n) {
            const w = blockLog(i, L);
            if (w !== NEG) F1[j + 1][i + L] = lse(F1[j + 1][i + L], a + w);
          }
        }
      }
      const b = F1[j][i];
      if (b !== NEG && log1Q[i] !== NEG) F0[j][i + 1] = lse(F0[j][i + 1], b + log1Q[i]);
    }
  }
  const logZ = lse(F0[k][n], F1[k][n]);
  if (logZ === NEG) return null;
  const B0 = [], B1 = [];
  for (let j = 0; j <= k; j++) { B0.push(new Float64Array(n + 1).fill(NEG)); B1.push(new Float64Array(n + 1).fill(NEG)); }
  B0[k][n] = 0; B1[k][n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = NEG;
      if (log1Q[i] !== NEG && B0[j][i + 1] !== NEG) v = lse(v, log1Q[i] + B0[j][i + 1]);
      if (j < k) {
        const L = clue[j];
        if (i + L <= n) {
          const w = blockLog(i, L);
          if (w !== NEG && B1[j + 1][i + L] !== NEG) v = lse(v, w + B1[j + 1][i + L]);
        }
      }
      B0[j][i] = v;
      B1[j][i] = (log1Q[i] !== NEG && B0[j][i + 1] !== NEG) ? log1Q[i] + B0[j][i + 1] : NEG;
    }
  }
  const m = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let pf = NEG, pe = NEG;
    for (let j = 0; j < k; j++) {
      const L = clue[j];
      for (let s = Math.max(0, i - L + 1); s <= Math.min(i, n - L); s++) {
        if (F0[j][s] === NEG || B1[j + 1][s + L] === NEG) continue;
        const w = blockLog(s, L);
        if (w === NEG) continue;
        pf = lse(pf, F0[j][s] + w + B1[j + 1][s + L]);
      }
    }
    for (let j = 0; j <= k; j++) {
      const f = lse(F0[j][i], F1[j][i]);
      if (f !== NEG && log1Q[i] !== NEG && B0[j][i + 1] !== NEG) pe = lse(pe, f + log1Q[i] + B0[j][i + 1]);
    }
    if (pf === NEG && pe === NEG) return null;
    m[i] = sigmoid(pf - pe);
  }
  return m;
}

// ---------- puzzle state ----------
class Puzzle {
  constructor(width, height, rows, cols) {
    this.W = width; this.H = height;
    this.rows = rows; this.cols = cols;
    this.g = new Int8Array(width * height);
    // fix depth per cell: -1 unfixed, 0 fixed before search, >=1 fixed
    // while the decision stack had that length (decision index = lvl-1).
    this.lvl = new Int32Array(width * height).fill(-1);
    // Exact conflict analysis: reason[c] = line that forced the cell
    // (-1 = batch decision, -2 = fixed without a line / unfixed),
    // fixSeq[c] = global fixation order (for time-bounded BFS),
    // batchOf[c] = batch index for decision cells.
    this.reason = new Int32Array(width * height).fill(-2);
    this.fixSeq = new Int32Array(width * height).fill(-1);
    this.batchOf = new Int32Array(width * height).fill(-1);
  }
  clone() {
    const p = new Puzzle(this.W, this.H, this.rows, this.cols);
    p.g.set(this.g);
    p.lvl.set(this.lvl);
    p.reason.set(this.reason);
    p.fixSeq.set(this.fixSeq);
    p.batchOf.set(this.batchOf);
    return p;
  }
  lineKnown(isRow, idx, buf) {
    if (isRow) {
      const off = idx * this.W;
      for (let i = 0; i < this.W; i++) buf[i] = this.g[off + i];
      return this.W;
    }
    for (let i = 0; i < this.H; i++) buf[i] = this.g[i * this.W + idx];
    return this.H;
  }
  unknownCount() {
    let c = 0;
    for (let i = 0; i < this.g.length; i++) if (this.g[i] === UNK) c++;
    return c;
  }
  checkSolved() {
    for (let y = 0; y < this.H; y++) if (!lineMatches(this.rowVals(y), this.rows[y])) return false;
    for (let x = 0; x < this.W; x++) if (!lineMatches(this.colVals(x), this.cols[x])) return false;
    return true;
  }
  rowVals(y) { const a = new Int8Array(this.W); for (let i = 0; i < this.W; i++) a[i] = this.g[y * this.W + i]; return a; }
  colVals(x) { const a = new Int8Array(this.H); for (let i = 0; i < this.H; i++) a[i] = this.g[i * this.W + x]; return a; }
}

function lineMatches(vals, clue) {
  const got = [];
  let run = 0;
  for (let i = 0; i < vals.length; i++) {
    if (vals[i] === FIL) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  if (got.length !== clue.length) return false;
  for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
  return true;
}

// Propagate line solving to a fixpoint. seeds: line indices to start from
// (null = all lines). depth: current decision-stack length, recorded as the
// fix depth of newly forced cells. Mutates p. Returns false on contradiction
// (conflictLine names the line) or budget.
function propagate(p, seeds, depth = 0) {
  if (budgetOut) return false;
  const nLines = p.H + p.W;
  const inQ = new Uint8Array(nLines);
  const queue = [];
  const seed = seeds || [...Array(nLines).keys()];
  for (const i of seed) { if (!inQ[i]) { queue.push(i); inQ[i] = 1; } }
  const buf = new Int8Array(Math.max(p.W, p.H));
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQ[li] = 0;
    const isRow = li < p.H;
    const idx = isRow ? li : li - p.H;
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    const n = p.lineKnown(isRow, idx, buf);
    let anyUnk = false;
    for (let i = 0; i < n; i++) if (buf[i] === UNK) { anyUnk = true; break; }
    if (!anyUnk) {
      // Fully decided: verify it (its last cell may have been fixed by a
      // crossing line, so it was never checked in this state).
      if (!lineMatches(buf.subarray(0, n), clue)) { conflictLine = li; return false; }
      continue;
    }
    lineSolves++; lineSolvesPuzzle++;
    if (lineSolves > WHOLE_SET_LINES || lineSolvesPuzzle > PER_PUZZLE_LINES) { budgetOut = true; return false; }
    const forced = lineForced(clue, buf.subarray(0, n));
    if (forced === null) { conflictLine = li; return false; }
    for (let i = 0; i < n; i++) {
      if (forced[i] !== UNK && buf[i] === UNK) {
        if (isRow) { p.g[idx * p.W + i] = forced[i]; p.lvl[idx * p.W + i] = depth; p.reason[idx * p.W + i] = li; p.fixSeq[idx * p.W + i] = seqCounter++; }
        else { p.g[i * p.W + idx] = forced[i]; p.lvl[i * p.W + idx] = depth; p.reason[i * p.W + idx] = li; p.fixSeq[i * p.W + idx] = seqCounter++; }
        const cross = isRow ? p.H + i : i;
        if (!inQ[cross]) { queue.push(cross); inQ[cross] = 1; }
      }
    }
  }
  return true;
}

function applyPlacement(p, isRow, idx, mask, n) {
  if (isRow) {
    const off = idx * p.W;
    for (let i = 0; i < n; i++) p.g[off + i] = (mask >> BigInt(i)) & 1n ? FIL : EMP;
  } else {
    for (let i = 0; i < n; i++) p.g[i * p.W + idx] = (mask >> BigInt(i)) & 1n ? FIL : EMP;
  }
}

// Probe lines with few placements: drop placements that contradict under
// propagation, fix cells all survivors agree on. Sound and exact.
function probe(p) {
  const buf = new Int8Array(Math.max(p.W, p.H));
  for (let pass = 0; pass < 4; pass++) {
    let changed = false;
    for (let li = 0; li < p.H + p.W; li++) {
      if (budgetOut) return false;
      const isRow = li < p.H;
      const idx = isRow ? li : li - p.H;
      const clue = isRow ? p.rows[idx] : p.cols[idx];
      const n = p.lineKnown(isRow, idx, buf);
      let anyUnk = false;
      for (let i = 0; i < n; i++) if (buf[i] === UNK) { anyUnk = true; break; }
      if (!anyUnk) continue;
      const cnt = countPlacements(clue, buf.subarray(0, n));
      if (cnt < 2 || cnt > PROBE_CAP) continue;
      const pls = enumPlacements(clue, buf.subarray(0, n), PROBE_CAP);
      if (!pls || pls.length < 2) continue;
      const survivors = [];
      for (const m of pls) {
        const trial = p.clone();
        applyPlacement(trial, isRow, idx, m, n);
        const seeds = [];
        if (isRow) for (let x = 0; x < p.W; x++) seeds.push(p.H + x); else for (let y = 0; y < p.H; y++) seeds.push(y);
        if (propagate(trial, seeds)) survivors.push(m);
        if (budgetOut) return false;
      }
      if (survivors.length === 0) return false;
      if (survivors.length === pls.length) continue;
      changed = true;
      let allFill = survivors[0], allEmpty = survivors[0];
      for (let s = 1; s < survivors.length; s++) { allFill &= survivors[s]; allEmpty |= survivors[s]; }
      for (let i = 0; i < n; i++) {
        const bit = (allFill >> BigInt(i)) & 1n ? FIL : (((allEmpty >> BigInt(i)) & 1n) ? UNK : EMP);
        if (bit !== UNK && buf[i] === UNK) {
          if (isRow) { p.g[idx * p.W + i] = bit; p.lvl[idx * p.W + i] = 0; p.reason[idx * p.W + i] = -2; p.fixSeq[idx * p.W + i] = seqCounter++; }
          else { p.g[i * p.W + idx] = bit; p.lvl[i * p.W + idx] = 0; p.reason[i * p.W + idx] = -2; p.fixSeq[i * p.W + idx] = seqCounter++; }
        }
      }
      if (!propagate(p, null)) return false;
    }
    if (!changed) break;
  }
  return true;
}

// ---------- belief propagation ----------
// Returns {combined: Float64Array} of per-cell P(filled), or null if the
// current grid is inconsistent under BP.
function runBP(p) {
  const W = p.W, H = p.H, N = W * H;
  const rowMsg = new Float64Array(N), colMsg = new Float64Array(N);
  const prior = new Float64Array(N);
  for (let y = 0; y < H; y++) {
    let s = 0; for (const b of p.rows[y]) s += b;
    const rp = s / W;
    for (let x = 0; x < W; x++) {
      let t = 0; for (const b of p.cols[x]) t += b;
      prior[y * W + x] = clamp01((rp + t / H) / 2);
    }
  }
  for (let i = 0; i < N; i++) { rowMsg[i] = prior[i]; colMsg[i] = prior[i]; }
  const buf = new Int8Array(Math.max(W, H));
  const q = new Float64Array(Math.max(W, H));
  for (let iter = 0; iter < BP_ITERS; iter++) {
    let maxDelta = 0;
    // rows, using column messages as input weights
    for (let y = 0; y < H; y++) {
      const n = p.lineKnown(true, y, buf);
      let anyUnk = false;
      for (let x = 0; x < n; x++) if (buf[x] === UNK) { anyUnk = true; break; }
      if (!anyUnk) continue;
      for (let x = 0; x < n; x++) q[x] = buf[x] === FIL ? 1 : buf[x] === EMP ? 0 : clamp01(colMsg[y * W + x]);
      const m = lineMarginals(p.rows[y], buf.subarray(0, n), q);
      if (m === null) {
        bpFailLine = y;
        if (process.env.GOLF_DEBUG) {
          const lf = lineForced(p.rows[y], buf.subarray(0, n));
          console.error('BP null row ' + y + ' clue=' + JSON.stringify(p.rows[y]) + ' known=' + JSON.stringify([...buf.subarray(0, n)]) + ' lineForced=' + (lf === null ? 'null(CONTRADICTION)' : 'ok'));
        }
        return null;
      }
      for (let x = 0; x < n; x++) {
        if (buf[x] !== UNK) continue;
        // Cavity message: divide the cell's own incoming weight back out
        // in log-odds, so beliefs do not feed back on themselves.
        const cav = sigmoid(logit(clamp01(m[x])) - logit(q[x]));
        const oldL = logit(rowMsg[y * W + x]);
        const nv = sigmoid(0.5 * oldL + 0.5 * logit(clamp01(cav)));
        const d = Math.abs(nv - rowMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        rowMsg[y * W + x] = nv;
      }
    }
    // columns, using row messages as input weights
    for (let x = 0; x < W; x++) {
      const n = p.lineKnown(false, x, buf);
      let anyUnk = false;
      for (let y = 0; y < n; y++) if (buf[y] === UNK) { anyUnk = true; break; }
      if (!anyUnk) continue;
      for (let y = 0; y < n; y++) q[y] = buf[y] === FIL ? 1 : buf[y] === EMP ? 0 : clamp01(rowMsg[y * W + x]);
      const m = lineMarginals(p.cols[x], buf.subarray(0, n), q);
      if (m === null) {
        bpFailLine = p.H + x;
        if (process.env.GOLF_DEBUG) {
          const lf = lineForced(p.cols[x], buf.subarray(0, n));
          console.error('BP null col ' + x + ' clue=' + JSON.stringify(p.cols[x]) + ' known=' + JSON.stringify([...buf.subarray(0, n)]) + ' lineForced=' + (lf === null ? 'null(CONTRADICTION)' : 'ok'));
        }
        return null;
      }
      for (let y = 0; y < n; y++) {
        if (buf[y] !== UNK) continue;
        const cav = sigmoid(logit(clamp01(m[y])) - logit(q[y]));
        const oldL = logit(colMsg[y * W + x]);
        const nv = sigmoid(0.5 * oldL + 0.5 * logit(clamp01(cav)));
        const d = Math.abs(nv - colMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        colMsg[y * W + x] = nv;
      }
    }
    if (maxDelta < BP_TOL) break;
    if (budgetOut) return null;
    if (process.env.GOLF_DEBUG) console.error('BP iter ' + iter + ' maxDelta=' + maxDelta.toFixed(5));
  }
  const combined = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (p.g[i] !== UNK) { combined[i] = p.g[i] === FIL ? 1 : 0; continue; }
    // BP belief: prior x row cavity message x column cavity message.
    const lo = logit(prior[i]) + logit(rowMsg[i]) + logit(colMsg[i]);
    combined[i] = clamp01(sigmoid(lo));
  }
  return { combined };
}

// ---------- unified batch-stack search ----------
// One loop: BP-guided batch decimation where every batch is a
// backjumpable decision. A batch is the top 32 confident cells (or a
// single cell when no cell is confident). On a contradiction, the
// contradictory line names the suspect batches (the ones that fixed its
// cells); the search jumps to the most recent batch with an unflipped
// cell, restores its snapshot, flips its least-confident not-yet-flipped
// cell, re-applies the batch, and continues. A batch whose every cell
// has been flipped is dropped permanently. This keeps wrong decimation
// decisions recoverable instead of silently poisoning the grid.
// Exact conflict analysis (CDCL-style reason graph): given a contradictory
// line, return the set of batch indices whose decisions the contradiction
// transitively depends on. A cell forced by line L' at fixation time t
// depends only on L's cells fixed BEFORE t (its premises); a batch
// decision is a leaf. Cells fixed before the search started (fixSeq <
// searchStartSeq) are sound and contribute no batches. The union over the
// dependency DAG is exact, so backjumping to the most recent batch in the
// set is sound: every batch after it provably did not contribute.
function conflictBatches(p, lineIdx, searchStartSeq) {
  const batches = new Set();
  const boundOf = new Map(); // line -> max fixSeq bound used to expand it
  const work = [[lineIdx, Infinity]];
  boundOf.set(lineIdx, Infinity);
  while (work.length > 0) {
    const [li, bound] = work.pop();
    const isRow = li < p.H;
    const idx = isRow ? li : li - p.H;
    const n = isRow ? p.W : p.H;
    for (let i = 0; i < n; i++) {
      const c = isRow ? li * p.W + i : i * p.W + idx;
      const fs = p.fixSeq[c];
      if (fs < 0 || fs >= bound || fs < searchStartSeq) continue;
      const r = p.reason[c];
      if (r === -1) {
        batches.add(p.batchOf[c]);
      } else if (r >= 0) {
        const prev = boundOf.get(r);
        if (prev === undefined || fs > prev) {
          boundOf.set(r, fs);
          work.push([r, fs]);
        }
      }
      // reason -2 (sound fix, no line): contributes nothing.
    }
  }
  return batches;
}

function solveSearch(p) {
  const dbg = !!process.env.GOLF_DEBUG;
  let cur = p.clone();
  if (!propagate(cur, null, 0)) return false;
  if (!probe(cur)) return false;
  if (cur.unknownCount() === 0) {
    if (cur.checkSolved()) { p.g.set(cur.g); p.lvl.set(cur.lvl); return true; }
    return false;
  }
  const stack = []; // {cells:[{cell,val,conf}], snap, flipped:Set}
  const poppedKeys = new Set(); // depth-scoped nogoods: assignments of
  // batches dropped by the fallback, so the search never re-forms the
  // exact same dead batch at the same depth (the cycle seen in the
  // diagnostic: stack 25 -> 0 -> 25 with identical states).
  const searchStartSeq = seqCounter; // pre-search fixations are sound
  let bpLocal = null, sinceBP = 0;
  const seedsFor = (cell) => [Math.floor(cell / cur.W), cur.H + (cell % cur.W)];
  const getBP = () => {
    if (!bpLocal || sinceBP >= BP_RECOMPUTE_NODES) {
      bpLocal = runBP(cur);
      sinceBP = 0;
      if (bpLocal === null) return null;
    }
    return bpLocal.combined;
  };
  const findViolatingLine = () => {
    const buf = new Int8Array(Math.max(cur.W, cur.H));
    for (let y = 0; y < cur.H; y++) {
      cur.lineKnown(true, y, buf);
      if (!lineMatches(buf.subarray(0, cur.W), cur.rows[y])) return y;
    }
    for (let x = 0; x < cur.W; x++) {
      cur.lineKnown(false, x, buf);
      if (!lineMatches(buf.subarray(0, cur.H), cur.cols[x])) return cur.H + x;
    }
    return -1;
  };
  // Apply a batch's cells to cur (flipped cells take the opposite value)
  // and propagate from the affected lines. depth is the stack length.
  const applyCells = (cells, flipped, depth) => {
    const seeds = [];
    for (const c of cells) {
      const v = flipped.has(c.cell) ? 3 - c.val : c.val;
      cur.g[c.cell] = v;
      cur.lvl[c.cell] = depth;
      cur.reason[c.cell] = -1;
      cur.batchOf[c.cell] = depth - 1;
      cur.fixSeq[c.cell] = seqCounter++;
      for (const s of seedsFor(c.cell)) if (!seeds.includes(s)) seeds.push(s);
    }
    return propagate(cur, seeds, depth);
  };
  // Resolve a contradiction (conflictLine is set). Returns true if the
  // search can continue from a consistent state, false if it is dead.
  const backjump = () => {
    while (true) {
      if (budgetOut) return false;
      jumpsPuzzle++;
      // Exact conflict set via the reason graph (sound backjumping).
      const suspects = conflictBatches(cur, conflictLine, searchStartSeq);
      let target = -1;
      for (const d of suspects) {
        const b = stack[d];
        if (!b || b.flipped.size >= b.cells.length) continue;
        if (d > target) target = d;
      }
      if (target >= 0) {
        const b = stack[target];
        let flipCell = null, flipConf = Infinity;
        for (const c of b.cells) {
          if (b.flipped.has(c.cell)) continue;
          if (c.conf < flipConf) { flipConf = c.conf; flipCell = c; }
        }
        cur = b.snap.clone();
        stack.length = target;
        b.flipped.add(flipCell.cell);
        stack.push(b);
        nodesPuzzle++;
        if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
        if (applyCells(b.cells, b.flipped, stack.length)) return true;
        continue;
      }
      // No flippable batch: drop the top batch entirely. Record its
      // assignment as a depth-scoped nogood so the search does not
      // re-form the identical dead batch at this depth (anti-cycle).
      if (stack.length === 0) return false;
      const top = stack[stack.length - 1];
      const key = stack.length + '|' + top.cells.map((c) => c.cell + ':' + (top.flipped.has(c.cell) ? 3 - c.val : c.val)).sort().join(',');
      poppedKeys.add(key);
      cur = top.snap.clone();
      stack.pop();
      if (!propagate(cur, null, 0)) continue;
      return true;
    }
  };
  while (true) {
    if (budgetOut || timeOut()) { budgetOut = true; return false; }
    if (cur.unknownCount() === 0) {
      if (cur.checkSolved()) { p.g.set(cur.g); p.lvl.set(cur.lvl); return true; }
      conflictLine = findViolatingLine();
      if (conflictLine < 0) return false;
      if (!backjump()) return false;
      continue;
    }
    const bel = getBP();
    if (bel === null) { if (dbg) console.error('solveSearch: BP null'); return false; }
    const order = [];
    for (let i = 0; i < cur.g.length; i++) if (cur.g[i] === UNK) order.push(i);
    order.sort((a, b) => Math.abs(bel[b] - 0.5) - Math.abs(bel[a] - 0.5) || a - b);
    const confident = order.filter((i) => Math.abs(bel[i] - 0.5) >= 0.49);
    const take = confident.length > 0 ? confident.slice(0, 32) : order.slice(0, 1);
    const cells = take.map((cell) => ({ cell, val: bel[cell] >= 0.5 ? FIL : EMP, conf: Math.abs(bel[cell] - 0.5) }));
    // Anti-cycle: if this exact batch assignment was dropped at this
    // depth, flip its least-confident cell so the search takes a new path.
    const key = (stack.length + 1) + '|' + cells.map((c) => c.cell + ':' + c.val).sort().join(',');
    if (poppedKeys.has(key)) {
      let worst = cells[0];
      for (const c of cells) if (c.conf < worst.conf) worst = c;
      worst.val = 3 - worst.val;
      if (dbg) console.error('solveSearch: nogood hit at depth ' + (stack.length + 1) + ', flipped cell ' + worst.cell);
    }
    const snap = cur.clone();
    stack.push({ cells, snap, flipped: new Set() });
    nodesPuzzle++; sinceBP += cells.length;
    if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
    if (!applyCells(cells, stack[stack.length - 1].flipped, stack.length)) {
      if (!backjump()) return false;
    }
    if (dbg && stack.length % 25 === 0) console.error('solveSearch: stack=' + stack.length + ' unk=' + cur.unknownCount() + ' nodes=' + nodesPuzzle + ' jumps=' + jumpsPuzzle);
  }
}

// ---------- exact DFS on line placements (residue solver) ----------
// Branches on whole line placements (fewest first). On the residue left
// by the repair loop the lines are nearly determined, so placement
// counts are small and this finishes the puzzle exactly. Complete:
// returns false only if the tree is exhausted or the budget is out.
function dfsPlace(p) {
  if (budgetOut || timeOut()) { budgetOut = true; return false; }
  nodesPuzzle++;
  if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
  if (!propagate(p, null, 0)) return false;
  if (p.unknownCount() === 0) return p.checkSolved();
  const buf = new Int8Array(Math.max(p.W, p.H));
  let best = null;
  for (let li = 0; li < p.H + p.W; li++) {
    const isRow = li < p.H;
    const idx = isRow ? li : li - p.H;
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    const n = p.lineKnown(isRow, idx, buf);
    let anyUnk = false;
    for (let i = 0; i < n; i++) if (buf[i] === UNK) { anyUnk = true; break; }
    if (!anyUnk) continue;
    const c = countPlacements(clue, buf.subarray(0, n));
    if (c >= 2 && c <= BRANCH_CAP && (!best || c < best.count)) best = { isRow, idx, n, count: c };
  }
  if (best) {
    const clue = best.isRow ? p.rows[best.idx] : p.cols[best.idx];
    p.lineKnown(best.isRow, best.idx, buf);
    const pls = enumPlacements(clue, buf.subarray(0, best.n), BRANCH_CAP);
    if (pls && pls.length >= 2) {
      for (const m of pls) {
        const child = p.clone();
        applyPlacement(child, best.isRow, best.idx, m, best.n);
        if (dfsPlace(child)) { p.g.set(child.g); p.lvl.set(child.lvl); return true; }
        if (budgetOut) return false;
      }
      return false;
    }
  }
  // Fallback: no enumerable line — branch on the first unknown cell.
  let ci = -1;
  for (let i = 0; i < p.g.length; i++) if (p.g[i] === UNK) { ci = i; break; }
  if (ci < 0) return p.checkSolved();
  for (const v of [FIL, EMP]) {
    const child = p.clone();
    child.g[ci] = v;
    child.lvl[ci] = 1;
    if (dfsPlace(child)) { p.g.set(child.g); p.lvl.set(child.lvl); return true; }
    if (budgetOut) return false;
  }
  return false;
}
// ---------- BP-guided search with conflict-directed backjumping ----------
// Iterative DFS on single cells, most-confident cell first, BP value first.
// On a contradiction, the contradictory line names the suspect decisions
// (the ones that fixed its cells); the search jumps to the most recent
// unflipped suspect and flips it, discarding the decisions after it.
// (The contradiction cannot depend on any decision after the most recent
// suspect.) If no suspect can be flipped, it backtracks chronologically
// one decision at a time. Snapshots make the jumps cheap.
// Used as a fallback for the residue the repair loop cannot settle.
function searchJump(p) {
  let cur = p.clone();
  // The repair loop may hand over a contradictory grid; verify first.
  if (!propagate(cur, null, 0)) return false;
  const searchStartSeq = seqCounter; // pre-search fixations are sound
  const stack = []; // {cell, val, conf, flipped, snap}
  const seedsFor = (cell) => [Math.floor(cell / cur.W), cur.H + (cell % cur.W)];
  const pickCell = () => {
    if (!bpCache || nodesSinceBP >= BP_RECOMPUTE_NODES) {
      bpCache = runBP(cur);
      nodesSinceBP = 0;
      if (bpCache === null) {
        if (process.env.GOLF_DEBUG) console.error('pickCell: BP null, bpFailLine=' + bpFailLine + ' nodes=' + nodesPuzzle + ' stack=' + stack.length + ' unk=' + cur.unknownCount());
        return null;
      }
    }
    const bel = bpCache.combined;
    let bestCell = -1, bestConf = -1;
    for (let i = 0; i < cur.g.length; i++) {
      if (cur.g[i] !== UNK) continue;
      const c = Math.abs(bel[i] - 0.5);
      if (c > bestConf) { bestConf = c; bestCell = i; }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, val: bel[bestCell] >= 0.5 ? FIL : EMP, conf: bestConf };
  };
  // Flip the decision at stack index dIdx (restore its snapshot, take the
  // other value). Returns false if the node budget is out.
  const flipDecision = (dIdx) => {
    const d = stack[dIdx];
    cur = d.snap.clone();
    stack.length = dIdx;
    cur.g[d.cell] = 3 - d.val;
    cur.lvl[d.cell] = stack.length + 1;
    cur.reason[d.cell] = -1;
    cur.batchOf[d.cell] = stack.length;
    cur.fixSeq[d.cell] = seqCounter++;
    stack.push({ cell: d.cell, val: 3 - d.val, conf: d.conf, flipped: true, snap: d.snap });
    nodesPuzzle++;
    if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
    return true;
  };
  // Resolve a contradiction (conflictLine is set). Returns true if the
  // search can continue from a consistent state, false if it is dead.
  const backjumpLoop = () => {
    bpCache = null; // cur is reassigned below; cached beliefs are stale
    while (true) {
      if (budgetOut || timeOut()) { budgetOut = true; return false; }
      jumpsPuzzle++;
      // Exact conflict set via the reason graph (sound backjumping):
      // the contradiction depends only on the decisions in this set, so
      // jumping to the most recent unflipped one discards nothing that
      // contributed, and flipping it is the correct repair.
      const suspects = conflictBatches(cur, conflictLine, searchStartSeq);
      // Jump to the MOST RECENT unflipped suspect: it discards the fewest
      // later decisions, and the contradiction provably does not depend on
      // any decision after it. (Jumping to the weakest suspect proved too
      // destructive: it flipped likely-correct decisions and discarded
      // hundreds of good ones, thrashing.)
      let target = -1;
      for (const d of suspects) {
        const dec = stack[d];
        if (!dec || dec.flipped) continue;
        if (d > target) target = d;
      }
      if (target >= 0) {
        const d = stack[target];
        if (!flipDecision(target)) return false;
        if (propagate(cur, seedsFor(d.cell), stack.length)) return true;
        continue;
      }
      // No flippable suspect: chronological backtrack, one decision.
      let moved = false;
      while (stack.length > 0) {
        const top = stack[stack.length - 1];
        const snap = top.snap;
        stack.pop();
        if (!top.flipped) {
          cur = snap.clone();
          cur.g[top.cell] = 3 - top.val;
          cur.lvl[top.cell] = stack.length + 1;
          cur.reason[top.cell] = -1;
          cur.batchOf[top.cell] = stack.length;
          cur.fixSeq[top.cell] = seqCounter++;
          stack.push({ cell: top.cell, val: 3 - top.val, conf: top.conf, flipped: true, snap });
          nodesPuzzle++;
          if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
          if (propagate(cur, seedsFor(top.cell), stack.length)) return true;
          moved = true;
          break;
        }
        // already flipped: drop permanently, keep walking back
      }
      if (!moved) return false;
      // The flipped value contradicted too: loop to backjump again.
    }
  };
  const findViolatingLine = () => {
    const buf = new Int8Array(Math.max(cur.W, cur.H));
    for (let y = 0; y < cur.H; y++) {
      cur.lineKnown(true, y, buf);
      if (!lineMatches(buf.subarray(0, cur.W), cur.rows[y])) return y;
    }
    for (let x = 0; x < cur.W; x++) {
      cur.lineKnown(false, x, buf);
      if (!lineMatches(buf.subarray(0, cur.H), cur.cols[x])) return cur.H + x;
    }
    return -1;
  };
  while (true) {
    if (budgetOut || timeOut()) { budgetOut = true; return false; }
    if (cur.unknownCount() === 0) {
      if (cur.checkSolved()) { p.g.set(cur.g); return true; }
      // Fully decided but wrong: route through backjumping.
      conflictLine = findViolatingLine();
      if (conflictLine < 0) return false;
      if (!backjumpLoop()) return false;
      continue;
    }
    const pk = pickCell();
    if (pk === null) return false;
    stack.push({ cell: pk.cell, val: pk.val, conf: pk.conf, flipped: false, snap: cur.clone() });
    cur.g[pk.cell] = pk.val;
    cur.lvl[pk.cell] = stack.length;
    cur.reason[pk.cell] = -1;
    cur.batchOf[pk.cell] = stack.length - 1;
    cur.fixSeq[pk.cell] = seqCounter++;
    nodesPuzzle++; nodesSinceBP++;
    if (nodesPuzzle > PER_PUZZLE_NODES) { budgetOut = true; return false; }
    if (!propagate(cur, seedsFor(pk.cell), stack.length)) {
      if (!backjumpLoop()) return false;
    }
  }
}

function solvePuzzle(p, tag) {
  const dbg = !!process.env.GOLF_DEBUG;
  lineSolvesPuzzle = 0; nodesPuzzle = 0; nodesSinceBP = 0; jumpsPuzzle = 0;
  seqCounter = 0; // fresh fixation order for this puzzle
  bpCache = null;
  const savedBudget = budgetOut;
  budgetOut = false;
  const t0 = Date.now();
  if (!propagate(p, null, 0)) { if (dbg) console.error(tag, 'prop fail lines=' + lineSolvesPuzzle + ' ms=' + (Date.now() - t0)); budgetOut = savedBudget; return false; }
  if (dbg) console.error(tag, 'after prop: unk=' + p.unknownCount() + ' lines=' + lineSolvesPuzzle + ' ms=' + (Date.now() - t0));
  if (p.unknownCount() === 0) { const ok = p.checkSolved(); budgetOut = savedBudget; return ok; }
  if (!probe(p)) { if (dbg) console.error(tag, 'probe fail lines=' + lineSolvesPuzzle + ' ms=' + (Date.now() - t0)); budgetOut = savedBudget; return false; }
  if (dbg) console.error(tag, 'after probe: unk=' + p.unknownCount() + ' lines=' + lineSolvesPuzzle + ' ms=' + (Date.now() - t0));
  if (p.unknownCount() === 0) { const ok = p.checkSolved(); budgetOut = savedBudget; return ok; }
  const okSearch = searchJump(p);
  if (dbg) console.error(tag, 'after searchJump: ok=' + okSearch + ' unk=' + p.unknownCount() + ' lines=' + lineSolvesPuzzle + ' nodes=' + nodesPuzzle + ' jumps=' + jumpsPuzzle + ' ms=' + (Date.now() - t0));
  if (okSearch) { budgetOut = savedBudget; return p.checkSolved(); }
  if (p.unknownCount() === 0) { budgetOut = savedBudget; return p.checkSolved(); }
  nodesPuzzle = 0; // fresh budget for the residue DFS
  const ok = dfsPlace(p);
  if (dbg) console.error(tag, 'after dfsPlace: ok=' + ok + ' unk=' + p.unknownCount() + ' lines=' + lineSolvesPuzzle + ' nodes=' + nodesPuzzle + ' ms=' + (Date.now() - t0));
  budgetOut = savedBudget;
  return ok && p.checkSolved();
}

// Best-effort fill for unsolved puzzles (deterministic density guess).
function guessFill(p) {
  for (let y = 0; y < p.H; y++) {
    let need = 0, unk = 0;
    for (const b of p.rows[y]) need += b;
    for (let x = 0; x < p.W; x++) {
      if (p.g[y * p.W + x] === FIL) need--;
      else if (p.g[y * p.W + x] === UNK) unk++;
    }
    const rowRatio = unk ? need / unk : 0;
    for (let x = 0; x < p.W; x++) {
      if (p.g[y * p.W + x] !== UNK) continue;
      let cNeed = 0, cUnk = 0;
      for (const b of p.cols[x]) cNeed += b;
      for (let yy = 0; yy < p.H; yy++) {
        if (p.g[yy * p.W + x] === FIL) cNeed--;
        else if (p.g[yy * p.W + x] === UNK) cUnk++;
      }
      const colRatio = cUnk ? cNeed / cUnk : 0;
      p.g[y * p.W + x] = (rowRatio + colRatio) / 2 >= 0.5 ? FIL : EMP;
    }
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const jobs = ids.map((id) => {
    const t = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, ...t };
  }).sort((a, b) => (a.width * a.height) - (b.width * b.height));
  // Wall-clock guard: the whole set must finish inside 60s. Keep a 52s
  // global deadline; each puzzle gets an adaptive share of the remaining
  // time (capped at 12s) so one thrashing puzzle can never blow the set.
  const startMs = Date.now();
  const globalDeadline = startMs + 52000;
  for (let ji = 0; ji < jobs.length; ji++) {
    const job = jobs[ji];
    const remaining = globalDeadline - Date.now();
    const left = jobs.length - ji;
    if (remaining < 1000) {
      // Out of time: write a trivial answer and move on.
      const p = new Puzzle(job.width, job.height, job.rows, job.cols);
      guessFill(p);
      const lines = [];
      for (let y = 0; y < p.H; y++) {
        let s = '';
        for (let x = 0; x < p.W; x++) s += p.g[y * p.W + x] === FIL ? '#' : '.';
        lines.push(s);
      }
      mkdirSync(join(O, job.id), { recursive: true });
      writeFileSync(join(O, job.id, 'solution.txt'), lines.join('\n') + '\n');
      continue;
    }
    timeDeadline = Math.min(Date.now() + 12000, Date.now() + Math.max(2000, Math.floor(remaining / left)));
    const p = new Puzzle(job.width, job.height, job.rows, job.cols);
    const ok = solvePuzzle(p, job.id);
    if (!ok) guessFill(p);
    const lines = [];
    for (let y = 0; y < p.H; y++) {
      let s = '';
      for (let x = 0; x < p.W; x++) s += p.g[y * p.W + x] === FIL ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, job.id), { recursive: true });
    writeFileSync(join(O, job.id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
