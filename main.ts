// Nonogram solver — written from scratch for the make.fun bounty
// "Build the best nonogram solver" (nonogram-solver-01-run-20261202).
//
// Method: exact line solving by dynamic programming (a prefix table and a
// suffix table over each line's clue, giving every forced cell), propagation
// to a fixed point over all rows and columns, then nested backtracking
// search. The branch cell is picked from the most constrained line using
// placement counts (how many of the line's placements fill each unknown
// cell), and the majority value is tried first. Puzzles the backtracker
// cannot finish go to a second phase: a CDCL solver (DPLL over cell vars
// with the line DP as a theory propagator, watched-literal clause
// propagation, 1-UIP learning, VSIDS branching and restarts). Both phases
// are bounded by budgets counted in work units (line solves), never by the
// clock, so two runs write identical bytes. Unsolved puzzles still get a
// validly formatted answer (best partial grid, unknowns written as empty).
//
// Node 22 runs this file as-is (erasable TypeScript syntax only; no enums,
// no namespaces, no parameter properties). Standard library only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

/** One puzzle's shared search state: work counter, budget, best grid seen. */
interface Ctx {
  work: number;
  budget: number;
  bestGrid: Int8Array | null;
  bestUnknown: number;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const first = lines[0].trim().split(/\s+/);
  const w = Number(first[0]);
  const h = Number(first[1]);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

/** Work budget for one puzzle, in line-solve units, scaled by puzzle size.
 * Calibrated on the practice set: the hardest puzzle the exact search can
 * solve needs ~15,000 units. The CDCL phase below handles the puzzles the
 * exact search cannot finish, so this budget stays lean: the unsolvable
 * big puzzles burn their whole budget and still score 0, so a larger
 * budget would only waste wall time. */
function budgetFor(w: number, h: number): number {
  return 12000 + 300 * (w + h);
}

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';
type SearchStatus = 'solved' | 'fail' | 'budget';

class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  unknown: number;
  ctx: Ctx;

  // Scratch, reused by every line solve / placement count in this instance.
  line: Int8Array;
  forced: Int8Array;
  prefF: Int32Array;
  prefE: Int32Array;
  ok: Uint8Array;
  suf: Uint8Array;
  preC: Float64Array;
  sufC: Float64Array;
  fillC: Float64Array;
  queue: Int32Array;
  inQueue: Uint8Array;
  /** Lines completed by the branch assignment (setCell) that the next
   *  propagate() must check even though they have no unknown cells left.
   *  -1 = none. */
  checkRow: number;
  checkCol: number;

  constructor(p: Puzzle, ctx: Ctx, grid?: Int8Array) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.ctx = ctx;
    const n = p.w * p.h;
    this.grid = grid ?? new Int8Array(n);
    this.rowUnknown = new Int32Array(p.h);
    this.colUnknown = new Int32Array(p.w);
    let unk = 0;
    for (let y = 0; y < p.h; y++) {
      for (let x = 0; x < p.w; x++) {
        if (this.grid[y * p.w + x] === UNKNOWN) {
          this.rowUnknown[y]++;
          this.colUnknown[x]++;
          unk++;
        }
      }
    }
    this.unknown = unk;
    const maxN = Math.max(p.w, p.h, 1);
    let maxK = 1;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    const cells = (maxK + 1) * (maxN + 1);
    this.line = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.prefF = new Int32Array(maxN + 1);
    this.prefE = new Int32Array(maxN + 1);
    this.ok = new Uint8Array(cells);
    this.suf = new Uint8Array(cells);
    this.preC = new Float64Array(cells);
    this.sufC = new Float64Array(cells);
    this.fillC = new Float64Array(maxN);
    this.queue = new Int32Array(p.w + p.h + n + 16);
    this.inQueue = new Uint8Array(p.w + p.h);
    this.checkRow = -1;
    this.checkCol = -1;
  }

  clone(): Solver {
    const c = new Solver(
      { w: this.w, h: this.h, rows: this.rows, cols: this.cols },
      this.ctx,
      this.grid.slice(),
    );
    return c;
  }

  setCell(isRow: boolean, lineIdx: number, pos: number, v: number): void {
    const y = isRow ? lineIdx : pos;
    const x = isRow ? pos : lineIdx;
    this.grid[y * this.w + x] = v;
    this.rowUnknown[y]--;
    this.colUnknown[x]--;
    this.unknown--;
    // If this assignment just completed a line, the next propagate()
    // must still solve that line: a fully determined line can break its
    // clue, and that contradiction must prune this branch now instead
    // of only being caught at the final verify.
    if (this.rowUnknown[y] === 0) this.checkRow = y;
    if (this.colUnknown[x] === 0) this.checkCol = x;
  }

  /** Prefix counts of known-filled / known-empty cells along this.line. */
  private prefixCounts(n: number): void {
    this.prefF[0] = 0;
    this.prefE[0] = 0;
    for (let i = 0; i < n; i++) {
      this.prefF[i + 1] = this.prefF[i] + (this.line[i] === FILLED ? 1 : 0);
      this.prefE[i + 1] = this.prefE[i] + (this.line[i] === EMPTY ? 1 : 0);
    }
  }

  /**
   * Exact line solve. this.line holds the line's cells (UNKNOWN/FILLED/EMPTY).
   * Fills this.forced with the forced value per cell (UNKNOWN where free).
   * Returns false when no placement of the clue fits the known cells.
   */
  lineSolve(clue: number[], n: number): boolean {
    const k = clue.length;
    const s = n + 1;
    const ok = this.ok;
    const suf = this.suf;
    this.prefixCounts(n);
    // ok[j][i]: first j blocks fit in the first i cells, every filled cell
    // in that prefix covered by a block.
    for (let i = 0; i <= n; i++) ok[i] = this.prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * s;
      const prev = (j - 1) * s;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && ok[base + i - 1] === 1 && this.line[i - 1] !== FILLED) v = 1;
        if (v === 0) {
          const st = i - c;
          if (st >= 0 && this.prefE[i] - this.prefE[st] === 0) {
            // A block starting at 0 leaves no room for earlier blocks.
            if (st === 0 && j === 1) v = 1;
            else if (st > 0 && ok[prev + st - 1] === 1 && this.line[st - 1] !== FILLED) v = 1;
          }
        }
        ok[base + i] = v;
      }
    }
    // suf[j][i]: blocks j..k-1 fit in cells [i, n), every filled cell there covered.
    const kbase = k * s;
    for (let i = 0; i <= n; i++) suf[kbase + i] = this.prefF[n] - this.prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const c = clue[j];
      const base = j * s;
      const next = (j + 1) * s;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && suf[base + i + 1] === 1 && this.line[i] !== FILLED) v = 1;
        if (v === 0) {
          const e = i + c;
          if (e <= n && this.prefE[e] - this.prefE[i] === 0) {
            // A block ending at n leaves no room for later blocks.
            if (e === n && j === k - 1) v = 1;
            else if (e < n && suf[next + e + 1] === 1 && this.line[e] !== FILLED) v = 1;
          }
        }
        suf[base + i] = v;
      }
    }
    if (ok[kbase + n] === 0) return false;
    for (let i = 0; i < n; i++) {
      const cell = this.line[i];
      if (cell !== UNKNOWN) {
        this.forced[i] = cell;
        continue;
      }
      let pe = 0;
      for (let j = 0; j <= k; j++) {
        if (ok[j * s + i] === 1 && suf[j * s + i + 1] === 1) {
          pe = 1;
          break;
        }
      }
      if (pe === 0) {
        this.forced[i] = FILLED;
        continue;
      }
      let pf = 0;
      outer: for (let j = 0; j < k; j++) {
        const c = clue[j];
        const sMin = Math.max(0, i - c + 1);
        const sMax = Math.min(i, n - c);
        for (let st = sMin; st <= sMax; st++) {
          const e = st + c;
          if (this.prefE[e] - this.prefE[st] !== 0) continue;
          if (st === 0) {
            if (j !== 0) continue;
          } else if (this.line[st - 1] === FILLED || ok[j * s + st - 1] === 0) continue;
          if (e === n) {
            if (j !== k - 1) continue;
          } else if (this.line[e] === FILLED || suf[(j + 1) * s + e + 1] === 0) continue;
          pf = 1;
          break outer;
        }
      }
      this.forced[i] = pf === 0 ? EMPTY : UNKNOWN;
    }
    return true;
  }

  /**
   * Count the line's placements (capped) and, per unknown cell, how many
   * placements fill it. Fills this.fillC (-1 for known cells) and returns
   * the total placement count.
   */
  countLine(clue: number[], n: number): number {
    const CAP = 1000000000;
    const k = clue.length;
    const s = n + 1;
    const preC = this.preC;
    const sufC = this.sufC;
    this.prefixCounts(n);
    for (let i = 0; i <= n; i++) preC[i] = this.prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * s;
      const prev = (j - 1) * s;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && this.line[i - 1] !== FILLED) v += preC[base + i - 1];
        const st = i - c;
        if (st >= 0 && this.prefE[i] - this.prefE[st] === 0) {
          if (st === 0) {
            if (j === 1) v += 1;
          } else if (this.line[st - 1] !== FILLED) v += preC[prev + st - 1];
        }
        preC[base + i] = v > CAP ? CAP : v;
      }
    }
    const kbase = k * s;
    for (let i = 0; i <= n; i++) sufC[kbase + i] = this.prefF[n] - this.prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const c = clue[j];
      const base = j * s;
      const next = (j + 1) * s;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && this.line[i] !== FILLED) v += sufC[base + i + 1];
        const e = i + c;
        if (e <= n && this.prefE[e] - this.prefE[i] === 0) {
          if (e === n) {
            if (j === k - 1) v += 1;
          } else if (this.line[e] !== FILLED) v += sufC[next + e + 1];
        }
        sufC[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = preC[kbase + n];
    for (let i = 0; i < n; i++) {
      if (this.line[i] !== UNKNOWN) {
        this.fillC[i] = -1;
        continue;
      }
      let f = 0;
      for (let j = 0; j < k; j++) {
        const c = clue[j];
        const sMin = Math.max(0, i - c + 1);
        const sMax = Math.min(i, n - c);
        for (let st = sMin; st <= sMax; st++) {
          const e = st + c;
          if (this.prefE[e] - this.prefE[st] !== 0) continue;
          let a = 1;
          if (st === 0) {
            if (j !== 0) continue;
          } else {
            if (this.line[st - 1] === FILLED) continue;
            a = preC[j * s + st - 1];
          }
          let b = 1;
          if (e === n) {
            if (j !== k - 1) continue;
          } else {
            if (this.line[e] === FILLED) continue;
            b = sufC[(j + 1) * s + e + 1];
          }
          let prod = a * b;
          if (prod > CAP) prod = CAP;
          f += prod;
          if (f > CAP) f = CAP;
        }
      }
      this.fillC[i] = f;
    }
    return total;
  }

  /** Run the line solver over rows and columns until nothing changes. */
  propagate(): PropStatus {
    const q = this.queue;
    const inQ = this.inQueue;
    inQ.fill(0);
    let qh = 0;
    let qt = 0;
    for (let y = 0; y < this.h; y++) {
      if (this.rowUnknown[y] > 0) {
        q[qt++] = y;
        inQ[y] = 1;
      }
    }
    for (let x = 0; x < this.w; x++) {
      if (this.colUnknown[x] > 0) {
        q[qt++] = this.h + x;
        inQ[this.h + x] = 1;
      }
    }
    // Lines completed by the branch assignment: check them even though
    // they have no unknown cells left (they may contradict their clue).
    if (this.checkRow >= 0 && inQ[this.checkRow] === 0) {
      q[qt++] = this.checkRow;
      inQ[this.checkRow] = 1;
    }
    if (this.checkCol >= 0) {
      const cid = this.h + this.checkCol;
      if (inQ[cid] === 0) {
        q[qt++] = cid;
        inQ[cid] = 1;
      }
    }
    while (qh < qt) {
      if (this.ctx.work >= this.ctx.budget) return 'budget';
      const id = q[qh++];
      inQ[id] = 0;
      const isRow = id < this.h;
      const idx = isRow ? id : id - this.h;
      // A line with no unknown cells is still solved here: it may
      // contradict its clue (a fully determined line that breaks the clue
      // must prune the branch now, not only at the final verify).
      const clue = isRow ? this.rows[idx] : this.cols[idx];
      const n = isRow ? this.w : this.h;
      if (isRow) {
        const base = idx * this.w;
        for (let i = 0; i < n; i++) this.line[i] = this.grid[base + i];
      } else {
        for (let i = 0; i < n; i++) this.line[i] = this.grid[i * this.w + idx];
      }
      this.ctx.work++;
      if (!this.lineSolve(clue, n)) return 'contradiction';
      for (let i = 0; i < n; i++) {
        if (this.line[i] !== UNKNOWN) continue;
        const f = this.forced[i];
        if (f === UNKNOWN) continue;
        if (isRow) {
          const y = idx;
          const x = i;
          this.grid[y * this.w + x] = f;
          this.rowUnknown[y]--;
          this.colUnknown[x]--;
          this.unknown--;
          const cid = this.h + x;
          // Enqueue even when the column just became fully determined, so
          // its consistency with its clue is checked (see the note above).
          if (inQ[cid] === 0) {
            q[qt++] = cid;
            inQ[cid] = 1;
          }
        } else {
          const x = idx;
          const y = i;
          this.grid[y * this.w + x] = f;
          this.rowUnknown[y]--;
          this.colUnknown[x]--;
          this.unknown--;
          if (inQ[y] === 0) {
            q[qt++] = y;
            inQ[y] = 1;
          }
        }
      }
    }
    return this.unknown === 0 ? 'solved' : 'stuck';
  }

  noteBest(): void {
    if (this.unknown < this.ctx.bestUnknown) {
      this.ctx.bestUnknown = this.unknown;
      this.ctx.bestGrid = this.grid.slice();
    }
  }

  verify(): boolean {
    // Every row's and column's blocks must match its clue exactly.
    for (let y = 0; y < this.h; y++) {
      if (!lineMatches(this.grid, y * this.w, 1, this.w, this.rows[y])) return false;
    }
    for (let x = 0; x < this.w; x++) {
      if (!lineMatches(this.grid, x, this.w, this.h, this.cols[x])) return false;
    }
    return true;
  }

  search(): SearchStatus {
    const st = this.propagate();
    if (st === 'contradiction') return 'fail';
    if (st === 'budget') return 'budget';
    if (st === 'solved') return this.verify() ? 'solved' : 'fail';
    if (this.ctx.work >= this.ctx.budget) {
      this.noteBest();
      return 'budget';
    }
    this.noteBest();
    // Branch on the line with the fewest unknown cells (first on a tie).
    let bestLine = -1;
    let bestUnk = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < this.h; y++) {
      const u = this.rowUnknown[y];
      if (u > 0 && u < bestUnk) {
        bestUnk = u;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < this.w; x++) {
      const u = this.colUnknown[x];
      if (u > 0 && u < bestUnk) {
        bestUnk = u;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return 'fail';
    const n = bestIsRow ? this.w : this.h;
    const clue = bestIsRow ? this.rows[bestLine] : this.cols[bestLine];
    if (bestIsRow) {
      const base = bestLine * this.w;
      for (let i = 0; i < n; i++) this.line[i] = this.grid[base + i];
    } else {
      for (let i = 0; i < n; i++) this.line[i] = this.grid[i * this.w + bestLine];
    }
    this.ctx.work += 2;
    const total = this.countLine(clue, n);
    // Most decisive unknown cell: the fewest placements disagree with the
    // majority value. Try the majority value first.
    let cell = -1;
    let cellScore = Infinity;
    let cellFill = 0;
    for (let i = 0; i < n; i++) {
      if (this.line[i] !== UNKNOWN) continue;
      const f = this.fillC[i];
      const score = Math.min(f, total - f);
      if (score < cellScore) {
        cellScore = score;
        cell = i;
        cellFill = f;
      }
    }
    if (cell < 0) return 'fail';
    const order = cellFill * 2 >= total ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      if (this.ctx.work >= this.ctx.budget) return 'budget';
      const child = this.clone();
      child.setCell(bestIsRow, bestLine, cell, v);
      const r = child.search();
      if (r === 'solved') {
        this.grid.set(child.grid);
        return 'solved';
      }
      if (r === 'budget') return 'budget';
    }
    return 'fail';
  }
}

/** Do the blocks of one line (offset, stride, length) equal the clue? */
function lineMatches(grid: Int8Array, off: number, stride: number, n: number, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[off + i * stride] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}


// ---- CDCL phase (DPLL over cell vars + line-DP theory propagator) ----
// Second-phase solver for puzzles the exact backtracker cannot finish
// within its budget. Architecture: DPLL over cell variables with a lazy
// clause generation theory propagator (the exact line DP). The SAT core
// does watched-literal unit propagation over learned clauses, 1-UIP
// conflict analysis, VSIDS branching, phase saving and geometric
// restarts; the theory explains every forced cell with a short reason
// clause (assigned cells in a window around the cell, verified by
// re-solving the line) and minimises conflict clauses by deletion.
// All code is fresh and ours. Deterministic: the only budget is a count
// of line solves, never the clock, so two runs write identical bytes.

/** Shared deterministic work budget for the CDCL phase (line solves).
 *  `used` accumulates across every puzzle in a run; `limit` is the total
 *  the CDCL may spend. Exceeding it throws CdclBudgetError.
 *  Limit 1,500,000 (cut from 2,000,000 after measuring): across 7 sets
 *  (70 puzzles) the hardest successful CDCL solve used 959,425 line
 *  solves and the hardest combined set use was 537,638, so 1.5M keeps
 *  56% headroom over any observed solve; the 500k above it never bought
 *  a point, it only burned wall (~28 s) on a puzzle the CDCL could not
 *  solve. At ~72k line solves/s, 1.5M caps the worst CDCL burn at ~21 s
 *  (worst observed set wall ~27 s vs ~34 s before), protecting the
 *  60 s wall, past which the whole run scores 0. */
interface CdclWork {
  used: number;
  limit: number;
}
const cdclWork: CdclWork = { used: 0, limit: 1500000 };
class CdclBudgetError extends Error {}

function litVal(assign: Int8Array, lit: number): number {
  // 1 = true, -1 = false, 0 = unassigned
  const a = assign[lit >> 1];
  if (a === 0) return 0;
  const isFilledLit = (lit & 1) === 0;
  if (isFilledLit) return a === FILLED ? 1 : -1;
  return a === EMPTY ? 1 : -1;
}

/** Exact line solver (DP over a clue), operating on a scratch line array.
 *  lineSolve fills `forced` and returns false when no placement fits.
 *  countLine is not needed here. */
class LineDP {
  line: Int8Array;
  forced: Int8Array;
  prefF: Int32Array;
  prefE: Int32Array;
  ok: Uint8Array;
  suf: Uint8Array;
  diff: Int32Array;
  constructor(maxN: number, maxK: number) {
    this.line = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.prefF = new Int32Array(maxN + 1);
    this.prefE = new Int32Array(maxN + 1);
    const cells = (maxK + 1) * (maxN + 1);
    this.ok = new Uint8Array(cells);
    this.suf = new Uint8Array(cells);
    this.diff = new Int32Array(maxN + 1);
  }
  private prefixCounts(n: number): void {
    this.prefF[0] = 0;
    this.prefE[0] = 0;
    for (let i = 0; i < n; i++) {
      this.prefF[i + 1] = this.prefF[i] + (this.line[i] === FILLED ? 1 : 0);
      this.prefE[i + 1] = this.prefE[i] + (this.line[i] === EMPTY ? 1 : 0);
    }
  }
  lineSolve(clue: number[], n: number): boolean {
    if (++cdclWork.used > cdclWork.limit) throw new CdclBudgetError();
    const k = clue.length;
    const s = n + 1;
    const ok = this.ok;
    const suf = this.suf;
    this.prefixCounts(n);
    for (let i = 0; i <= n; i++) ok[i] = this.prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * s;
      const prev = (j - 1) * s;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && ok[base + i - 1] === 1 && this.line[i - 1] !== FILLED) v = 1;
        if (v === 0) {
          const st = i - c;
          if (st >= 0 && this.prefE[i] - this.prefE[st] === 0) {
            if (st === 0 && j === 1) v = 1;
            else if (st > 0 && ok[prev + st - 1] === 1 && this.line[st - 1] !== FILLED) v = 1;
          }
        }
        ok[base + i] = v;
      }
    }
    const kbase = k * s;
    for (let i = 0; i <= n; i++) suf[kbase + i] = this.prefF[n] - this.prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const c = clue[j];
      const base = j * s;
      const next = (j + 1) * s;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && suf[base + i + 1] === 1 && this.line[i] !== FILLED) v = 1;
        if (v === 0) {
          const e = i + c;
          if (e <= n && this.prefE[e] - this.prefE[i] === 0) {
            if (e === n && j === k - 1) v = 1;
            else if (e < n && suf[next + e + 1] === 1 && this.line[e] !== FILLED) v = 1;
          }
        }
        suf[base + i] = v;
      }
    }
    if (ok[kbase + n] === 0) return false;
    // canBeFilled via a difference array: for each block j and each valid
    // start st, mark [st, st+c). A prefix sum then gives, per cell, whether
    // any block can cover it in some valid placement. (Same validity
    // conditions as the per-cell check it replaces.)
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const c = clue[j];
      const jbase = j * s;
      const nextBase = (j + 1) * s;
      for (let st = 0; st + c <= n; st++) {
        const e = st + c;
        if (this.prefE[e] - this.prefE[st] !== 0) continue;
        if (st === 0) {
          if (j !== 0) continue;
        } else if (this.line[st - 1] === FILLED || ok[jbase + st - 1] === 0) continue;
        if (e === n) {
          if (j !== k - 1) continue;
        } else if (this.line[e] === FILLED || suf[nextBase + e + 1] === 0) continue;
        diff[st]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let i = 0; i < n; i++) {
      const cell = this.line[i];
      if (cell !== UNKNOWN) {
        this.forced[i] = cell;
        run += diff[i];
        continue;
      }
      let pe = 0;
      for (let j = 0; j <= k; j++) {
        if (ok[j * s + i] === 1 && suf[j * s + i + 1] === 1) {
          pe = 1;
          break;
        }
      }
      if (pe === 0) {
        this.forced[i] = FILLED;
        run += diff[i];
        continue;
      }
      run += diff[i];
      this.forced[i] = run > 0 ? UNKNOWN : EMPTY;
    }
    return true;
  }
}

/** The CDCL core. A Theory supplies the domain propagator. */
interface Theory {
  onAssign(lit: number): void;
  onUnassign(lit: number): void;
  /** Run the theory propagator to a fixpoint. Assigns forced literals via
   *  core.assignLit and returns a conflict clause (all literals false) or
   *  null when no conflict. */
  propagate(core: CdclSolver): number[] | null;
  /** Branching hint: preferred literal for an unassigned var, or -1. */
  branchHint(core: CdclSolver, v: number): number;
  /** Variable choice when VSIDS has no signal (all activities 0), or -1. */
  pickVar(core: CdclSolver): number;
  /** Full-grid check, used when the trail is complete: true iff every
   *  row and column satisfies its clue. */
  verifyFull(): boolean;
}

class CdclSolver {
  nVars: number;
  assign: Int8Array;
  level: Int32Array;
  reason: Array<number[] | null>;
  phase: Int8Array; // last value per var (FILLED/EMPTY), 0 = none
  trail: number[];
  trailLim: number[];
  /** Trail length after the initial root-level theory propagation. Root
   *  assignments (deductions forced by the puzzle itself) must survive a
   *  backjump to level 0: they are not decisions and no learned clause
   *  can re-derive them, so wiping them would leave the theory state
   *  inconsistent with the retained clauses. */
  rootTrailEnd: number;
  qhead: number;
  learnt: Array<number[] | null>;
  watchers: number[][];
  activity: Float64Array;
  varInc: number;
  seen: Uint8Array;
  theory: Theory;
  decisions: number;
  conflicts: number;
  propagations: number;
  restartsDone: number;
  nextRestart: number;
  restartBase: number;
  maxLearnt: number;
  stats: { learntAdded: number };

  constructor(nVars: number, theory: Theory) {
    this.nVars = nVars;
    this.assign = new Int8Array(nVars);
    this.level = new Int32Array(nVars);
    this.reason = new Array(nVars).fill(null);
    this.phase = new Int8Array(nVars);
    this.trail = [];
    this.trailLim = [];
    this.rootTrailEnd = 0;
    this.qhead = 0;
    this.learnt = [];
    // watchers[lit] = indices of learnt clauses watching `lit`
    this.watchers = Array.from({ length: nVars * 2 }, () => []);
    this.activity = new Float64Array(nVars);
    this.varInc = 1;
    this.seen = new Uint8Array(nVars);
    this.theory = theory;
    this.decisions = 0;
    this.conflicts = 0;
    this.propagations = 0;
    this.restartsDone = 0;
    this.nextRestart = 100;
    this.restartBase = 100;
    this.maxLearnt = 20000;
    this.stats = { learntAdded: 0 };
  }

  curLevel(): number {
    return this.trailLim.length;
  }

  assignLit(lit: number, reason: number[] | null): void {
    const v = lit >> 1;
    this.assign[v] = (lit & 1) === 0 ? FILLED : EMPTY;
    this.level[v] = this.curLevel();
    this.reason[v] = reason;
    this.phase[v] = this.assign[v];
    this.trail.push(lit);
    this.theory.onAssign(lit);
  }

  /** Backjump: unassign everything above `level` (trailLim[level] onward).
   *  At level 0 keep the root assignments (trail up to rootTrailEnd):
   *  they are deductions forced by the puzzle, not decisions. */
  unassignTo(level: number): void {
    const target = level === 0 ? this.rootTrailEnd : this.trailLim[level];
    while (this.trail.length > target) {
      const lit = this.trail.pop();
      const v = lit >> 1;
      this.assign[v] = 0;
      this.level[v] = 0;
      this.reason[v] = null;
      this.theory.onUnassign(lit);
    }
    this.trailLim.length = level;
    if (this.qhead > this.trail.length) this.qhead = this.trail.length;
  }

  private bumpActivity(v: number): void {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
  }

  /** Unit-propagate learned clauses with watched literals. When a trail
   *  literal is assigned, its negation becomes false; only clauses
   *  watching that negation are examined. Returns a falsified clause. */
  private propagateClauses(): number[] | null {
    while (this.qhead < this.trail.length) {
      const assignedLit = this.trail[this.qhead++];
      const falseLit = assignedLit ^ 1;
      const list = this.watchers[falseLit];
      let i = 0;
      while (i < list.length) {
        const ci = list[i];
        const cl = this.learnt[ci];
        if (cl === null) {
          // Deleted clause: drop it from this watch list.
          list[i] = list[list.length - 1];
          list.pop();
          continue;
        }
        this.propagations++;
        // The two watched literals are cl[0] and cl[1] (kept at the front).
        // falseLit is one of them; find the other.
        let other = cl[0] === falseLit ? cl[1] : cl[0];
        const otherVal = litVal(this.assign, other);
        if (otherVal === 1) { i++; continue; } // clause satisfied
        // Try to find a replacement literal to watch (not false).
        let replacement = -1;
        for (let j = 2; j < cl.length; j++) {
          if (litVal(this.assign, cl[j]) !== -1) { replacement = j; break; }
        }
        if (replacement >= 0) {
          // Move the watch from falseLit to cl[replacement]: swap it into
          // the watched slot, and move the clause to that literal's list.
          const repLit = cl[replacement];
          if (cl[0] === falseLit) cl[0] = repLit; else cl[1] = repLit;
          cl[replacement] = falseLit;
          this.watchers[repLit].push(ci);
          list[i] = list[list.length - 1];
          list.pop();
          continue;
        }
        if (otherVal === 0) {
          // Unit: force the other watched literal.
          this.assignLit(other, cl);
          i++;
          continue;
        }
        // Both watched literals false and no replacement: conflict.
        return cl;
      }
    }
    return null;
  }

  /** Full propagation: learned clauses + theory, to a fixpoint. */
  propagate(): number[] | null {
    while (true) {
      const confl = this.propagateClauses();
      if (confl !== null) return confl;
      const before = this.trail.length;
      const tconfl = this.theory.propagate(this);
      if (tconfl !== null) return tconfl;
      if (this.trail.length === before && this.qhead >= this.trail.length) return null;
    }
  }

  private analyze(confl: number[]): { learnt: number[]; backLevel: number; rootConflict: boolean } {
    const learnt: number[] = [];
    let pathC = 0;
    let index = this.trail.length - 1;
    let p = -1;
    let c: number[] | null = confl;
    const curLevel = this.curLevel();
    while (true) {
      for (let i = 0; i < c.length; i++) {
        const q = c[i];
        // Only FALSE literals belong in the resolvent. A reason clause
        // contains one TRUE literal (the literal it implies); skipping it
        // is what keeps the 1-UIP resolution correct. Without this, the
        // implied literal is re-marked and the learnt clause is corrupted.
        if (litVal(this.assign, q) === 1) continue;
        const v = q >> 1;
        if (this.level[v] === 0) continue;
        if (this.seen[v] === 0) {
          this.seen[v] = 1;
          this.bumpActivity(v);
          if (this.level[v] === curLevel) pathC++;
          else learnt.push(q);
        }
      }
      while (index >= 0 && this.seen[this.trail[index] >> 1] === 0) index--;
      if (index < 0) break;
      p = this.trail[index];
      const pv = p >> 1;
      const r = this.reason[pv];
      this.seen[pv] = 0;
      pathC--;
      index--;
      if (pathC === 0) break;
      if (r === null) break; // decision literal: it is the UIP
      c = r;
    }
    // No literal of the conflict is at a decision level above 0: the
    // conflict is already forced at level 0 (a root conflict), so there
    // is no UIP to learn. Report it instead of building a clause from
    // p = -1, which would make the invalid literal -2.
    if (p < 0) {
      for (const q of learnt) this.seen[q >> 1] = 0;
      return { learnt: [], backLevel: 0, rootConflict: true };
    }
    const learntClause = [p ^ 1, ...learnt];
    let backLevel = 0;
    for (const q of learnt) {
      const lv = this.level[q >> 1];
      if (lv > backLevel) backLevel = lv;
    }
    for (const q of learnt) this.seen[q >> 1] = 0;
    if (p >= 0) this.seen[p >> 1] = 0;
    return { learnt: learntClause, backLevel, rootConflict: false };
  }

  private addLearnt(cl: number[]): void {
    if (cl.length < 2) return; // unit clauses are asserted directly, not stored
    if (this.learnt.length >= this.maxLearnt) this.reduceDB();
    const idx = this.learnt.length;
    this.learnt.push(cl);
    this.stats.learntAdded++;
    // Watch the first two literals (kept at cl[0], cl[1]).
    this.watchers[cl[0]].push(idx);
    this.watchers[cl[1]].push(idx);
  }

  /** Halve the learnt-clause database, keeping the shortest clauses
   *  (short clauses propagate most). Deleted clauses are nulled and
   *  lazily dropped from watch lists. */
  private reduceDB(): void {
    const keep = Math.floor(this.maxLearnt / 2);
    const idxs: number[] = [];
    for (let i = 0; i < this.learnt.length; i++) if (this.learnt[i] !== null) idxs.push(i);
    if (idxs.length <= keep) return;
    idxs.sort((a, b) => this.learnt[a].length - this.learnt[b].length);
    const keepSet = new Set(idxs.slice(0, keep));
    for (let i = 0; i < this.learnt.length; i++) {
      if (this.learnt[i] !== null && !keepSet.has(i)) this.learnt[i] = null;
    }
    // Compact: rebuild the array and remap watcher indices.
    const remap = new Map<number, number>();
    const compact: Array<number[] | null> = [];
    for (let i = 0; i < this.learnt.length; i++) {
      if (this.learnt[i] !== null) {
        remap.set(i, compact.length);
        compact.push(this.learnt[i]);
      }
    }
    this.learnt = compact;
    for (let l = 0; l < this.watchers.length; l++) {
      const wl = this.watchers[l];
      let w = 0;
      for (let i = 0; i < wl.length; i++) {
        const ni = remap.get(wl[i]);
        if (ni !== undefined) wl[w++] = ni;
      }
      wl.length = w;
    }
    this.maxLearnt = Math.max(keep * 2, 4000);
  }

  private pickBranch(): number {
    // VSIDS: highest activity unassigned var.
    let best = -1;
    let bestAct = 0;
    for (let v = 0; v < this.nVars; v++) {
      if (this.assign[v] !== 0) continue;
      const a = this.activity[v];
      if (a > bestAct) {
        bestAct = a;
        best = v;
      }
    }
    if (best >= 0) return best;
    // No conflict signal yet: let the theory choose (line-DP heuristic).
    const tv = this.theory.pickVar(this);
    if (tv >= 0) return tv;
    for (let v = 0; v < this.nVars; v++) if (this.assign[v] === 0) return v;
    return -1;
  }

  private restartDue(): boolean {
    return this.conflicts >= this.nextRestart;
  }

  solve(): boolean {
    // Root propagation (level 0).
    let confl = this.propagate();
    if (confl !== null) return false; // UNSAT at level 0
    // Everything on the trail now is a root deduction: remember the
    // boundary so later backjumps to level 0 preserve it.
    this.rootTrailEnd = this.trail.length;
    while (true) {
      if (this.trail.length === this.nVars) {
        // All assigned: SAT only if every line actually satisfies its
        // clue. Propagation alone does not guarantee this (a line can
        // reach a full assignment without being re-checked), so verify
        // explicitly. An inconsistent full assignment is not a solution:
        // report UNSAT rather than accept a grid the final check in
        // solvePuzzle would reject anyway.
        if (!this.theory.verifyFull()) return false;
        return true;
      }
      if (this.restartDue()) {
        this.unassignTo(0);
        this.restartsDone++;
        this.nextRestart = Math.floor(this.nextRestart * 1.5) + 1;
        confl = this.propagate();
        if (confl !== null) return false;
        continue;
      }
      // Branch.
      const v = this.pickBranch();
      if (v < 0) return true;
      let lit = this.phase[v] !== 0 ? (v * 2 + (this.phase[v] === EMPTY ? 1 : 0)) : -1;
      if (lit < 0) lit = this.theory.branchHint(this, v);
      if (lit < 0) lit = v * 2; // default: FILLED
      this.trailLim.push(this.trail.length);
      this.decisions++;
      this.assignLit(lit, null);
      // Propagate + handle conflicts.
      while (true) {
        confl = this.propagate();
        if (confl === null) break;
        this.conflicts++;
        if (this.curLevel() === 0) return false;
        const { learnt, backLevel, rootConflict } = this.analyze(confl);
        if (rootConflict) return false; // conflict forced at level 0: UNSAT
        this.varInc *= 1 / 0.95; // decay activities (MiniSat-style: varInc /= 0.95)
        this.unassignTo(backLevel);
        this.addLearnt(learnt);
        // Assert the learnt clause's UIP literal immediately.
        this.assignLit(learnt[0], learnt);
      }
    }
  }
}

/** Count placements (capped) + per-cell fill counts. Reuses LineDP scratch. */
interface LineDPWithCount extends LineDP {
  preC: Float64Array;
  sufC: Float64Array;
  fillC: Float64Array;
}
function attachCount(dp: LineDP, maxN: number, maxK: number): LineDPWithCount {
  const d = dp;
  const cells = (maxK + 1) * (maxN + 1);
  d.preC = new Float64Array(cells);
  d.sufC = new Float64Array(cells);
  d.fillC = new Float64Array(maxN);
  return d;
}
function countLine(dp: LineDPWithCount, clue: number[], n: number): number {
  if ((cdclWork.used += 2) > cdclWork.limit) throw new CdclBudgetError();
  const CAP = 1000000000;
  const k = clue.length;
  const s = n + 1;
  const preC = dp.preC;
  const sufC = dp.sufC;
  dp.prefixCounts(n);
  for (let i = 0; i <= n; i++) preC[i] = dp.prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const c = clue[j - 1];
    const base = j * s;
    const prev = (j - 1) * s;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && dp.line[i - 1] !== FILLED) v += preC[base + i - 1];
      const st = i - c;
      if (st >= 0 && dp.prefE[i] - dp.prefE[st] === 0) {
        if (st === 0) {
          if (j === 1) v += 1;
        } else if (dp.line[st - 1] !== FILLED) v += preC[prev + st - 1];
      }
      preC[base + i] = v > CAP ? CAP : v;
    }
  }
  const kbase = k * s;
  for (let i = 0; i <= n; i++) sufC[kbase + i] = dp.prefF[n] - dp.prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const c = clue[j];
    const base = j * s;
    const next = (j + 1) * s;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && dp.line[i] !== FILLED) v += sufC[base + i + 1];
      const e = i + c;
      if (e <= n && dp.prefE[e] - dp.prefE[i] === 0) {
        if (e === n) {
          if (j === k - 1) v += 1;
        } else if (dp.line[e] !== FILLED) v += sufC[next + e + 1];
      }
      sufC[base + i] = v > CAP ? CAP : v;
    }
  }
  const total = preC[kbase + n];
  for (let i = 0; i < n; i++) {
    if (dp.line[i] !== UNKNOWN) {
      dp.fillC[i] = -1;
      continue;
    }
    let f = 0;
    for (let j = 0; j < k; j++) {
      const c = clue[j];
      const sMin = Math.max(0, i - c + 1);
      const sMax = Math.min(i, n - c);
      for (let st = sMin; st <= sMax; st++) {
        const e = st + c;
        if (dp.prefE[e] - dp.prefE[st] !== 0) continue;
        let a = 1;
        if (st === 0) {
          if (j !== 0) continue;
        } else {
          if (dp.line[st - 1] === FILLED) continue;
          a = preC[j * s + st - 1];
        }
        let b = 1;
        if (e === n) {
          if (j !== k - 1) continue;
        } else {
          if (dp.line[e] === FILLED) continue;
          b = sufC[(j + 1) * s + e + 1];
        }
        let prod = a * b;
        if (prod > CAP) prod = CAP;
        f += prod;
        if (f > CAP) f = CAP;
      }
    }
    dp.fillC[i] = f;
  }
  return total;
}

class CdclNonogramTheory implements Theory {
  p: Puzzle;
  w: number;
  h: number;
  grid: Int8Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  dp: LineDPWithCount;
  dpVerify: LineDP;
  queue: Int32Array;
  qcap: number;
  qh: number;
  qt: number;
  inQueue: Uint8Array;
  reasonScratch: number[];
  lineSolvedAt: Int32Array;
  cacheValid: boolean;

  constructor(p: Puzzle) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.grid = new Int8Array(p.w * p.h);
    this.rowUnknown = new Int32Array(p.h).fill(p.w);
    this.colUnknown = new Int32Array(p.w).fill(p.h);
    const maxN = Math.max(p.w, p.h, 1);
    let maxK = 1;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.dp = attachCount(new LineDP(maxN, maxK), maxN, maxK);
    this.dpVerify = new LineDP(maxN, maxK);
    this.qcap = p.w + p.h + 16;
    this.queue = new Int32Array(this.qcap);
    this.inQueue = new Uint8Array(p.w + p.h);
    this.lineSolvedAt = new Int32Array(p.w + p.h).fill(-1);
    this.cacheValid = true;
    this.qh = 0;
    this.qt = 0;
    for (let y = 0; y < p.h; y++) this.enqueue(y);
    for (let x = 0; x < p.w; x++) this.enqueue(p.h + x);
    this.reasonScratch = [];
  }

  private enqueue(id: number): void {
    if (this.inQueue[id] === 0) {
      // Circular buffer: at most w+h lines can be pending at once
      // (dedup via inQueue), and qcap = w+h+16, so no overwrite.
      this.queue[this.qt % this.qcap] = id;
      this.qt++;
      this.inQueue[id] = 1;
    }
  }

  onAssign(lit: number): void {
    const v = lit >> 1;
    const val = (lit & 1) === 0 ? FILLED : EMPTY;
    const y = Math.floor(v / this.w);
    const x = v % this.w;
    this.grid[v] = val;
    this.rowUnknown[y]--;
    this.colUnknown[x]--;
    this.enqueue(y);
    this.enqueue(this.h + x);
  }

  onUnassign(lit: number): void {
    const v = lit >> 1;
    const y = Math.floor(v / this.w);
    const x = v % this.w;
    this.grid[v] = UNKNOWN;
    this.rowUnknown[y]++;
    this.colUnknown[x]++;
    this.cacheValid = false;
    // Mirror onAssign: both affected lines must be re-solved, or their
    // deductions (and contradictions) stay invisible to the propagator
    // after a backjump. Clearing the cache alone does not schedule them.
    this.enqueue(y);
    this.enqueue(this.h + x);
  }

  /** Collect the TRUE literals of the assigned cells in a line. */
  private lineAssignedLits(isRow: boolean, idx: number, out: number[]): number[] {
    out.length = 0;
    if (isRow) {
      const base = idx * this.w;
      for (let i = 0; i < this.w; i++) {
        const g = this.grid[base + i];
        if (g !== UNKNOWN) out.push((base + i) * 2 + (g === EMPTY ? 1 : 0));
      }
    } else {
      for (let i = 0; i < this.h; i++) {
        const g = this.grid[i * this.w + idx];
        if (g !== UNKNOWN) out.push((i * this.w + idx) * 2 + (g === EMPTY ? 1 : 0));
      }
    }
    return out;
  }

  /** Short reason for a forced cell: assigned cells in the line within a
   *  window around the cell, VERIFIED by re-solving the line with only
   *  those cells assigned (1 extra line solve). Falls back to all assigned
   *  cells in the line when the window does not force the cell. */
  private shortReason(isRow: boolean, idx: number, pos: number, forcedVal: number, out: number[]): number[] {
    const n = isRow ? this.w : this.h;
    const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
    let maxBlock = 1;
    for (const c of clue) if (c > maxBlock) maxBlock = c;
    const W = maxBlock + 3;
    const lo = Math.max(0, pos - W);
    const hi = Math.min(n - 1, pos + W);
    // Collect the window's assigned cells (as TRUE literals).
    const win: number[] = [];
    for (let i = lo; i <= hi; i++) {
      const g = isRow ? this.grid[idx * this.w + i] : this.grid[i * this.w + idx];
      if (g !== UNKNOWN) {
        const cellIdx = isRow ? idx * this.w + i : i * this.w + idx;
        win.push(cellIdx * 2 + (g === EMPTY ? 1 : 0));
      }
    }
    // Verify: solve the line with ONLY the window cells assigned.
    const dv = this.dpVerify;
    for (let i = 0; i < n; i++) dv.line[i] = UNKNOWN;
    for (const lit of win) {
      const cellIdx = lit >> 1;
      const p = isRow ? cellIdx % this.w : Math.floor(cellIdx / this.w);
      dv.line[p] = (lit & 1) === 0 ? FILLED : EMPTY;
    }
    if (dv.lineSolve(clue, n) && dv.forced[pos] === forcedVal) {
      out.length = 0;
      for (const lit of win) out.push(lit);
      return out;
    }
    // Fallback: all assigned cells in the line.
    return this.lineAssignedLits(isRow, idx, out);
  }

  /** Minimal conflict set for an infeasible line, by deletion: start with
   *  all assigned cells, drop each one while the line stays infeasible. */
  private minimizeConflict(isRow: boolean, idx: number): number[] {
    const n = isRow ? this.w : this.h;
    const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
    const cells = this.lineAssignedLits(isRow, idx, this.reasonScratch);
    // cells: TRUE literals of assigned cells. Work on a copy (positions).
    const posList: number[] = [];
    for (const lit of cells) {
      const cellIdx = lit >> 1;
      posList.push(isRow ? cellIdx % this.w : Math.floor(cellIdx / this.w));
    }
    const dv = this.dpVerify;
    const kept: number[] = [];
    for (let k = 0; k < posList.length; k++) {
      // Try dropping posList[k]: rebuild the line with the kept cells so
      // far plus the remaining (not yet decided) cells, minus posList[k].
      for (let i = 0; i < n; i++) dv.line[i] = UNKNOWN;
      for (const p of kept) {
        const g = isRow ? this.grid[idx * this.w + p] : this.grid[p * this.w + idx];
        dv.line[p] = g;
      }
      for (let j = k + 1; j < posList.length; j++) {
        const p = posList[j];
        const g = isRow ? this.grid[idx * this.w + p] : this.grid[p * this.w + idx];
        dv.line[p] = g;
      }
      if (!dv.lineSolve(clue, n)) {
        // Still infeasible without posList[k]: drop it.
        continue;
      }
      kept.push(posList[k]);
    }
    const out: number[] = [];
    for (const p of kept) {
      const cellIdx = isRow ? idx * this.w + p : p * this.w + idx;
      const g = this.grid[cellIdx];
      out.push(cellIdx * 2 + (g === EMPTY ? 1 : 0));
    }
    return out;
  }

  propagate(core: CdclSolver): number[] | null {
    const dp = this.dp;
    if (!this.cacheValid) {
      this.lineSolvedAt.fill(-1);
      this.cacheValid = true;
    }
    while (this.qh < this.qt) {
      const id = this.queue[this.qh % this.qcap];
      this.qh++;
      this.inQueue[id] = 0;
      const isRow = id < this.h;
      const idx = isRow ? id : id - this.h;
      const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
      const n = isRow ? this.w : this.h;
      // Skip re-solving a line whose assignment count is unchanged since
      // its last solve (nothing new to learn from it).
      const assigned = n - (isRow ? this.rowUnknown[idx] : this.colUnknown[idx]);
      if (this.lineSolvedAt[id] === assigned) continue;
      this.lineSolvedAt[id] = assigned;
      if (isRow) {
        const base = idx * this.w;
        for (let i = 0; i < n; i++) dp.line[i] = this.grid[base + i];
      } else {
        for (let i = 0; i < n; i++) dp.line[i] = this.grid[i * this.w + idx];
      }
      if (!dp.lineSolve(clue, n)) {
        // Conflict: a minimal subset of the line's assigned cells.
        const lits = this.minimizeConflict(isRow, idx);
        return lits.map(l => l ^ 1);
      }
      for (let i = 0; i < n; i++) {
        if (dp.line[i] !== UNKNOWN) continue;
        const f = dp.forced[i];
        if (f === UNKNOWN) continue;
        // Reason: short (window, verified) or full line assignment.
        const lits = this.shortReason(isRow, idx, i, f, this.reasonScratch);
        const cellIdx = isRow ? idx * this.w + i : i * this.w + idx;
        const forcedLit = cellIdx * 2 + (f === EMPTY ? 1 : 0);
        const reason = lits.map(l => l ^ 1);
        reason.push(forcedLit);
        core.assignLit(forcedLit, reason);
      }
    }
    return null;
  }

  /** Full-grid check, used when the trail is complete: every row and
   *  column must satisfy its clue. (The theory grid mirrors the SAT
   *  trail, so this is the grid the solver is about to declare SAT.) */
  verifyFull(): boolean {
    for (let y = 0; y < this.h; y++) {
      if (!lineMatches(this.grid, y * this.w, 1, this.w, this.p.rows[y])) return false;
    }
    for (let x = 0; x < this.w; x++) {
      if (!lineMatches(this.grid, x, this.w, this.h, this.p.cols[x])) return false;
    }
    return true;
  }

  /** Most-constrained line, most-decisive cell (by placement counts). */
  pickVar(core: CdclSolver): number {
    let bestLine = -1;
    let bestUnk = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < this.h; y++) {
      const u = this.rowUnknown[y];
      if (u > 0 && u < bestUnk) { bestUnk = u; bestLine = y; bestIsRow = true; }
    }
    for (let x = 0; x < this.w; x++) {
      const u = this.colUnknown[x];
      if (u > 0 && u < bestUnk) { bestUnk = u; bestLine = x; bestIsRow = false; }
    }
    if (bestLine < 0) return -1;
    const n = bestIsRow ? this.w : this.h;
    const clue = bestIsRow ? this.p.rows[bestLine] : this.p.cols[bestLine];
    const dp = this.dp;
    if (bestIsRow) {
      const base = bestLine * this.w;
      for (let i = 0; i < n; i++) dp.line[i] = this.grid[base + i];
    } else {
      for (let i = 0; i < n; i++) dp.line[i] = this.grid[i * this.w + bestLine];
    }
    const total = countLine(dp, clue, n);
    let cell = -1;
    let cellScore = Infinity;
    for (let i = 0; i < n; i++) {
      if (dp.line[i] !== UNKNOWN) continue;
      const f = dp.fillC[i];
      const score = Math.min(f, total - f);
      if (score < cellScore) {
        cellScore = score;
        cell = i;
      }
    }
    if (cell < 0) return -1;
    return bestIsRow ? bestLine * this.w + cell : cell * this.w + bestLine;
  }

  branchHint(core: CdclSolver, v: number): number {
    // Majority value of the most-decisive cell in v's row (or column).
    const y = Math.floor(v / this.w);
    const x = v % this.w;
    const dp = this.dp;
    // Use the row containing v.
    const clue = this.p.rows[y];
    const n = this.w;
    const base = y * this.w;
    for (let i = 0; i < n; i++) dp.line[i] = this.grid[base + i];
    const total = countLine(dp, clue, n);
    if (total <= 0) return -1;
    const f = dp.fillC[x];
    if (f < 0) return -1; // cell already known (shouldn't happen for unassigned v)
    return v * 2 + (f * 2 >= total ? 0 : 1);
  }
}


/** Run the CDCL solver on one puzzle. Returns the solved grid, or null
 *  when the shared budget runs out or the puzzle is unsatisfiable. */
function solveWithCdcl(p: Puzzle): Int8Array | null {
  const theory = new CdclNonogramTheory(p);
  const cdcl = new CdclSolver(p.w * p.h, theory);
  let sat: boolean;
  try {
    sat = cdcl.solve();
  } catch (e) {
    if (e instanceof CdclBudgetError) return null;
    throw e;
  }
  if (!sat) return null;
  const grid = new Int8Array(p.w * p.h);
  for (let v = 0; v < p.w * p.h; v++) grid[v] = cdcl.assign[v];
  return grid;
}

/** Do the blocks of every row and column of a grid equal the clues? */
function gridMatches(p: Puzzle, grid: Int8Array): boolean {
  for (let y = 0; y < p.h; y++) {
    if (!lineMatches(grid, y * p.w, 1, p.w, p.rows[y])) return false;
  }
  for (let x = 0; x < p.w; x++) {
    if (!lineMatches(grid, x, p.w, p.h, p.cols[x])) return false;
  }
  return true;
}

/** Solve one puzzle; return the answer text (always validly formatted). */
function solvePuzzle(p: Puzzle): string {
  const ctx: Ctx = { work: 0, budget: budgetFor(p.w, p.h), bestGrid: null, bestUnknown: Infinity };
  const solver = new Solver(p, ctx);
  const status = solver.search();
  let grid: Int8Array;
  if (status === 'solved') {
    grid = solver.grid;
  } else {
    // Second phase: the CDCL (DPLL + line-DP theory) cracks puzzles the
    // exact backtracker cannot finish within its budget. It shares one
    // deterministic line-solve budget across the whole run; when that is
    // spent it returns null and the best partial grid is used instead.
    // Only run it where it has a realistic chance (w+h <= 110 covers the
    // 40-50 tier); the 60-70 tier needs far more conflicts than any budget
    // allows, so running it there only burns wall time.
    const cdclGrid = p.w + p.h <= 110 ? solveWithCdcl(p) : null;
    if (cdclGrid !== null && gridMatches(p, cdclGrid)) {
      grid = cdclGrid;
    } else if (ctx.bestGrid !== null) {
      grid = ctx.bestGrid;
    } else {
      grid = solver.grid;
    }
  }
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.length > 0 ? lines.join('\n') + '\n' : '';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let text: string;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  let out: string;
  try {
    out = solvePuzzle(parsePuzzle(text));
  } catch {
    // Never leave an instance unanswered: fall back to an all-empty grid
    // of the puzzle's size when parsing or solving throws.
    try {
      const p = parsePuzzle(text);
      out = Array.from({ length: p.h }, () => '.'.repeat(p.w)).join('\n') + (p.h > 0 ? '\n' : '');
    } catch {
      continue;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out);
}
