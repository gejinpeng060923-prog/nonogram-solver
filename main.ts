// Nonogram solver for make.fun's nonogram-solver-01 (program/v1, Node 22).
//
// Reads each instance's puzzle.txt from MAKEFUN_INPUT_DIR (default /input):
//   "<width> <height>", then the row clues top to bottom, then the column
//   clues left to right; a clue is its block lengths separated by spaces, "0"
//   for none. Writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output):
//   one line a row, '#' filled and '.' empty. Any grid satisfying every clue
//   scores; the puzzles are planted at random and kept only when line solving
//   alone stalls, so this solver pairs exact line deduction with probing
//   (every unknown cell tried both ways, contradictions and agreements
//   adopted) and depth-first search on top.
//
// Determinism: no clock, no randomness, nothing read beyond the two directory
// variables. All cutoffs are budgets counted in line deductions, never time,
// so two runs write the same bytes. A puzzle that exhausts its budget is
// answered with the grid as far as it got (valid format, no points) so the
// run always finishes well inside the wall.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Work is counted in line deductions, globally and per instance. */
const GLOBAL_LINE_BUDGET = 320_000;
const INSTANCE_LINE_BUDGET = 180_000;
let linesGlobal = 0;
let linesInstance = 0;

// ---------------------------------------------------------------------------
// Exact line deduction by an automaton DP over the line's cells.
//
// States: gap j (blocks 0..j-1 placed, block j next) for j = 0..k, and run
// (j, r): inside block j with r cells filled so far, r = 1..clue[j]. A forward
// pass marks the states reachable at each position under the known cells, a
// backward pass marks the states that can still complete the line, and a cell
// is deduced when only one of its values lies on a complete path. This weighs
// every legal placement of the blocks, exactly like enumerating them all.
// ---------------------------------------------------------------------------

interface LineMachine {
  states: number;
  transF: Int32Array; // state after a filled cell, -1 when impossible
  transE: Int32Array; // state after an empty cell, -1 when impossible
  accept: Uint8Array; // states that may end the line
}

function runOffset(clue: number[], j: number): number {
  let off = 0;
  for (let t = 0; t < j; t++) off += clue[t]!;
  return off;
}

function buildMachine(clue: number[]): LineMachine {
  const k = clue.length;
  let sum = 0;
  for (const b of clue) sum += b;
  const states = k + 1 + sum;
  const transF = new Int32Array(states).fill(-1);
  const transE = new Int32Array(states).fill(-1);
  const accept = new Uint8Array(states);
  // Gap states have ids 0..k; gap k is the state after the last block.
  for (let j = 0; j <= k; j++) {
    transE[j] = j; // a gap absorbs empty cells
    if (j < k) transF[j] = k + 1 + runOffset(clue, j); // first cell of block j
  }
  accept[k] = 1;
  for (let j = 0; j < k; j++) {
    const base = k + 1 + runOffset(clue, j);
    const len = clue[j]!;
    for (let r = 1; r <= len; r++) {
      const s = base + (r - 1);
      if (r < len) transF[s] = s + 1;
      else transE[s] = j + 1; // block complete: an empty cell moves to gap j+1
    }
    if (j === k - 1) accept[base + len - 1] = 1; // last block may end the line
  }
  return { states, transF, transE, accept };
}

/** Scratch buffers for the DP, sized once for the largest line of a puzzle. */
interface LineScratch {
  reach: Uint8Array;
  can: Uint8Array;
  stride: number;
}

function makeScratch(maxN: number, maxStates: number): LineScratch {
  return {
    reach: new Uint8Array((maxN + 1) * maxStates),
    can: new Uint8Array((maxN + 1) * maxStates),
    stride: maxStates,
  };
}

/**
 * Deduce one line exactly. `line` holds the current cells, `out` receives the
 * deduced cells (a cell stays UNKNOWN when both values remain possible).
 * Returns false when no placement of the blocks fits (a contradiction).
 */
function deduceLine(m: LineMachine, line: Int8Array, n: number, out: Int8Array, sc: LineScratch): boolean {
  const S = m.states;
  const stride = sc.stride;
  const reach = sc.reach;
  const can = sc.can;
  reach.fill(0, 0, (n + 1) * stride);
  can.fill(0, 0, (n + 1) * stride);
  reach[0] = 1; // gap 0 at position 0
  for (let i = 0; i < n; i++) {
    const cell = line[i]!;
    const rowBase = i * stride;
    const nextBase = (i + 1) * stride;
    if (cell !== EMPTY) {
      for (let s = 0; s < S; s++) {
        if (reach[rowBase + s] === 0) continue;
        const t = m.transF[s]!;
        if (t >= 0) reach[nextBase + t] = 1;
      }
    }
    if (cell !== FILLED) {
      for (let s = 0; s < S; s++) {
        if (reach[rowBase + s] === 0) continue;
        const t = m.transE[s]!;
        if (t >= 0) reach[nextBase + t] = 1;
      }
    }
  }
  const lastBase = n * stride;
  for (let s = 0; s < S; s++) if (m.accept[s] === 1 && reach[lastBase + s] === 1) can[lastBase + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = line[i]!;
    const rowBase = i * stride;
    const nextBase = (i + 1) * stride;
    if (cell !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const t = m.transF[s]!;
        if (t >= 0 && can[nextBase + t] === 1) can[rowBase + s] = 1;
      }
    }
    if (cell !== FILLED) {
      for (let s = 0; s < S; s++) {
        const t = m.transE[s]!;
        if (t >= 0 && can[nextBase + t] === 1) can[rowBase + s] = 1;
      }
    }
  }
  if (can[0] === 0) return false; // the start state cannot complete the line
  for (let i = 0; i < n; i++) {
    const cell = line[i]!;
    if (cell !== UNKNOWN) {
      out[i] = cell;
      continue;
    }
    const rowBase = i * stride;
    const nextBase = (i + 1) * stride;
    let canF = false;
    let canE = false;
    for (let s = 0; s < S && !(canF && canE); s++) {
      if (reach[rowBase + s] === 0) continue;
      if (!canF) {
        const t = m.transF[s]!;
        if (t >= 0 && can[nextBase + t] === 1) canF = true;
      }
      if (!canE) {
        const t = m.transE[s]!;
        if (t >= 0 && can[nextBase + t] === 1) canE = true;
      }
    }
    if (!canF && !canE) return false;
    out[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// A puzzle, propagation to a fixed point, probing, and search.
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rowMachines: LineMachine[];
  colMachines: LineMachine[];
  scratch: LineScratch;
  lineBuf: Int8Array;
  lineOut: Int8Array;
}

function makePuzzle(width: number, height: number, rows: number[][], cols: number[][]): Puzzle {
  const rowMachines = rows.map(buildMachine);
  const colMachines = cols.map(buildMachine);
  let maxStates = 0;
  for (const m of rowMachines) maxStates = Math.max(maxStates, m.states);
  for (const m of colMachines) maxStates = Math.max(maxStates, m.states);
  const maxN = Math.max(width, height);
  return {
    width,
    height,
    rowMachines,
    colMachines,
    scratch: makeScratch(maxN, maxStates),
    lineBuf: new Int8Array(maxN),
    lineOut: new Int8Array(maxN),
  };
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

function chargeLine(): boolean {
  linesGlobal++;
  linesInstance++;
  return linesGlobal <= GLOBAL_LINE_BUDGET && linesInstance <= INSTANCE_LINE_BUDGET;
}

/**
 * Line deduction to a fixed point on `grid` (changed in place), starting from
 * the given dirty lines. Running out of budget answers 'budget' with the grid
 * left as far as it got.
 */
function propagate(p: Puzzle, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
  const W = p.width;
  const H = p.height;
  const line = p.lineBuf;
  const out = p.lineOut;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] === 0) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        line[x] = grid[base + x]!;
        if (line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!chargeLine()) return 'budget';
      if (!deduceLine(p.rowMachines[y]!, line, W, out, p.scratch)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== line[x]) {
          grid[base + x] = out[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] === 0) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x]!;
        if (line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!chargeLine()) return 'budget';
      if (!deduceLine(p.colMachines[x]!, line, H, out, p.scratch)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== line[y]) {
          grid[y * W + x] = out[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number): { g: Int8Array; st: Status } {
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(p.height);
  const cd = new Uint8Array(p.width);
  rd[(cell / p.width) | 0] = 1;
  cd[cell % p.width] = 1;
  return { g, st: propagate(p, g, rd, cd) };
}

/**
 * Probing on `grid` (changed in place): propagate, then try every unknown
 * cell both ways; a value that contradicts is ruled out and the other trial's
 * grid adopted, the cells both trials agree on are adopted too, and it goes
 * on until a full pass moves nothing.
 */
function probe(p: Puzzle, grid: Int8Array): Status {
  let st = propagate(p, grid, new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1));
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED);
      if (a.st === 'budget') return 'budget';
      if (a.st === 'solved') {
        grid.set(a.g);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY);
      if (b.st === 'budget') return 'budget';
      if (b.st === 'solved' && a.st === 'contradiction') {
        grid.set(b.g);
        return 'solved';
      }
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.st === 'contradiction') {
        grid.set(b.g);
        changed = true;
      } else if (b.st === 'contradiction') {
        grid.set(a.g);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
            grid[i] = a.g[i]!;
            changed = true;
          }
        }
        if (changed) {
          st = propagate(p, grid, new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1));
          if (st !== 'stuck') return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === UNKNOWN) {
        n++;
        if (first < 0) first = base + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/** Depth-first search: probe at every node, then branch, filled before empty. */
function search(p: Puzzle, grid: Int8Array): Status {
  const st = probe(p, grid);
  if (st !== 'stuck') return st;
  const cell = branchCell(p, grid);
  if (cell < 0) return 'stuck';
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = search(p, g);
    if (r === 'solved') {
      grid.set(g);
      return 'solved';
    }
    if (r === 'budget') return 'budget';
  }
  return 'contradiction';
}

function solvePuzzle(p: Puzzle): Int8Array {
  linesInstance = 0;
  const grid = new Int8Array(p.width * p.height);
  search(p, grid);
  return grid;
}

// ---------------------------------------------------------------------------
// Instance files: puzzle.txt in, solution.txt out.
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return makePuzzle(width, height, rows, cols);
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    const base = y * p.width;
    for (let x = 0; x < p.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
