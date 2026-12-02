// Rubik's Cube solver entry for rubiks-cube-solver-01 (make.fun).
//
// Strategy: Herbert Kociemba's two-phase algorithm as implemented by cubejs 1.3.2, via the kit's
// house-baseline port (cube.mjs / twophase.mjs beside this file; MIT, see LICENSE and NOTICE, which
// carry the cubejs copyright notices), with two deterministic improvements over the baseline's
// "first solution of at most 22 moves, one view of the cube":
//
//   1. Axis search. The same cube is solved in six views: the six whole-cube rotations that put a
//      different original face on top (spinning about the vertical axis does not change the
//      two-phase search, so one spin per axis is enough). A view is built by rotating the facelet
//      string in 3D and renaming the colours so the centres sit in their standard places again;
//      a solution found in a view is mapped back by the inverse colour rename (a proper rotation
//      preserves each turn's face-relative direction and power). Every mapped solution was
//      verified against the kit's checker during development.
//   2. Node-budgeted shortening. Each view is searched with solve()'s continuing search (never
//      first-only) under a fixed budget of 4,000,000 search nodes, and once any view has a
//      solution, later views only count if they beat it (maxLength = best - 1). All budgets are
//      node counts, never the clock, so two runs on the same input are byte-identical.
//   3. Inverse-cube search. When the best forward solution is still 19 moves or longer, the
//      inverse cube (the cubie inverse of the scrambled state) is searched the same way, capped
//      at best - 1 moves and under the same per-view node budget. A solution T of the inverse
//      cube yields a solution of the original cube by reversing T's order and inverting each
//      move's power (quarter <-> counter-quarter, half unchanged); this mapping was verified
//      against the kit's checker on every practice instance during development. The shortest
//      result overall wins.
//
// If no view finds a solution within its budget (not seen on the practice set), the entry falls
// back to the baseline's own call, solve(cube, { maxLength: 22, first: true }), so every cube is
// still answered. Consecutive turns of one face in a finished solution are merged (powers added
// modulo 4) as a final tidy; two-phase solutions almost never contain any.
//
// No network, no installs, Node built-ins only. Reads only the input directory, writes only the
// output directory.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName, FACES } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const NODES_PER_VIEW = 4000000;

// ---- the six axis views -------------------------------------------------------------
// Facelet geometry: each facelet has a 3D position and an outward normal. Face rows are read as
// the face is seen from outside, U up for R, F, L and B, F at the bottom of U's picture and at
// the top of D's (the layout in cube.mjs's header).
const NORM = { U: [0, 1, 0], D: [0, -1, 0], F: [0, 0, 1], B: [0, 0, -1], R: [1, 0, 0], L: [-1, 0, 0] };
function faceletPos(face, r, c) {
  switch (face) {
    case 'U': return [c - 1, 1, r - 1];
    case 'D': return [c - 1, -1, 1 - r];
    case 'F': return [c - 1, 1 - r, 1];
    case 'B': return [1 - c, 1 - r, -1];
    case 'R': return [1, 1 - r, 1 - c];
    case 'L': return [-1, 1 - r, c - 1];
  }
}
const FACELETS = [];
for (const f of FACES) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) FACELETS.push({ pos: faceletPos(f, r, c), norm: NORM[f] });
const FL_LOOKUP = new Map(FACELETS.map((x, i) => [x.pos.join(',') + '|' + x.norm.join(','), i]));
const faceOfNormal = (n) => { for (const f of FACES) if (NORM[f].join() === n.join()) return f; };

// All 24 proper rotations (signed permutation matrices with determinant +1), in a fixed order.
// Views 0, 4, 8, 12, 16 and 20 are one spin of each choice of top face.
const ROTATIONS = [];
{
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const sgn = (p) => { let s = 1; for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) if (p[i] > p[j]) s = -s; return s; };
  for (const p of perms) for (let mask = 0; mask < 8; mask++) {
    const signs = [0, 1, 2].map((i) => ((mask >> i) & 1) ? -1 : 1);
    if (sgn(p) * signs[0] * signs[1] * signs[2] !== 1) continue;
    ROTATIONS.push((v) => [signs[0] * v[p[0]], signs[1] * v[p[1]], signs[2] * v[p[2]]]);
  }
}
const VIEW_INDEX = [0, 4, 8, 12, 16, 20];

/** The cube seen in view M: rotate the facelets, then rename colours so centres are standard.
 *  Returns the rotated facelet string and the map from a view face back to the original face. */
function viewOf(facelets, M) {
  const rename = {}; // original colour -> colour name in the view
  for (const f of FACES) rename[f] = faceOfNormal(M(NORM[f]));
  const rotated = new Array(54);
  for (let i = 0; i < 54; i++) {
    const j = FL_LOOKUP.get(M(FACELETS[i].pos).join(',') + '|' + M(FACELETS[i].norm).join(','));
    rotated[j] = facelets[i];
  }
  const back = {}; // view face -> original face
  for (const f of FACES) back[rename[f]] = f;
  return { facelets: rotated.map((ch) => rename[ch]).join(''), back };
}

/** Merge consecutive turns of one face (powers 0,1,2 = quarter, half, counter-quarter; added mod 4). */
function simplify(moves) {
  const out = [];
  for (const m of moves) {
    const face = (m / 3) | 0, power = m % 3;
    const last = out[out.length - 1];
    if (last !== undefined && ((last / 3) | 0) === face) {
      const sum = ((last % 3) + 1 + (power + 1)) % 4; // quarter-turn counts: power+1, except half=2 -> (1+1)=2 ok, counter=3
      out.pop();
      if (sum !== 0) out.push(face * 3 + (sum - 1));
    } else out.push(m);
  }
  return out;
}

/** Search `facelets` in the six axis views, accepting only solutions of at most `cap` moves and
 *  tightening the cap to best - 1 as solutions are found. Returns the shortest moves found, or null. */
function searchViews(facelets, cap, nodesPerView) {
  let best = null;
  for (const vi of VIEW_INDEX) {
    const view = viewOf(facelets, ROTATIONS[vi]);
    const cube = Cube.fromFacelets(view.facelets);
    if (cube === null) continue;
    const { moves } = solve(cube, { maxLength: best === null ? cap : best.length - 1, nodes: nodesPerView });
    if (moves !== null && (best === null || moves.length < best.length)) {
      best = moves.map((m) => FACES.indexOf(view.back[FACES[(m / 3) | 0]]) * 3 + (m % 3));
      if (best.length <= 14) break; // par is at most 16 and at least 14; 14 cannot be beaten meaningfully enough to spend more nodes
    }
  }
  return best;
}

/** The facelet string of the inverse cube: the cubie inverse of the state `facelets` names.
 *  Corner orientations negate modulo 3, edge orientations are their own inverse modulo 2. */
function invertFacelets(facelets) {
  const c = Cube.fromFacelets(facelets);
  if (c === null) return null;
  const inv = new Cube();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv.toFacelets();
}

/** A solution of the inverse cube as a solution of the original: reverse the order and invert
 *  each power (encoded powers 0, 1, 2 are 1, 2, 3 quarter turns, so the inverse power is 2 - p). */
const invertSolution = (moves) => moves.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (2 - (m % 3)));

function solveCube(facelets) {
  let best = searchViews(facelets, 22, NODES_PER_VIEW);
  if (best !== null && best.length >= 19) {
    const invFacelets = invertFacelets(facelets);
    if (invFacelets !== null) {
      const invBest = searchViews(invFacelets, best.length - 1, NODES_PER_VIEW);
      if (invBest !== null) {
        const mapped = invertSolution(invBest);
        if (mapped.length < best.length) best = mapped;
      }
    }
  }
  if (best === null) {
    const cube = Cube.fromFacelets(facelets);
    const { moves } = solve(cube, { maxLength: 22, first: true });
    best = moves ?? [];
  }
  return simplify(best);
}

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  if (Cube.fromFacelets(facelets) === null) throw new Error(`${id}/cube.txt names no cube`);
  const moves = solveCube(facelets);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
