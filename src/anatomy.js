// The inside of a generated body: bones, muscles, organs and fat of one person, in the rest pose.
//
//   const anatomy = await loadAnatomy('male');
//   const inside = fitAnatomy(people, anatomy, person);   // person: decodePerson(...)
//   inside.positions, inside.tissues[k].kg, inside.fat, inside.weight
//
// All tissues are one network of triangles; two that touch share the triangles between them, so they cannot overlap or leave a gap.
// 1. Frame. Two twins of the person (same height, age and genes, one lean, one 1.4 times as heavy) are set on the person's own joints, and
//    the change of their skin from the template is spread inwards by a smooth interpolant. Every blend of the two is a possible frame of
//    bones, organs and muscles under the person's skin; which one is right follows from the fat of the trunk.
// 2. Fat. What lies between that frame and the skin is new muscle or fat. The shares are solved for arms and legs, and the wall of the
//    belly for the fat among the organs, until each part holds as much fat as body scans show for such a person.
// 3. Give. Muscles and belly fat stretch to follow, organs grow or shrink to their size, bones keep theirs (a lattice relaxed to
//    equilibrium). Where the network still folds over, unfold.js straightens it.
// 4. Weight. What is missing to the person's weight is made up by moving the skin, by 4 mm at most.
// Data: tools/human-body/anatomy_*.py; see its README for sources and licences.

import { shapeCoefficients } from './dna.js';
import { sculptMuscleTone } from './muscleTone.js';
import { restBody } from './rig.js';
import { sculptBreastCleft, sculptSoftFatPads } from './shape.js';
import { links, unfold } from './unfold.js';

export const PARTS = ['arm', 'leg', 'trunk', 'head'];
const ARM = 0, LEG = 1, TRUNK = 2, HEAD = 3;
// kg per litre; adipose tissue is 80 % fat by mass (ICRP 89: 14.6 kg of fat in 18.2 kg)
export const DENSITY = { bone: 1.39, cartilage: 1.1, muscle: 1.05, organ: 1.05, vessel: 1.06, brain: 1.04, lung: 0.38, 'brain fluid': 1.01, 'belly fat': 0.95, 'loose tissue': 0.98, fat: 0.95, skin: 1.09 };
export const LIPID = { fat: 0.8, 'belly fat': 0.8, 'loose tissue': 0.5, muscle: 0.02 };
const VISCERAL = 0.024; // litres of fat among the organs per cm2 of it in the scanned slice at L4
const DENSITY_OF_PART = [1.05, 1.04, 0.99, 1.05]; // kg per litre; the trunk holds the lungs
// tissues that keep their size: how much they grow with BMI (power); NaN: as all muscles do
const SIZED = { liver: 0.4, heart: 0.4, spleen: 0.3, kidney: 0.3, pancreas: 0.3, 'small bowel': 0.1, 'large bowel': 0.1, stomach: 0.1, bladder: 0, uterus: 0, 'rectus abdominis': NaN, 'abdominal wall': NaN };
const SINK = 0.012; // a share above 1 lets the muscles sink by this much per unit, everywhere alike
const THIN = -0.8, STOUT = 2; // range of the blend of the two twins
const FULLER = 1.4; // BMI of the second twin, as a multiple of the lean one's
const PIN = 400; // how much firmer bone holds a node than muscle does
const SQUEEZE = 0.4, SHEAR = 0.2; // most that neighbouring nodes approach or slide past each other, as a share of their distance
const COVER = 0.0007; // least fat under the dermis, m
const TYPES = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, float32: Float32Array };

export async function loadAnatomy(sex, read = async (f) => {
  const r = await fetch(new URL(`../model/${f}`, import.meta.url));
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return r.arrayBuffer();
}) {
  const [json, bin] = await Promise.all([read(`anatomy-${sex}.json`), read(`anatomy-${sex}.bin`)]);
  return parseAnatomy(JSON.parse(new TextDecoder().decode(json)), bin);
}

export function parseAnatomy(json, buffer) {
  const get = (name) => { const [at, n, type] = json.blocks[name]; return new TYPES[type](buffer, at, n); };
  const unbox = (q) => { const out = new Float32Array(q.length), [lo, hi] = json.box; for (let i = 0; i < q.length; i++) out[i] = lo[i % 3] + ((hi[i % 3] - lo[i % 3]) * q[i]) / 65535; return out; };
  const raw = get('index'), index = new Uint32Array(raw.length / 3);
  for (let i = 0; i < index.length; i++) index[i] = raw[i * 3] | (raw[i * 3 + 1] << 8) | (raw[i * 3 + 2] << 16);
  const a = { ...json, positions: unbox(get('position')), index, boneIndex: get('boneIndex'), boneShare: get('boneShare'), give: get('give'), cell: get('cell'), frac: get('frac'), cells: get('cells'), near: get('near'), stuff: get('stuff'), stuffShare: get('stuffShare'),
    borderPoint: unbox(get('borderPoint')), borderSkin: get('borderSkin'), borderShare: get('borderShare'), borderRegion: get('borderRegion'), borderRoom: get('borderRoom'), centre: get('centre'), skinPart: get('skinPart'), skinFace: get('skinFace'),
    musclePart: get('musclePart'), skinRegion: get('skinRegion') };
  a.count = a.positions.length / 3;
  // tissue of each side of every triangle
  a.sides = new Uint8Array((index.length / 3) * 2);
  for (const [p, q, from, n] of json.pairs) for (let t = from; t < from + n; t++) { a.sides[t * 2] = p; a.sides[t * 2 + 1] = q; }
  // muscle surface: triangles between any tissue (or a bone) and the fat under the skin; tissue 0 is outside
  const surface = []; for (let t = 0; t < index.length / 3; t++) if (!a.sides[t * 2] || !a.sides[t * 2 + 1]) surface.push(t);
  a.surface = Uint32Array.from(surface);
  const seen = new Uint8Array(a.count); for (const t of surface) for (let k = 0; k < 3; k++) seen[index[t * 3 + k]] = 1;
  a.surfaceVertices = Uint32Array.from(seen.keys()).filter((v) => seen[v]);
  // lattice: conductance between inner nodes and their six neighbours
  const firm = Float32Array.from(get('firm'), (x) => 2 ** (x / 25 - 4)), bone = get('bone'), n = json.inner;
  a.pull = new Float32Array(n * 6); a.diagonal = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let sum = PIN * (bone[i] / 255);
    for (let k = 0; k < 6; k++) { const j = a.near[i * 6 + k]; if (j === 65535) continue; const c = (2 * firm[i] * firm[j]) / (firm[i] + firm[j]); a.pull[i * 6 + k] = c; sum += c; }
    a.diagonal[i] = sum;
  }
  a.nodes = firm.length; a.pinned = Uint8Array.from({ length: a.nodes }, (_, i) => (i < n && bone[i] > 25 ? 1 : 0));
  a.invDiag = Float32Array.from(a.diagonal, (d) => 1 / d);
  // pairs of neighbouring nodes along +x, +y and +z
  const along = [[], [], []], pair = new Set();
  const join = (p, q, k) => { const id_ = p * 65536 + q; if (!pair.has(id_)) { pair.add(id_); along[k].push(p, q); } };
  for (let i = 0; i < n; i++) for (let k = 0; k < 6; k++) { const j = a.near[i * 6 + k]; if (j !== 65535) k & 1 ? join(j, i, k >> 1) : join(i, j, k >> 1); }
  for (let c = 0; c < a.cells.length; c += 8) for (let k = 0; k < 8; k++) for (const [bit, d] of [[4, 0], [2, 1], [1, 2]]) if (!(k & bit)) join(a.cells[c + k], a.cells[c + k + bit], d);
  a.along = along.map((x) => Uint16Array.from(x));
  a.activeAlong = a.along.map((q) => {
    const p3 = [], s3 = [], wu = [], wv = [];
    for (let i = 0; i < q.length; i += 2) {
      const p = q[i], s = q[i + 1], u = a.pinned[p] ? 0 : 1, v = a.pinned[s] ? 0 : 1;
      if (!u && !v) continue;
      p3.push(p * 3); s3.push(s * 3);
      wu.push((1.05 * u) / (u + v)); wv.push((1.05 * v) / (u + v));
    }
    return { p3: Uint32Array.from(p3), s3: Uint32Array.from(s3), wu: Float64Array.from(wu), wv: Float64Array.from(wv) };
  });
  a.surfSgn = Int8Array.from(a.surface, (t) => (a.sides[t * 2] ? 1 : -1));
  a.surfTri = new Uint32Array(a.surface.length * 3);
  for (let i = 0; i < a.surface.length; i++) {
    const t3 = a.surface[i] * 3;
    a.surfTri[i * 3] = index[t3] * 3;
    a.surfTri[i * 3 + 1] = index[t3 + 1] * 3;
    a.surfTri[i * 3 + 2] = index[t3 + 2] * 3;
  }
  a.grows = json.sized.map((t) => SIZED[json.tissues[t].name]);
  a.fixed = new Uint8Array(a.count); json.pairs.forEach(([p, q, from, n]) => { if (json.tissues[p].layer === 'bone' || json.tissues[q].layer === 'bone') for (let i = from * 3; i < (from + n) * 3; i++) a.fixed[index[i]] = 1; });
  a.links = null; // made when first needed
  // centres of the interpolant: points of the skin, then the joints
  const at = get('centreAt'), m = at.length / 3 + json.jointsAt.length;
  a.centres = new Float64Array(m * 3); a.centres.set(at); json.jointsAt.forEach((p, j) => a.centres.set(p, at.length + j * 3));
  a.spread = null;
  return a;
}

/** LU factors of the interpolation matrix |x - y|, with a linear part. Once per template. */
function factor(C) {
  const m = C.length / 3, n = m + 4, A = new Float64Array(n * n), order = Int32Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < m; i++) {
    const ix = C[i * 3], iy = C[i * 3 + 1], iz = C[i * 3 + 2], inOff = i * n;
    for (let j = 0; j < i; j++) {
      const dx = ix - C[j * 3], dy = iy - C[j * 3 + 1], dz = iz - C[j * 3 + 2];
      A[inOff + j] = A[j * n + i] = Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    A[inOff + m] = A[m * n + i] = 1;
    A[inOff + m + 1] = A[(m + 1) * n + i] = ix;
    A[inOff + m + 2] = A[(m + 2) * n + i] = iy;
    A[inOff + m + 3] = A[(m + 3) * n + i] = iz;
  }
  const swapRow = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let p = c, best = Math.abs(A[c * n + c]);
    for (let i = c + 1; i < n; i++) {
      const v = Math.abs(A[i * n + c]);
      if (v > best) { best = v; p = i; }
    }
    const cOff = c * n;
    if (p !== c) {
      const pOff = p * n;
      for (let j = 0; j < n; j++) { const t = A[cOff + j]; A[cOff + j] = A[pOff + j]; A[pOff + j] = t; }
      const tmp = order[c]; order[c] = order[p]; order[p] = tmp;
    }
    void swapRow;
    const d = 1 / A[cOff + c];
    for (let i = c + 1; i < n; i++) {
      const rOff = i * n, f = A[rOff + c] * d;
      A[rOff + c] = f;
      if (!f) continue;
      let j = c + 1;
      for (; j + 3 < n; j += 4) {
        A[rOff + j] -= f * A[cOff + j];
        A[rOff + j + 1] -= f * A[cOff + j + 1];
        A[rOff + j + 2] -= f * A[cOff + j + 2];
        A[rOff + j + 3] -= f * A[cOff + j + 3];
      }
      for (; j < n; j++) A[rOff + j] -= f * A[cOff + j];
    }
  }
  return { A, order, n, m };
}
function solve({ A, order, n }, D) { // D: n x 3
  const x = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) { let a = D[order[i] * 3], b = D[order[i] * 3 + 1], c = D[order[i] * 3 + 2]; for (let j = 0, r = i * n; j < i; j++) { const f = A[r + j]; a -= f * x[j * 3]; b -= f * x[j * 3 + 1]; c -= f * x[j * 3 + 2]; } x[i * 3] = a; x[i * 3 + 1] = b; x[i * 3 + 2] = c; }
  for (let i = n - 1; i >= 0; i--) { let a = x[i * 3], b = x[i * 3 + 1], c = x[i * 3 + 2]; const r = i * n; for (let j = i + 1; j < n; j++) { const f = A[r + j]; a -= f * x[j * 3]; b -= f * x[j * 3 + 1]; c -= f * x[j * 3 + 2]; } const d = A[r + i]; x[i * 3] = a / d; x[i * 3 + 1] = b / d; x[i * 3 + 2] = c / d; }
  return x;
}
const _carryWasm = (() => {
  try {
    const I32 = 0x7f, F64 = 0x7c, V128 = 0x7b, VOID = 0x40;
    const uleb = (v) => { const o = []; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
    const sleb = (v) => { const o = []; for (;;) { let b = v & 0x7f; v >>= 7; if ((!v && !(b & 0x40)) || (v === -1 && (b & 0x40))) { o.push(b); return o; } o.push(b | 0x80); } };
    const vec = (a) => [...uleb(a.length), ...a.flat()];
    const sec = (id, b) => [id, ...uleb(b.length), ...b];
    const str = (s) => [...uleb(s.length), ...[...s].map((c) => c.charCodeAt(0))];
    const simd = (op, ...imm) => [0xfd, ...uleb(op), ...imm];
    const L = {
      pPack: 0, m: 1, pL: 2, pX: 3, pOut0: 4, pOut1: 5, nVerts: 6,
      i: 7, nLim: 8, pJ: 9, pEnd: 10, off: 11, outOff: 12,
      sx: 13, sy: 14, sz: 15, sa0: 16, sb0: 17, sc0: 18, sa1: 19, sb1: 20, sc1: 21, sdx: 22, sdy: 23, sdz: 24, sr: 25,
      xA: 26, yA: 27, zA: 28, xB: 29, yB: 30, zB: 31,
      a0A: 32, b0A: 33, c0A: 34, a1A: 35, b1A: 36, c1A: 37,
      a0B: 38, b0B: 39, c0B: 40, a1B: 41, b1B: 42, c1B: 43,
      t0: 44, t1: 45, t2: 46, rA: 47, rB: 48,
    };
    const get = (l) => [0x20, ...uleb(l)], set = (l) => [0x21, ...uleb(l)], tee = (l) => [0x22, ...uleb(l)];
    const ic = (n) => [0x41, ...sleb(n)], iadd = [0x6a], isub = [0x6b], imul = [0x6c];
    const f32load = (o = 0) => [0x2a, 2, ...uleb(o)], f64load = (o = 0) => [0x2b, 3, ...uleb(o)], f32store = (o = 0) => [0x38, 2, ...uleb(o)];
    const f64promote = [0xbb], f32demote = [0xb6], fadd = [0xa0], fsub = [0xa1], fmul = [0xa2], fsqrt = [0x9f];
    const vload64Splat = (o = 0) => simd(10, 3, ...uleb(o)), f64x2Splat = simd(20);
    const f64x2Extract = (l) => simd(33, l), f64x2Replace = (l) => simd(34, l);
    const vadd = simd(240), vsub = simd(241), vmul = simd(242), vsqrt = simd(239);
    const loadPair = (oA, oB, dst) => [...get(L.off), ...f32load(oA), ...f64promote, ...f64x2Splat, ...get(L.off), ...f32load(oB), ...f64promote, ...f64x2Replace(1), ...set(dst)];
    const storePair = (base, oA, oB, xV, accV) => [
      ...get(xV), ...get(accV), ...vadd, ...set(L.t0),
      ...get(base), ...get(L.outOff), ...iadd, ...tee(L.pJ),
      ...get(L.t0), ...f64x2Extract(0), ...f32demote, ...f32store(oA),
      ...get(L.pJ), ...get(L.t0), ...f64x2Extract(1), ...f32demote, ...f32store(oB),
    ];
    const initLin = (bOff, xV, yV, zV, dA, dB, dC) => [0, 1, 2].flatMap((k, idx) => [
      ...get(L.pL), ...vload64Splat(bOff + k * 8),
      ...get(xV), ...get(L.pL), ...vload64Splat(bOff + (3 + k) * 8), ...vmul, ...vadd,
      ...get(yV), ...get(L.pL), ...vload64Splat(bOff + (6 + k) * 8), ...vmul, ...vadd,
      ...get(zV), ...get(L.pL), ...vload64Splat(bOff + (9 + k) * 8), ...vmul, ...vadd,
      ...set([dA, dB, dC][idx]),
    ]);
    const accW = (bOff, aA, aB) => [
      ...get(L.pJ), ...vload64Splat(bOff), ...set(L.t0),
      ...get(aA), ...get(L.rA), ...get(L.t0), ...vmul, ...vadd, ...set(aA),
      ...get(aB), ...get(L.rB), ...get(L.t0), ...vmul, ...vadd, ...set(aB),
    ];
    const initLinS = (bOff, dA, dB, dC) => [0, 1, 2].flatMap((k, idx) => [
      ...get(L.pL), ...f64load(bOff + k * 8),
      ...get(L.sx), ...get(L.pL), ...f64load(bOff + (3 + k) * 8), ...fmul, ...fadd,
      ...get(L.sy), ...get(L.pL), ...f64load(bOff + (6 + k) * 8), ...fmul, ...fadd,
      ...get(L.sz), ...get(L.pL), ...f64load(bOff + (9 + k) * 8), ...fmul, ...fadd,
      ...set([dA, dB, dC][idx]),
    ]);
    const code = [
      ...vec([[6, I32], [13, F64], [23, V128]].map(([c, t]) => [...uleb(c), t])),
      ...get(L.pPack), ...get(L.m), ...ic(72), ...imul, ...iadd, ...set(L.pEnd),
      ...get(L.nVerts), ...ic(3), ...isub, ...set(L.nLim),
      ...ic(0), ...set(L.i),
      0x02, VOID, 0x03, VOID,
        ...get(L.i), ...get(L.nLim), 0x4e, 0x0d, 1,
        ...get(L.i), ...ic(12), ...imul, ...tee(L.outOff), ...get(L.pX), ...iadd, ...set(L.off),
        ...loadPair(0, 12, L.xA), ...loadPair(4, 16, L.yA), ...loadPair(8, 20, L.zA),
        ...loadPair(24, 36, L.xB), ...loadPair(28, 40, L.yB), ...loadPair(32, 44, L.zB),
        ...initLin(0, L.xA, L.yA, L.zA, L.a0A, L.b0A, L.c0A), ...initLin(96, L.xA, L.yA, L.zA, L.a1A, L.b1A, L.c1A),
        ...initLin(0, L.xB, L.yB, L.zB, L.a0B, L.b0B, L.c0B), ...initLin(96, L.xB, L.yB, L.zB, L.a1B, L.b1B, L.c1B),
        ...get(L.pPack), ...set(L.pJ),
        0x02, VOID, 0x03, VOID,
          ...get(L.pJ), ...get(L.pEnd), 0x4e, 0x0d, 1,
          ...get(L.pJ), ...vload64Splat(0), ...set(L.t0),
          ...get(L.pJ), ...vload64Splat(8), ...set(L.t1),
          ...get(L.pJ), ...vload64Splat(16), ...set(L.t2),
          ...get(L.xA), ...get(L.t0), ...vsub, ...tee(L.rA), ...get(L.rA), ...vmul,
          ...get(L.yA), ...get(L.t1), ...vsub, ...tee(L.rB), ...get(L.rB), ...vmul, ...vadd,
          ...get(L.zA), ...get(L.t2), ...vsub, ...tee(L.rB), ...get(L.rB), ...vmul, ...vadd, ...vsqrt, ...set(L.rA),
          ...get(L.xB), ...get(L.t0), ...vsub, ...tee(L.rB), ...get(L.rB), ...vmul,
          ...get(L.yB), ...get(L.t1), ...vsub, ...tee(L.t0), ...get(L.t0), ...vmul, ...vadd,
          ...get(L.zB), ...get(L.t2), ...vsub, ...tee(L.t0), ...get(L.t0), ...vmul, ...vadd, ...vsqrt, ...set(L.rB),
          ...accW(24, L.a0A, L.a0B), ...accW(32, L.b0A, L.b0B), ...accW(40, L.c0A, L.c0B),
          ...accW(48, L.a1A, L.a1B), ...accW(56, L.b1A, L.b1B), ...accW(64, L.c1A, L.c1B),
          ...get(L.pJ), ...ic(72), ...iadd, ...set(L.pJ), 0x0c, 0,
        0x0b, 0x0b,
        ...storePair(L.pOut0, 0, 12, L.xA, L.a0A), ...storePair(L.pOut0, 4, 16, L.yA, L.b0A), ...storePair(L.pOut0, 8, 20, L.zA, L.c0A),
        ...storePair(L.pOut1, 0, 12, L.xA, L.a1A), ...storePair(L.pOut1, 4, 16, L.yA, L.b1A), ...storePair(L.pOut1, 8, 20, L.zA, L.c1A),
        ...storePair(L.pOut0, 24, 36, L.xB, L.a0B), ...storePair(L.pOut0, 28, 40, L.yB, L.b0B), ...storePair(L.pOut0, 32, 44, L.zB, L.c0B),
        ...storePair(L.pOut1, 24, 36, L.xB, L.a1B), ...storePair(L.pOut1, 28, 40, L.yB, L.b1B), ...storePair(L.pOut1, 32, 44, L.zB, L.c1B),
        ...get(L.i), ...ic(4), ...iadd, ...set(L.i), 0x0c, 0,
      0x0b, 0x0b,
      0x02, VOID, 0x03, VOID,
        ...get(L.i), ...get(L.nVerts), 0x4e, 0x0d, 1,
        ...get(L.i), ...ic(12), ...imul, ...tee(L.outOff), ...get(L.pX), ...iadd, ...tee(L.off),
        ...f32load(0), ...f64promote, ...set(L.sx),
        ...get(L.off), ...f32load(4), ...f64promote, ...set(L.sy),
        ...get(L.off), ...f32load(8), ...f64promote, ...set(L.sz),
        ...initLinS(0, L.sa0, L.sb0, L.sc0), ...initLinS(96, L.sa1, L.sb1, L.sc1),
        ...get(L.pPack), ...set(L.pJ),
        0x02, VOID, 0x03, VOID,
          ...get(L.pJ), ...get(L.pEnd), 0x4e, 0x0d, 1,
          ...get(L.sx), ...get(L.pJ), ...f64load(0), ...fsub, ...tee(L.sdx), ...get(L.sdx), ...fmul,
          ...get(L.sy), ...get(L.pJ), ...f64load(8), ...fsub, ...tee(L.sdy), ...get(L.sdy), ...fmul, ...fadd,
          ...get(L.sz), ...get(L.pJ), ...f64load(16), ...fsub, ...tee(L.sdz), ...get(L.sdz), ...fmul, ...fadd, ...fsqrt, ...set(L.sr),
          ...get(L.sa0), ...get(L.sr), ...get(L.pJ), ...f64load(24), ...fmul, ...fadd, ...set(L.sa0),
          ...get(L.sb0), ...get(L.sr), ...get(L.pJ), ...f64load(32), ...fmul, ...fadd, ...set(L.sb0),
          ...get(L.sc0), ...get(L.sr), ...get(L.pJ), ...f64load(40), ...fmul, ...fadd, ...set(L.sc0),
          ...get(L.sa1), ...get(L.sr), ...get(L.pJ), ...f64load(48), ...fmul, ...fadd, ...set(L.sa1),
          ...get(L.sb1), ...get(L.sr), ...get(L.pJ), ...f64load(56), ...fmul, ...fadd, ...set(L.sb1),
          ...get(L.sc1), ...get(L.sr), ...get(L.pJ), ...f64load(64), ...fmul, ...fadd, ...set(L.sc1),
          ...get(L.pJ), ...ic(72), ...iadd, ...set(L.pJ), 0x0c, 0,
        0x0b, 0x0b,
        ...get(L.pOut0), ...get(L.outOff), ...iadd, ...tee(L.pJ),
        ...get(L.sx), ...get(L.sa0), ...fadd, ...f32demote, ...f32store(0),
        ...get(L.pJ), ...get(L.sy), ...get(L.sb0), ...fadd, ...f32demote, ...f32store(4),
        ...get(L.pJ), ...get(L.sz), ...get(L.sc0), ...fadd, ...f32demote, ...f32store(8),
        ...get(L.pOut1), ...get(L.outOff), ...iadd, ...tee(L.pJ),
        ...get(L.sx), ...get(L.sa1), ...fadd, ...f32demote, ...f32store(0),
        ...get(L.pJ), ...get(L.sy), ...get(L.sb1), ...fadd, ...f32demote, ...f32store(4),
        ...get(L.pJ), ...get(L.sz), ...get(L.sc1), ...fadd, ...f32demote, ...f32store(8),
        ...get(L.i), ...ic(1), ...iadd, ...set(L.i), 0x0c, 0,
      0x0b, 0x0b,
      0x0b,
    ];
    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ...sec(1, vec([[0x60, ...vec([I32, I32, I32, I32, I32, I32, I32]), ...vec([])]])),
      ...sec(3, vec([[0]])),
      ...sec(5, vec([[0x00, ...uleb(1)]])),
      ...sec(7, vec([[...str('memory'), 0x02, 0], [...str('carry'), 0x00, 0]])),
      ...sec(10, vec([[...uleb(code.length), ...code]])),
    ]);
    return new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  } catch {
    return null;
  }
})();

/** Evaluate RBF interpolation for both lean (`w0`) and full (`w1`) twins simultaneously, sharing distances and L1 loads. */
function carryBoth(C, w0, w1, X) {
  const m = C.length / 3, len = X.length;
  if (_carryWasm && len > 0) {
    const nVerts = len / 3, pPack = 0, pL = m * 72, pX = pL + 192, pOut0 = pX + len * 4, pOut1 = pOut0 + len * 4, need = pOut1 + len * 4 + 64;
    const cur = _carryWasm.memory.buffer.byteLength;
    if (need > cur) _carryWasm.memory.grow(Math.ceil((need - cur) / 65536));
    const buf = _carryWasm.memory.buffer, pack = new Float64Array(buf, pPack, m * 9);
    for (let j = 0; j < m; j++) {
      const j3 = j * 3, j9 = j * 9;
      pack[j9] = C[j3]; pack[j9 + 1] = C[j3 + 1]; pack[j9 + 2] = C[j3 + 2];
      pack[j9 + 3] = w0[j3]; pack[j9 + 4] = w0[j3 + 1]; pack[j9 + 5] = w0[j3 + 2];
      pack[j9 + 6] = w1[j3]; pack[j9 + 7] = w1[j3 + 1]; pack[j9 + 8] = w1[j3 + 2];
    }
    const lin = new Float64Array(buf, pL, 24);
    lin.set(w0.subarray(m * 3, m * 3 + 12), 0);
    lin.set(w1.subarray(m * 3, m * 3 + 12), 12);
    new Float32Array(buf, pX, len).set(X);
    _carryWasm.carry(pPack, m, pL, pX, pOut0, pOut1, nVerts);
    return [new Float32Array(buf, pOut0, len).slice(), new Float32Array(buf, pOut1, len).slice()];
  }
  const out0 = new Float32Array(len), out1 = new Float32Array(len);
  const cx = new Float64Array(m), cy = new Float64Array(m), cz = new Float64Array(m);
  const wx0 = new Float64Array(m), wy0 = new Float64Array(m), wz0 = new Float64Array(m);
  const wx1 = new Float64Array(m), wy1 = new Float64Array(m), wz1 = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    const j3 = j * 3;
    cx[j] = C[j3]; cy[j] = C[j3 + 1]; cz[j] = C[j3 + 2];
    wx0[j] = w0[j3]; wy0[j] = w0[j3 + 1]; wz0[j] = w0[j3 + 2];
    wx1[j] = w1[j3]; wy1[j] = w1[j3 + 1]; wz1[j] = w1[j3 + 2];
  }
  const L0 = w0.subarray(m * 3), L1 = w1.subarray(m * 3);
  const l0_0 = L0[0], l0_1 = L0[1], l0_2 = L0[2], l0_3 = L0[3], l0_4 = L0[4], l0_5 = L0[5], l0_6 = L0[6], l0_7 = L0[7], l0_8 = L0[8], l0_9 = L0[9], l0_10 = L0[10], l0_11 = L0[11];
  const l1_0 = L1[0], l1_1 = L1[1], l1_2 = L1[2], l1_3 = L1[3], l1_4 = L1[4], l1_5 = L1[5], l1_6 = L1[6], l1_7 = L1[7], l1_8 = L1[8], l1_9 = L1[9], l1_10 = L1[10], l1_11 = L1[11];

  let i = 0;
  for (; i + 11 < len; i += 12) {
    const x0 = X[i], y0 = X[i + 1], z0 = X[i + 2];
    const x1 = X[i + 3], y1 = X[i + 4], z1 = X[i + 5];
    const x2 = X[i + 6], y2 = X[i + 7], z2 = X[i + 8];
    const x3 = X[i + 9], y3 = X[i + 10], z3 = X[i + 11];

    let a00 = l0_0 + x0 * l0_3 + y0 * l0_6 + z0 * l0_9, b00 = l0_1 + x0 * l0_4 + y0 * l0_7 + z0 * l0_10, c00 = l0_2 + x0 * l0_5 + y0 * l0_8 + z0 * l0_11;
    let a10 = l1_0 + x0 * l1_3 + y0 * l1_6 + z0 * l1_9, b10 = l1_1 + x0 * l1_4 + y0 * l1_7 + z0 * l1_10, c10 = l1_2 + x0 * l1_5 + y0 * l1_8 + z0 * l1_11;
    let a01 = l0_0 + x1 * l0_3 + y1 * l0_6 + z1 * l0_9, b01 = l0_1 + x1 * l0_4 + y1 * l0_7 + z1 * l0_10, c01 = l0_2 + x1 * l0_5 + y1 * l0_8 + z1 * l0_11;
    let a11 = l1_0 + x1 * l1_3 + y1 * l1_6 + z1 * l1_9, b11 = l1_1 + x1 * l1_4 + y1 * l1_7 + z1 * l1_10, c11 = l1_2 + x1 * l1_5 + y1 * l1_8 + z1 * l1_11;
    let a02 = l0_0 + x2 * l0_3 + y2 * l0_6 + z2 * l0_9, b02 = l0_1 + x2 * l0_4 + y2 * l0_7 + z2 * l0_10, c02 = l0_2 + x2 * l0_5 + y2 * l0_8 + z2 * l0_11;
    let a12 = l1_0 + x2 * l1_3 + y2 * l1_6 + z2 * l1_9, b12 = l1_1 + x2 * l1_4 + y2 * l1_7 + z2 * l1_10, c12 = l1_2 + x2 * l1_5 + y2 * l1_8 + z2 * l1_11;
    let a03 = l0_0 + x3 * l0_3 + y3 * l0_6 + z3 * l0_9, b03 = l0_1 + x3 * l0_4 + y3 * l0_7 + z3 * l0_10, c03 = l0_2 + x3 * l0_5 + y3 * l0_8 + z3 * l0_11;
    let a13 = l1_0 + x3 * l1_3 + y3 * l1_6 + z3 * l1_9, b13 = l1_1 + x3 * l1_4 + y3 * l1_7 + z3 * l1_10, c13 = l1_2 + x3 * l1_5 + y3 * l1_8 + z3 * l1_11;

    for (let j = 0; j < m; j++) {
      const cxj = cx[j], cyj = cy[j], czj = cz[j];
      const u0 = wx0[j], v0 = wy0[j], s0 = wz0[j], u1 = wx1[j], v1 = wy1[j], s1 = wz1[j];

      const dx0 = x0 - cxj, dy0 = y0 - cyj, dz0 = z0 - czj, r0 = Math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
      a00 += r0 * u0; b00 += r0 * v0; c00 += r0 * s0;
      a10 += r0 * u1; b10 += r0 * v1; c10 += r0 * s1;

      const dx1 = x1 - cxj, dy1 = y1 - cyj, dz1 = z1 - czj, r1 = Math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
      a01 += r1 * u0; b01 += r1 * v0; c01 += r1 * s0;
      a11 += r1 * u1; b11 += r1 * v1; c11 += r1 * s1;

      const dx2 = x2 - cxj, dy2 = y2 - cyj, dz2 = z2 - czj, r2 = Math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
      a02 += r2 * u0; b02 += r2 * v0; c02 += r2 * s0;
      a12 += r2 * u1; b12 += r2 * v1; c12 += r2 * s1;

      const dx3 = x3 - cxj, dy3 = y3 - cyj, dz3 = z3 - czj, r3 = Math.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3);
      a03 += r3 * u0; b03 += r3 * v0; c03 += r3 * s0;
      a13 += r3 * u1; b13 += r3 * v1; c13 += r3 * s1;
    }

    out0[i] = x0 + a00; out0[i + 1] = y0 + b00; out0[i + 2] = z0 + c00;
    out1[i] = x0 + a10; out1[i + 1] = y0 + b10; out1[i + 2] = z0 + c10;
    out0[i + 3] = x1 + a01; out0[i + 4] = y1 + b01; out0[i + 5] = z1 + c01;
    out1[i + 3] = x1 + a11; out1[i + 4] = y1 + b11; out1[i + 5] = z1 + c11;
    out0[i + 6] = x2 + a02; out0[i + 7] = y2 + b02; out0[i + 8] = z2 + c02;
    out1[i + 6] = x2 + a12; out1[i + 7] = y2 + b12; out1[i + 8] = z2 + c12;
    out0[i + 9] = x3 + a03; out0[i + 10] = y3 + b03; out0[i + 11] = z3 + c03;
    out1[i + 9] = x3 + a13; out1[i + 10] = y3 + b13; out1[i + 11] = z3 + c13;
  }
  for (; i < len; i += 3) {
    const x = X[i], y = X[i + 1], z = X[i + 2];
    let a0 = l0_0 + x * l0_3 + y * l0_6 + z * l0_9, b0 = l0_1 + x * l0_4 + y * l0_7 + z * l0_10, c0 = l0_2 + x * l0_5 + y * l0_8 + z * l0_11;
    let a1 = l1_0 + x * l1_3 + y * l1_6 + z * l1_9, b1 = l1_1 + x * l1_4 + y * l1_7 + z * l1_10, c1 = l1_2 + x * l1_5 + y * l1_8 + z * l1_11;
    for (let j = 0; j < m; j++) {
      const p = x - cx[j], q = y - cy[j], s = z - cz[j], r = Math.sqrt(p * p + q * q + s * s);
      a0 += r * wx0[j]; b0 += r * wy0[j]; c0 += r * wz0[j];
      a1 += r * wx1[j]; b1 += r * wy1[j]; c1 += r * wz1[j];
    }
    out0[i] = x + a0; out0[i + 1] = y + b0; out0[i + 2] = z + c0;
    out1[i] = x + a1; out1[i + 1] = y + b1; out1[i + 2] = z + c1;
  }
  return [out0, out1];
}

const logistic = (c, x) => Math.exp(c.reduce((t, k, i) => t + k * x[i], 0));
/** Fat share of the body, fat : lean of arms, legs and trunk, visceral area (cm2) and lean shares that body scans show for such a person. */
export function scanTargets(anatomy, person) {
  const f = anatomy.fat, s = (person.height - f.stature) / 0.07, b = Math.log(person.bmi / 27) / 0.2, a = (Math.min(person.age, 80) - 45) / 17, female = person.sex === 'female';
  const w = Math.log(person.tape.waist_girth_iliac / person.height / 0.57) / 0.14, x = [1, s, b, b * b, a, a * a, w, Math.log(person.tape.arm_girth / person.height / 0.2) / 0.12, 0, 0], fat = Math.min(0.62, Math.max(0.05, logistic(f.fat, x)));
  const g = Math.log(fat / (female ? 0.4 : 0.28)) / 0.2; x[8] = g; x[9] = g * g;
  return { share: fat, total: fat * person.weight, ratio: [logistic(f.arm, x), logistic(f.leg, x), logistic(f.trunk, x)], visceral: logistic(f.vat, x), lean: { arm: logistic(f.leanArm, x), leg: logistic(f.leanLeg, x) }, skinfold: { triceps: logistic(f.tri, x), subscapular: logistic(f.sub, x) } };
}

/** Signed litres of the triangles `list`, seen from the point c(part) of each. */
function cones(P, index, list, part, c, flip, out) {
  for (let i = 0; i < list.length; i++) {
    const t = list[i] * 3, q = c[part[i]], sgn = flip ? flip(list[i]) : 1, a = index[t] * 3, b = index[t + 1] * 3, d = index[t + 2] * 3, o = P[a] < 0 && q.left ? q.right : q.left ?? q;
    const ax = P[a] - o[0], ay = P[a + 1] - o[1], az = P[a + 2] - o[2], bx = P[b] - o[0], by = P[b + 1] - o[1], bz = P[b + 2] - o[2], dx = P[d] - o[0], dy = P[d + 1] - o[1], dz = P[d + 2] - o[2];
    out[part[i]] += (sgn * (ax * (by * dz - bz * dy) + ay * (bz * dx - bx * dz) + az * (bx * dy - by * dx)) * 1000) / 6;
  }
  return out;
}
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Outward normals and area share of every skin vertex. */
function skinNormals(P, faces, list) {
  const N = new Float32Array(P.length), area = new Float32Array(P.length / 3);
  for (const f of list) {
    const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2], ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2], vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx, s = Math.hypot(x, y, z) / 6;
    for (const v of [a, b, c]) { N[v * 3] += x; N[v * 3 + 1] += y; N[v * 3 + 2] += z; area[v] += s; }
  }
  for (let v = 0; v < area.length; v++) { const l = Math.hypot(N[v * 3], N[v * 3 + 1], N[v * 3 + 2]) || 1; N[v * 3] /= l; N[v * 3 + 1] /= l; N[v * 3 + 2] /= l; }
  return { N, area };
}

/**
 * Fit the anatomy to a decoded adult. Returns positions of the network in the rest pose (`rest` is the skin it was made for, which is
 * moved by `offset` metres away from head, hands and feet so that the tissues add up to the person's weight).
 * `quick` leaves out the search for folds and stops at a coarser balance: for sliders.
 */
export function fitAnatomy(people, anatomy, person, options) { const g = fitting(people, anatomy, person, options); for (;;) { const s = g.next(); if (s.done) return s.value; } }
/** The same as a generator: it stops many times a second, and gives the result at the end. */
export function* fitting(people, anatomy, person, { closeWeight = true, quick = false } = {}) {
  if (!person.shape) throw new RangeError('Only adults have an anatomy'); // this model is made from adults and is never used for children
  if (anatomy.sex !== person.sex) throw new RangeError('This anatomy belongs to the other sex');
  const { model, rig, bodies, faces } = people, body = bodies[person.sex], a = anatomy;
  yield; a.spread ??= factor(a.centres); yield;
  const twins = [a.lean.bmi, a.lean.bmi * FULLER].map((bmi) => {
    const t = { ...person, bmi, fatPads: null }; t.shape = shapeCoefficients(model, person.sex, t, person.axes, Array.from(person.shape.slice(-model.skew)));
    const r = restBody(rig, body, t); sculptBreastCleft(r.positions, t); return r;
  });
  const rest = restBody(rig, body, person); sculptSoftFatPads(rest.positions, person); sculptMuscleTone(rest.positions, people.faces, people.muscle, person); sculptBreastCleft(rest.positions, person);
  const lean = twins[0], J = rest.joints, S0 = rest.positions, { N, area } = skinNormals(S0, faces, a.skinFace);
  // 1. frame: the skins of two twins, moved onto the person's joints. All frames between and a little beyond them are blends of the two
  yield;
  const { n } = a.spread, k0 = a.centre.length;
  const twinWeights = twins.map((twin) => {
    const D = new Float64Array(n * 3), move = rig.standing.map((_, d) => { const j = d < J.length ? d : rig.joints.indexOf(rig.helpers[d - J.length].on); return J[j].map((x, c) => x - twin.joints[j][c]); });
    for (let i = 0; i < k0; i++) {
      const v = a.centre[i];
      for (let c = 0; c < 3; c++) { let d = twin.positions[v * 3 + c] - a.centres[i * 3 + c]; for (let k = 0; k < 4; k++) d += rig.skinWeight[v * 4 + k] * move[rig.from[v * 4 + k]][c]; D[i * 3 + c] = d; }
    }
    for (let j = 0; j < J.length; j++) for (let c = 0; c < 3; c++) D[(k0 + j) * 3 + c] = J[j][c] - a.centres[(k0 + j) * 3 + c];
    return solve(a.spread, D);
  });
  yield;
  const [inside0, inside1] = carryBoth(a.centres, twinWeights[0], twinWeights[1], a.positions);
  yield;
  const [border0, border1] = carryBoth(a.centres, twinWeights[0], twinWeights[1], a.borderPoint);
  yield;
  const frames = [{ frame: inside0, border: border0 }, { frame: inside1, border: border1 }];
  const [thin, full] = frames, frame = thin.frame.slice(), border = thin.border.slice(); let build = 0;
  const blend = (s) => { build = s; for (let i = 0; i < frame.length; i++) frame[i] = thin.frame[i] + s * (full.frame[i] - thin.frame[i]); for (let i = 0; i < border.length; i++) border[i] = thin.border[i] + s * (full.border[i] - thin.border[i]); };
  // 2. fat under the skin. Skin points above the border nodes, and the depth of the lean muscles there
  const inner = a.inner, B = a.nodes - inner, E = new Float32Array(a.nodes * 3), kappa = [1, 1, 1, 1], S = S0.slice();
  const mask = new Float32Array(S.length / 3), limb = (v) => a.skinRegion[v], still = [1, 4, 7, 10, 13]; // head, hands, feet keep their size
  const jl = (name) => J[rig.joints.indexOf(name)], neckY = jl('neck')[1], headY = jl('head')[1], ankle = jl('left_foot')[1];
  for (let v = 0; v < mask.length; v++) { let s = still.includes(limb(v)) ? 0 : 1; for (let k = 0; k < 4; k++) if (/_(hand|foot|toe|eye)|^head/.test(rig.joints[rig.from[v * 4 + k]] ?? '')) s *= 1 - rig.skinWeight[v * 4 + k]; mask[v] = s * (1 - smooth(neckY, headY, S0[v * 3 + 1])) * smooth(ankle, ankle + 0.06, S0[v * 3 + 1]); }
  const dermis = (v) => a.dermis[a.skinRegion[v]] / 1000, normal = new Float32Array(B * 3), depth = new Float32Array(B), least = new Float32Array(B);
  const measure = () => {
    for (let i = 0; i < B; i++) {
      let x = 0, y = 0, z = 0, p = 0, q = 0, r = 0, t = 0;
      for (let k = 0; k < 3; k++) { const v = a.borderSkin[i * 3 + k], s = a.borderShare[i * 3 + k] / 255; x += s * S[v * 3]; y += s * S[v * 3 + 1]; z += s * S[v * 3 + 2]; p += s * N[v * 3]; q += s * N[v * 3 + 1]; r += s * N[v * 3 + 2]; t += s * dermis(v); }
      const l = Math.hypot(p, q, r) || 1; p /= l; q /= l; r /= l; normal[i * 3] = p; normal[i * 3 + 1] = q; normal[i * 3 + 2] = r;
      depth[i] = (x - border[i * 3]) * p + (y - border[i * 3 + 1]) * q + (z - border[i * 3 + 2]) * r; least[i] = t + COVER;
    }
  };
  const thickness = () => {
    for (let i = 0; i < B; i++) {
      let k = 1; for (let r = 0; r < 4; r++) k += (a.borderRegion[i * 4 + r] / 255) * (kappa[r] - 1);
      const thick = k < 1 ? k * depth[i] : depth[i] + Math.min((k - 1) * SINK, a.borderRoom[i] / 5000), e = depth[i] - Math.max(thick, least[i]), o = (inner + i) * 3; E[o] = e * normal[i * 3]; E[o + 1] = e * normal[i * 3 + 1]; E[o + 2] = e * normal[i * 3 + 2];
    }
  };
  const X = frame.slice();
  const { cell: aCell, give: aGive, frac: aFrac, cells: aCells } = a;
  const inv255 = 1 / 255;
  const place = (v) => {
    const c = aCell[v]; if (c === 65535) return;
    const gRaw = aGive[v]; if (!gRaw) return;
    const g = gRaw * inv255, v3 = v * 3;
    const fx = aFrac[v3] * inv255, fy = aFrac[v3 + 1] * inv255, fz = aFrac[v3 + 2] * inv255;
    const ux = 1 - fx, uy = 1 - fy, uz = 1 - fz, c8 = c * 8;
    const w00 = ux * uy, w01 = ux * fy, w10 = fx * uy, w11 = fx * fy;
    const s0 = w00 * uz, s1 = w00 * fz, s2 = w01 * uz, s3 = w01 * fz;
    const s4 = w10 * uz, s5 = w10 * fz, s6 = w11 * uz, s7 = w11 * fz;
    const o0 = aCells[c8] * 3, o1 = aCells[c8 + 1] * 3, o2 = aCells[c8 + 2] * 3, o3 = aCells[c8 + 3] * 3;
    const o4 = aCells[c8 + 4] * 3, o5 = aCells[c8 + 5] * 3, o6 = aCells[c8 + 6] * 3, o7 = aCells[c8 + 7] * 3;
    const x = s0 * E[o0] + s1 * E[o1] + s2 * E[o2] + s3 * E[o3] + s4 * E[o4] + s5 * E[o5] + s6 * E[o6] + s7 * E[o7];
    const y = s0 * E[o0 + 1] + s1 * E[o1 + 1] + s2 * E[o2 + 1] + s3 * E[o3 + 1] + s4 * E[o4 + 1] + s5 * E[o5 + 1] + s6 * E[o6 + 1] + s7 * E[o7 + 1];
    const z = s0 * E[o0 + 2] + s1 * E[o1 + 2] + s2 * E[o2 + 2] + s3 * E[o3 + 2] + s4 * E[o4 + 2] + s5 * E[o5 + 2] + s6 * E[o6 + 2] + s7 * E[o7 + 2];
    X[v3] = frame[v3] + g * x; X[v3 + 1] = frame[v3 + 1] + g * y; X[v3 + 2] = frame[v3 + 2] + g * z;
  };
  // 3. give: soft tissue in equilibrium between bones and the border
  const relax = (rounds) => {
    const { near, pull, invDiag } = a;
    for (let r = 0; r < rounds; r++) {
      const u = r ? 1.8 : 1;
      for (let i = 0; i < inner; i++) {
        const o = i * 3, k0 = i * 6;
        let x = push[o], y = push[o + 1], z = push[o + 2];
        for (let k = k0; k < k0 + 6; k++) {
          const c = pull[k]; if (!c) continue;
          const j = near[k] * 3;
          x += c * E[j]; y += c * E[j + 1]; z += c * E[j + 2];
        }
        const d = invDiag[i];
        E[o] += u * (x * d - E[o]); E[o + 1] += u * (y * d - E[o + 1]); E[o + 2] += u * (z * d - E[o + 2]);
      }
    }
  };
  /** Limits squeezing and shearing between neighbouring nodes; what goes beyond is handed on to the next cell. The field cannot fold. */
  const limit = (rounds = 300) => {
    const h = a.step, sqH = -SQUEEZE * h, shH = SHEAR * h, tol = 0.02 * h, active = a.activeAlong;
    for (let r = 0; r < rounds; r++) {
      let most = 0;
      for (let k = 0; k < 3; k++) {
        const { p3, s3, wu, wv } = active[k], len = p3.length;
        for (let i = 0; i < len; i++) {
          const po = p3[i], so = s3[i], fu = wu[i], fv = wv[i];
          for (let c = 0; c < 3; c++) {
            const d = E[so + c] - E[po + c];
            const g = c === k ? (sqH > d ? sqH - d : 0) : d > shH ? shH - d : d < -shH ? -shH - d : 0;
            if (!g) continue;
            const ag = g < 0 ? -g : g;
            if (ag > most) most = ag;
            E[po + c] -= fu * g;
            E[so + c] += fv * g;
          }
        }
      }
      if (most < tol) break;
    }
  };
  // parts are cut where a scanner's operator cuts them: at the shoulder joints, from the crotch through the hips, under the skull. Each
  // volume is summed as cones from a point on its cut, to which the cut itself adds nothing.
  // The cuts go by the bones of the lean twin: the rig's own joints move outwards with weight, bones do not.
  const jt = (name) => lean.joints[rig.joints.indexOf(name)], along = {};
  const socket = (side) => { const p = jt(`${side}_arm`), q = jt(`${side}_elbow`), u = q.map((x, c) => x - p[c]), l = Math.hypot(...u), s = u.map((x, c) => x / l + (c ? 0 : side === 'left' ? 1 : -1)), k = Math.hypot(...s); along[side] = s.map((x) => x / k); return p.map((x, c) => x - (a.socket * s[c]) / k); };
  const crotch = rig.landmarks.crotch * 3, cut = { 0: { left: socket('left'), right: socket('right') }, 1: [0, S0[crotch + 1], S0[crotch + 2]], 2: [0, jl('spine_2')[1], jl('spine_2')[2]], 3: [0, headY - 0.012, jl('head')[2]] };
  const slope = (jt('left_leg')[1] - a.neck[1] - S0[crotch + 1]) / (jt('left_leg')[0] + a.neck[0]);
  const crotchY0 = S0[crotch + 1];
  const cutL = cut[0].left, cutR = cut[0].right, alongL = along.left, alongR = along.right;
  const cut1 = cut[1], cut2 = cut[2], cut3 = cut[3];
  /** Part of each triangle: 0 arm, 1 leg, 2 trunk, 3 head. */
  const divide = (P, idx, list, may, out = new Uint8Array(may.length)) => {
    const third = 1 / 3;
    for (let i = 0; i < may.length; i++) {
      const p = may[i], t = list[i] * 3;
      const a0 = idx[t] * 3, a1 = idx[t + 1] * 3, a2 = idx[t + 2] * 3;
      const x0 = (P[a0] + P[a1] + P[a2]) * third;
      const x1 = (P[a0 + 1] + P[a1 + 1] + P[a2 + 1]) * third;
      const x2 = (P[a0 + 2] + P[a1 + 2] + P[a2 + 2]) * third;
      if (p === ARM) {
        const o = x0 < 0 ? cutR : cutL, n = x0 < 0 ? alongR : alongL;
        out[i] = (x0 - o[0]) * n[0] + (x1 - o[1]) * n[1] + (x2 - o[2]) * n[2] > 0 ? ARM : TRUNK;
      } else {
        out[i] = p === TRUNK && x1 < crotchY0 + slope * Math.abs(x0) ? LEG : p;
      }
    }
    return out;
  };
  const outside = (t) => (a.sides[t * 2] ? 1 : -1), litres = (P, list, part, f) => cones(P, f ?? a.index, list, part, cut, f ? null : outside, [0, 0, 0, 0]);
  const total = (P, index, list, flip) => cones(P, index, list, zero(list.length), { 0: cut[2] }, flip, [0])[0];
  const target = scanTargets(a, person), index = Object.fromEntries(a.tissues.map((t, i) => [t.name, i])), loose = index['loose tissue'], belly = index['belly fat'], organsL = VISCERAL * target.visceral;
  const skinPart = divide(S0, faces, a.skinFace, a.skinPart), musclePartBuf = new Uint8Array(a.musclePart.length);
  let musclePart = divide(frame, a.index, a.surface, a.musclePart, musclePartBuf), volume = null, skinL, dermisL, fatL, offset = 0;
  const skins = () => {
    skinL = litres(S, a.skinFace, skinPart, faces); skinL[TRUNK] = total(S, faces, a.skinFace, null) - skinL[ARM] - skinL[LEG] - skinL[HEAD]; dermisL = [0, 0, 0, 0];
    a.skinFace.forEach((f, i) => { const [p, q, r] = [faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]], ux = S[q * 3] - S[p * 3], uy = S[q * 3 + 1] - S[p * 3 + 1], uz = S[q * 3 + 2] - S[p * 3 + 2], vx = S[r * 3] - S[p * 3], vy = S[r * 3 + 1] - S[p * 3 + 1], vz = S[r * 3 + 2] - S[p * 3 + 2];
      dermisL[skinPart[i]] += (Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2) * dermis(p) * 1000; });
  };
  /** Litres of fat between dermis and muscle in each part. */
  const under = () => {
    thickness();
    const sv = a.surfaceVertices;
    for (let i = 0; i < sv.length; i++) place(sv[i]);
    return (fatL = beneath());
  };
  const beneath = () => {
    const { surfTri, surfSgn } = a, mSurf = surfSgn.length;
    const c20 = cut2[0], c21 = cut2[1], c22 = cut2[2];
    let q0 = 0, q1 = 0, q3 = 0, all = 0;
    for (let i = 0; i < mSurf; i++) {
      const i3 = i * 3, ia = surfTri[i3], ib = surfTri[i3 + 1], id = surfTri[i3 + 2], sgn = surfSgn[i];
      const pax = X[ia], pay = X[ia + 1], paz = X[ia + 2];
      const pbx = X[ib], pby = X[ib + 1], pbz = X[ib + 2];
      const pdx = X[id], pdy = X[id + 1], pdz = X[id + 2];
      {
        const ax = pax - c20, ay = pay - c21, az = paz - c22;
        const bx = pbx - c20, by = pby - c21, bz = pbz - c22;
        const dx = pdx - c20, dy = pdy - c21, dz = pdz - c22;
        all += (sgn * (ax * (by * dz - bz * dy) + ay * (bz * dx - bx * dz) + az * (bx * dy - by * dx)) * 1000) / 6;
      }
      const p = musclePart[i];
      if (p !== TRUNK) {
        const o = p === ARM ? (pax < 0 ? cutR : cutL) : p === LEG ? cut1 : cut3;
        const o0 = o[0], o1 = o[1], o2 = o[2];
        const ax = pax - o0, ay = pay - o1, az = paz - o2;
        const bx = pbx - o0, by = pby - o1, bz = pbz - o2;
        const dx = pdx - o0, dy = pdy - o1, dz = pdz - o2;
        const val = (sgn * (ax * (by * dz - bz * dy) + ay * (bz * dx - bx * dz) + az * (bx * dy - by * dx)) * 1000) / 6;
        if (p === ARM) q0 += val;
        else if (p === LEG) q1 += val;
        else q3 += val;
      }
    }
    const q2 = all - q0 - q1 - q3;
    return [skinL[0] - dermisL[0] - q0, skinL[1] - dermisL[1] - q1, skinL[2] - dermisL[2] - q2, skinL[3] - dermisL[3] - q3];
  };
  const everything = () => { for (let v = 0; v < a.count; v++) place(v); musclePart = divide(X, a.index, a.surface, a.musclePart, musclePartBuf); volume = tissueLitres(a, X); resize(); };
  const kg = (l, k) => l * DENSITY[k] * LIPID[k], share = a.share['loose tissue'];
  /** Fat of a part apart from what lies under the skin. */
  const within = (p) => kg(volume[loose] * share[p], 'loose tissue') + (p === TRUNK ? kg(volume[belly], 'belly fat') : 0) + volume.muscle * DENSITY.muscle * LIPID.muscle * [0.13, 0.45, 0.4, 0.02][p];
  /** Fat (kg) wanted in each part: its scanned share of what the part weighs, all moved alike so that they add up to the body's fat. */
  const wanted = () => {
    const M = skinL.map((v, p) => v * DENSITY_OF_PART[p]), rest_ = target.total - kg(fatL[HEAD], 'fat') - within(HEAD); let lo = -3, hi = 3;
    const at = (d) => target.ratio.map((r, p) => (M[p] * r * Math.exp(d)) / (1 + r * Math.exp(d)));
    for (let i = 0; i < 40; i++) { const d = (lo + hi) / 2; if (at(d).reduce((t, v) => t + v, 0) > rest_) hi = d; else lo = d; }
    target.shift = Math.exp(lo); target.parts = [...at(lo), kg(fatL[HEAD], 'fat') + within(HEAD)]; target.scan = target.ratio.map((r) => r / (1 + r)); target.mass = M;
  };
  const want = (p) => (target.parts[p] - within(p)) / (DENSITY.fat * LIPID.fat);
  const bias = [0, 0, 0, 0]; // litres that the limits below add to what the shares give
  /** Regula falsi on one share. The head keeps the fat that its frame leaves; what it lacks or has too much goes to the trunk. */
  const bend = (r, p) => {
    let lo = 0.12, hi = 3, x = kappa[r]; under(); const goal = Math.max(0.01, want(p) - bias[p]);
    for (let i = 0; i < 9; i++) { kappa[r] = x; const e = under()[p] - goal; if (Math.abs(e) < 0.004 * goal + 0.003) break; if (e > 0) hi = x; else lo = x; const g = x * Math.max(0.5, Math.min(1.9, goal / Math.max(fatL[p], 0.02))); x = g > lo && g < hi ? g : (lo + hi) / 2; }
  };
  // Organs and the wall of the belly grow or shrink by a strain of their own until they have their size; the fat beside them fills the room.
  const muscles0 = a.tissues.reduce((t, q) => t + (q.layer === 'muscle' ? q.litres : 0), 0), size = (person.height / a.lean.height) ** 2, fuller = person.bmi / a.lean.bmi, growth = new Float32Array(a.sized.length), push = new Float32Array(inner * 3);
  const ownBuf = new Float32Array(a.nodes);
  const resize = () => {
    const { stuffShare, stuff, near, pull } = a;
    a.sized.forEach((t, i) => { const goal = a.tissues[t].litres * (Number.isNaN(a.grows[i]) ? volume.muscle / muscles0 : size * fuller ** a.grows[i]); growth[i] = Math.max(-0.45, Math.min(0.2, growth[i] + (goal / Math.max(volume[t], 0.2 * goal)) ** (1 / 3) - 1)); });
    for (let i = 0; i < a.nodes; i++) ownBuf[i] = (stuffShare[i] * inv255) * growth[stuff[i]];
    const halfStep = a.step / 2;
    for (let i = 0; i < inner; i++) {
      const i6 = i * 6, i3 = i * 3, oi = ownBuf[i];
      for (let k = 0; k < 3; k++) {
        const p = near[i6 + k * 2], q = near[i6 + k * 2 + 1];
        push[i3 + k] = halfStep * ((q === 65535 ? 0 : pull[i6 + k * 2 + 1] * (oi + ownBuf[q])) - (p === 65535 ? 0 : pull[i6 + k * 2] * (oi + ownBuf[p])));
      }
    }
  };
  const mass = () => { let t = 0; a.tissues.forEach((q, i) => { if (i) t += volume[i] * densityOf(q); }); return t + fatL.reduce((s, v) => s + v, 0) * DENSITY.fat + dermisL.reduce((s, v) => s + v, 0) * DENSITY.skin; };
  const moved = area.reduce((s, x, v) => s + x * mask[v], 0) * 1000; // litres per metre of offset
  skins(); measure(); everything();
  // The frame's leanness is the knob of the trunk, the thickness of the muscles that of arms and legs, the wall of the belly that of the
  // fat among the organs, and the skin that of the weight. All depend on each other a little, so they are turned in turns.
  const secant = (at, least_, most, first) => { let x0 = null, y0 = 0, g = first; return (x, y) => { if (x0 !== null && Math.abs(x - x0) > 1e-3) { const s = (y - y0) / (x - x0); if (s < first * 0.2 && s > first * 5) g = s; } x0 = x; y0 = y; return Math.min(most, Math.max(least_, x - y / g)); }; };
  const nextFrame = secant(0, THIN, STOUT, -0.4 * skinL[TRUNK] * (FULLER - 1)); let nextBelly = null, folded = 0;
  for (let i = 0; i < 4; i++) { // a first guess from the fat of the whole body
    under(); wanted(); const e = fatL[ARM] + fatL[LEG] + fatL[TRUNK] - want(ARM) - want(LEG) - want(TRUNK); if (Math.abs(e) < 0.3) break;
    blend(Math.max(THIN, Math.min(STOUT, build + e / (0.4 * skinL.reduce((t, v) => t + v, 0) * (FULLER - 1))))); measure();
  }
  everything();
  for (let pass = 0; pass < (quick ? 1 : 3); pass++) {
    for (let round = 0; round < (quick ? 4 : 8); round++) {
      yield; wanted(); bend(0, ARM); bend(1, LEG); if (build <= THIN || build >= STOUT) bend(2, TRUNK); relax(round || pass ? 30 : 100); everything();
      nextBelly ??= secant(1, 0.3, 1.6, -Math.max(1.2, 0.35 * fatL[TRUNK]));
      const trunk = beneath()[TRUNK] - want(TRUNK) + bias[TRUNK], inside_ = volume[belly] - organsL, gap = closeWeight ? person.weight - mass() : 0, s = nextFrame(build, trunk), k = nextBelly(kappa[3], inside_);
      const done = (Math.abs(trunk) < 0.006 * want(TRUNK) || s === build) && (Math.abs(inside_) < 0.04 * organsL + 0.02 || k === kappa[3]) && Math.abs(gap) < 0.002 * person.weight; if (done && round) break;
      blend(s); kappa[3] = k; if (closeWeight) { offset = Math.min(0.004, Math.max(-0.004, offset + gap / DENSITY.muscle / moved)); for (let i = 0; i < S.length; i++) S[i] = S0[i] + N[i] * mask[(i / 3) | 0] * offset; skins(); } measure();
    }
    wanted(); under(); const before = fatL.slice(); limit(); everything(); if (!quick) { yield; a.links ??= links(a.positions, a.index, a.sides, a.fixed); yield; folded = yield* unfold(a.links, a.index, a.fixed, frame, X); } volume = tissueLitres(a, X); fatL = beneath(); wanted();
    const parts = [ARM, LEG, TRUNK]; for (const p of parts) bias[p] = fatL[p] - before[p];
    if (parts.every((p) => Math.abs(fatL[p] - want(p)) < 0.015 * want(p) + 0.01)) break;
  }
  const kilos = a.tissues.map((q, i) => (i ? volume[i] * densityOf(q) : 0)), fat = PARTS.map((_, p) => kg(fatL[p], 'fat') + within(p));
  return { positions: X, frame, rest: { ...rest, positions: S }, anatomy: a, person, offset, folded, build, kappa: [...kappa], target, tissues: a.tissues.map((q, i) => ({ ...q, litres: volume[i], kg: kilos[i] })), skin: { litres: dermisL.reduce((s, v) => s + v, 0) }, under: { litres: fatL }, body: { litres: skinL.reduce((s, v) => s + v, 0) }, parts: { litres: skinL },
    fat, visceral: volume[belly], weight: mass() };
}
const zeros = new Map(), zero = (n) => { if (!zeros.has(n)) zeros.set(n, new Uint8Array(n)); return zeros.get(n); };
export const densityOf = (t) => DENSITY[t.name] ?? DENSITY[t.layer] ?? 1.05;

/** Litres of every tissue: each triangle counts for the two it separates. `muscle` is the sum over all muscles. */
export function tissueLitres(a, P) {
  const v = new Float64Array(a.tissues.length), { index, pairs } = a;
  for (const [p, q, from, n] of pairs) {
    let s = 0;
    for (let i = from * 3; i < (from + n) * 3; i += 3) { const x = index[i] * 3, y = index[i + 1] * 3, z = index[i + 2] * 3; s += P[x] * (P[y + 1] * P[z + 2] - P[y + 2] * P[z + 1]) + P[x + 1] * (P[y + 2] * P[z] - P[y] * P[z + 2]) + P[x + 2] * (P[y] * P[z + 1] - P[y + 1] * P[z]); }
    s = (s * 1000) / 6; v[p] += s; v[q] -= s;
  }
  v.muscle = a.tissues.reduce((t, q, i) => t + (q.layer === 'muscle' ? v[i] : 0), 0);
  return v;
}
