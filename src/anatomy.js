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
  // pairs of neighbouring nodes along +x, +y and +z
  const along = [[], [], []], pair = new Set();
  const join = (p, q, k) => { const id_ = p * 65536 + q; if (!pair.has(id_)) { pair.add(id_); along[k].push(p, q); } };
  for (let i = 0; i < n; i++) for (let k = 0; k < 6; k++) { const j = a.near[i * 6 + k]; if (j !== 65535) k & 1 ? join(j, i, k >> 1) : join(i, j, k >> 1); }
  for (let c = 0; c < a.cells.length; c += 8) for (let k = 0; k < 8; k++) for (const [bit, d] of [[4, 0], [2, 1], [1, 2]]) if (!(k & bit)) join(a.cells[c + k], a.cells[c + k + bit], d);
  a.along = along.map((x) => Uint16Array.from(x));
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
    for (let j = 0; j < i; j++) A[i * n + j] = A[j * n + i] = Math.hypot(C[i * 3] - C[j * 3], C[i * 3 + 1] - C[j * 3 + 1], C[i * 3 + 2] - C[j * 3 + 2]);
    A[i * n + m] = A[m * n + i] = 1;
    for (let k = 0; k < 3; k++) A[i * n + m + 1 + k] = A[(m + 1 + k) * n + i] = C[i * 3 + k];
  }
  for (let c = 0; c < n; c++) {
    let p = c; for (let i = c + 1; i < n; i++) if (Math.abs(A[i * n + c]) > Math.abs(A[p * n + c])) p = i;
    if (p !== c) { const r = A.slice(c * n, c * n + n); A.copyWithin(c * n, p * n, p * n + n); A.set(r, p * n); [order[c], order[p]] = [order[p], order[c]]; }
    const top = A.subarray(c * n, c * n + n), d = 1 / top[c];
    for (let i = c + 1; i < n; i++) { const row = A.subarray(i * n, i * n + n), f = row[c] * d; row[c] = f; if (f) for (let j = c + 1; j < n; j++) row[j] -= f * top[j]; }
  }
  return { A, order, n, m };
}
function solve({ A, order, n }, D) { // D: n x 3
  const x = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) { let a = D[order[i] * 3], b = D[order[i] * 3 + 1], c = D[order[i] * 3 + 2]; for (let j = 0, r = i * n; j < i; j++) { const f = A[r + j]; a -= f * x[j * 3]; b -= f * x[j * 3 + 1]; c -= f * x[j * 3 + 2]; } x[i * 3] = a; x[i * 3 + 1] = b; x[i * 3 + 2] = c; }
  for (let i = n - 1; i >= 0; i--) { let a = x[i * 3], b = x[i * 3 + 1], c = x[i * 3 + 2]; const r = i * n; for (let j = i + 1; j < n; j++) { const f = A[r + j]; a -= f * x[j * 3]; b -= f * x[j * 3 + 1]; c -= f * x[j * 3 + 2]; } const d = A[r + i]; x[i * 3] = a / d; x[i * 3 + 1] = b / d; x[i * 3 + 2] = c / d; }
  return x;
}
/** X plus the interpolated displacement. */
function carry(C, w, X) {
  const m = C.length / 3, out = new Float32Array(X.length), cx = new Float64Array(m), cy = new Float64Array(m), cz = new Float64Array(m), wx = new Float64Array(m), wy = new Float64Array(m), wz = new Float64Array(m), L = w.subarray(m * 3);
  for (let j = 0; j < m; j++) { cx[j] = C[j * 3]; cy[j] = C[j * 3 + 1]; cz[j] = C[j * 3 + 2]; wx[j] = w[j * 3]; wy[j] = w[j * 3 + 1]; wz[j] = w[j * 3 + 2]; }
  for (let i = 0; i < X.length; i += 3) {
    const x = X[i], y = X[i + 1], z = X[i + 2]; let a = L[0] + x * L[3] + y * L[6] + z * L[9], b = L[1] + x * L[4] + y * L[7] + z * L[10], c = L[2] + x * L[5] + y * L[8] + z * L[11];
    for (let j = 0; j < m; j++) { const p = x - cx[j], q = y - cy[j], s = z - cz[j], r = Math.sqrt(p * p + q * q + s * s); a += r * wx[j]; b += r * wy[j]; c += r * wz[j]; }
    out[i] = x + a; out[i + 1] = y + b; out[i + 2] = z + c;
  }
  return out;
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
  const { m, n } = a.spread, k0 = a.centre.length, frames = [];
  for (const twin of twins) {
    const D = new Float64Array(n * 3), move = rig.standing.map((_, d) => { const j = d < J.length ? d : rig.joints.indexOf(rig.helpers[d - J.length].on); return J[j].map((x, c) => x - twin.joints[j][c]); });
    for (let i = 0; i < k0; i++) {
      const v = a.centre[i];
      for (let c = 0; c < 3; c++) { let d = twin.positions[v * 3 + c] - a.centres[i * 3 + c]; for (let k = 0; k < 4; k++) d += rig.skinWeight[v * 4 + k] * move[rig.from[v * 4 + k]][c]; D[i * 3 + c] = d; }
    }
    for (let j = 0; j < J.length; j++) for (let c = 0; c < 3; c++) D[(k0 + j) * 3 + c] = J[j][c] - a.centres[(k0 + j) * 3 + c];
    const w = solve(a.spread, D); yield; const inside = carry(a.centres, w, a.positions); yield; frames.push({ frame: inside, border: carry(a.centres, w, a.borderPoint) }); yield;
  }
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
  const place = (v) => {
    const c = a.cell[v]; if (c === 65535) return;
    const g = a.give[v] / 255; if (!g) return;
    const fx = a.frac[v * 3] / 255, fy = a.frac[v * 3 + 1] / 255, fz = a.frac[v * 3 + 2] / 255; let x = 0, y = 0, z = 0;
    for (let k = 0; k < 8; k++) { const o = a.cells[c * 8 + k] * 3, s = (k & 4 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy) * (k & 1 ? fz : 1 - fz); x += s * E[o]; y += s * E[o + 1]; z += s * E[o + 2]; }
    X[v * 3] = frame[v * 3] + g * x; X[v * 3 + 1] = frame[v * 3 + 1] + g * y; X[v * 3 + 2] = frame[v * 3 + 2] + g * z;
  };
  // 3. give: soft tissue in equilibrium between bones and the border
  const relax = (rounds) => {
    const { near, pull, diagonal } = a;
    for (let r = 0; r < rounds; r++) for (let i = 0; i < inner; i++) {
      let x = push[i * 3], y = push[i * 3 + 1], z = push[i * 3 + 2]; for (let k = i * 6; k < i * 6 + 6; k++) { const c = pull[k]; if (!c) continue; const j = near[k] * 3; x += c * E[j]; y += c * E[j + 1]; z += c * E[j + 2]; }
      const d = 1 / diagonal[i], o = i * 3, u = r ? 1.8 : 1; E[o] += u * (x * d - E[o]); E[o + 1] += u * (y * d - E[o + 1]); E[o + 2] += u * (z * d - E[o + 2]);
    }
  };
  /** Limits squeezing and shearing between neighbouring nodes; what goes beyond is handed on to the next cell. The field cannot fold. */
  const limit = (rounds = 300) => {
    const h = a.step, { pinned } = a;
    for (let r = 0; r < rounds; r++) {
      let most = 0;
      for (let k = 0; k < 3; k++) for (let i = 0, q = a.along[k]; i < q.length; i += 2) {
        const p = q[i], s = q[i + 1], u = pinned[p] ? 0 : 1, v = pinned[s] ? 0 : 1; if (!u && !v) continue;
        for (let c = 0; c < 3; c++) { const d = E[s * 3 + c] - E[p * 3 + c], g = c === k ? Math.max(0, -SQUEEZE * h - d) : d > SHEAR * h ? SHEAR * h - d : d < -SHEAR * h ? -SHEAR * h - d : 0; if (!g) continue; most = Math.max(most, Math.abs(g)); const f = (1.05 * g) / (u + v); E[p * 3 + c] -= u * f; E[s * 3 + c] += v * f; }
      }
      if (most < 0.02 * h) break;
    }
  };
  // parts are cut where a scanner's operator cuts them: at the shoulder joints, from the crotch through the hips, under the skull. Each
  // volume is summed as cones from a point on its cut, to which the cut itself adds nothing.
  // The cuts go by the bones of the lean twin: the rig's own joints move outwards with weight, bones do not.
  const jt = (name) => lean.joints[rig.joints.indexOf(name)], along = {};
  const socket = (side) => { const p = jt(`${side}_arm`), q = jt(`${side}_elbow`), u = q.map((x, c) => x - p[c]), l = Math.hypot(...u), s = u.map((x, c) => x / l + (c ? 0 : side === 'left' ? 1 : -1)), k = Math.hypot(...s); along[side] = s.map((x) => x / k); return p.map((x, c) => x - (a.socket * s[c]) / k); };
  const crotch = rig.landmarks.crotch * 3, cut = { 0: { left: socket('left'), right: socket('right') }, 1: [0, S0[crotch + 1], S0[crotch + 2]], 2: [0, jl('spine_2')[1], jl('spine_2')[2]], 3: [0, headY - 0.012, jl('head')[2]] };
  const slope = (jt('left_leg')[1] - a.neck[1] - S0[crotch + 1]) / (jt('left_leg')[0] + a.neck[0]);
  /** Part of each triangle: 0 arm, 1 leg, 2 trunk, 3 head. */
  const divide = (P, index, list, may) => may.map((p, i) => {
    const t = list[i] * 3, x = [0, 1, 2].map((c) => (P[index[t] * 3 + c] + P[index[t + 1] * 3 + c] + P[index[t + 2] * 3 + c]) / 3);
    if (p === ARM) { const side = x[0] < 0 ? 'right' : 'left', o = cut[0][side], n = along[side]; if ((x[0] - o[0]) * n[0] + (x[1] - o[1]) * n[1] + (x[2] - o[2]) * n[2] > 0) return ARM; return TRUNK; }
    return p === TRUNK && x[1] < S0[crotch + 1] + slope * Math.abs(x[0]) ? LEG : p;
  });
  const outside = (t) => (a.sides[t * 2] ? 1 : -1), litres = (P, list, part, f) => cones(P, f ?? a.index, list, part, cut, f ? null : outside, [0, 0, 0, 0]);
  const total = (P, index, list, flip) => cones(P, index, list, zero(list.length), { 0: cut[2] }, flip, [0])[0];
  const target = scanTargets(a, person), index = Object.fromEntries(a.tissues.map((t, i) => [t.name, i])), loose = index['loose tissue'], belly = index['belly fat'], organsL = VISCERAL * target.visceral;
  const skinPart = divide(S0, faces, a.skinFace, a.skinPart); let musclePart = divide(frame, a.index, a.surface, a.musclePart), volume = null, skinL, dermisL, fatL, offset = 0;
  const skins = () => {
    skinL = litres(S, a.skinFace, skinPart, faces); skinL[TRUNK] = total(S, faces, a.skinFace, null) - skinL[ARM] - skinL[LEG] - skinL[HEAD]; dermisL = [0, 0, 0, 0];
    a.skinFace.forEach((f, i) => { const [p, q, r] = [faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]], ux = S[q * 3] - S[p * 3], uy = S[q * 3 + 1] - S[p * 3 + 1], uz = S[q * 3 + 2] - S[p * 3 + 2], vx = S[r * 3] - S[p * 3], vy = S[r * 3 + 1] - S[p * 3 + 1], vz = S[r * 3 + 2] - S[p * 3 + 2];
      dermisL[skinPart[i]] += (Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2) * dermis(p) * 1000; });
  };
  /** Litres of fat between dermis and muscle in each part. */
  const under = () => {
    thickness(); for (const v of a.surfaceVertices) place(v); return (fatL = beneath()); };
  const beneath = () => {
    const q = litres(X, a.surface, musclePart), all = total(X, a.index, a.surface, outside); q[TRUNK] = all - q[ARM] - q[LEG] - q[HEAD]; return q.map((v, p) => skinL[p] - dermisL[p] - v);
  };
  const everything = () => { for (let v = 0; v < a.count; v++) place(v); musclePart = divide(X, a.index, a.surface, a.musclePart); volume = tissueLitres(a, X); resize(); };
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
  const resize = () => {
    a.sized.forEach((t, i) => { const goal = a.tissues[t].litres * (Number.isNaN(a.grows[i]) ? volume.muscle / muscles0 : size * fuller ** a.grows[i]); growth[i] = Math.max(-0.45, Math.min(0.2, growth[i] + (goal / Math.max(volume[t], 0.2 * goal)) ** (1 / 3) - 1)); });
    const own = Float32Array.from({ length: a.nodes }, (_, i) => (a.stuffShare[i] / 255) * growth[a.stuff[i]]);
    for (let i = 0; i < inner; i++) for (let k = 0; k < 3; k++) { const p = a.near[i * 6 + k * 2], q = a.near[i * 6 + k * 2 + 1]; push[i * 3 + k] = (a.step / 2) * ((q === 65535 ? 0 : a.pull[i * 6 + k * 2 + 1] * (own[i] + own[q])) - (p === 65535 ? 0 : a.pull[i * 6 + k * 2] * (own[i] + own[p]))); }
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
