// The body as a lattice of small elastic cells, each with the tissues that the anatomy puts there.
import { DENSITY, densityOf } from '../../src/anatomy.js';
import { FAT, SKIN, section } from '../../src/section.js';

// Young's modulus in pascal at small strain. Fat 1.5-3 kPa, breast tissue 1.5-3 kPa and resting/dancing muscle 10-20 kPa across the
// fibres sit in the range of published measurements, allowing natural elastic rebound on a lean frame. Skin forms a soft elastic envelope.
// Young's modulus in pascal at small strain (Langer's-line slack/toe region for skin; 1-2.5 kPa for mammary/subcutaneous adipose; 18 kPa muscle).
export const FIRM = {
  fat: 2500, 'breast tissue': 2600, 'belly fat': 12000, 'loose tissue': 2500, muscle: 19500,
  'rectus abdominis': 38000, 'external oblique': 34000, 'internal oblique': 34000, 'transversus abdominis': 36000, 'abdominal wall': 38000,
  organ: 16000, lung: 1500, vessel: 22000, tree: 22000, cartilage: 2e5, bone: 5e5, skin: 32000, 'brain fluid': 3000, 'calf tendon': 1e5, 'iliotibial tract': 1e5,
};
const HOLD = 300; // newton per metre for every 6 mm cube of bone round a node
const FIRMEST = 40000; // cells with bone in them hang on held nodes anyway; more would only make the equations harder to solve
const firm = (t) => FIRM[t.name] ?? FIRM[t.layer] ?? 5000;

/** Finds the nearest of many points. */
export function finder(P, use = null, cell = 0.02) {
  const map = new Map(), key = (x, y, z) => (Math.floor(x / cell) + 200) * 1e6 + (Math.floor(y / cell) + 200) * 1e3 + Math.floor(z / cell) + 200;
  for (let v = 0; v < P.length / 3; v++) if (!use || use(v)) { const k = key(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]); if (!map.has(k)) map.set(k, []); map.get(k).push(v); }
  return (x, y, z, count) => {
    for (const reach of [1, 2, 4, 9]) {
      const best = []; for (let i = -reach; i <= reach; i++) for (let j = -reach; j <= reach; j++) for (let k = -reach; k <= reach; k++) for (const v of map.get(key(x + i * cell, y + j * cell, z + k * cell)) ?? []) { const d = (P[v * 3] - x) ** 2 + (P[v * 3 + 1] - y) ** 2 + (P[v * 3 + 2] - z) ** 2; if (best.length < count || d < best.at(-1)[1]) { best.push([v, d]); best.sort((p, q) => p[1] - q[1]); if (best.length > count) best.pop(); } }
      if (best.length >= count && best[0][1] < (reach * cell) ** 2) return best;
    }
    return [];
  };
}

/**
 * Cells of `size` metres. Returns nodes (rest positions, mass, pinned, bones with weights), tetrahedra with their firmness, and `locate`,
 * which gives the eight nodes and shares of any point. `breast`: share of the usual firmness of the breasts. Bone numbers: those of the anatomy first, then those of the skin's skeleton.
 */
export function buildLattice(people, inside, { size = 0.018, per = 6, joint = 500, shift = 0, breast = 1 } = {}) {
  const { anatomy: a, rest: { positions: S }, positions: X } = inside, { rig, faces } = people, p = size / 3, tissues = a.tissues, bones = a.controls + a.bones.length;
  const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < S.length; i++) { lo[i % 3] = Math.min(lo[i % 3], S[i]); hi[i % 3] = Math.max(hi[i % 3], S[i]); }
  const nx = Math.ceil(Math.max(-lo[0], hi[0]) / size) * 2, ox = (-nx / 2) * size, oz = lo[2] - (0.5 + shift) * size, nz = Math.ceil((hi[2] - oz) / size) + 1, ny = Math.ceil(hi[1] / size) + 1, origin = [ox, 0, oz], crotch = S[rig.landmarks.crotch * 3 + 1];
  const W = nx * 3, D = nz * 3, labels = new Uint8Array(W * D * ny * 3);
  for (let l = 0; l < ny * 3; l++) { const s = section(inside, faces, { axis: 1, at: (l + 0.5) * p + 1e-6, pitch: p, box: [ox, oz + p / 2, ox + W * p - 1e-7, oz + p / 2 + D * p - 1e-7] }); if (s.width !== W || s.rows !== D) throw new Error('sections do not fit the lattice'); labels.set(s.labels, l * W * D); }
  const label = (x, y, z) => (x < 0 || y < 0 || z < 0 || x >= W || z >= D || y >= ny * 3 ? 0 : labels[(y * D + z) * W + x]);
  // firmness and density of every label
  const E = new Float64Array(256), R = new Float64Array(256), bony = new Uint8Array(256); tissues.forEach((t, i) => { if (i) { E[i] = firm(t); R[i] = densityOf(t); bony[i] = t.layer === 'bone' ? 1 : 0; } }); E[FAT] = E[SKIN] = FIRM.fat; R[FAT] = R[SKIN] = DENSITY.fat;
  // skin is thinner than the samples: its area is given to the cells it runs through
  const skinIn = new Float64Array(nx * ny * nz), index = (i, j, k) => (j * nz + k) * nx + i, cellAt = (x, y, z) => [Math.floor((x - ox) / size), Math.floor(y / size), Math.floor((z - oz) / size)];
  for (const f of a.skinFace) { const [q, r, s] = [faces[f * 3] * 3, faces[f * 3 + 1] * 3, faces[f * 3 + 2] * 3], u = [0, 1, 2].map((c) => S[r + c] - S[q + c]), v = [0, 1, 2].map((c) => S[s + c] - S[q + c]), area = Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2, [i, j, k] = cellAt(...[0, 1, 2].map((c) => (S[q + c] + S[r + c] + S[s + c]) / 3)); if (j >= 0) skinIn[index(i, j, k)] += (area * a.dermis[a.skinRegion[q / 3]]) / 1000; }
  const cells = [], cellOf = new Int32Array(nx * ny * nz).fill(-1), nodeOf = new Map(), nodes = [], cellE = [], cellR = [], cellTissue = [], fleshy = tissues.map((t) => t.layer === 'muscle'), breastId = tissues.findIndex((t) => t.name === 'breast tissue');
  // Locate anterior breast mound and posterior gluteal fat cushion so supple adipose skin is not over-stiffened
  let bustY = 0, bustZ = -9, gluteY = 0, gluteZ = 9;
  const hY = inside.rest.joints[rig.joints.indexOf('hips')][1];
  for (let v = 0; v < S.length / 3; v++) {
    const x = Math.abs(S[v * 3]), y = S[v * 3 + 1], z = S[v * 3 + 2];
    if (x > 0.035 && x < 0.14 && y > hY - 0.12 && y < hY + 0.08 && z < gluteZ) { gluteZ = z; gluteY = y; }
  }
  if (breastId >= 0) {
    const wY = inside.rest.joints[rig.joints.indexOf('spine_2')][1], sY = inside.rest.joints[rig.joints.indexOf('left_arm')][1];
    for (let v = 0; v < S.length / 3; v++) { const x = Math.abs(S[v * 3]), y = S[v * 3 + 1], z = S[v * 3 + 2]; if (x > 0.035 && x < 0.14 && y > wY + 0.08 && y < sY - 0.04 && z > bustZ) { bustZ = z; bustY = y; } }
  }
  const node = (i, j, k, side) => { const split = i === nx / 2 && j * size < crotch - 0.004 ? side : 0, key = ((i * 1000 + j) * 1000 + k) * 3 + split; if (!nodeOf.has(key)) { nodeOf.set(key, nodes.length); nodes.push([ox + i * size, j * size, oz + k * size]); } return nodeOf.get(key); }; // the legs do not grow together in the middle
  for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    let n = 0, e = 0, r = 0, best = -1, softN = 0, boneN = 0; const seen = new Map(); for (let y = 0; y < 3; y++) for (let z = 0; z < 3; z++) for (let x = 0; x < 3; x++) { const l = label(i * 3 + x, j * 3 + y, k * 3 + z); if (l) { n++; e += E[l]; r += R[l]; if (l === breastId || l === FAT || l === SKIN) softN++; if (bony[l]) boneN++; if (fleshy[l]) { const c = (seen.get(l) ?? 0) + 1; seen.set(l, c); if (best < 0 || c > seen.get(best)) best = l; } } }
    if (n < 3) continue; const side = i < nx / 2 ? 1 : 2; cellOf[index(i, j, k)] = cells.length; cells.push(Array.from({ length: 8 }, (_, c) => node(i + (c >> 2), j + ((c >> 1) & 1), k + (c & 1), side)));
    const cx = ox + (i + 0.5) * size, cy = (j + 0.5) * size, cz = oz + (k + 0.5) * size;
    const inBreast = breastId >= 0 && !boneN && Math.abs(cx) > 0.016 && Math.abs(cx) < 0.165 && cy > bustY - 0.108 && cy < bustY + 0.072 && cz > bustZ - 0.095;
    const inGlute = !boneN && Math.abs(cx) > 0.016 && Math.abs(cx) < 0.165 && cy > gluteY - 0.105 && cy < gluteY + 0.095 && cz < gluteZ + 0.075;
    // Active core bracing & taut rectus-sheath / Scarpa's fascia across the anterior abdominal wall (strictly below inframammary fold)
    const abdTop = (bustY > 0 ? bustY - 0.102 : hY + 0.24), abdBot = crotch + 0.055;
    const inAbdomen = !inBreast && !boneN && Math.abs(cx) < 0.125 && cy > abdBot && cy < abdTop && cz > 0.015;
    const bFrac = inBreast ? softN / n : 0, gFrac = inGlute ? softN / n : 0;
    const skinMult = inBreast ? 1 - 0.65 * Math.min(1, bFrac * 1.4) : inGlute ? 1 - 0.42 * Math.min(1, gFrac * 1.5) : inAbdomen ? 1.55 : 1;
    let ce = Math.min(FIRMEST, e / 27 + (FIRM.skin * skinMult * skinIn[index(i, j, k)]) / size ** 3);
    if (bFrac > 0.25) { const w = Math.min(1, (bFrac - 0.25) / 0.45), softBreast = breast * (Math.max(FIRM['breast tissue'] * 0.7, FIRM['breast tissue'] / (0.65 + 0.35 * bFrac)) + (FIRM.skin * 0.35 * skinIn[index(i, j, k)]) / size ** 3); ce = inBreast && ce < softBreast ? ce * (1 - w) + softBreast * w : ce * (1 - w) + Math.min(ce, softBreast) * w; }
    else if (gFrac > 0.35) { const w = Math.min(1, (gFrac - 0.35) / 0.45), softGlute = 2550 + (FIRM.skin * 0.45 * skinIn[index(i, j, k)]) / size ** 3; ce = ce * (1 - w) + Math.min(ce, softGlute) * w; }
    else if (inAbdomen) { const wCore = Math.exp(-0.5 * (cx / 0.085) ** 2) * Math.min(1, (cz - 0.015) / 0.045); ce = Math.min(FIRMEST, ce + 18000 * wCore); }
    cellE.push(ce); cellR.push(r / 27); cellTissue.push(best >= 0 && seen.get(best) >= 10 ? best : -1);
  }
  // five tetrahedra a cell, mirrored from cell to cell so that the faces meet
  const tets = [], tetE = [], tetVol = [], mass = new Float32Array(nodes.length), EVEN = [[0, 6, 5, 3], [4, 0, 5, 6], [2, 0, 6, 3], [1, 0, 3, 5], [7, 5, 6, 3]], ODD = [[4, 2, 1, 7], [0, 4, 1, 2], [6, 4, 2, 7], [5, 4, 7, 1], [3, 2, 1, 7]];
  for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const c = cellOf[index(i, j, k)]; if (c < 0) continue;
    ((i + j + k) & 1 ? ODD : EVEN).forEach((t, n) => { const q = t.map((x) => cells[c][x]), [A, B, C, Q] = q.map((x) => nodes[x]), u = B.map((x, d) => x - A[d]), v = C.map((x, d) => x - A[d]), w = Q.map((x, d) => x - A[d]), det = u[0] * (v[1] * w[2] - v[2] * w[1]) + u[1] * (v[2] * w[0] - v[0] * w[2]) + u[2] * (v[0] * w[1] - v[1] * w[0]); if (det < 0) [q[1], q[2]] = [q[2], q[1]]; const vol = Math.abs(det) / 6; if (Math.abs(vol / size ** 3 - (n ? 1 / 6 : 1 / 3)) > 1e-6) throw new Error('bad split'); tets.push(...q); tetE.push(cellE[c]); tetVol.push(vol); for (const x of q) mass[x] += (cellR[c] * 1000 * vol) / 4; });
  }
  // what carries each node: the nearest points of the anatomy and of the skin
  const hold = new Float32Array(nodes.length), net = finder(X), skin = finder(S), hard = finder(X, (v) => a.fixed[v] && a.boneShare[v * 4] === 255), still = new Set([1, 4, 7, 10, 13]), pinned = new Int32Array(nodes.length), nodeBone = new Int32Array(nodes.length * per), nodeWeight = new Float32Array(nodes.length * per);
  nodes.forEach(([x, y, z], n) => {
    const s = skin(x, y, z, 4), sum = new Map(), give = (b, w) => sum.set(b, (sum.get(b) ?? 0) + w), i = Math.round((x - ox) / p), j = Math.round(y / p), k = Math.round((z - oz) / p); let bone = 0; for (let q = 0; q < 64; q++) bone += bony[label(i - 2 + (q >> 4), j - 2 + ((q >> 2) & 3), k - 2 + (q & 3))];
    const end = s.length > 0 && still.has(a.skinRegion[s[0][0]]); pinned[n] = bone >= 20 || end ? 1 : 0;
    if (!pinned[n]) {
      let h = bone * HOLD;
      // Linea alba & rectus sheath aponeurosis tension spanning vertically between costal arch and pubic symphysis
      const abdTopN = bustY > 0 ? bustY - 0.105 : hY + 0.235, abdBotN = crotch + 0.055;
      if (y > abdBotN && y < abdTopN && z > 0.025 && Math.abs(x) < 0.115) {
        const wy = Math.sin(Math.PI * ((y - abdBotN) / (abdTopN - abdBotN)));
        const wx = Math.exp(-0.5 * (x / 0.068) ** 2);
        const wz = Math.min(1, (z - 0.025) / 0.045);
        h += 145 * wy * wx * wz;
      }
      hold[n] = h;
    }
    if (bone >= 3 && !end) { const v = hard(x, y, z, 1)[0][0]; give(a.boneIndex[v * 4], 1); }
    else { for (const [v, d] of end ? [] : net(x, y, z, 4)) for (let q = v * 4; q < v * 4 + 4; q++) if (a.boneShare[q]) give(a.boneIndex[q], a.boneShare[q] / 255 / (d + 1e-5)); for (const [v, d] of s) for (let q = v * 4; q < v * 4 + 4; q++) if (rig.skinWeight[q]) give(bones + rig.skinIndex[q], rig.skinWeight[q] / (d + 1e-5)); }
    const top = [...sum].sort((p_, q) => q[1] - p_[1]).slice(0, per), total = top.reduce((t, e) => t + e[1], 0); top.forEach(([b, w], q) => { nodeBone[n * per + q] = b; nodeWeight[n * per + q] = w / total; });
  });
  // cells that hold on to two bones are joints: what lies between must give
  for (let t = 0; t < tetE.length; t++) { const held = new Set(); for (let k = 0; k < 4; k++) if (pinned[tets[t * 4 + k]]) held.add(nodeBone[tets[t * 4 + k] * per]); if (held.size > 1) tetE[t] = joint; }
  // points beyond the kept cells hold on to the nearest one
  const middles = Float32Array.from(cells.flatMap((c) => nodes[c[0]].map((x) => x + size / 2))), nearestCell = finder(middles), sideOf = (c) => (middles[c * 3] < 0 ? 1 : 2);
  const locate = (P, side = null) => {
    const n = P.length / 3, cell = new Int32Array(n * 8), share = new Float32Array(n * 8);
    for (let v = 0; v < n; v++) { const q = [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], [i, j, k] = cellAt(...q); let c = i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz ? cellOf[index(i, j, k)] : -1; if (c < 0) { const list = nearestCell(...q, 6); if (!list.length) continue; c = (list.find(([x]) => q[1] > crotch || sideOf(x) === (q[0] < 0 ? 1 : 2)) ?? list[0])[0]; }
      const f = q.map((x, d) => (x - (middles[c * 3 + d] - size / 2)) / size).map((x) => Math.min(1.6, Math.max(-0.6, x))); for (let o = 0; o < 8; o++) { cell[v * 8 + o] = cells[c][o]; share[v * 8 + o] = (o >> 2 ? f[0] : 1 - f[0]) * ((o >> 1) & 1 ? f[1] : 1 - f[1]) * (o & 1 ? f[2] : 1 - f[2]); } }
    return { cell, share };
  };
  return { rest: Float32Array.from(nodes.flat()), mass, pinned, nodeBone, nodeWeight, hold, per, tets: Int32Array.from(tets), tetE: Float32Array.from(tetE), tetVol: Float32Array.from(tetVol), cells: cells.length, cellNodes: Int32Array.from(cells.flat()), cellTissue: Int32Array.from(cellTissue), locate, origin, size, bones };
}
