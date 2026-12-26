// Bake `model/muscle-male.bin`: how the skin of a lean man follows the muscles under it, one signed byte per vertex in steps of
// 0.05 mm along the normal. `src/muscleTone.js` adds it to a body in proportion to `muscleTone`.
//
//   node --no-warnings tools/export_muscle.mjs            fits the male atlas (a minute or more, once: kept in tools/work), then bakes
//
// 1. The atlas (BodyParts3D, see THIRD_PARTY_NOTICES.md) is fitted in a lean, broad-shouldered man. From every skin vertex a line runs
//    inwards to the first muscle or bone: how deep it lies, and which one it is.
// 2. Where muscle lies nearer than around it, lean skin stands out; along the borders between muscles it sinks in.
// 3. The atlas has no tendinous intersections in the rectus abdominis. Those, and the line down the middle, are drawn by hand.
// Left and right are averaged. Face, hands, feet, groin and the crease of the armpit keep their own shape.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), work = path.join(root, 'tools/work'), cache = path.join(work, 'muscle-depth.json');
const { people } = await import('../test/node.mjs');
const { DNA_DIMENSIONS, GENE, decodePerson } = await import('../src/dna.js');
const { fitAnatomy, parseAnatomy } = await import('../src/anatomy.js');
const { restBody } = await import('../src/rig.js');
const { computeNormals } = await import('../src/vendor/geometry.js');
const { MUSCLE_STEP } = await import('../src/muscleTone.js');
const { AXILLA_APEX_LEFT, AXILLA_APEX_RIGHT } = await import('../src/axillaHair.js');
const { faces: F, paint, rig } = people, n = rig.vertices;

const dna = new Array(DNA_DIMENSIONS).fill(0);
for (const [k, v] of Object.entries({ region: 1, asymmetry: -6, strength: 1.8, shoulderHip: 1.2, upperLower: 0.8, visceral: -1.2, waistHip: -0.8, breast: -0.6 })) dna[GENE[k]] = v;
const person = decodePerson(people.model, dna, { kind: 'man', age: 30, height: 1.82, bmi: 24 });

/** Depth (m) and name of the first muscle, bone or cartilage under each skin vertex. */
function probe() {
  const buffer = (f) => { const b = fs.readFileSync(path.join(root, 'model', f)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
  const atlas = parseAnatomy(JSON.parse(fs.readFileSync(path.join(root, 'model/anatomy-male.json'))), buffer('anatomy-male.bin'));
  const inside = fitAnatomy(people, atlas, person), X = inside.positions, S = inside.rest.positions, N = computeNormals(S, F), I = atlas.index;
  const solid = atlas.tissues.map((t) => ['muscle', 'bone', 'cartilage'].includes(t.layer) && t.name !== 'diaphragm'), hits = [], cells = new Map(), H = 0.012;
  const key = (i, j, k) => (i + 200) * 160000 + (j + 20) * 400 + k + 100;
  for (const [p, q, from, count] of atlas.pairs) if (solid[p] !== solid[q]) for (let i = from; i < from + count; i++) hits.push([i, solid[p] ? p : q]);
  hits.forEach(([t], h) => {
    const at = [0, 1, 2].map((c) => I[t * 3 + c] * 3), lo = [0, 1, 2].map((c) => Math.floor(Math.min(...at.map((v) => X[v + c])) / H)), hi = [0, 1, 2].map((c) => Math.floor(Math.max(...at.map((v) => X[v + c])) / H));
    for (let i = lo[0]; i <= hi[0]; i++) for (let j = lo[1]; j <= hi[1]; j++) for (let k = lo[2]; k <= hi[2]; k++) { const c = key(i, j, k); if (!cells.has(c)) cells.set(c, []); cells.get(c).push(h); }
  });
  const depth = new Array(n).fill(0), name = new Array(n).fill(null), max = 0.07;
  for (let v = 0; v < n; v++) {
    if (paint[v * 3 + 2] > 0) continue;
    const ox = S[v * 3], oy = S[v * 3 + 1], oz = S[v * 3 + 2], dx = -N[v * 3], dy = -N[v * 3 + 1], dz = -N[v * 3 + 2], seen = new Set(); let best = max, id = -1;
    for (let s = 0; s <= max && best >= s - H; s += H * 0.45) for (const h of cells.get(key(Math.floor((ox + dx * s) / H), Math.floor((oy + dy * s) / H), Math.floor((oz + dz * s) / H))) ?? []) {
      if (seen.has(h)) continue; seen.add(h);
      const [t, tissue] = hits[h], a = I[t * 3] * 3, b = I[t * 3 + 1] * 3, c = I[t * 3 + 2] * 3;
      const ux = X[b] - X[a], uy = X[b + 1] - X[a + 1], uz = X[b + 2] - X[a + 2], wx = X[c] - X[a], wy = X[c + 1] - X[a + 1], wz = X[c + 2] - X[a + 2];
      const px = dy * wz - dz * wy, py = dz * wx - dx * wz, pz = dx * wy - dy * wx, det = ux * px + uy * py + uz * pz; if (Math.abs(det) < 1e-14) continue;
      const sx = ox - X[a], sy = oy - X[a + 1], sz = oz - X[a + 2], g = (sx * px + sy * py + sz * pz) / det; if (g < 0 || g > 1) continue;
      const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux, e = (dx * qx + dy * qy + dz * qz) / det; if (e < 0 || g + e > 1) continue;
      const w = (wx * qx + wy * qy + wz * qz) / det; if (w > -0.004 && w < best) { best = w; id = tissue; }
    }
    depth[v] = +best.toFixed(5); name[v] = id < 0 ? null : atlas.tissues[id].name;
  }
  return { depth, name };
}
if (!fs.existsSync(cache)) { fs.mkdirSync(work, { recursive: true }); fs.writeFileSync(cache, JSON.stringify(probe())); }
const { depth, name } = JSON.parse(fs.readFileSync(cache)), P = restBody(rig, people.bodies.male, person).positions, joint = restBody(rig, people.bodies.male, person).joints;

const near = Array.from({ length: n }, () => new Set());
for (let i = 0; i < F.length; i += 3) for (let e = 0; e < 3; e++) { near[F[i + e]].add(F[i + ((e + 1) % 3)]); near[F[i + e]].add(F[i + ((e + 2) % 3)]); }
const around = near.map((s) => [...s]);
const smooth = (x, rounds) => { let a = Float32Array.from(x); for (let r = 0; r < rounds; r++) { const b = new Float32Array(n); for (let v = 0; v < n; v++) { let s = 0; for (const w of around[v]) s += a[w]; b[v] = around[v].length ? 0.5 * a[v] + (0.5 * s) / around[v].length : a[v]; } a = b; } return a; };
const ramp = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, clamp = (x, m) => Math.max(-m, Math.min(m, x));

// 2. relief from depth, and furrows between muscles that a lean man shows
const shallow = smooth(depth.map((d) => Math.min(d, 0.03)), 2), wide = smooth(shallow, 40);
const GROUPS = { pec: /^pectoralis major/, delt: /^deltoid/, trap: /^trapezius/, lat: /^(latissimus|teres major)/, abs: /^rectus abdominis/, side: /^(external oblique|serratus anterior)/, biceps: /^(biceps brachii|brachialis|coraco)/, triceps: /^triceps/, forearm: /^(brachioradialis|extensor carpi radialis|wrist ext)/, flexors: /^(flexor|palmaris|pronator)/,
  rectus: /^rectus femoris/, lateral: /^vastus lateralis/, medial: /^vastus medialis/, sartorius: /^sartorius/, hams: /^(biceps femoris|semi)/, glute: /^gluteus maximus/, calf: /^gastrocnemius/, shin: /^(tibialis|toe ext|fibularis)/ };
const fields = Object.fromEntries(Object.entries(GROUPS).map(([k, re]) => [k, smooth(name.map((s) => +(s !== null && re.test(s))), 4)]));
const furrow = new Float32Array(n);
for (let v = 0; v < n; v++) { let first = 0, second = 0; for (const f of Object.values(fields)) { if (f[v] > first) { second = first; first = f[v]; } else if (f[v] > second) second = f[v]; } furrow[v] = Math.min(1, 2 * second) * ramp(0, 0.6, first + second); }

// 3. the front of the belly
const at = (j) => joint[rig.joints.indexOf(j)], xiphoid = at('spine_3')[1] - 0.035, navel = at('spine_1')[1] + 0.01, span = xiphoid - navel, bell = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mm = new Float32Array(n), neckY = at('neck')[1], crotchY = P[rig.landmarks.crotch * 3 + 1];
for (let v = 0; v < n; v++) {
  if (paint[v * 3 + 2] > 0) continue;
  const x = Math.abs(P[v * 3]), y = P[v * 3 + 1], z = P[v * 3 + 2], front = ramp(0.02, 0.06, z);
  let d = clamp(700 * (wide[v] - shallow[v]), 3.6) - 1.7 * furrow[v];
  if (x < 0.14 && y > crotchY && y < xiphoid + 0.06) {
    const u = (y - navel) / span, belly = fields.abs[v];
    d -= front * 1.7 * bell(x, 0.009) * ramp(-0.35, 0.05, u) * (1 - ramp(0.95, 1.15, u)); // linea alba
    for (const [at_, a] of [[0.08, 1.0], [0.42, 1.5], [0.74, 1.35]]) d -= front * a * belly * bell((y - navel - at_ * span - 0.12 * x) / 0.0095, 1) * ramp(0.004, 0.018, x);
    for (const at_ of [0.25, 0.58, 0.9]) d += front * 1.0 * belly * bell((y - navel - at_ * span) / 0.019, 1) * bell((x - 0.034) / 0.02, 1);
  }
  // where the relief ends: the jaw, the wrists, the ankles, the groin and the armpits
  const hand = Math.min(...['left', 'right'].map((s) => Math.hypot(...at(`${s}_hand`).map((c, i) => c - P[v * 3 + i])))), beyond = Math.abs(at('left_hand')[0]) - 0.05;
  const keep = (1 - ramp(neckY - 0.02, neckY + 0.045, y)) * (1 - ramp(beyond - 0.05, beyond, x)) * ramp(0.05, 0.13, hand) * ramp(0.1, 0.19, y) * (1 - (1 - ramp(0.035, 0.085, x)) * (1 - ramp(crotchY + 0.035, crotchY + 0.11, y)) * ramp(crotchY - 0.13, crotchY - 0.07, y));
  const pit = Math.min(...[AXILLA_APEX_LEFT, AXILLA_APEX_RIGHT].map((a) => Math.hypot(P[a * 3] - P[v * 3], P[a * 3 + 1] - y, P[a * 3 + 2] - z)));
  mm[v] = d * keep * ramp(0.02, 0.06, pit);
}

// left and right alike
const cell = new Map(), K = 0.01, id = (x, y, z) => `${Math.round(x / K)},${Math.round(y / K)},${Math.round(z / K)}`;
for (let v = 0; v < n; v++) { const k = id(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]); if (!cell.has(k)) cell.set(k, []); cell.get(k).push(v); }
const twin = (v) => { const x = -P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2]; let best = v, least = 1e9; for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) for (const w of cell.get(id(x + i * K, y + j * K, z + k * K)) ?? []) { const q = (P[w * 3] - x) ** 2 + (P[w * 3 + 1] - y) ** 2 + (P[w * 3 + 2] - z) ** 2; if (q < least) { least = q; best = w; } } return best; };
const even = smooth(mm.map((d, v) => (Math.abs(d) < 1e-4 ? d : (d + mm[twin(v)]) / 2)), 1), out = Int8Array.from(even, (d) => Math.round(clamp(d / 1000 / MUSCLE_STEP, 127)));
fs.writeFileSync(path.join(root, 'model/muscle-male.bin'), Buffer.from(out.buffer));
console.log(`model/muscle-male.bin: ${out.length} bytes, ${(Math.min(...out) * MUSCLE_STEP * 1000).toFixed(1)} to ${(Math.max(...out) * MUSCLE_STEP * 1000).toFixed(1)} mm, ${out.filter(Boolean).length} vertices moved`);
