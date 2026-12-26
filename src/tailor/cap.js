// A knitted cap: a tube of rib knit with two stitches up and two down, gathered at the crown, its edge turned up into a cuff.
import * as THREE from 'three';
import { BONE } from '../vendor/bases.js';
import { skinned } from '../vendor/meshUtils.js';
import { clothMaterial } from './fabric.js';

const PI = Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }, mix = (a, b, t) => a + (b - a) * t;
const RIBS = 32, RIB = 0.018, PER = 12; // ribs round the head, how wide one is as knitted, points across one
const TURNS = 72, RISES = 26, LOW = -0.5; // how finely the head is measured
let plain = null; const noStitches = () => (plain ??= (() => { const t = new THREE.DataTexture(new Float32Array([20, 0, 30, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; return t; })());

/** How far the skull reaches from a point inside it, in every direction from the brows up: ears, eyes and hair left out. */
function skullOf(host, k) {
  const L = host.landmarks, { positions: H, rigid } = host.head, C = [0, L.eyeY + 0.03 * k, L.center[2]], R = new Float32Array(TURNS * (RISES + 1)), ear = Math.abs(L.earL[0]) - 0.016 * k; let earTop = -9;
  for (let i = 0; i < H.length / 3; i++) {
    if (rigid?.id?.[i] >= 0) continue; const x = H[i * 3], y = H[i * 3 + 1] - C[1], z = H[i * 3 + 2] - C[2], flat = Math.hypot(x, z), beside = Math.abs(x) > ear && Math.abs(H[i * 3 + 2] - L.earL[2]) < 0.045 * k && y < 0.03 * k;
    if (beside) { if (Math.abs(x) > ear + 0.012 * k) earTop = Math.max(earTop, H[i * 3 + 1]); continue; }
    const el = Math.atan2(y, flat); if (el < LOW - 0.06) continue; const t = ((Math.atan2(x, z) / (2 * PI) + 1) % 1) * TURNS, e = ((el - LOW) / (PI / 2 - LOW)) * RISES, r = Math.hypot(flat, y);
    for (let a = Math.floor(t) - 1; a <= Math.floor(t) + 2; a++) for (let b = Math.max(0, Math.floor(e)); b <= Math.min(RISES, Math.floor(e) + 1); b++) { const o = b * TURNS + ((a + TURNS) % TURNS); if (r > R[o]) R[o] = r; }
  }
  for (let pass = 0; pass < TURNS; pass++) { let open = false; const Q = R.slice(); for (let b = 0; b <= RISES; b++) for (let a = 0; a < TURNS; a++) { const o = b * TURNS + a; if (R[o]) continue; let s = 0, n = 0; for (const q of [b * TURNS + ((a + 1) % TURNS), b * TURNS + ((a + TURNS - 1) % TURNS), b < RISES ? o + TURNS : -1, b ? o - TURNS : -1]) if (q >= 0 && R[q]) { s += R[q]; n++; } if (n) Q[o] = s / n; else open = true; } R.set(Q); if (!open) break; }
  for (let pass = 0; pass < 10; pass++) { const Q = R.slice(); for (let b = 0; b <= RISES; b++) for (let a = 0; a < TURNS; a++) { const o = b * TURNS + a, l = b * TURNS + ((a + TURNS - 1) % TURNS), r = b * TURNS + ((a + 1) % TURNS); R[o] = 0.4 * Q[o] + 0.18 * (Q[l] + Q[r]) + 0.12 * (Q[Math.max(0, b - 1) * TURNS + a] + Q[Math.min(RISES, b + 1) * TURNS + a]); } }
  { let s = 0; for (let a = 0; a < TURNS; a++) s += R[RISES * TURNS + a] / TURNS; for (let a = 0; a < TURNS; a++) R[RISES * TURNS + a] = s; }
  const at = (th, el) => { const t = (((th / (2 * PI)) % 1) + 1) % 1 * TURNS, e = clamp(((el - LOW) / (PI / 2 - LOW)) * RISES, 0, RISES - 1e-6), a = Math.floor(t) % TURNS, b = Math.floor(e), u = t - Math.floor(t), v = e - b, a1 = (a + 1) % TURNS; return mix(mix(R[b * TURNS + a], R[b * TURNS + a1], u), mix(R[(b + 1) * TURNS + a], R[(b + 1) * TURNS + a1], u), v); };
  return { C, at, earTop };
}

/** `item`: { color, color2, pattern: 'stripes' }, `spec`: { bobble: radius of a pompom }. Returns the meshes. */
export function knitCap(character, item = {}, { bobble = 0 } = {}) {
  const { host } = character, L = host.landmarks, k = L.H / 0.235, { C, at, earTop } = skullOf(host, k), hair = host.params?.hair?.style, under = (!hair || /^(bald|buzz)$/.test(hair) ? 0.0008 : 0.0042) * k, turn = 0.05 * k, noise = (a, b, s) => Math.sin(a * 2.1 + s) * Math.cos(b * 3.3 - s) + 0.6 * Math.sin(a * 4.7 - b * 5.1 + 2 * s);
  // it sits level, a little lower behind, and clear of the ears
  const zf = C[2] + at(0, 0.15), zb = C[2] - at(PI, 0), need = earTop > -9 ? earTop + 0.007 * k : -9, front = L.eyeY + 0.05 * k; let back = L.eyeY - 0.004 * k; const te = (zf - L.earL[2]) / (zf - zb); if (mix(front, back, te) < need) back = Math.min(front + 0.004 * k, front + (need - front) / te);
  const cols = RIBS * PER, pos = [], cut = [], look = [], idx = [], up = 40, tables = [];
  for (let c = 0; c <= cols; c++) { // along each line from the edge to the crown: how far it is, and at which angle
    const th = (c / cols) * 2 * PI, level = (el) => { const r = at(th, el); return C[1] + r * Math.sin(el) - mix(front, back, (zf - C[2] - r * Math.cos(el) * Math.cos(th)) / (zf - zb)); }; let lo = LOW, hi = 1.2; for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (level(m) < 0) lo = m; else hi = m; }
    const el0 = (lo + hi) / 2, S = [0]; let p = null; for (let i = 0; i <= 48; i++) { const el = mix(el0, PI / 2, i / 48), r = at(th, el), q = [r * Math.cos(el), r * Math.sin(el)]; if (p) S.push(S[i - 1] + Math.hypot(q[0] - p[0], q[1] - p[1])); p = q; } tables.push({ th, el0, S });
  }
  const angle = ({ el0, S }, s) => { if (s <= 0) return el0 + s / 0.1; let i = 1; while (i < 48 && S[i] < s) i++; return mix(el0, PI / 2, (i - 1 + clamp((s - S[i - 1]) / (S[i] - S[i - 1] || 1), 0, 1)) / 48); };
  const rib = (c) => { const t = (c / PER) % 1; return t < 0.5 ? Math.sin(t * 2 * PI) ** 0.6 : -0.45 * Math.sin((t - 0.5) * 2 * PI); };
  /** `rows`: [share of the way up or metres from the edge, off the head, depth of the ribs, how hollow it is], from one edge to the other. */
  function strip(rows, dome) {
    const first = pos.length / 3; let along = 0; const run = new Float32Array(cols + 1);
    rows.forEach(([s, off, deep, hollow], r) => { tables.forEach((line, c) => {
      const { th, S } = line, total = S[48], way = dome ? mix(0.034 * k, total, s) : s, el = angle(line, way), wide = Math.cos(el), ribs = rib(c), h = deep * k * ribs * smooth(0.02, 0.45, wide);
      let far = at(th, el) + under + off * k + h, back_ = 0, more = 0;
      if (dome) { // it stands off the crown, falls back a little and is gathered in folds there
        const t = smooth(0.35, 1, s); more = 0.017 * k * t; back_ = 0.012 * k * t; far += (0.0011 * noise(th, s * 5, 1.3) + 0.0007 * noise(th * 2, s * 9, 4.1)) * k * smooth(0.1, 0.35, s) - 0.0042 * k * smooth(0.72, 0.97, s) * smooth(1, 0.985, s) * (0.5 + 0.5 * Math.cos(th * 8)) ** 3;
        if (s > 0.985) more -= 0.004 * k * smooth(0.985, 1, s);
      } else far += 0.0007 * k * noise(th, s * 40, 2.2);
      pos.push(C[0] + Math.sin(th) * wide * far, C[1] + Math.sin(el) * far + more, C[2] + Math.cos(th) * wide * far - back_);
      const n = pos.length / 3 - 1; if (r) { const q = (n - cols - 1) * 3; run[c] += Math.hypot(pos[n * 3] - pos[q], pos[n * 3 + 1] - pos[q + 1], pos[n * 3 + 2] - pos[q + 2]); } if (c === 0) along = run[0];
      cut.push((c / PER) * RIB, dome ? 0.2 + run[c] : along); look.push(hollow - 0.32 * ribs, 0, 0, 0);
    }); });
    for (let r = 0; r < rows.length - 1; r++) for (let c = 0; c < cols; c++) { const a = first + r * (cols + 1) + c, b = a + 1, d = a + cols + 1, e = d + 1; idx.push(a, b, d, b, e, d); }
  }
  strip(Array.from({ length: up + 1 }, (_, i) => { const s = i / up; return [s, 0.0032, mix(0.0011, 0.0009, s), 0.75 * smooth(0.14, 0.05, s) + 0.5 * smooth(0.9, 1, s)]; }), true);
  const cuff = [[0.014, 0.0004, 0.0002, 0.5], [0.006, 0.0006, 0.0003, 0.5]]; for (let i = 1; i <= 8; i++) { const a = (i / 8) * PI; cuff.push([0.0025 - 0.0042 * Math.sin(a), mix(0.0006, 0.0088, 0.5 - 0.5 * Math.cos(a)), 0.0012 * (i / 8) + 0.0002, 0.35 * (1 - i / 8)]); }
  for (let i = 1; i <= 14; i++) { const t = i / 14; cuff.push([mix(0.0025, turn / k, t), 0.0088 + 0.0012 * Math.sin(t * PI) + 0.0006 * t, 0.0014, 0]); } for (let i = 1; i <= 6; i++) { const a = (i / 6) * PI; cuff.push([turn / k + 0.0026 * Math.sin(a), 0.0094 - 0.0052 * (0.5 - 0.5 * Math.cos(a)), 0.0012 * (1 - 0.4 * i / 6), 0.3 * smooth(0.5, 1, i / 6)]); } cuff.push([turn / k - 0.006, 0.0038, 0.0006, 0.8]);
  strip(cuff.map(([s, ...rest]) => [s * k, ...rest]), false);
  const n = pos.length / 3, g = new THREE.BufferGeometry(), si = new Uint16Array(n * 4), sw = new Float32Array(n * 4); for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  for (const [name, a, size] of [['position', pos, 3], ['cut', cut, 2], ['look', look, 4], ['sheet', new Float32Array(n * 2), 2], ['skinIndex', si, 4], ['skinWeight', sw, 4]]) g.setAttribute(name, new THREE.BufferAttribute(ArrayBuffer.isView(a) ? a : Float32Array.from(a), size));
  g.setIndex(new THREE.BufferAttribute(Uint32Array.from(idx), 1)); g.computeVertexNormals(); const N = g.getAttribute('normal').array;
  for (let o = 0; o < n; o += cols + 1) { const a = o * 3, b = (o + cols) * 3; for (let j = 0; j < 3; j++) N[a + j] = N[b + j] = N[a + j] + N[b + j]; const l = Math.hypot(N[a], N[a + 1], N[a + 2]) || 1; for (let j = 0; j < 3; j++) N[a + j] = N[b + j] /= l; } // where the round closes
  { const o = up * (cols + 1); for (let c = 0; c <= cols; c++) { N[(o + c) * 3] = 0; N[(o + c) * 3 + 1] = 1; N[(o + c) * 3 + 2] = 0; } }
  const color = item.color ?? '#8a6a3c', cloth = { color, sheet: noStitches(), weft: item.weft ?? '#efe6d2', ...(item.pattern === 'stripes' && { stripes: [item.color2 ?? '#26324a'], sett: [0.05, 0.45] }) }, meshes = [skinned(g, clothMaterial('knit', cloth), character.skeleton, 'hat')];
  if (bobble) { // a pompom of cut yarn
    const b = new THREE.IcosahedronGeometry(bobble * k, 24), P = b.getAttribute('position'), m = P.count, top = [C[0], C[1] + at(0, PI / 2) + under + 0.018 * k + bobble * 0.8 * k, C[2] - 0.012 * k], I = new Uint16Array(m * 4), W = new Float32Array(m * 4), U = new Float32Array(m * 2), K = new Float32Array(m * 4);
    for (let i = 0; i < m; i++) { const [x, y, z] = [P.getX(i), P.getY(i), P.getZ(i)], r = Math.hypot(x, y, z), tuft = 1 + 0.05 * noise(x * 160 / k, y * 160 / k + z * 210 / k, 3) + 0.03 * noise(z * 330 / k, x * 300 / k, 1); P.setXYZ(i, top[0] + x * tuft, top[1] + y * tuft * 0.94, top[2] + z * tuft); I[i * 4] = BONE.Bip01_Head; W[i * 4] = 1; U[i * 2] = Math.atan2(x, z) * r; U[i * 2 + 1] = Math.acos(clamp(y / r, -1, 1)) * r; K[i * 4] = -4 * (tuft - 1); }
    b.setAttribute('cut', new THREE.BufferAttribute(U, 2)); b.setAttribute('look', new THREE.BufferAttribute(K, 4)); b.setAttribute('sheet', new THREE.BufferAttribute(new Float32Array(m * 2), 2)); b.setAttribute('skinIndex', new THREE.BufferAttribute(I, 4)); b.setAttribute('skinWeight', new THREE.BufferAttribute(W, 4)); b.setIndex(Array.from({ length: m }, (_, i) => i)); b.computeVertexNormals();
    meshes.push(skinned(b, clothMaterial('fleece', { color: item.color2 ?? color, sheet: noStitches(), weave: 'sherpa' }), character.skeleton, 'hat'));
  }
  return meshes;
}
