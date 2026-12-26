// The figure clothes are fitted on: the wearer with lowered arms, as people stand when they look at their clothes. The bodies are modelled with
// the arms held out; a sleeve draped like that would crumple when they come down. So cloth is draped on the lowered arms and carried back
// to the pose of the model afterwards, from where skinning brings it to exactly where it was draped.
import { BONE } from '../vendor/bases.js';
import { computeNormals } from '../vendor/geometry.js';
import { createSurface } from './drape.js';

const DEG = Math.PI / 180;
export const LOWERED = 33; // degrees from the pose of the model down to where the arms hang
const ARM = [BONE.Bip01_L_UpperArm, BONE.Bip01_L_Forearm, BONE.Bip01_L_Hand], ARM_R = [BONE.Bip01_R_UpperArm, BONE.Bip01_R_Forearm, BONE.Bip01_R_Hand];

/** `host`: the body as the wardrobe sees it; `coords`: its `bodyCoords`. */
export function createFigure(host, coords) {
  const { positions: P0, skinIndex: I, skinWeight: W, indices } = host.body, n = P0.length / 3, J = host.joints; let s = Math.sin(LOWERED * DEG), k = Math.cos(LOWERED * DEG);
  const left = J[BONE.Bip01_L_UpperArm], right = J[BONE.Bip01_R_UpperArm];
  /** Lowers `share` of an arm at a point (left if `side` > 0), or raises it back. */
  const turn = (x, y, z, side, share, out, o) => {
    const c = side > 0 ? left : right, a = side > 0 ? -s : s, dx = x - c[0], dy = y - c[1]; out[o] = x + share * (dx * k - dy * a - dx); out[o + 1] = y + share * (dx * a + dy * k - dy); out[o + 2] = z;
  };
  const P = new Float32Array(P0.length), N = new Float32Array(P0.length), arm = new Float32Array(n);
  for (let v = 0; v < n; v++) { let l = 0, r = 0; for (let j = v * 4; j < v * 4 + 4; j++) { if (ARM.includes(I[j])) l += W[j]; else if (ARM_R.includes(I[j])) r += W[j]; } const side = l >= r ? 1 : -1; arm[v] = side * Math.max(l, r); }
  /** Back to the pose of the model: undoes `turn` for a point that carries `l` and `r` of the arms. */
  function restOf(x, y, z, l, r, out, o) {
    const share = Math.max(l, r); if (share < 1e-4) { out[o] = x; out[o + 1] = y; out[o + 2] = z; return; }
    const side = l >= r ? 1 : -1, c = side > 0 ? left : right, a = side > 0 ? -s : s, p = 1 + share * (k - 1), q = share * a, d = p * p + q * q, dx = x - c[0], dy = y - c[1]; out[o] = c[0] + (p * dx + q * dy) / d; out[o + 1] = c[1] + (-q * dx + p * dy) / d; out[o + 2] = z;
  }
  const lowered = (p, side) => { const o = [0, 0, 0]; turn(...p, side, 1, o, 0); return o; }, joint = (nm) => J[BONE[`Bip01_${nm}`]], fig = { host, coords, n, P, N, P0, indices, arm, joints: J, arms: {}, s: coords.s, sex: host.sex, turn, restOf, surface: null, skin: null, crotch: coords.crotch, neckY: coords.neckY, yT: coords.yT, tape: host.tape };
  /** Turns the arms `degrees` down from the pose of the model; less than 0 is up. Clothes are put on with raised arms, which come down while the cloth hangs. `worn`: other clothes the cloth lies on: { P, N }. `arms`: whether the cloth can touch them; what hangs from the hips would catch on the hands. `under(v)`: whether skin is covered by them already. */
  const turned = ({ rest, restN, arm: a }, degrees) => { // other clothes go down with the arms; `a`: how much of each point they carry, over 0 the left one
    const Q = new Float32Array(rest.length), M = new Float32Array(rest.length); for (let i = 0; i < a.length; i++) { const o = i * 3, t = -a[i] * degrees * DEG, c = Math.cos(t), e = Math.sin(t); turn(rest[o], rest[o + 1], rest[o + 2], a[i] < 0 ? -1 : 1, Math.abs(a[i]), Q, o); M[o] = restN[o] * c - restN[o + 1] * e; M[o + 1] = restN[o] * e + restN[o + 1] * c; M[o + 2] = restN[o + 2]; } return { P: Q, N: M };
  };
  fig.turned = turned;
  fig.pose = (degrees = LOWERED, worn = [], pad = 0.003, arms = true, under = null) => {
    s = Math.sin(degrees * DEG); k = Math.cos(degrees * DEG); for (let v = 0; v < n; v++) turn(P0[v * 3], P0[v * 3 + 1], P0[v * 3 + 2], arm[v] < 0 ? -1 : 1, Math.abs(arm[v]), P, v * 3); computeNormals(P, indices, N);
    for (const [d, side] of [['L', 1], ['R', -1]]) fig.arms[d] = { side, shoulder: joint(`${d}_UpperArm`), elbow: lowered(joint(`${d}_Forearm`), side), wrist: lowered(joint(`${d}_Hand`), side) };
    const on = worn.map((w) => (w.rest ? turned(w, degrees) : w)); fig.surface = createSurface(join([P, ...on.map((w) => w.P)]), join([N, ...on.map((w) => w.N)]), pad, undefined, arms && !under ? null : (v) => v >= n || ((arms || Math.abs(arm[v]) < 0.3) && !under?.(v))); fig.skin = createSurface(P, N);
    // what covers the trunk is pushed about by the inner side of an arm only: it hangs between arm and body and never gets round to the outside
    fig.around = arms ? createSurface(join([P, ...on.map((w) => w.P)]), join([N, ...on.map((w) => w.N)]), pad, undefined, (v) => v >= n || (!under?.(v) && (Math.abs(arm[v]) < 0.5 || N[v * 3] * Math.sign(arm[v]) < -0.35 || N[v * 3 + 1] < -0.6))) : null; return fig;
  };
  /** How much of each knot of a garment the arms carry: over 0 the left one. `sleeve(k)`: 1 for a knot of a left sleeve, -1 of a right one, 0 of the rest. */
  fig.shares = (X, net, sleeve) => {
    let A = new Float32Array(X.length / 3), B = A.slice(); for (let i = 0; i < A.length; i++) { const w = sleeve(i), v = fig.skin.nearest(X[i * 3], X[i * 3 + 1], X[i * 3 + 2], 0.14, (u) => (w ? arm[u] * w > 0 : Math.abs(arm[u]) < 0.7)); A[i] = v < 0 ? w : arm[v]; }
    for (let p = 0; p < 14; p++) { for (let i = 0; i < A.length; i++) { let t = 0; const a = net.offsets[i], z = net.offsets[i + 1]; for (let j = a; j < z; j++) t += A[net.list[j]]; B[i] = (A[i] + t) / (1 + z - a); } [A, B] = [B, A]; } return A;
  };
  /** Carries cloth along when the arms go `degrees` further down. */
  fig.swing = (X, share, degrees) => { for (let i = 0; i < share.length; i++) { const w = share[i]; if (Math.abs(w) < 1e-3) continue; const c = w > 0 ? left : right, a = degrees * DEG * -w, p = Math.cos(a), q = Math.sin(a), x = X[i * 3] - c[0], y = X[i * 3 + 1] - c[1]; X[i * 3] = c[0] + p * x - q * y; X[i * 3 + 1] = c[1] + q * x + p * y; } };
  fig.pose();

  // ---- measures
  const trunk = (v) => Math.abs(arm[v]) < 0.3;
  /** Outline of trunk and hips at a height: [x, z] of its corners, anticlockwise seen from above with z to the front. */
  const cuts = new Map();
  function outline(y, use = trunk, key = '') { const id = `${key}${Math.round(y * 400)}`; if (!cuts.has(id)) { let pts = []; for (let near = 0.0075; near < 0.04 && pts.length < 3; near *= 1.6) { pts = []; for (let v = 0; v < n; v++) if (Math.abs(P[v * 3 + 1] - y) < near && use(v)) pts.push([P[v * 3], P[v * 3 + 2]]); } cuts.set(id, hull(pts)); /* a slim leg may have no point just there */ } return cuts.get(id); }
  const girth = (y, use, key) => around(outline(y, use, key));
  /** Highest point of the body over a line across it, `x` from the middle. */
  const ridge = (x, w = 0.006) => { let y = -Infinity, z = 0; for (let v = 0; v < n; v++) if (Math.abs(P[v * 3] - x) < w && P[v * 3 + 1] > y && P[v * 3 + 1] < host.landmarks.chinY) { y = P[v * 3 + 1]; z = P[v * 3 + 2]; } return [y, z]; };
  return Object.assign(fig, { outline, girth, ridge });
}

const join = (list) => { if (list.length === 1) return list[0]; const out = new Float32Array(list.reduce((t, a) => t + a.length, 0)); let o = 0; for (const a of list) { out.set(a, o); o += a.length; } return out; };

export function hull(points) {
  const q = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]); if (q.length < 3) return q;
  const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), half = (l) => { const h = []; for (const p of l) { while (h.length > 1 && turn(h.at(-2), h.at(-1), p) <= 0) h.pop(); h.push(p); } h.pop(); return h; }; return [...half(q), ...half(q.reverse())];
}
export const around = (loop) => loop.reduce((t, p, i) => t + Math.hypot(p[0] - loop[(i + 1) % loop.length][0], p[1] - loop[(i + 1) % loop.length][1]), 0);
/** Where a ray from [cx, cz] leaves an outline: the distance. `a`: its angle, 0 to the front, turning towards the left hand. */
export function reach(loop, a, cx = 0, cz = 0) {
  const dx = Math.sin(a), dz = Math.cos(a); let best = 0; for (let i = 0; i < loop.length; i++) { const p = loop[i], q = loop[(i + 1) % loop.length], px = p[0] - cx, pz = p[1] - cz, ex = q[0] - p[0], ez = q[1] - p[1], den = dx * ez - dz * ex; if (Math.abs(den) < 1e-9) continue; const t = (px * ez - pz * ex) / den, u = (px * dz - pz * dx) / den; if (t > 0 && u >= -1e-6 && u <= 1 + 1e-6) best = Math.max(best, t); } return best;
}
