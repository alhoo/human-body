// Finishing: from a draped net to something that can be worn and looked at. Hems are folded over, every knot is given to the bones that carry it,
// and the cloth is taken back to the pose the bodies are modelled in.
import { BONE, BONES } from '../vendor/bases.js';
import { adjacency, clamp, writeSkin } from '../vendor/geometry.js';
import { finder, layPatch, metal } from './trim.js';

const ARM_L = ['L_UpperArm', 'L_Forearm', 'L_Hand'].map((b) => BONE[`Bip01_${b}`]), ARM_R = ['R_UpperArm', 'R_Forearm', 'R_Hand'].map((b) => BONE[`Bip01_${b}`]), PUSHED = 0.55, KNEES = 1; // how far a thigh takes a short skirt along, and one that reaches down to the knees
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** Direction out of the cloth at each knot. */
export function knotNormals(g, X) {
  const N = new Float64Array(g.knots * 3), { faces, sewn } = g;
  for (let t = 0; t < faces.length; t += 3) { const a = sewn[faces[t]] * 3, b = sewn[faces[t + 1]] * 3, c = sewn[faces[t + 2]] * 3, ux = X[b] - X[a], uy = X[b + 1] - X[a + 1], uz = X[b + 2] - X[a + 2], vx = X[c] - X[a], vy = X[c + 1] - X[a + 1], vz = X[c + 2] - X[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const o of [a, b, c]) { N[o] += x; N[o + 1] += y; N[o + 2] += z; } }
  for (let o = 0; o < N.length; o += 3) { const l = Math.hypot(N[o], N[o + 1], N[o + 2]) || 1; N[o] /= l; N[o + 1] /= l; N[o + 2] /= l; } return N;
}
/** Neighbours of each knot. */
export const knotNet = (g) => adjacency(g.knots, Uint32Array.from(g.faces, (i) => g.sewn[i]));

/** Distance of each knot from the nearest open edge, along the cloth, and which edges are open: [piece, edge]. */
export function openEdges(g, X, net, keep = null) {
  const sewnEdges = new Set(g.seams.flatMap(([a, b]) => [a.join('|'), b.join('|')])), open = g.pieces.flatMap((p) => p.edges.map(([e]) => [p.name, e])).filter((e) => !sewnEdges.has(e.join('|')) && (!keep || keep(...e))), far = new Float64Array(g.knots).fill(Infinity); let front = [];
  for (const e of open) for (const i of g.edge(...e)) if (far[g.sewn[i]]) { far[g.sewn[i]] = 0; front.push(g.sewn[i]); }
  while (front.length) { const next = new Set(); for (const a of front) for (let k = net.offsets[a]; k < net.offsets[a + 1]; k++) { const b = net.list[k], d = far[a] + Math.hypot(X[a * 3] - X[b * 3], X[a * 3 + 1] - X[b * 3 + 1], X[a * 3 + 2] - X[b * 3 + 2]); if (d < far[b] - 1e-6) { far[b] = d; next.add(b); } } front = [...next]; }
  return { open, far };
}

/** Points of the body nobody sees any more: cloth lies over them, away from its edges. */
export function hidden(fig, X, N, far, arms, margin = 0.03) {
  const cell = 0.03, cells = new Map(), key = (a, b, c) => ((a + 200) * 400 + b + 200) * 400 + c + 200, at = (x) => Math.floor(x / cell), out = [], gone = new Uint8Array(fig.n), reach = new Float32Array(fig.n).fill(NaN);
  for (let k = 0; k < X.length / 3; k++) { const q = key(at(X[k * 3]), at(X[k * 3 + 1]), at(X[k * 3 + 2])); if (cells.has(q)) cells.get(q).push(k); else cells.set(q, [k]); }
  const { P, N: M, n } = fig; let lo = Infinity, hi = -Infinity, wide = 0; for (let o = 0; o < X.length; o += 3) { lo = Math.min(lo, X[o + 1]); hi = Math.max(hi, X[o + 1]); wide = Math.max(wide, Math.abs(X[o])); }
  for (let v = 0; v < n; v++) {
    const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2], a = at(x), b = at(y), c = at(z); if (y < lo - 0.02 || y > hi + 0.02 || Math.abs(x) > wide) continue; let best = Infinity, on = -1;
    for (let r = 1; r <= 4 && on < 0; r++) for (let i = a - r; i <= a + r; i++) for (let j = b - r; j <= b + r; j++) for (let k = c - r; k <= c + r; k++) { if (Math.max(Math.abs(i - a), Math.abs(j - b), Math.abs(k - c)) < r && r > 1) continue; for (const w of cells.get(key(i, j, k)) ?? []) { if (Math.abs(fig.arm[v]) > 0.9 ? arms[w * 2] + arms[w * 2 + 1] < 0.35 : Math.abs(fig.arm[v]) < 0.1 && arms[w * 2] + arms[w * 2 + 1] > 0.6) continue; const o = w * 3, dx = X[o] - x, dy = X[o + 1] - y, dz = X[o + 2] - z, d = dx * dx + dy * dy + dz * dz; if (d < best && dx * M[v * 3] + dy * M[v * 3 + 1] + dz * M[v * 3 + 2] > -0.004 && N[o] * M[v * 3] + N[o + 1] * M[v * 3 + 1] + N[o + 2] * M[v * 3 + 2] > 0.1) { best = d; on = w; } } }
    if (on >= 0) { reach[v] = far[on]; if (far[on] > margin + 1.6 * Math.max(0, Math.sqrt(best) - 0.006)) gone[v] = 1; }
  }
  // in the fold of an armpit some skin finds no cloth that faces its way: what is hidden all round is hidden too
  const next = (fig.net ??= adjacency(n, fig.indices)); for (let pass = 0; pass < 4; pass++) { const more = []; for (let v = 0; v < n; v++) { if (gone[v]) continue; const a = next.offsets[v], z = next.offsets[v + 1]; let c = 0; for (let k = a; k < z; k++) c += gone[next.list[k]]; if (z > a && c >= 0.55 * (z - a) && !(reach[v] < margin)) more.push(v); } for (const v of more) gone[v] = 1; }
  for (let v = 0; v < n; v++) if (gone[v]) out.push(v); return out;
}

/**
 * Which bones carry each knot: those of the skin it hangs on, evened out along the cloth, as cloth that stands off the body does not take over every
 * change below it. `side(piece)`: 'L' or 'R' for a sleeve, 'legs' for trousers, 'hips' for a skirt, null for the rest of a top. Below a bodice a skirt takes over from it little by little.
 */
export function carry(fig, g, X, net, side, passes = 24, lead = null, push = 1) {
  const nb = BONES.length, W = new Float32Array(g.knots * nb), { skinIndex: I, skinWeight: K } = fig.host.body, kind = new Array(g.knots); for (let i = 0; i < g.piece.length; i++) kind[g.sewn[i]] ??= side(g.pieces[g.piece[i]].name);
  const use = { L: (v) => fig.arm[v] > 0.05, R: (v) => fig.arm[v] < -0.05, null: (v) => Math.abs(fig.arm[v]) < 0.6, legs: (v) => Math.abs(fig.arm[v]) < 0.1, hips: (v) => Math.abs(fig.arm[v]) < 0.1 };
  for (let k = 0; k < g.knots; k++) {
    const s = kind[k], v = fig.skin.nearest(X[k * 3], X[k * 3 + 1], X[k * 3 + 2], 0.05, use[s]), u = v >= 0 ? v : fig.skin.nearest(X[k * 3], X[k * 3 + 1], X[k * 3 + 2], 0.2, use[s]); if (u < 0) { W[k * nb + BONE.Bip01_Pelvis] = 1; continue; }
    for (let j = u * 4; j < u * 4 + 4; j++) { let b = I[j]; if ((s === null || s === 'hips') && /Calf|Foot|Toe/.test(BONES[b].name)) b = BONE[BONES[b].name.replace(/Calf|Foot|Toe0/, 'Thigh')]; W[k * nb + b] += K[j]; }
  }
  let A = W, B = new Float32Array(W.length); const used = [...Array(nb).keys()].filter((b) => { for (let k = b; k < W.length; k += nb) if (W[k]) return true; return false; });
  for (let p = 0; p < passes; p++) { for (let k = 0; k < g.knots; k++) { const a = net.offsets[k], z = net.offsets[k + 1], f = 0.6 / (z - a || 1); for (const b of used) { let s = 0; for (let j = a; j < z; j++) s += A[net.list[j] * nb + b]; B[k * nb + b] = 0.4 * A[k * nb + b] + f * s; } } [A, B] = [B, A]; }
  const bones = [...new Set([...used, BONE.Bip01_Pelvis, BONE.Bip01_L_Thigh, BONE.Bip01_R_Thigh])];
  // a skirt hangs from the hips: a thigh pushes it along only so far, as cloth that stands off the leg gives way first
  const legs = [BONE.Bip01_L_Thigh, BONE.Bip01_R_Thigh], share = Float32Array.from({ length: g.knots }, (_, k) => A[k * nb + legs[0]] + A[k * nb + legs[1]]), gown = kind.includes(null) && kind.includes('hips'), pushed = gown ? KNEES : PUSHED;
  const fork = fig.coords.crotch, middle = (k) => (gown && kind[k] === 'hips' ? 0.13 : 0.075 + 0.09 * clamp((fork - X[k * 3 + 1]) / 0.15, 0, 1)); // half the width over which cloth goes from one leg to the other: the further the legs swing apart, the more cloth it takes
  for (let k = 0; k < g.knots; k++) if (kind[k] === 'hips') { const o = k * nb, up = lead?.[k] ?? -1, f = up < 0 ? 0 : clamp((X[up * 3 + 1] - X[k * 3 + 1]) / 0.12, 0, 1), both = up < 0 ? share[k] : share[up] + (Math.max(0.95, share[up]) - share[up]) * f * f * (3 - 2 * f), t = clamp(0.5 + (0.5 * X[k * 3]) / middle(k), 0, 1), left = t * t * (3 - 2 * t); const own = gown ? 1 - f * f * (3 - 2 * f) : 0; for (const b of bones) A[o + b] *= own; A[o + BONE.Bip01_Pelvis] += (1 - own) * (1 - both * pushed); A[o + legs[0]] += (1 - own) * both * pushed * left; A[o + legs[1]] += (1 - own) * both * pushed * (1 - left); } // across the body, not along the cloth: the layers of a pleat move as one
  // the hem of a long top lies on the thighs and is pushed along by them, in one piece from side to side
  for (let k = 0; k < g.knots; k++) if (kind[k] === null && share[k] > 0) { const o = k * nb, t = clamp(0.5 + (0.5 * X[k * 3]) / middle(k), 0, 1), left = t * t * (3 - 2 * t); A[o + BONE.Bip01_Pelvis] += share[k] * (1 - push); A[o + legs[0]] = share[k] * push * left; A[o + legs[1]] = share[k] * push * (1 - left); }
  const skinIndex = new Uint16Array(g.knots * 4), skinWeight = new Float32Array(g.knots * 4), arms = new Float32Array(g.knots * 2);
  for (let k = 0; k < g.knots; k++) { writeSkin(skinIndex, skinWeight, k, bones.map((b) => [b, A[k * nb + b]])); for (let j = k * 4; j < k * 4 + 4; j++) { if (ARM_L.includes(skinIndex[j])) arms[k * 2] += skinWeight[j]; else if (ARM_R.includes(skinIndex[j])) arms[k * 2 + 1] += skinWeight[j]; } }
  return { skinIndex, skinWeight, arms };
}

/**
 * The finished garment as arrays: one point for each point of the cut, and folded edges. `thick`: of a folded hem, in metres.
 * `push`: how far the thighs take a long top along. `beneath`: clothes under it, of which `hides` tells the points nobody sees any more; `over`: what is sewn to its neck, so that one sees less far in there. `inner`: how far the fold goes up on the inside. `sheet`: where the pieces lie on the common sheet (atlas.js), [x, y] of each piece and its size.
 */
export function finish(fig, g, X, { side, thick = 0.0016, inner = 0.012, sheet, passes, keep = null, second = () => 0, patches = [], studs = [], lead = null, beneath = [], push = 1, over = null }) {
  const net = knotNet(g), N = knotNormals(g, X), { open, far } = openEdges(g, X, net, keep), { skinIndex, skinWeight, arms } = carry(fig, g, X, net, side, passes, lead, push);
  const P = [], M = [], U = [], V = [], A = [], F = Array.from(g.faces), weld = [], knot = [], hollow = new Float32Array(g.knots);
  // hollows are darker: how far the neighbours stand above a knot
  for (let k = 0; k < g.knots; k++) { let s = 0, l = 0; const a = net.offsets[k], z = net.offsets[k + 1]; for (let j = a; j < z; j++) { const o = net.list[j] * 3, x = X[o] - X[k * 3], y = X[o + 1] - X[k * 3 + 1], w = X[o + 2] - X[k * 3 + 2]; s += x * N[k * 3] + y * N[k * 3 + 1] + w * N[k * 3 + 2]; l += Math.hypot(x, y, w); } hollow[k] = l ? s / l : 0; }
  for (let p = 0; p < 2; p++) { const h = hollow.slice(); for (let k = 0; k < g.knots; k++) { let s = 0; const a = net.offsets[k], z = net.offsets[k + 1]; for (let j = a; j < z; j++) s += h[net.list[j]]; hollow[k] = (h[k] + s) / (1 + z - a); } }
  const add = (k, x, y, z, nx, ny, nz, u, v, piece, inside, du = 0, dv = 0) => { P.push(x, y, z); M.push(nx, ny, nz); U.push(g.pieces[piece].mirror ? -u - du : u + du, v + dv); V.push((sheet.at[piece][0] + u) / sheet.size, (sheet.at[piece][1] + v) / sheet.size); A.push(clamp(hollow[k] * 4, -1, 1), inside, second(g.pieces[piece].name), 0); knot.push(k); return knot.length - 1; };
  // a crease is sharp: each side of it keeps its own direction, and is a knot of its own to whoever smooths the cloth later
  const creased = new Map(), own = new Float64Array(g.piece.length * 3), side1 = (i) => creased.get(i) ?? g.sewn[i]; let ring = g.knots;
  for (const [a, b, , kind] of g.seams) if (kind === 'fold') for (const e of [a, b]) for (const i of g.edge(...e)) if (!creased.has(i)) creased.set(i, ring++);
  if (creased.size) for (let t = 0; t < g.faces.length; t += 3) { const v = [0, 1, 2].map((c) => g.faces[t + c]); if (!v.some((i) => creased.has(i))) continue; const [a, b, c] = v.map((i) => X.subarray(g.sewn[i] * 3, g.sewn[i] * 3 + 3)), q = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]); for (const i of v) for (let j = 0; j < 3; j++) own[i * 3 + j] += q[j]; }
  const facing = (i) => { if (!creased.has(i)) { const o = g.sewn[i] * 3; return [N[o], N[o + 1], N[o + 2]]; } const l = Math.hypot(own[i * 3], own[i * 3 + 1], own[i * 3 + 2]) || 1; return [own[i * 3] / l, own[i * 3 + 1] / l, own[i * 3 + 2] / l]; };
  for (let i = 0; i < g.piece.length; i++) { const k = g.sewn[i], o = k * 3; add(k, X[o], X[o + 1], X[o + 2], ...facing(i), g.flat[i * 2], g.flat[i * 2 + 1], g.piece[i], 0); weld.push(side1(i)); }
  // points that hang between the knots, with shares of three of them
  const mix = new Map(), find = finder(g), spot = (w) => { const p = [0, 0, 0], m = [0, 0, 0]; w.knots.forEach((k, i) => { for (let j = 0; j < 3; j++) { p[j] += w.share[i] * X[k * 3 + j]; m[j] += w.share[i] * N[k * 3 + j]; } }); const l = Math.hypot(...m) || 1; return [p, m.map((e) => e / l)]; };
  // folded edges: over the edge, and up again on the inside, where the fold lies along the cloth it is sewn to
  const out = new Float64Array(g.knots * 3), rim = new Map(); for (const e of open) { const ids = g.edge(...e).map((i) => g.sewn[i]); for (let i = 1; i < ids.length; i++) { for (const [a, b] of [[ids[i - 1], ids[i]], [ids[i], ids[i - 1]]]) { if (!rim.has(a)) rim.set(a, []); rim.get(a).push(b); } } }
  for (const [k, next] of rim) { let tx = 0, ty = 0, tz = 0; const o = k * 3; for (let j = net.offsets[k]; j < net.offsets[k + 1]; j++) { const b = net.list[j]; if (rim.has(b) && next.includes(b)) continue; tx += X[o] - X[b * 3]; ty += X[o + 1] - X[b * 3 + 1]; tz += X[o + 2] - X[b * 3 + 2]; } if (next.length > 1) { const a = next[0] * 3, b = next[1] * 3, ex = X[b] - X[a], ey = X[b + 1] - X[a + 1], ez = X[b + 2] - X[a + 2], q = ex * ex + ey * ey + ez * ez || 1, f = (tx * ex + ty * ey + tz * ez) / q; tx -= f * ex; ty -= f * ey; tz -= f * ez; } const d = tx * N[o] + ty * N[o + 1] + tz * N[o + 2]; tx -= d * N[o]; ty -= d * N[o + 1]; tz -= d * N[o + 2]; const l = Math.hypot(tx, ty, tz) || 1; out[o] = tx / l; out[o + 1] = ty / l; out[o + 2] = tz / l; }
  const rings = new Map(), RING = [[0.0, -0.0, 1, 0], [0.45, -0.18, 0.75, 0.7], [0.62, -0.5, 0, 1], [0.45, -0.82, -0.75, 0.7], [0, -1, -1, 0], [-1, -1.05, -1, 0]], ROUND = [0, 0.5, 0.86, 1.22, 1.7, 1.7 + inner / thick]; // and how far along the cloth that is
  for (const [p, e] of open) {
    const piece = g.pieces.findIndex((q) => q.name === p), ids = g.edge(p, e), off = ids.map((_, j) => { const a = ids[Math.max(0, j - 1)] * 2, b = ids[Math.min(ids.length - 1, j + 1)] * 2, x = g.flat[b] - g.flat[a], y = g.flat[b + 1] - g.flat[a + 1], l = Math.hypot(x, y) || 1; return [(y / l) * thick, (-x / l) * thick]; }), rows = ids.map((i, j_) => {
      const k = g.sewn[i], o = k * 3, own1 = side1(i), F_ = facing(i); if (!rings.has(own1)) { rings.set(own1, ring); ring += RING.length; } const base = rings.get(own1);
      return RING.map(([t, n, nn, nt], r) => {
        const u = g.flat[i * 2], v = g.flat[i * 2 + 1], w = r === RING.length - 1 && !creased.has(i) ? find(piece, u - off[j_][0] * (inner / thick), v - off[j_][1] * (inner / thick)) : null;
        if (w) { const [q, m] = spot(w); weld.push(base + r); const id = add(k, ...q.map((e, j) => e + n * thick * m[j]), ...m.map((e) => -e), u, v, piece, 1, off[j_][0] * ROUND[r], off[j_][1] * ROUND[r]); mix.set(id, w); return id; }
        const a = r === RING.length - 1 ? -inner : t * thick, b = n * thick, q = [0, 1, 2].map((j) => X[o + j] + a * out[o + j] + b * F_[j]), m = [0, 1, 2].map((j) => nn * F_[j] + nt * out[o + j]), l = Math.hypot(...m) || 1; weld.push(r ? base + r : own1); return add(k, ...q, m[0] / l, m[1] / l, m[2] / l, g.flat[i * 2], g.flat[i * 2 + 1], piece, r < 3 ? 0 : 1, off[j_][0] * ROUND[r], off[j_][1] * ROUND[r]); });
    });
    const turn = g.pieces[piece].mirror; for (let i = 1; i < rows.length; i++) for (let r = 1; r < RING.length; r++) { const a = rows[i - 1][r - 1], b = rows[i][r - 1], c = rows[i - 1][r], d = rows[i][r]; if (turn) F.push(a, b, c, b, d, c); else F.push(a, c, b, b, c, d); }
  }
  // what is sewn on
  const numberOf = (p) => g.pieces.findIndex((q) => q.name === p);
  const drawn = (p, x, y, dx, dy) => { const e = 0.004, a = find(numberOf(p), x - dx * e, y - dy * e), b = find(numberOf(p), x + dx * e, y + dy * e), [q] = spot(a), [r] = spot(b), d = r.map((v, j) => v - q[j]), l = Math.hypot(...d) || 1; return d.map((v) => v / l); }; // a direction of the cut as it lies in space
  const toward = (at, u, v, [ox, oy]) => { const [a, b] = [-0.004, 0.004].map((e) => { const [on, x, y] = at(u + e * ox, v + e * oy); return spot(find(numberOf(on), x, y))[0]; }), d = b.map((c, j) => c - a[j]), l = Math.hypot(...d) || 1; return d.map((c) => c / l); }; // the same across a seam, where the pieces may be turned over
  patches.forEach((patch, i) => {
    const piece = g.pieces.length + i, flip = patch.piece.mirror ? -1 : 1, first = ring; ring += 1e6; const base = knot.length;
    F.push(...layPatch(patch, find, numberOf, (w, off, tilt, out, u, v) => {
      const [p, m] = spot(w); let d = [0, 0, 0]; if (tilt) d = patch.at ? toward(patch.at, u, v, out) : drawn(patch.on, u, v, ...out); const q = p.map((e, j) => e + off * m[j]), nn = m.map((e, j) => e * (1 - tilt * 0.8) + d[j] * tilt), l = Math.hypot(...nn) || 1;
      P.push(...q); M.push(...nn.map((e) => e / l)); U.push(flip * u, v); V.push((sheet.at[piece][0] + u) / sheet.size, (sheet.at[piece][1] + v) / sheet.size); A.push(clamp(hollow[w.knots[0]], -0.2, 0.2) - (tilt ? 0.25 : 0), 0, patch.second ?? 0, patch.metal ? 1 : 0); mix.set(knot.length, w); weld.push(first + knot.length - base); knot.push(w.knots[0]); return knot.length - 1;
    }));
  });
  for (const { on, x, y, kind, off = 0 } of studs) {
    const w = find(numberOf(on), x, y); if (!w) continue; const [p, m] = spot(w), flip = g.pieces[numberOf(on)].mirror ? -1 : 1, e1 = drawn(on, x, y, flip, 0), e2 = cross(m, e1), first = knot.length, part = metal(kind), put = (v) => [0, 1, 2].map((j) => v[0] * e1[j] + v[1] * e2[j] + v[2] * m[j]);
    part.V.forEach((v, i) => { P.push(...put([v[0], v[1], v[2] + off]).map((c, j) => c + p[j])); M.push(...put(part.N[i])); U.push(x + v[0], y + v[1]); V.push(0, 0); A.push(0, 0, 0, 1); mix.set(knot.length, w); weld.push(++ring); knot.push(w.knots[0]); });
    for (const f of part.F) { const [a, b, c] = f.map((i) => part.V[i]), q = cross(b.map((v, j) => v - a[j]), c.map((v, j) => v - a[j])), d = f.reduce((s, i) => s + q[0] * part.N[i][0] + q[1] * part.N[i][1] + q[2] * part.N[i][2], 0); F.push(first + f[0], first + f[d < 0 ? 2 : 1], first + f[d < 0 ? 1 : 2]); }
  }
  // back to the pose of the model
  const n = knot.length, R = new Float32Array(n * 3), NR = new Float32Array(n * 3), SI = new Uint16Array(n * 4), SW = new Float32Array(n * 4), q = [0, 0, 0], w = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const k = knot[i], o = i * 3, m = mix.get(i); let l = arms[k * 2], r = arms[k * 2 + 1];
    if (m) { l = r = 0; const pairs = new Map(), all = m.share.reduce((s, e) => s + Math.max(0, e), 0); m.knots.forEach((c, t) => { const s = Math.max(0, m.share[t]) / all; l += s * arms[c * 2]; r += s * arms[c * 2 + 1]; for (let j = c * 4; j < c * 4 + 4; j++) if (skinWeight[j]) pairs.set(skinIndex[j], (pairs.get(skinIndex[j]) ?? 0) + s * skinWeight[j]); }); writeSkin(SI, SW, i, [...pairs]); } else for (let j = 0; j < 4; j++) { SI[i * 4 + j] = skinIndex[k * 4 + j]; SW[i * 4 + j] = skinWeight[k * 4 + j]; }
    fig.restOf(P[o], P[o + 1], P[o + 2], l, r, q, 0); fig.restOf(P[o] + 1e-3 * M[o], P[o + 1] + 1e-3 * M[o + 1], P[o + 2] + 1e-3 * M[o + 2], l, r, w, 0); const d = Math.hypot(w[0] - q[0], w[1] - q[1], w[2] - q[2]) || 1; for (let j = 0; j < 3; j++) { R[o + j] = q[j]; NR[o + j] = (w[j] - q[j]) / d; }
  }
  // what each point hangs on: up to three knots and their shares, so that whoever moves the cloth later moves knots, and seams stay shut
  const of = new Int32Array(n * 3), share = new Float32Array(n * 3), first = new Int32Array(g.knots).fill(-1), ids = new Map(), same = new Int32Array(n);
  for (let i = 0; i < n; i++) { const m = mix.get(i); if (m) for (let j = 0; j < 3; j++) { of[i * 3 + j] = m.knots[j]; share[i * 3 + j] = m.share[j]; } else { of.fill(knot[i], i * 3, i * 3 + 3); share[i * 3] = 1; if (first[knot[i]] < 0) first[knot[i]] = i; } if (!ids.has(weld[i])) ids.set(weld[i], ids.size); same[i] = ids.get(weld[i]); }
  const seen = over ? openEdges(g, X, net, (p, e) => !e.startsWith('neck') && (!keep || keep(p, e))).far.map((d, k) => Math.min(d, far[k] + 0.07)) : far;
  // pleats move as one with the waist; a loose skirt gives way to what is under it
  return { knots: { count: g.knots, of, share, first, offsets: net.offsets, list: net.list, lead: g.pieces.some((p) => side(p.name) === null) ? null : lead }, positions: R, normals: NR, draped: Float32Array.from(P), drapedNormals: Float32Array.from(M), uv: Float32Array.from(U), uv1: Float32Array.from(V), look: Float32Array.from(A), indices: Uint32Array.from(F), skinIndex: SI, skinWeight: SW, weld: same, covered: hidden(fig, X, N, far, arms), hides: beneath.map((b) => hidden(b, X, N, seen, arms, 0.12)), far };
}
