// A plane through a body with its anatomy: which tissue lies where. Used to draw cross-sections, and to look for overlaps.
//
// Every triangle that the plane cuts gives a line with a tissue on each side. Along each row of the picture these lines are crossed one
// after the other, and the tissues are counted in and out. Where the layers fit together, exactly one tissue is "in" at any place; where
// the network is folded over, some count is 2 or -1, and the length of that stretch is the depth of the overlap in this direction.

export const FAT = 254, SKIN = 253; // labels besides the tissue numbers; 0 is outside the body

/** Skin moved inwards by the thickness of the dermis. */
export function underDermis(inside, faces) {
  const { anatomy: a, rest: { positions: S } } = inside, N = new Float32Array(S.length), P = S.slice();
  for (const f of a.skinFace) {
    const [p, q, r] = [faces[f * 3] * 3, faces[f * 3 + 1] * 3, faces[f * 3 + 2] * 3], ux = S[q] - S[p], uy = S[q + 1] - S[p + 1], uz = S[q + 2] - S[p + 2], vx = S[r] - S[p], vy = S[r + 1] - S[p + 1], vz = S[r + 2] - S[p + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const v of [p, q, r]) { N[v] += x; N[v + 1] += y; N[v + 2] += z; }
  }
  for (let v = 0; v < S.length; v += 3) { const l = Math.hypot(N[v], N[v + 1], N[v + 2]), d = l ? a.dermis[a.skinRegion[v / 3]] / 1000 / l : 0; P[v] -= N[v] * d; P[v + 1] -= N[v + 1] * d; P[v + 2] -= N[v + 2] * d; }
  return P;
}

/** Where rows of the plane cross the triangles `list`. Calls add(row, u, sign, triangle); sign +1: u grows along the triangle's normal. */
function cross(P, index, list, axis, at, u, v, origin, pitch, rows, add) {
  const p = new Float64Array(6), n = list ? list.length : index.length / 3;
  for (let i = 0; i < n; i++) {
    const t = list ? list[i] : i, a = index[t * 3] * 3, b = index[t * 3 + 1] * 3, c = index[t * 3 + 2] * 3, sa = P[a + axis] >= at, sb = P[b + axis] >= at, sc = P[c + axis] >= at;
    if (sa === sb && sb === sc) continue;
    // the corner alone on its side, then the two others in order; the line runs so that the triangle's front is on a known side
    const [k, l, m, up] = sa !== sb && sa !== sc ? [a, b, c, sa] : sb !== sa && sb !== sc ? [b, c, a, sb] : [c, a, b, sc];
    // points on the edges, always computed from the lower to the higher corner so that neighbours agree to the last bit
    const edge = (x, y, o) => { if (x > y) [x, y] = [y, x]; const s = (at - P[x + axis]) / (P[y + axis] - P[x + axis]); p[o] = P[x + u] + s * (P[y + u] - P[x + u]); p[o + 1] = P[x + v] + s * (P[y + v] - P[x + v]); };
    edge(k, l, 0); edge(k, m, 2);
    const v0 = (p[1] - origin[1]) / pitch, v1 = (p[3] - origin[1]) / pitch, from = Math.max(0, Math.ceil(Math.min(v0, v1))), to = Math.min(rows, Math.ceil(Math.max(v0, v1)));
    if (from >= to) continue;
    const sign = (v1 > v0) === up ? -1 : 1;
    for (let j = from; j < to; j++) add(j, p[0] + ((j - v0) / (v1 - v0)) * (p[2] - p[0]), sign, t);
  }
}

/**
 * Tissues on the plane where coordinate `axis` equals `at` (metres, rest pose or any pose given by `net` and `skin`).
 * `labels[row * width + column]`: 0 outside, a tissue number, FAT or SKIN. `overlaps`: depth in metres of every stretch that belongs to
 * two tissues; `bare`: of every stretch of tissue outside the skin, `thin`: inside the dermis.
 */
export function section(inside, faces, { axis = 1, at, pitch = 0.001, box, net = inside.positions, skin = inside.rest.positions, dermis = underDermis(inside, faces), check = false, log = null }) {
  const a = inside.anatomy, u = axis === 0 ? 2 : 0, v = axis === 1 ? 2 : 1, flip = axis === 0 ? 1 : axis === 1 ? 1 : -1; // (u, v, axis) right-handed or not
  box ??= bounds(skin, u, v, pitch);
  const [x0, y0, x1, y1] = box, width = Math.ceil((x1 - x0) / pitch), rows = Math.ceil((y1 - y0) / pitch), origin = [x0, y0], events = Array.from({ length: rows }, () => []);
  cross(net, a.index, null, axis, at, u, v, origin, pitch, rows, (j, x, s, t) => events[j].push([x, 0, s * flip > 0 ? a.sides[t * 2] : a.sides[t * 2 + 1], s * flip > 0 ? a.sides[t * 2 + 1] : a.sides[t * 2]]));
  cross(skin, faces, a.skinFace, axis, at, u, v, origin, pitch, rows, (j, x, s) => events[j].push([x, 1, s * flip]));
  cross(dermis, faces, a.skinFace, axis, at, u, v, origin, pitch, rows, (j, x, s) => events[j].push([x, 2, s * flip]));
  const labels = new Uint8Array(width * rows), count = new Int16Array(256), overlaps = [], bare = [], thin = [];
  for (let j = 0; j < rows; j++) {
    const row = events[j]; if (!row.length) continue; row.sort((p, q) => p[0] - q[0]);
    count.fill(0); count[0] = 1; let now = 0, wrong = 0, body = 0, deep = 0, x = x0, over = 0, out = 0, touch = 0, last = null;
    for (const e of row) {
      const label = now ? now : body <= 0 ? 0 : deep > 0 ? FAT : SKIN, c0 = Math.max(0, Math.ceil((x - x0) / pitch - 0.5)), c1 = Math.min(width, Math.ceil((e[0] - x0) / pitch - 0.5));
      if (label && c1 > c0) labels.fill(label, j * width + c0, j * width + c1);
      if (check) {
        const d = e[0] - x; if (wrong) over += d; else if (over) { overlaps.push(over); if (log) log.push([over, x, y0 + j * pitch, at, axis, last]); over = 0; }
        if (now && body <= 0) out += d; else if (out) { bare.push(out); out = 0; }
        if (now && deep <= 0) touch += d; else if (touch) { thin.push(touch); touch = 0; }
      }
      x = e[0];
      if (e[1] === 1) body -= e[2]; else if (e[1] === 2) deep -= e[2];
      else {
        for (const [t, s] of [[e[2], -1], [e[3], 1]]) { const b = count[t]; if (!wrong && b + s !== 0 && b + s !== 1) last = [e[2], e[3]]; wrong += (b + s === 0 || b + s === 1 ? 0 : 1) - (b === 0 || b === 1 ? 0 : 1); count[t] = b + s; }
        if (count[e[3]] > 0 && (e[3] || !(now && now !== e[2] && count[now] > 0))) now = e[3]; else if (count[now] <= 0) now = Math.max(0, count.findIndex((c, i) => i && c > 0));
      }
    }
    if (check) { if (over) overlaps.push(over); if (out) bare.push(out); if (touch) thin.push(touch); if (wrong || body || deep) overlaps.push(Infinity); }
  }
  return { labels, width, rows, box, pitch, u, v, axis, at, overlaps, bare, thin };
}
function bounds(P, u, v, margin) { let a = 9, b = 9, c = -9, d = -9; for (let i = 0; i < P.length; i += 3) { a = Math.min(a, P[i + u]); c = Math.max(c, P[i + u]); b = Math.min(b, P[i + v]); d = Math.max(d, P[i + v]); } return [a - margin * 4, b - margin * 4, c + margin * 4, d + margin * 4]; }
