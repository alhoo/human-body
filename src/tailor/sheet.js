// The sheet: all pieces of a garment laid out side by side, with what a pattern has drawn on it. Not a picture but distances: from the nearest line of
// stitches, how far along it, and from the nearest seam or edge. Distances stay sharp however near one looks, so a small sheet is enough.
import * as THREE from 'three';

const GAP = 0.012;
/** Places the pieces on a square sheet: { size: metres, at: [x, y] to add to the coordinates of each piece }. */
export function layOut(pieces) {
  const boxes = pieces.map((p, i) => { const pts = p.edges.flatMap(([, e]) => e), x = pts.map((q) => q[0]), y = pts.map((q) => q[1]); return { i, x0: Math.min(...x) - GAP, y0: Math.min(...y) - GAP, w: Math.max(...x) - Math.min(...x) + 2 * GAP, h: Math.max(...y) - Math.min(...y) + 2 * GAP }; }).sort((a, b) => b.h - a.h);
  const area = boxes.reduce((s, b) => s + b.w * b.h, 0); let size = Math.max(Math.sqrt(area), ...boxes.map((b) => Math.max(b.w, b.h)));
  for (;;) { const at = []; let x = 0, y = 0, row = 0, ok = true; for (const b of boxes) { if (x + b.w > size) { x = 0; y += row; row = 0; } if (y + b.h > size) { ok = false; break; } at[b.i] = [x - b.x0, y - b.y0]; x += b.w; row = Math.max(row, b.h); } if (ok) return { size, at }; size *= 1.04; }
}

/**
 * `lines`: { piece, pts, kind: 'stitch' | 'seam', pitch } with points in the coordinates of the piece. Returns a texture: red the distance from the
 * nearest stitches (mm), green how many stitches along, blue the distance from the nearest seam (mm), alpha `tint(piece, x, y)`, 1 if left out.
 */
export function drawSheet(sheet, lines, { px = 1024, tint = null } = {}) {
  const S = sheet.size, k = px / S, near = new Float32Array(px * px).fill(20), count = new Float32Array(px * px), seam = new Float32Array(px * px).fill(30);
  for (const { piece, pts, kind, pitch = 0.0032 } of lines) {
    const [ox, oy] = sheet.at[piece], D = kind === 'seam' ? seam : near, far = kind === 'seam' ? 0.03 : 0.009; let along = 0;
    for (let i = 1; i < pts.length; i++) {
      const ax = pts[i - 1][0] + ox, ay = pts[i - 1][1] + oy, bx = pts[i][0] + ox, by = pts[i][1] + oy, ux = bx - ax, uy = by - ay, l = Math.hypot(ux, uy); if (!l) continue;
      const x0 = Math.max(0, Math.floor((Math.min(ax, bx) - far) * k)), x1 = Math.min(px - 1, Math.ceil((Math.max(ax, bx) + far) * k)), y0 = Math.max(0, Math.floor((Math.min(ay, by) - far) * k)), y1 = Math.min(px - 1, Math.ceil((Math.max(ay, by) + far) * k));
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const px_ = (x + 0.5) / k - ax, py = (y + 0.5) / k - ay, t = Math.min(1, Math.max(0, (px_ * ux + py * uy) / (l * l))), d = 1000 * Math.hypot(px_ - t * ux, py - t * uy), o = y * px + x; if (d < D[o]) { D[o] = d; if (kind !== 'seam') count[o] = (along + t * l) / pitch; } }
      along += l;
    }
  }
  const half = THREE.DataUtils.toHalfFloat, data = new Uint16Array(px * px * 4), one = half(1), away = half(20), deep = half(30); for (let o = 0; o < px * px; o++) { data[o * 4] = near[o] < 20 ? half(near[o]) : away; data[o * 4 + 1] = count[o] ? half(count[o]) : 0; data[o * 4 + 2] = seam[o] < 30 ? half(seam[o]) : deep; data[o * 4 + 3] = one; }
  if (tint) sheet.at.forEach(([ox, oy], piece) => { const b = sheet.box?.[piece]; if (!b) return; for (let y = Math.max(0, Math.floor((b[1] + oy) * k)); y < Math.min(px, (b[3] + oy) * k); y++) for (let x = Math.max(0, Math.floor((b[0] + ox) * k)); x < Math.min(px, (b[2] + ox) * k); x++) data[(y * px + x) * 4 + 3] = half(tint(piece, (x + 0.5) / k - ox, (y + 0.5) / k - oy)); });
  const t = new THREE.DataTexture(data, px, px, THREE.RGBAFormat, THREE.HalfFloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
}

/** A line beside an edge, `by` metres into the cloth (the cloth is on the left of an edge). */
export function beside(pts, by) {
  return pts.map((p, i) => { const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)], x = b[0] - a[0], y = b[1] - a[1], l = Math.hypot(x, y) || 1; return [p[0] - (y / l) * by, p[1] + (x / l) * by]; });
}
