// A dress: a close bodice with a V-neck and short sleeves, and a skirt cut from a wide arc, which falls in folds of its own.
import { line } from './cut.js';
import { reach } from './figure.js';
import { topPattern } from './tops.js';

const { PI, sin, cos, hypot, atan2, max } = Math, arc = (r, a, b, n = 40) => Array.from({ length: n + 1 }, (_, i) => { const t = a + ((b - a) * i) / n; return [r * sin(t), -r * cos(t)]; });

/** `d`: measures of the bodice (tops.js), and `round`: how much of a full circle the skirt is, `drop`: its length, `full`: how much wider than the waist it is gathered from. */
export function gownPattern(d) {
  const bodice = topPattern(d), q = (d.round * PI) / 2, R1 = (d.hem * d.full) / (2 * q), R2 = R1 + d.drop, edges = [['hem', arc(R2, -q, q)], ['sideL', line(arc(R2, q, q, 1)[0], arc(R1, q, q, 1)[0])], ['top', arc(R1, q, -q)], ['sideR', line(arc(R1, -q, -q, 1)[0], arc(R2, -q, -q, 1)[0])]];
  return { size: d, marks: { q, R1 }, pieces: [...bodice.pieces, { name: 'skirtF', edges }, { name: 'skirtB', mirror: true, edges }], seams: [...bodice.seams, [['front', 'hem'], ['skirtF', 'top'], true], [['back', 'hem'], ['skirtB', 'top'], true], [['skirtF', 'sideL'], ['skirtB', 'sideL']], [['skirtF', 'sideR'], ['skirtB', 'sideR']]] };
}
/** Where a point of the skirt starts: on a cone that is narrower than its cloth, which is laid in waves, as it would not fall into folds by itself. */
export function below(fig, d, { q, R1 }) {
  const waist = fig.outline(d.at), zs = waist.map((p) => p[1]), zc = (Math.max(...zs) + Math.min(...zs)) / 2, slope = 0.3, WAVES = 9;
  return (name, x, y) => { const r = hypot(x, y), far = r - R1, th = (atan2(x, -y) / q) * (PI / 2), a = name === 'skirtB' ? PI - th : th, h = d.at - far * Math.sqrt(max(0.05, 1 - slope * slope)), at0 = reach(waist, a, 0, zc) + 0.012, mean = max(at0 + slope * far, reach(fig.outline(h), a, 0, zc) + 0.02), much = max(0, (4 * q * r) / (2 * PI * mean) - 1), R = mean + (1.7 * mean / WAVES) * Math.sqrt(much) * Math.min(1, far / 0.08) * sin(WAVES * (a + 0.22 * sin(2 * a + 1) + 0.12 * sin(5 * a))); return [R * sin(a), h, zc + R * cos(a)]; };
}
/** For each knot of the skirt the one of the waist right above it. */
export function leadGown(g, { q }) {
  const out = new Int32Array(g.knots).fill(-1); for (const [name, on] of [['skirtF', 'top'], ['skirtB', 'top']]) { const ring = g.edge(name, on).map((i) => g.sewn[i]), p = g.pieces.findIndex((e) => e.name === name), n = ring.length - 1; g.piece.forEach((e, i) => { if (e === p) out[g.sewn[i]] = ring[Math.round(Math.min(1, Math.max(0, (1 - atan2(g.flat[i * 2], -g.flat[i * 2 + 1]) / q) / 2)) * n)]; }); for (const k of ring) out[k] = -1; }
  return out;
}
/** A summer dress to the knees. */
export function summerDress(fig, tape) {
  const s = fig.s, neck = fig.coords.neckR + 0.034 * s, [y0] = fig.ridge(neck), arm = tape.arm_girth / 2; let waist = Infinity, at = 0; for (let y = fig.yT(0.36); y < fig.yT(0.6); y += 0.01) { const g = fig.girth(y); if (g < waist) { waist = g; at = y; } }
  return { half: tape.chest_girth / 2 + 0.022 * s, hem: waist / 2 + 0.014 * s, length: y0 - at + 0.012 * s, at, neck, vee: true, front: 0.165 * s, back: 0.05 * s, shoulder: tape.biacromial_breadth / 2 - 0.002 * s, slope: 0.036 * s, armhole: 0.188 * s + (arm - 0.14) * 0.3, hollow: 0.018 * s, arm: [tape.arm_girth, tape.wrist_girth], sleeve: { length: 0.165 * s, top: arm + 0.03 * s, hem: arm + 0.05 * s }, round: 0.56, full: 1.2, drop: at - fig.crotch + 0.27 * s };
}
