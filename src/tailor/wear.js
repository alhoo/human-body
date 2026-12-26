// Tailored clothes on a character: cut, sewn and draped for this body, and handed to the wardrobe as a mesh like any other.
import * as THREE from 'three';
import { BONE } from '../vendor/bases.js';
import { adjacency } from '../vendor/geometry.js';
import { skinned } from '../vendor/meshUtils.js';
import { createSurface } from './drape.js';
import { clothMaterial } from './fabric.js';
import { createFigure, LOWERED } from './figure.js';
import { finish } from './finish.js';
import { GARMENTS } from './garments.js';
import { drapeGarment, linesOf } from './index.js';
import { drawSheet } from './sheet.js';

const KEPT = 14; // garments a body remembers, so that another colour or a change of outfit does not have to be sewn again
const COLOURS = ['weft', 'fade', 'thread', 'metal', 'lining'];
const ARMS = ['L_UpperArm', 'L_Forearm', 'L_Hand', 'R_UpperArm', 'R_Forearm', 'R_Hand'].map((b) => BONE[`Bip01_${b}`]);

/** Whether the tailor can work for this body: it needs its measurements. */
export const canTailor = (character) => character.host.kind !== 'robot' && !!character.person?.tape;

/**
 * Makes a garment for a character. `item`: { color, weft, fade, thread, metal, lining, pattern: 'camo' or 'stripes', camo, plaid or flowers: [three colours], stripes: [colour] }. `worn`: what is under it,
 * meshes or [{ P, N }]; `under(v)`: whether that covers a point of the body; `key`: names it. Returns { meshes, covered: points of the body it hides }; what `worn` meshes called 'inner'
 * lose sight of is cut out of them.
 */
export function tailor(character, type, item = {}, { name = 'top', worn = [], under = null, key = '' } = {}) {
  const { host } = character, spec = GARMENTS[type], hides = (w) => w.isMesh && (w.name === 'inner' || (w.name === 'briefs' && spec.arms)), cut = (host._tailored ??= new Map()), opts = item.at !== undefined ? { at: item.at } : undefined, id = `${type}|${name}|${key}${opts ? `|at=${opts.at}` : ''}`; let made = cut.get(id);
  if (!made) {
    const t0 = performance.now(); host.tape = character.person.tape; const fig = createFigure(host, character.coords ?? host._coords), on = worn.map((w) => (w.isMesh ? asWorn(w) : w)), inner = worn.flatMap((w, i) => (hides(w) ? [on[i]] : []));
    const beneath = inner.map(({ all }) => ({ ...fig.turned(all, LOWERED), n: all.arm.length, arm: all.arm, indices: all.indices })), parts = [], hid = inner.length && under ? (v) => under(v) && Math.abs(fig.arm[v]) < 0.3 : under; let base = null;
    for (const part of [spec, ...(spec.over ? [spec.over] : [])]) { // what is sewn to it is draped on top of it
      const r = drapeGarment(fig, part, { worn: [...on, ...parts.map((p) => p.outside)], under: hid, base, inside: name === 'inner', opts }), m = { ...finish(fig, r.g, r.X, { ...part, keep: part.keep ?? (base ? (_, e) => e !== 'neck' : null), sheet: r.sheet, patches: r.patches, studs: r.studs, lead: r.lead, beneath }), sheet: drawSheet(r.sheet, linesOf(r, part.lines)), strain: r.strain, spec: part }; m.outside = outsideOf(m); parts.push(m); base ??= r;
    }
    const covered = [...new Set(parts.flatMap((p) => p.covered))], unseen = beneath.map((b, i) => new Set([...parts.flatMap((p) => p.hides[i]), ...b.arm.keys().filter((k) => Math.abs(b.arm[k]) > 0.3)])); made = { parts, covered, hides: unseen, took: performance.now() - t0 }; delete host.tape;
    if (cut.size >= KEPT) cut.delete(cut.keys().next().value);
  }
  cut.delete(id); cut.set(id, made); // the latest last
  worn.filter(hides).forEach((w, i) => { const hid = made.hides[i], I = w.geometry.index.array, kept = []; for (let t = 0; t < I.length; t += 3) if (!(hid.has(I[t]) && hid.has(I[t + 1]) && hid.has(I[t + 2]))) kept.push(I[t], I[t + 1], I[t + 2]); w.geometry.setIndex(new THREE.BufferAttribute(Uint32Array.from(kept), 1)); });
  return { meshes: made.parts.map((m, i) => sewn(character, m, item, i ? m.spec.name : name, i ? `${type}.${m.spec.name}` : type, i ? 0 : made.took)), covered: made.covered };
}
/** The mesh of a part of a garment in the colours somebody wants. */
function sewn(character, made, item, name, type, took) {
  const { spec } = made, g = new THREE.BufferGeometry(), at = (n, a, size) => g.setAttribute(n, new THREE.BufferAttribute(a, size)); at('position', made.positions.slice(), 3); at('normal', made.normals.slice(), 3); at('cut', made.uv, 2); at('sheet', made.uv1, 2); at('look', made.look, 4); at('skinIndex', made.skinIndex.slice(), 4); at('skinWeight', made.skinWeight.slice(), 4); g.setIndex(new THREE.BufferAttribute(made.indices, 1));
  g.userData.knots = made.knots; g.userData.weld = made.weld;
  const main = spec.tint ? item[spec.tint] : item.color, look = { ...spec.look, color: main ?? spec.look?.color }, own = main && main !== spec.look?.color; if (own) for (const c of COLOURS) if (c !== 'metal' && c !== 'lining' && (c !== 'weft' || spec.tones?.weft)) look[c] = spec.tones?.[c]?.(main) ?? null;
  if (!spec.tint) for (const c of COLOURS) if (item[c]) look[c] = item[c]; if (item.camo || item.pattern === 'camo') look.camo = item.camo ?? spec.camo ?? ['#87835f', '#625c43', '#454132']; if (!spec.tint) { if (item.pattern === 'solid') { delete look.flowers; delete look.plaid; delete look.camo; delete look.stripes; } for (const p of ['plaid', 'flowers', 'stripes', 'sett']) { if (item[p] === false) delete look[p]; else if (item[p]) look[p] = item[p]; } if (item.pattern === 'stripes' && !item.stripes) look.stripes = [item.color2 ?? '#26324a']; } if (look.weft === null) delete look.weft;
  const material = clothMaterial((!spec.tint && item.cloth) || spec.cloth, { ...look, sheet: made.sheet }); material.addEventListener('dispose', () => made.sheet.dispose());
  const mesh = skinned(g, material, character.skeleton, name); Object.assign(mesh.userData, { tailored: type, draped: made.outside, strain: made.strain, took }); return mesh;
}

/** What other cloth can lie on, in the pose it was draped in and in the pose of the model: not the inside of a folded edge, which faces the body. */
function outsideOf({ draped, drapedNormals, positions, normals, look, skinIndex, skinWeight }) {
  const on = []; for (let i = 0; i < look.length / 4; i++) if (!look[i * 4 + 1]) on.push(i); const pick = (a) => Float32Array.from({ length: on.length * 3 }, (_, k) => a[on[Math.floor(k / 3)] * 3 + (k % 3)]), arm = armsOf(skinIndex, skinWeight);
  return { P: pick(draped), N: pick(drapedNormals), rest: pick(positions), restN: pick(normals), arm: Float32Array.from(on, (i) => arm[i]) };
}
/** How much of each point the arms carry: over 0 the left one. */
function armsOf(I, W) { return Float32Array.from({ length: I.length / 4 }, (_, i) => { let l = 0, r = 0; for (let j = i * 4; j < i * 4 + 4; j++) { const a = ARMS.indexOf(I[j]); if (a >= 0 && a < 3) l += W[j]; else if (a >= 3) r += W[j]; } return l >= r ? l : -r; }); }
const COARSE = 0.005; // metres; the triangles of shells are large, and their edges stand out between the points cloth lies on
/** A garment as something to lie on. The sleeves of what is worn inside are left out: they are pushed up in the outer ones. */
function asWorn(mesh) {
  const { geometry: g } = mesh, a = (n) => g.getAttribute(n).array, all = { rest: a('position'), restN: a('normal'), arm: armsOf(a('skinIndex'), a('skinWeight')), indices: g.index.array }, d = mesh.userData.draped ?? { ...all, rest: all.rest.map((x, i) => x + COARSE * all.restN[i]) }; if (mesh.name !== 'inner') return { ...d, all };
  const on = [...d.arm.keys()].filter((i) => Math.abs(d.arm[i]) < 0.3), pick = (x) => Float32Array.from({ length: on.length * 3 }, (_, k) => x[on[Math.floor(k / 3)] * 3 + (k % 3)]); return { rest: pick(d.rest), restN: pick(d.restN), arm: Float32Array.from(on, (i) => d.arm[i]), all };
}

/** After `followSkin`: the finer bones of loose cloth jump from knot to knot, as the skin nearest to it does. Evens them out along the cloth. */
export function evenBones(geometry, passes = 6) {
  const { count, of, share, first, offsets, list } = geometry.userData.knots, SI = geometry.getAttribute('skinIndex'), SW = geometry.getAttribute('skinWeight'), used = new Map(), n = SI.count;
  for (let k = 0; k < count; k++) for (let j = first[k] * 4; j < first[k] * 4 + 4; j++) if (SW.array[j] > 0 && !used.has(SI.array[j])) used.set(SI.array[j], used.size);
  const bones = [...used.keys()], nb = bones.length; let A = new Float32Array(count * nb), B = new Float32Array(count * nb);
  for (let k = 0; k < count; k++) for (let j = first[k] * 4; j < first[k] * 4 + 4; j++) if (SW.array[j] > 0) A[k * nb + used.get(SI.array[j])] += SW.array[j];
  for (let p = 0; p < passes; p++) { for (let k = 0; k < count; k++) { const a = offsets[k], z = offsets[k + 1], f = 0.6 / (z - a || 1); for (let b = 0; b < nb; b++) { let s = 0; for (let j = a; j < z; j++) s += A[list[j] * nb + b]; B[k * nb + b] = 0.4 * A[k * nb + b] + f * s; } } [A, B] = [B, A]; }
  const top = new Int32Array(4), much = new Float32Array(4), sum = new Float32Array(nb);
  for (let i = 0; i < n; i++) {
    sum.fill(0); for (let j = i * 3; j < i * 3 + 3; j++) { const w = Math.max(0, share[j]); if (w) for (let b = 0; b < nb; b++) sum[b] += w * A[of[j] * nb + b]; }
    much.fill(0); top.fill(0); for (let b = 0; b < nb; b++) { if (sum[b] <= much[3]) continue; let q = 3; while (q > 0 && much[q - 1] < sum[b]) { much[q] = much[q - 1]; top[q] = top[q - 1]; q--; } much[q] = sum[b]; top[q] = b; }
    const all = much[0] + much[1] + much[2] + much[3] || 1; for (let q = 0; q < 4; q++) { SI.array[i * 4 + q] = much[q] ? bones[top[q]] : 0; SW.array[i * 4 + q] = much[q] / all; }
  }
  SI.needsUpdate = SW.needsUpdate = true;
}

/** Moves points of a shell out of the cloth that is worn under it. `positions` are changed in place; `free(i)`: whether point `i` may move. */
export function layOver(positions, indices, { P, N }, free, gap = 0.004) {
  const surface = createSurface(P, N, gap), n = positions.length / 3, plane = new Float64Array(5), next = adjacency(n, indices); let out = new Float32Array(n * 3), even = new Float32Array(n * 3);
  for (let pass = 0; pass < 3; pass++) {
    out.fill(0); let any = false;
    for (let i = 0; i < n; i++) { if (!free(i)) continue; const o = i * 3; surface.plane(positions[o], positions[o + 1], positions[o + 2], plane, 0); if (!plane[4]) continue; const d = plane[3] - plane[0] * positions[o] - plane[1] * positions[o + 1] - plane[2] * positions[o + 2]; if (d <= 0) continue; any = true; for (let j = 0; j < 3; j++) out[o + j] = d * plane[j]; }
    if (!any) return;
    for (let i = 0; i < n; i++) { const o = i * 3, a = next.offsets[i], z = next.offsets[i + 1]; for (let j = 0; j < 3; j++) { let s = 0; for (let k = a; k < z; k++) s += out[next.list[k] * 3 + j]; const e = s / (z - a || 1); even[o + j] = Math.abs(out[o + j]) > Math.abs(e) ? out[o + j] : 0.7 * e; } }
    for (let i = 0; i < n; i++) if (free(i)) for (let j = i * 3; j < i * 3 + 3; j++) positions[j] += even[j];
  }
}
