// What flesh does at bent joints, learned from simulated bodies (see bend/README.md).
//
//   const learned = await loadCorrectives(read);                      // read(file) -> ArrayBuffer of model/<file>
//   const bend = bendCharacter(people, learned, character);           // skin and clothes of buildHuman
//   bend.update();                                                    // after the skeleton has been posed
//   bend.update({ live: true });                                      // the same in every frame of a moving body, at a tenth of the cost
//
// Plain skinning blends the matrices of the bones; bent elbows lose flesh and raised shoulders swell. Here every point is first carried by
// blended turns (dual quaternions) and then shifted by what simulated flesh does in such a pose on a body of that sex and build. The result is
// handed back as shifted points of the body at rest, so that the drawing side stays ordinary skinning with ordinary materials. Raised arms are
// beyond what was learned well: raisedArm.js forms the shoulder there.

import * as THREE from 'three';
import { createClothOnSkin } from './clothOnSkin.js';
import { createRaisedArm } from './raisedArm.js';

const TYPES = { int32: Int32Array, int16: Int16Array, float32: Float32Array };
export async function loadCorrectives(readOrBaseUrl = new URL('../model/', import.meta.url).href) {
  const read = typeof readOrBaseUrl === 'function'
    ? readOrBaseUrl
    : async (f) => {
        const base = String(readOrBaseUrl).endsWith('/') ? String(readOrBaseUrl) : `${readOrBaseUrl}/`;
        const r = await fetch(`${base}${f}`);
        if (!r.ok) throw new Error(`${f}: ${r.status}`);
        return r.arrayBuffer();
      };
  const text = await read('correctives.json'), info = typeof text === 'string' ? JSON.parse(text) : JSON.parse(new TextDecoder().decode(text)), bin = await read('correctives.bin'), a = {};
  for (const [k, [type, at, shape]] of Object.entries(info.arrays)) a[k] = new TYPES[type](bin, at, shape.reduce((x, y) => x * y, 1));
  return { ...info, a, code: await WebAssembly.compile(await read('correctives.wasm')) };
}

// ---------------------------------------------------------------- what the joints do. The same terms, in the same order, as bend/learn.py
const DEG = 180 / Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const hats = (x, k) => { const out = k.map(() => 0); if (x <= k[0]) out[0] = 1; else if (x >= k[k.length - 1]) out[k.length - 1] = 1; else { let i = 0; while (x > k[i + 1]) i++; const t = (x - k[i]) / (k[i + 1] - k[i]); out[i] = 1 - t; out[i + 1] = t; } return out; };
/** Aᵀ B of two turns, 3 x 3 row by row. */
const rel = (A, B) => { const o = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j]; return o; };
const mul = (R, v) => [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
/** Seen in the mirror. */
const flip = (R) => [R[0], -R[1], -R[2], -R[3], R[4], R[5], -R[6], R[7], R[8]];
const nine = (R) => [R[0] - 1, R[1], R[2], R[3], R[4] - 1, R[5], R[6], R[7], R[8] - 1];
/** Sine and cosine of the part of a turn that goes about `axis`. */
function turnAbout(R, axis) { const w = 0.5 * Math.sqrt(Math.max(0, 1 + R[0] + R[4] + R[8])), k = 1 / (4 * Math.max(w, 1e-4)), t = k * ((R[7] - R[5]) * axis[0] + (R[2] - R[6]) * axis[1] + (R[3] - R[1]) * axis[2]), l = Math.hypot(w, t) + 1e-9, c = w / l, s = t / l; return [2 * s * c, c * c - s * s]; }
const ELBOW = [0, 25, 55, 85, 115, 145], NARROW = 1 - Math.cos(0.62), KNEE = [0, 35, 70, 100, 125, 147], HIP = [-25, 0, 40, 75, 100, 125], X = [1, 0, 0], Y = [0, 1, 0], DOWN = [0, -1, 0];

function jointTerms(centres, names, joints, jointNames) {
  const id = Object.fromEntries(names.map((n, i) => [n, i])), at = (n, side) => { const p = joints[jointNames.indexOf(n)]; return side ? [-p[0], p[1], p[2]] : p; }, dir = (a, b, side) => { const p = at(a, side), q = at(b, side), d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], l = Math.hypot(...d); return d.map((x) => x / l); };
  const mirror = (v) => [-v[0], v[1], v[2]], fixed = [0, 1].map((side) => { const w = ['left', 'right'][side], q = ['left', 'right'][1 - side]; return { arm: dir(`${w}_arm`, `${w}_elbow`, side), fore: dir(`${w}_elbow`, `${w}_hand`, side), farArm: mirror(dir(`${q}_arm`, `${q}_elbow`, side)) }; });
  const bumps = (v) => centres.map((c) => Math.exp(-(1 - dot(v, c)) / NARROW));
  /** `R(name)`: turn of a bone, 9 numbers. */
  return (turnOf, side) => {
    const s = side ? 'R' : 'L', o = side ? 'L' : 'R', cache = {}, R = (n) => (cache[n] ??= side ? flip(turnOf(id[`Bip01_${n}`])) : turnOf(id[`Bip01_${n}`])), { arm, fore, farArm } = fixed[side], out = {};
    const E = rel(R(`${s}_UpperArm`), R(`${s}_Forearm`)), flex = Math.acos(clamp(dot(mul(E, fore), arm), -1, 1)) * DEG, h = hats(flex, ELBOW), h0 = hats(Math.acos(clamp(dot(fore, arm), -1, 1)) * DEG, ELBOW), [es, ec] = turnAbout(E, fore);
    out.elbow = [0, 2, 3, 4, 5].map((i) => h[i] - h0[i]).concat([es, 1 - ec, (es * flex) / 90, ((1 - ec) * flex) / 90]);
    const shoulder = (q, a, far) => {
      let A = rel(R('Spine2'), R(`${q}_UpperArm`)), C = rel(R('Spine2'), R(`${q}_Clavicle`)); if (far) { A = flip(A); C = flip(C); } const d = mul(A, a), g = bumps(d), g0 = bumps(a), [sn, cs] = turnAbout(A, a), c = mul(C, X);
      return g.map((x, i) => x - g0[i]).concat([sn, 1 - cs, sn * d[1], c[1], c[2], c[1] * c[1]], nine(A), nine(rel(C, A)));
    };
    out.shoulder = shoulder(s, arm); const f = shoulder(o, farArm, true); out['far shoulder'] = [f[4] + f[5] + f[6] + f[7], f[8] + f[9] + f[10] + f[11], f[3] + f[7], f[15], f[16]];
    const hip = (q, far) => {
      let H = rel(R('Pelvis'), R(`${q}_Thigh`)); if (far) H = flip(H); const t = mul(H, DOWN); let a = Math.atan2(t[2], -t[1]) * DEG; if (a < -90) a += 360; const b = Math.asin(clamp(t[0], -1, 1)) * DEG, [sn, cs] = turnAbout(H, Y), k = hats(a, HIP), u = Math.max(0, b) / 45, n = Math.max(0, -b) / 45, up = clamp(a, 0, 125) / 90;
      return [k[0], k[2], k[3], k[4], k[5], u, n, u * u, u * up, n * up, sn, 1 - cs, sn * up, ...nine(H)];
    };
    out.hip = hip(s); const g = hip(o, true); out['far hip'] = [...g.slice(0, 7), ...g.slice(8, 10)];
    const k = mul(rel(R(`${s}_Thigh`), R(`${s}_Calf`)), DOWN); let kf = Math.atan2(-k[2], -k[1]) * DEG; if (kf < -60) kf += 360; out.knee = hats(kf, KNEE).slice(1);
    const a = mul(rel(R(`${s}_Calf`), R(`${s}_Foot`)), [0, 0, 1]), af = Math.atan2(a[1], a[2]); out.ankle = [Math.max(0, af), Math.max(0, -af)];
    const column = (p, q) => { const M = rel(R(p), R(q)), v = [M[7] - M[5], M[2] - M[6], M[3] - M[1]], l = Math.hypot(...v) + 1e-12, w = Math.atan2(l / 2, (M[0] + M[4] + M[8] - 1) / 2) / l, [x, y, z] = v.map((e) => e * w); return [Math.max(0, x), Math.max(0, -x), x * x, y, y * y, z, z * z, x * z, y * x]; };
    out.spine = column('Pelvis', 'Spine2'); out.neck = column('Spine2', 'Head');
    return out;
  };
}

// ---------------------------------------------------------------- one body
// Elbows and knees reach from the middle of the bone above to just short of wrist or ankle. What is left is the trunk, with five soft places.
const LIMB = [['left_elbow', 'left_arm', 'left_hand', 'L_Forearm'], ['right_elbow', 'right_arm', 'right_hand', 'R_Forearm'], ['left_knee', 'left_leg', 'left_foot', 'L_Calf'], ['right_knee', 'right_leg', 'right_foot', 'R_Calf']], SOFT = [['left_arm', 0.17], ['right_arm', 0.17], ['left_leg', 0.21], ['right_leg', 0.21], ['spine_1', 0.2]], TRUNK = ['spine_1', 'Pelvis'];
/** Correctives for one person. `rest`: skin at rest (all points of the rig), `joints`: at rest. `update(M)` with M: movement of every bone from rest, 3 x 4 row by row, fills
 *  `moved` (the skin) and `before` (the body at rest that plain skinning would take there). `rounds`: how often contact and volume are gone over, 16 if not given; 0 leaves them out.
 *  `live`: for a body that moves from picture to picture. Goes on from the last one, with 1 round if not given, for about a tenth of the time. */
export function createCorrective(people, learned, person, rest, joints) {
  const { rig, faces } = people, { a, half, parts } = learned, { used, free } = a, n = used.length, nv = rig.vertices, nb = rig.names.length, terms = jointTerms(learned.centres, rig.names, joints, rig.joints), size = person.tape.stature / 1.7, at = (j) => joints[rig.joints.indexOf(j)], bone = (b) => rig.names.indexOf(`Bip01_${b}`);
  const { exports: C } = new WebAssembly.Instance(learned.code), room = [], put = (Type, count, from) => { const p = C.alloc(count * Type.BYTES_PER_ELEMENT), e = { p, Type, count, view: null }; room.push(e); if (from) new Type(C.memory.buffer, p, count).set(from); return e; }, F32 = Float32Array, I32 = Int32Array;
  // where volume is kept
  const slot = new I32(nv).fill(-1), sub = (p, q) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]], fade = (x) => { const t = clamp(x, 0, 1); return t * t * (3 - 2 * t); }, limbOf = new Int8Array(nv).fill(-1), places = new F32(n * 9); used.forEach((v, u) => { slot[v] = u; });
  const len = (p, up, s, down, t) => { const [q, h] = t > 0 && t > s ? [down, t] : [up, Math.max(0, s)]; return Math.hypot(p[0] - q[0] * h, p[1] - q[1] * h, p[2] - q[2] * h); }; // from the axis of the limb
  LIMB.forEach(([j, upper, lower], k) => {
    const c = at(j), up = sub(at(upper), c), down = sub(at(lower), c), lu = Math.hypot(...up), ld = Math.hypot(...down);
    const maxR = 1.05 * Math.max(lu, ld), maxR2 = maxR * maxR, c0 = c[0], c1 = c[1], c2 = c[2];
    for (let v = 0; v < nv; v++) {
      const rx = rest[v * 3];
      if (c0 * rx < 0) continue;
      const px = rx - c0, py = rest[v * 3 + 1] - c1, pz = rest[v * 3 + 2] - c2;
      if (px * px + py * py + pz * pz > maxR2) continue;
      const p = [px, py, pz];
      const s = dot(p, up) / lu / lu;
      if (s >= 0.5) continue;
      const t = dot(p, down) / ld / ld;
      if (t < 0.92 && len(p, up, s, down, t) < 0.42 * lu) {
        limbOf[v] = k;
        if (slot[v] >= 0) places[k * n + slot[v]] = fade((0.5 - s) / 0.3) * fade((0.92 - t) / 0.25) * free[slot[v]];
      }
    }
  });
  SOFT.forEach(([j, r], k) => { const c = at(j); for (let u = 0; u < n; u++) { const v = used[u] * 3; if (limbOf[used[u]] < 0) places[(4 + k) * n + u] = fade((1 - Math.hypot(rest[v] - c[0], rest[v + 1] - c[1], rest[v + 2] - c[2]) / r) / 0.5) * free[u]; } });
  const limbFace = Int8Array.from({ length: faces.length / 3 }, (_, f) => { const k = limbOf[faces[f * 3]]; return k === limbOf[faces[f * 3 + 1]] && k === limbOf[faces[f * 3 + 2]] ? k : -1; });
  // patches of about 15 mm in areas of about 45 mm, to find quickly what comes near what; numbered area by area
  const group = (points, r) => {
    const heads = [], cells = new Map(), key = (x, y, z) => (x + 512) * 1048576 + (y + 512) * 1024 + z + 512, of = points.map((v) => {
      const [x, y, z] = [0, 1, 2].map((k) => Math.floor(rest[v + k] / r)); let best = -1, d = r * r;
      for (let a = x - 1; a <= x + 1; a++) for (let b = y - 1; b <= y + 1; b++) for (let c = z - 1; c <= z + 1; c++) for (const i of cells.get(key(a, b, c)) ?? []) { const w = heads[i], e = (rest[v] - rest[w]) ** 2 + (rest[v + 1] - rest[w + 1]) ** 2 + (rest[v + 2] - rest[w + 2]) ** 2; if (e < d) { d = e; best = i; } }
      if (best < 0) { best = heads.length; heads.push(v); const k = key(x, y, z); if (cells.has(k)) cells.get(k).push(best); else cells.set(k, [best]); }
      return best;
    });
    return { heads, of };
  };
  const small = group(Array.from(used, (v) => v * 3), 0.015), large = group(small.heads, 0.045), order = small.heads.map((_, p) => p).sort((p, q) => large.of[p] - large.of[q] || p - q), rank = new I32(order.length), areas = new I32(large.heads.length + 1).fill(order.length); order.forEach((p, i) => { rank[p] = i; areas[large.of[p]] = Math.min(areas[large.of[p]], i); }); const patch = I32.from(small.of, (p) => rank[p]);
  const S = put(F32, nv * 3, rest); C.init(nv, faces.length / 3, n, order.length, large.heads.length, put(I32, faces.length, faces).p, put(I32, n, used).p, put(I32, n, patch).p, put(I32, areas.length, areas).p, put(Int8Array, limbFace.length, limbFace).p, S.p, put(F32, n, free).p, put(F32, n * 9, places).p);
  // the learned part for this body: patterns x terms
  const body = [1, clamp((person.bmi - 26) / 7, -1.35, 2.7), person.sex === 'male' ? 1 : -1].slice(0, learned.bodyTerms), own = parts.map((p, i) => {
    const E = a[`coef${i}`], k = p.patterns, t = E.length / k / body.length, m = new F32(k * t); for (let f = 0; f < t; f++) for (let b = 0; b < body.length; b++) for (let q = 0; q < k; q++) m[q * t + f] += E[(f * body.length + b) * k + q] * body[b] * size;
    const points = a[`points${i}`], share = a[`share${i}`], P = a[`patterns${i}`], U = new F32(P.length); for (let j = 0; j < P.length; j++) U[j] = (P[j] / 32767) * share[(j / (3 * k)) | 0]; return { sets: p.sets, m, t, k, count: points.length, points: put(I32, points.length, points), U: put(F32, U.length, U), c: put(F32, k) };
  });
  const sides = [put(F32, half * 3), put(F32, half * 3)], from = ['own', 'ownShare', 'twin', 'twinShare', 'ownPart'].map((k) => put(a[k].constructor, a[k].length, a[k])), shift = put(F32, n * 3), Mw = put(F32, nb * 12), dq = put(F32, nb * 8), index = put(Uint16Array, nv * 4, rig.skinIndex), weight = put(F32, nv * 4, rig.skinWeight), blend = put(F32, n * 12), X = put(F32, nv * 3, rest), Y = put(F32, nv * 3, rest), N = put(F32, nv * 3), centre = put(F32, 15), goal = put(F32, 5), act = put(F32, 10);
  const see = () => { const { buffer } = C.memory; if (S.view?.buffer !== buffer) for (const e of room) e.view = new e.Type(buffer, e.p, e.count); };
  see(); centre.view.set([...LIMB.map(([j]) => at(j)), at(TRUNK[0])].flat()); C.measure(S.p, centre.p, goal.p); C.atRest(); const turns = Array.from({ length: nb }, () => new Array(9)), report = { left: 0, deepest: 0, rounds: 0 };

  function shifts(M) {
    for (let b = 0; b < nb; b++) for (let i = 0; i < 9; i++) turns[b][i] = M[b * 12 + ((i / 3) | 0) * 4 + (i % 3)];
    for (let side = 0; side < 2; side++) {
      const T = terms((b) => turns[b], side); sides[side].view.fill(0);
      for (const { sets, m, t, k, count, points, U, c } of own) { const w = c.view; let f = 0; w.fill(0); for (const s of sets) for (const x of T[s]) { if (x) for (let q = 0; q < k; q++) w[q] += m[q * t + f] * x; f++; } C.shift(U.p, c.p, points.p, count, k, sides[side].p); }
    }
    C.both(sides[0].p, sides[1].p, ...from.map((e) => e.p), shift.p);
  }
  function asQuaternions(M, Q) {
    for (let b = 0; b < nb; b++) {
      const o = b * 12, m0 = M[o], m1 = M[o + 1], m2 = M[o + 2], m3 = M[o + 4], m4 = M[o + 5], m5 = M[o + 6], m6 = M[o + 8], m7 = M[o + 9], m8 = M[o + 10], tr = m0 + m4 + m8; let w, x, y, z;
      if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = s / 4; x = (m7 - m5) / s; y = (m2 - m6) / s; z = (m3 - m1) / s; } else if (m0 > m4 && m0 > m8) { const s = Math.sqrt(1 + m0 - m4 - m8) * 2; w = (m7 - m5) / s; x = s / 4; y = (m1 + m3) / s; z = (m2 + m6) / s; } else if (m4 > m8) { const s = Math.sqrt(1 + m4 - m0 - m8) * 2; w = (m2 - m6) / s; x = (m1 + m3) / s; y = s / 4; z = (m5 + m7) / s; } else { const s = Math.sqrt(1 + m8 - m0 - m4) * 2; w = (m3 - m1) / s; x = (m2 + m6) / s; y = (m5 + m7) / s; z = s / 4; }
      const tx = M[o + 3] / 2, ty = M[o + 7] / 2, tz = M[o + 11] / 2; Q.set([w, x, y, z, -tx * x - ty * y - tz * z, tx * w + ty * z - tz * y, ty * w + tz * x - tx * z, tz * w + tx * y - ty * x], b * 8);
    }
  }
  const shareOf = (kind) => { const is = rig.names.map((b) => kind.test(b)); return (v) => { let s = 0; for (let k = v * 4; k < v * 4 + 4; k++) if (is[rig.skinIndex[k]]) s += rig.skinWeight[k]; return s; }; }, onArm = shareOf(/UpperArm|Forearm|Hand|_(arm|elbow|hand)/), onNeck = shareOf(/Neck|Head|neck|head/);
  const loose = new F32(nv); used.forEach((v, u) => { loose[v] = free[u]; }); const shoulders = createRaisedArm(faces, rest, loose, at, size, onArm, onNeck, person), armBones = ['L', 'R'].map((q) => ({ chest: bone('Spine2'), clavicle: bone(`${q}_Clavicle`), upperArm: bone(`${q}_UpperArm`), neck: bone('Neck') }));
  const turned = (M, p, q) => { const A = bone(p) * 12, B = bone(q) * 12; let tr = 0; for (const i of [0, 1, 2, 4, 5, 6, 8, 9, 10]) tr += M[A + i] * M[B + i]; return Math.acos(clamp((tr - 1) / 2, -1, 1)); };
  // Live: what contact and volume did to the last picture is where this one starts, so one round a picture does. It fades, slowly where skin lies on skin, or it
  // would creep on for ever. A bone that turned by more than JUMP (rad) since then starts afresh.
  const FADE = 0.85, HELD = 0.9, JUMP = 0.5, last = new F32(nb * 12); let going = false;
  const jumped = (M) => { for (let b = 0; b < nb * 12; b += 12) { let tr = 0; for (const i of [0, 1, 2, 4, 5, 6, 8, 9, 10]) tr += M[b + i] * last[b + i]; if (tr < 1 + 2 * Math.cos(JUMP)) return true; } return false; };
  function update(M, { rounds, live = false, skipShoulders = false, skipBack = false } = {}) {
    rounds ??= live ? 1 : 16;
    see(); Mw.view.set(M); asQuaternions(M, dq.view); shifts(M);
    const up = skipShoulders ? null : [0, 1].map((side) => shoulders.raised(side, M, armBones[side]));
    if (up) up.forEach((how, side) => shoulders.calm(side, shift.view, slot, how));
    C.carry(Mw.p, dq.p, index.p, weight.p, shift.p, blend.p, X.p);
    if (up) up.forEach((how, side) => shoulders.form(side, X.view, how));
    const on = live && going && !jumped(M); if (live && rounds) { if (!on) rounds = Math.max(rounds, 2); last.set(M); } going = live && rounds > 0;
    if (rounds) {
      const trunk = [turned(M, 'Spine2', 'L_UpperArm'), turned(M, 'Spine2', 'R_UpperArm'), turned(M, 'Pelvis', 'L_Thigh'), turned(M, 'Pelvis', 'R_Thigh'), 1.5 * turned(M, 'Pelvis', 'Spine2')], limbs = [turned(M, 'L_UpperArm', 'L_Forearm'), turned(M, 'R_UpperArm', 'R_Forearm'), turned(M, 'L_Thigh', 'L_Calf'), turned(M, 'R_Thigh', 'R_Calf')];
      const self = Math.min(1, trunk.reduce((x, y) => x + y) / 0.3), all = limbs.reduce((x, y) => x + y) + 1e-3; act.view.set([...limbs.map((x) => ((1 - self) * x) / all), ...trunk, self]);
      [...LIMB.map((l) => [l[0], l[3]]), TRUNK].forEach(([j, b], k) => { const p = at(j), m = bone(b) * 12; for (let i = 0; i < 3; i++) centre.view[k * 3 + i] = M[m + i * 4] * p[0] + M[m + i * 4 + 1] * p[1] + M[m + i * 4 + 2] * p[2] + M[m + i * 4 + 3]; });
      const r = new F32(C.memory.buffer, C.settle(X.p, centre.p, goal.p, act.p, rounds, on ? 2 : live ? 1 : 0, blend.p, FADE, HELD), 4); report.crumpled = r[3]; report.left = r[0]; report.deepest = r[1] * 1000; report.rounds = r[2]; if (live) C.keep(X.p, blend.p);
    }
    if (up) up.forEach((how, side) => shoulders.finish(side, X.view, how));
    if (skipBack) { see(); out.moved = X.view; return Y.view; }
    C.back(X.p, blend.p, Y.p); see(); out.moved = X.view; out.before = Y.view; return Y.view;
  }
  /** Normals of the skin where it is (`posed`), or those that plain skinning turns into them. The shifted body at rest is no surface to take normals from: under a raised
   *  arm the blended matrices squeeze and shear, so what lies open there is folded over at rest, and its normals would point into the body. */
  function normals(posed = false) {
    C.normals(X.p, N.p); see(); if (posed) return N.view; const O = N.view, B = blend.view;
    for (let u = 0; u < n; u++) {
      const b = u * 12, o = used[u] * 3, x = O[o], y = O[o + 1], z = O[o + 2], a0 = B[b], a1 = B[b + 4], a2 = B[b + 8], b0 = B[b + 1], b1 = B[b + 5], b2 = B[b + 9], c0 = B[b + 2], c1 = B[b + 6], c2 = B[b + 10];
      const p0 = b1 * c2 - b2 * c1, p1 = b2 * c0 - b0 * c2, p2 = b0 * c1 - b1 * c0, s = a0 * p0 + a1 * p1 + a2 * p2 < 0 ? -1 : 1; // the inverse, but for its size
      const i = p0 * x + p1 * y + p2 * z, j = (c1 * a2 - c2 * a1) * x + (c2 * a0 - c0 * a2) * y + (c0 * a1 - c1 * a0) * z, k = (a1 * b2 - a2 * b1) * x + (a2 * b0 - a0 * b2) * y + (a0 * b1 - a1 * b0) * z, l = s / (Math.hypot(i, j, k) || 1); O[o] = i * l; O[o + 1] = j * l; O[o + 2] = k * l;
    }
    return O;
  }
  const out = { update, moved: X.view, before: Y.view, used, report, normals }; return out;
}

/** Lets skin and clothes of a character of `buildHuman` bend like flesh. `update()` after posing; `off()` gives the plain skinning back. */
export function bendCharacter(people, learned, character) {
  const { rig } = people, { human, rest } = character, P0 = rest.positions, core = createCorrective(people, learned, character.person, P0, rest.joints), nb = rig.names.length, M = new Float32Array(nb * 12), T = new THREE.Matrix4(), root = new THREE.Matrix4();
  const same = new Map(); for (let v = 0; v < P0.length / 3; v++) same.set(`${Math.fround(P0[v * 3])},${Math.fround(P0[v * 3 + 1])},${Math.fround(P0[v * 3 + 2])}`, v);
  const isUsed = new Uint8Array(rig.vertices); for (const v of core.used) isUsed[v] = 1;
  const inSkins = new Uint8Array(rig.vertices);
  const skins = ['body', 'head'].map((k) => { const g = character.meshes[k].geometry, p = g.getAttribute('position'), n = g.getAttribute('normal'), from = [], to = []; for (let i = 0; i < p.count; i++) { const v = same.get(`${p.array[i * 3]},${p.array[i * 3 + 1]},${p.array[i * 3 + 2]}`); if (v !== undefined && isUsed[v]) { from.push(v); to.push(i); inSkins[v] = 1; } } return { p, n, from: Int32Array.from(from), to: Int32Array.from(to), p0: p.array.slice(), n0: n.array.slice() }; }).filter((x) => x.to.length);
  // Clothes go along with the skin under them. Molded footwear keeps its rigid sole/last geometry instead of inheriting ankle-flesh rest shifts.
  const B0 = character.host.body.positions; let worn, clothes = [];
  /** `wear` may have changed the clothes since. */
  function dressed() {
    if (character.garments === worn) return; worn = character.garments;
    clothes = createClothOnSkin(people.faces, P0, isUsed, (worn ?? []).filter((m) => m.name !== 'shoes' && m.geometry.getAttribute('skinIndex')), (v) => same.get(`${B0[v * 3]},${B0[v * 3 + 1]},${B0[v * 3 + 2]}`));
  }
  dressed();
  function update(options) {
    if (bend.idle) return bend;
    human.byName.Bip01_Pelvis.updateWorldMatrix(true, true); root.copy(human.root.matrixWorld).invert(); // in the frame of the skeleton, wherever the person stands
    rig.names.forEach((n, i) => { const b = human.byName[n]; if (b) T.multiplyMatrices(root, b.matrixWorld).multiply(human.skeleton.boneInverses[i]); else T.identity(); const e = T.elements; for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) M[i * 12 + r * 4 + k] = e[k * 4 + r]; });
    dressed(); const before = core.update(M, options);
    if (options?.positionsOnly) {
      if (!options.skipBack) {
        for (const { p, from, to } of skins) { const A = p.array; for (let i = 0; i < to.length; i++) { const v = from[i] * 3, o = to[i] * 3; A[o] = before[v]; A[o + 1] = before[v + 1]; A[o + 2] = before[v + 2]; } p.needsUpdate = true; }
      }
      return bend;
    }
    if (clothes.length) { const up = core.normals(true); for (const c of clothes) c.update(M, core.moved, up); }
    const N = core.normals(); // skinning turns them into those of the bent skin
    for (const { p, n, from, to } of skins) { const A = p.array, B = n.array; for (let i = 0; i < to.length; i++) { const v = from[i] * 3, o = to[i] * 3; A[o] = before[v]; A[o + 1] = before[v + 1]; A[o + 2] = before[v + 2]; B[o] = N[v]; B[o + 1] = N[v + 1]; B[o + 2] = N[v + 2]; } p.needsUpdate = n.needsUpdate = true; }
    character.adornments?.syncCorrectives?.(before, P0, core.used);
    character.axillaHair?.syncCorrectives?.(before, P0, core.used);
    return bend;
  }
  const bend = { update, core, isUsed, inSkins, bones: M, names: rig.joints, idle: false, 
  /** The skin where it is in the scene, all points of the rig. */
  world(out, normals = null) {
    const e = human.root.matrixWorld.elements, carry = (X, to, w) => { for (let i = 0; i < X.length; i += 3) { const x = X[i], y = X[i + 1], z = X[i + 2]; to[i] = e[0] * x + e[4] * y + e[8] * z + w * e[12]; to[i + 1] = e[1] * x + e[5] * y + e[9] * z + w * e[13]; to[i + 2] = e[2] * x + e[6] * y + e[10] * z + w * e[14]; } };
    carry(core.moved, out, 1); if (normals) carry(core.normals(true), normals, 0); return !!normals;
  }, off() { for (const s of skins) { s.p.array.set(s.p0); s.n.array.set(s.n0); s.p.needsUpdate = s.n.needsUpdate = true; } for (const c of clothes) c.off(); character.adornments?.resetRest?.(); character.axillaHair?.resetRest?.(); } };
  character._bend = bend;
  return bend;
}
