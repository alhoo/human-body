// Read off this body what moving it needs: how thick each part is in every direction (so that limbs do not pass through each other),
// which points of its skin bear on the floor, and places on itself a hand or foot can be sent to.

import { add, clamp, cross, DEG, dot, length, scale, sub, unit } from './math.js';
import { B, createSkeleton, dof, place, skinPoint } from './skeleton.js';

const NU = 14, NT = 16; // bins along a part and around it
const TOUCH = 48; // skin points per part that look for other parts
const UNDER = 140; // and that must not go through the floor
const SIDES = ['l', 'r'];

/** The parts that can bump into each other: which bones' skin they are, and the frame they are measured in. */
const PARTS = [
  { name: 'hips', bones: [B.pelvis, B.spine], frame: B.pelvis },
  { name: 'chest', bones: [B.spine1, B.chest, B.l.clavicle, B.r.clavicle], frame: B.chest },
  { name: 'head', bones: [B.neck, B.head], frame: B.head },
  ...SIDES.flatMap((s) => [
    { name: `arm_${s}`, bones: [B[s].arm], frame: B[s].arm },
    { name: `forearm_${s}`, bones: [B[s].forearm], frame: B[s].forearm },
    { name: `hand_${s}`, bones: [B[s].hand], frame: B[s].hand },
    { name: `thigh_${s}`, bones: [B[s].thigh], frame: B[s].thigh },
    { name: `calf_${s}`, bones: [B[s].calf], frame: B[s].calf },
    { name: `foot_${s}`, bones: [B[s].foot, B[s].toe], frame: B[s].foot },
  ]),
];

/**
 * Parts that meet at a joint press into each other when it bends; the flesh there is left to the correctives. `from`: only the skin of
 * a part further than this share of its length is held to it.
 */
const JOINED = {
  'hips chest': null, 'hips thigh_l': null, 'hips thigh_r': null, 'chest head': null,
  'chest arm_l': { from: { arm_l: 0.5 } }, 'chest arm_r': { from: { arm_r: 0.5 } },
  'arm_l forearm_l': null, 'arm_r forearm_r': null, 'forearm_l hand_l': null, 'forearm_r hand_r': null,
  'thigh_l thigh_r': { from: { thigh_l: 0.35, thigh_r: 0.35 } }, 'thigh_l calf_l': null, 'thigh_r calf_r': null, 'calf_l foot_l': null, 'calf_r foot_r': null,
};

function axisOf(name, J, model) {
  const s = name.slice(-1), b = B[s], up = (p, y) => [p[0], p[1] + y, p[2]];
  switch (name.split('_')[0]) {
    case 'hips': return [up(J[B.pelvis], -0.12), J[B.spine1]];
    case 'chest': return [J[B.spine1], J[B.neck]];
    case 'head': return [J[B.neck], up(J[B.head], 0.17)];
    case 'arm': return [J[b.arm], J[b.forearm]];
    case 'forearm': return [J[b.forearm], J[b.hand]];
    case 'hand': return [J[b.hand], add(J[b.hand], scale(model.hands[s].along, 0.19))];
    case 'thigh': return [J[b.thigh], J[b.calf]];
    case 'calf': return [J[b.calf], J[b.foot]];
    default: return [[J[b.foot][0], 0.04, J[b.foot][2] - 0.07], [J[b.toe][0], 0.04, J[b.toe][2] + 0.08]];
  }
}

/** Picks `count` of the skin points in `list` as far from each other as can be. */
function spread(list, verts, count) {
  if (list.length <= count) return list;
  const far = new Float32Array(list.length).fill(Infinity), out = [];
  let best = 0;
  while (out.length < count) {
    const next = list[best], x = verts[next * 3], y = verts[next * 3 + 1], z = verts[next * 3 + 2];
    out.push(next);
    best = 0;
    for (let i = 0; i < list.length; i++) {
      const v = list[i] * 3, d = (verts[v] - x) ** 2 + (verts[v + 1] - y) ** 2 + (verts[v + 2] - z) ** 2;
      if (d < far[i]) far[i] = d;
      if (far[i] > far[best]) best = i;
    }
  }
  return out;
}

export function measureBody(model) {
  const J = model.joints, { verts, vbones, vweights } = model, count = verts.length / 3;
  const at = (v) => [verts[v * 3], verts[v * 3 + 1], verts[v * 3 + 2]];
  const point = (v) => Object.assign(skinPoint(J, at(v), vbones.subarray(v * 4, v * 4 + 4), vweights.subarray(v * 4, v * 4 + 4)), { v });
  const owner = new Uint8Array(count), byBone = Array.from({ length: 22 }, () => []);
  for (let v = 0; v < count; v++) {
    let best = 0;
    for (let k = 1; k < 4; k++) if (vweights[v * 4 + k] > vweights[v * 4 + best]) best = k;
    owner[v] = vbones[v * 4 + best];
    byBone[owner[v]].push(v);
  }
  const of = (...bones) => bones.flatMap((b) => byBone[b]);

  // the flat of each hand, taken from its skin: the way in which it is thinnest
  const hands = {};
  for (const [s, b] of [['l', 9], ['r', 13]]) {
    const { along, normal: guess } = model.hands[s], reach = (p) => dot(sub(p, J[b]), along);
    const palm = byBone[b].map(at).filter((p) => reach(p) > 0.02 && reach(p) < 0.1);
    const mean = [0, 1, 2].map((i) => palm.reduce((t, p) => t + p[i], 0) / palm.length);
    const spreadOf = [0, 1, 2].map((i) => [0, 1, 2].map((j) => palm.reduce((t, p) => t + (p[i] - mean[i]) * (p[j] - mean[j]), 0)));
    const all = spreadOf[0][0] + spreadOf[1][1] + spreadOf[2][2];
    let n = guess;
    for (let k = 0; k < 40; k++) n = unit(sub(scale(n, all), spreadOf.map((row) => dot(row, n))));
    n = unit(sub(n, scale(along, dot(n, along))));
    hands[s] = { along, normal: dot(n, guess) < 0 ? scale(n, -1) : n };
  }
  const skeleton = createSkeleton({ ...model, hands });

  // ---- how thick each part is
  const parts = PARTS.map((def, idx) => {
    const list = of(...def.bones), [a, b] = axisOf(def.name, J, model), dir = unit(sub(b, a)), len = length(sub(b, a));
    const e1 = unit(cross(dir, Math.abs(dir[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0])), e2 = cross(dir, e1);
    let lo = 0, hi = 1;
    for (const v of list) { const t = dot(sub(at(v), a), dir) / len; lo = Math.min(lo, t); hi = Math.max(hi, t); }
    const start = add(a, scale(dir, lo * len)), span = (hi - lo) * len;
    const R = new Float32Array(NU * NT), seen = new Uint8Array(NU * NT);
    let radius = 0;
    const middle = add(start, scale(dir, span / 2));
    for (const v of list) {
      const p = at(v), rel = sub(p, start), t = dot(rel, dir) / span, radial = sub(rel, scale(dir, dot(rel, dir)));
      const u = clamp(Math.floor(t * NU), 0, NU - 1), w = ((Math.floor(((Math.atan2(dot(radial, e2), dot(radial, e1)) / (2 * Math.PI)) + 1) * NT) % NT) + NT) % NT;
      R[u * NT + w] = Math.max(R[u * NT + w], length(radial));
      seen[u * NT + w] = 1;
      radius = Math.max(radius, length(sub(p, middle)));
    }
    for (let pass = 0; pass < NU; pass++) {
      const next = seen.slice();
      for (let u = 0; u < NU; u++) for (let w = 0; w < NT; w++) {
        if (seen[u * NT + w]) continue;
        let sum = 0, n = 0;
        for (const [du, dw] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const uu = u + du, ww = (w + dw + NT) % NT;
          if (uu >= 0 && uu < NU && seen[uu * NT + ww]) { sum += R[uu * NT + ww]; n++; }
        }
        if (n) { R[u * NT + w] = sum / n; next[u * NT + w] = 1; }
      }
      seen.set(next);
    }
    let maxR = 0;
    for (let k = 0; k < R.length; k++) if (R[k] > maxR) maxR = R[k];
    const maxR2 = Math.min(0.09, maxR * maxR);
    const touch = spread(list, verts, TOUCH).map((v) => ({ ...point(v), t: clamp(dot(sub(at(v), start), dir) / span, 0, 1) }));
    const under = spread(list, verts, UNDER).map(point);
    return { idx, name: def.name, frame: def.frame, start: sub(start, J[def.frame]), dir, e1, e2, span, R, maxR, maxR2, middle: sub(middle, J[def.frame]), radius, touch, under, bones: def.bones };
  });

  // which points of which part are held out of which other
  const pairs = [];
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const a = parts[i], b = parts[j], key = [`${a.name} ${b.name}`, `${b.name} ${a.name}`].find((k) => k in JOINED);
      if (key && JOINED[key] === null) continue;
      const from = key ? JOINED[key].from : null;
      // with one side of a joined pair limited, only that side is looked at
      for (const [p, q] of [[a, b], [b, a]]) {
        if (from && from[p.name] === undefined) continue;
        const fromT = from?.[p.name] ?? 0;
        const maxD = p.radius + q.radius;
        pairs.push({ of: p, in: q, from: fromT, maxDist2: maxD * maxD, touch: fromT > 0 ? p.touch.filter((pt) => pt.t >= fromT) : p.touch });
      }
    }
  }

  // ---- what bears on the floor
  const posed = (turns) => {
    const x = skeleton.neutral();
    for (const [name, degrees] of turns) x[dof[name]] = degrees * DEG;
    return skeleton.forward(skeleton.makeState(x));
  };
  const flat = posed([['elbow_l', 0], ['elbow_r', 0]]);
  // of the points that `where` accepts, the one `pos` puts lowest
  const lowestIn = (list, where, pos) => {
    let best = null;
    for (const v of list) { const p = pos(v); if (where(p, v) && (best === null || p[1] < best.y)) best = { v, y: p[1] }; }
    return best;
  };
  const contacts = {}, anchors = {};
  let seat;
  const named = (entries) => Object.fromEntries(Object.entries(entries).map(([n, found]) => [n, point(found.v)]));

  for (const s of SIDES) {
    const b = B[s], g = s === 'l' ? 1 : -1;
    // the sole, barefoot or shod
    const foot = of(b.foot, b.toe), floor = Math.min(...foot.map((v) => at(v)[1])), sole = foot.filter((v) => at(v)[1] < floor + 0.025);
    const zs = sole.map((v) => at(v)[2]), back = Math.min(...zs), front = Math.max(...zs), ball = J[b.toe][2];
    const xs = sole.filter((v) => Math.abs(at(v)[2] - ball) < 0.02).map((v) => at(v)[0] * g), inner = Math.min(...xs), outer = Math.max(...xs);
    contacts[`foot_${s}`] = named({
      heel: lowestIn(sole, (p) => p[2] < back + 0.04, at),
      ballIn: lowestIn(sole, (p) => Math.abs(p[2] - ball) < 0.025 && p[0] * g < inner + 0.035, at),
      ballOut: lowestIn(sole, (p) => Math.abs(p[2] - ball) < 0.025 && p[0] * g > outer - 0.035, at),
      tip: lowestIn(sole, (p) => p[2] > front - 0.03, at),
    });
    // the palm: the skin furthest out on the side the fingers curl to
    const hand = hands[s], wrist = J[b.hand], across = cross(hand.along, hand.normal), palm = of(b.hand);
    const reach = (p) => dot(sub(p, wrist), hand.along), side = (p) => dot(sub(p, wrist), across), out = (p) => -dot(sub(p, wrist), hand.normal);
    const inPalm = palm.filter((v) => reach(at(v)) > 0.06 && reach(at(v)) < 0.11).map((v) => side(at(v))), lo = Math.min(...inPalm), hi = Math.max(...inPalm);
    const outward = (v) => [0, out(at(v)), 0];
    const deepest = (where) => lowestIn(palm, (_, v) => where(at(v)), outward) ?? lowestIn(palm, () => true, outward);
    const found = {
      wrist: deepest((p) => reach(p) > 0 && reach(p) < 0.045),
      knuckleA: deepest((p) => reach(p) > 0.065 && reach(p) < 0.105 && side(p) < lo + 0.3 * (hi - lo)),
      knuckleB: deepest((p) => reach(p) > 0.065 && reach(p) < 0.105 && side(p) > hi - 0.3 * (hi - lo)),
      tip: deepest((p) => reach(p) > 0.14),
    };
    contacts[`palm_${s}`] = Object.fromEntries(Object.entries(found).map(([n, f]) => [n, point(f.v)]));

    // the knee, as one kneels on it
    const kneeling = posed([[`knee_${s}`, 100]]), where = (v) => place(kneeling, point(v)).at;
    const near = of(b.thigh, b.calf).filter((v) => length(sub(at(v), J[b.calf])) < 0.11);
    const lowest = lowestIn(near, () => true, where);
    contacts[`knee_${s}`] = named({ a: lowest, b: lowestIn(near, (p) => Math.abs(p[0] - where(lowest.v)[0]) > 0.025, where) ?? lowest });

    // places on the leg
    const knee = J[b.calf], level = (dy, within, list) => list.filter((v) => Math.abs(at(v)[1] - (knee[1] + dy)) < within);
    const most = (list, value) => list.reduce((best, v) => (value(at(v)) > value(at(best)) ? v : best), list[0]);
    anchors[`knee_${s}`] = point(most(level(0.02, 0.04, of(b.thigh, b.calf)), (p) => p[2]));
    anchors[`knee_inside_${s}`] = point(most(level(0.07, 0.03, of(b.thigh, b.calf)), (p) => -g * p[0]));
    anchors[`shin_${s}`] = point(most(level(-0.18, 0.03, of(b.calf)), (p) => p[2]));
    anchors[`hip_${s}`] = point(most(of(B.pelvis, b.thigh).filter((v) => Math.abs(at(v)[1] - J[b.thigh][1]) < 0.03), (p) => g * p[0]));
  }

  // the seat, as one sits on it: hips folded to a right angle
  {
    const sitting = posed([['hip_l', 90], ['hip_r', 90], ['knee_l', 90], ['knee_r', 90]]), where = (v) => place(sitting, point(v)).at;
    const hip = sitting.pos[B.l.thigh * 3 + 2];
    const under = of(B.pelvis, B.spine, B.l.thigh, B.r.thigh).filter((v) => { const p = where(v); return p[2] < hip + 0.06 && p[1] < J[B.pelvis][1]; });
    contacts.seat = named({
      l: lowestIn(under, (p) => p[0] > 0.04, where), r: lowestIn(under, (p) => p[0] < -0.04, where),
      back: lowestIn(under, (p) => p[2] < hip - 0.07, where) ?? lowestIn(under, () => true, where),
    });
    // all the skin one can sit on: which of it is lowest depends on how the legs are folded
    seat = spread(under, verts, 160).map(point);
  }

  // places on the head
  {
    const head = of(B.head), crown = head.reduce((best, v) => (at(v)[1] > at(best)[1] ? v : best), head[0]);
    const front = head.filter((v) => Math.abs(at(v)[0]) < 0.012 && at(v)[2] > J[B.head][2] + 0.05);
    anchors.crown = point(crown);
    anchors.chin = point(front.reduce((best, v) => (at(v)[1] < at(best)[1] ? v : best), front[0]));
    contacts.head = { crown: anchors.crown };
  }

  const mass = model.mass.map((m) => ({ bone: m.bone, share: m.mass, p: skinPoint(J, m.centre, [m.bone], [1]) }));
  const total = mass.reduce((s, m) => s + m.share, 0);
  for (const m of mass) m.share /= total;

  const l = B.l;
  const sizes = {
    hipHeight: J[l.thigh][1], pelvisHeight: J[B.pelvis][1], hipWidth: J[l.thigh][0] - J[B.r.thigh][0],
    thigh: length(sub(J[l.calf], J[l.thigh])), shin: length(sub(J[l.foot], J[l.calf])), ankle: J[l.foot][1],
    torso: J[B.neck][1] - J[B.pelvis][1], upperArm: length(sub(J[l.forearm], J[l.arm])), forearm: length(sub(J[l.hand], J[l.forearm])),
    footX: (J[l.foot][0] - J[B.r.foot][0]) / 2, height: model.person.height,
    // where the middle of each sole is, from its ankle
    soleZ: (contacts.foot_l.heel.rest[2] + contacts.foot_l.tip.rest[2]) / 2 - J[l.foot][2],
  };
  // the skin that has to be on the floor, not through it, where a contact is: by number, to be looked up on the rendered body
  const surface = {};
  for (const [name, patch] of Object.entries(contacts)) {
    const [kind, s] = name.split('_'), part = kind === 'palm' || kind === 'foot' ? parts.find((p) => p.name === `${kind === 'palm' ? 'hand' : 'foot'}_${s}`) : null;
    surface[name] = [...Object.values(patch), ...(part?.under ?? [])].map((p) => p.v);
  }
  surface.seat = seat.map((p) => p.v);

  return { skeleton, parts, pairs, contacts, anchors, seat, surface, mass, sizes, hands, person: model.person };
}

/** How deep `p` (world) is inside a part, and the way out: -> { depth, normal } or null. */
export function inside(state, part, p, out = null) {
  const f = part.frame, m = f * 9, f3 = f * 3, { rot, pos } = state;
  const dx = p[0] - pos[f3], dy = p[1] - pos[f3 + 1], dz = p[2] - pos[f3 + 2];
  // into the bone's frame, then along the part
  const s = part.start;
  const x = rot[m] * dx + rot[m + 3] * dy + rot[m + 6] * dz - s[0];
  const y = rot[m + 1] * dx + rot[m + 4] * dy + rot[m + 7] * dz - s[1];
  const z = rot[m + 2] * dx + rot[m + 5] * dy + rot[m + 8] * dz - s[2];
  const d = part.dir, along = x * d[0] + y * d[1] + z * d[2], t = along / part.span;
  if (t <= 0 || t >= 1) return null;
  const rx = x - d[0] * along, ry = y - d[1] * along, rz = z - d[2] * along;
  const r2 = rx * rx + ry * ry + rz * rz;
  if (r2 > (part.maxR2 ?? 0.09)) return null;
  const r = Math.hypot(rx, ry, rz);
  if (r > 0.3) return null;
  const e1 = part.e1, e2 = part.e2;
  const a = rx * e1[0] + ry * e1[1] + rz * e1[2], c = rx * e2[0] + ry * e2[1] + rz * e2[2];
  const u = clamp(t * NU - 0.5, 0, NU - 1), u0 = Math.floor(u), u1 = Math.min(NU - 1, u0 + 1), fu = u - u0;
  const w = ((Math.atan2(c, a) / (2 * Math.PI) + 1) * NT - 0.5) % NT, wPlus = (w + NT) % NT, w0 = Math.floor(wPlus), w1 = (w0 + 1) % NT, fw = wPlus - w0;
  const R = part.R, r0 = u0 * NT, r1 = u1 * NT;
  let radius = (R[r0 + w0] * (1 - fw) + R[r0 + w1] * fw) * (1 - fu) + (R[r1 + w0] * (1 - fw) + R[r1 + w1] * fw) * fu;
  // rounded ends
  const end = Math.min(t, 1 - t) * NU;
  if (end < 1) radius *= Math.sqrt(end * (2 - end));
  const depth = radius - r;
  if (depth <= 0) return null;
  const k = r > 1e-6 ? 1 / r : 0, nx = rx * k, ny = ry * k, nz = rz * k;
  const n0 = rot[m] * nx + rot[m + 1] * ny + rot[m + 2] * nz;
  const n1 = rot[m + 3] * nx + rot[m + 4] * ny + rot[m + 5] * nz;
  const n2 = rot[m + 6] * nx + rot[m + 7] * ny + rot[m + 8] * nz;
  if (out) {
    out.depth = depth;
    const nrm = out.normal;
    nrm[0] = n0; nrm[1] = n1; nrm[2] = n2;
    return out;
  }
  return { depth, normal: [n0, n1, n2] };
}
