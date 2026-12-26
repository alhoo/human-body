// Skeleton of a generated body.
//
// The 22 `Bip01_` bones that all existing motion drives are the first 22 bones here, with the same names, order and axes (no
// rotation at rest). Everything finer hangs below them, so it follows any motion written for the old characters:
//   fingers (15 joints per hand) and eyes,
//   helpers along each upper arm, forearm, thigh and shin, which spread a twist over the limb instead of wringing one joint,
//   an elbow that only bends: turning the palm is passed on to the forearm helpers, as the radius rolls around the ulna.
// Call `solve()` after the 22 bones have been posed. Rest pose: arms at 45 degrees, soles flat at y = 0.

import * as THREE from 'three';
import { BONE, BONES, buildSkeleton } from './vendor/bases.js';
import { clamp, smoothstep } from './vendor/geometry.js';
import { FINGER_LIMITS, EYE_LIMITS } from './limits.js';
import { sculptBellyButton, shapeVertices } from './shape.js';

const DEG = Math.PI / 180;
const CORE = { hips: 'Pelvis', spine_1: 'Spine', spine_2: 'Spine1', spine_3: 'Spine2', neck: 'Neck', head: 'Head' };
const LIMB = { shoulder: 'Clavicle', arm: 'UpperArm', elbow: 'Forearm', hand: 'Hand', leg: 'Thigh', knee: 'Calf', foot: 'Foot', toe_base: 'Toe0' };
export const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];

/** Bip01 name of a joint, or null for the finer ones. */
export function bipName(joint) {
  if (CORE[joint]) return `Bip01_${CORE[joint]}`;
  const [side, ...rest] = joint.split('_'), limb = LIMB[rest.join('_')];
  return limb ? `Bip01_${side === 'left' ? 'L' : 'R'}_${limb}` : null;
}

/** Skin weights and lookup tables, shared by every body. `json`, `buffer`: model/rig.json and model/rig.bin. */
export function parseRig(json, buffer, vertices) {
  if (buffer.byteLength !== vertices * 12) throw new RangeError('rig.bin does not match model.json');
  const from = new Uint8Array(buffer, 0, vertices * 4), share = new Uint16Array(buffer.slice(vertices * 4));
  const names = BONES.map((b) => b.name), extra = [];
  const slot = json.joints.map((j) => {
    const b = bipName(j);
    if (b && !j.endsWith('_elbow') && !json.helpers.some((h) => h.name === `${j}_twist_0`)) return names.indexOf(b);
    if (j.endsWith('_4')) return -1; // fingertips carry no skin of their own
    if (b && !j.endsWith('_elbow')) return -2; // skin at the root of a limb goes to a helper that does not turn
    extra.push(j);
    return names.push(j) - 1;
  });
  const helper = json.helpers.map((h) => names.push(h.name) - 1);
  json.joints.forEach((j, i) => { if (slot[i] === -2) slot[i] = names.indexOf(`${j}_twist_0`); });
  const bones = [...slot, ...helper];
  const skinIndex = new Uint16Array(vertices * 4), skinWeight = new Float32Array(vertices * 4);
  for (let i = 0; i < from.length; i++) { skinIndex[i] = Math.max(0, bones[from[i]]); skinWeight[i] = share[i] / 65535; }
  // the bone among the first 22 that each bone hangs from
  const coarse = names.map((n, i) => {
    if (i < BONES.length) return i;
    const j = n.includes('_twist_') ? json.helpers[i - helper[0]].on : n;
    if (j.endsWith('_eye')) return BONE.Bip01_Head;
    return BONE[bipName(j.includes('_hand_') ? j.replace(/_hand_.*/, '_hand') : j)];
  });
  // the same weights over the 22 bones, for the wardrobe
  const coarseIndex = new Uint16Array(vertices * 4), coarseWeight = new Float32Array(vertices * 4);
  for (let v = 0; v < vertices; v++) {
    let n = 0;
    for (let k = 0; k < 4; k++) {
      const w = skinWeight[v * 4 + k], b = coarse[skinIndex[v * 4 + k]];
      if (!w) continue;
      let at = 0;
      while (at < n && coarseIndex[v * 4 + at] !== b) at++;
      if (at === n) { coarseIndex[v * 4 + at] = b; n++; }
      coarseWeight[v * 4 + at] += w;
    }
  }
  return { ...json, names, helper, extra, coarse, vertices, from, skinIndex, skinWeight, coarseIndex, coarseWeight, unpose: null };
}

/** Joints at rest, [x, y, z] each, before scaling. */
function restJoints(rig, sex, coefficients) {
  const { joints, jointShapes } = rig.sexes[sex];
  return joints.map((p, j) => p.map((x, c) => jointShapes.reduce((t, s, k) => t + coefficients[k] * s[j][c], x)));
}

const apply = (m, v) => [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2], m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]];

/** Inverse of each vertex's blended rotation in the standing pose; the same for every body. */
function unposeMatrices(rig) {
  if (rig.unpose) return rig.unpose;
  const D = rig.standing.map((m) => m.flat()), out = new Float32Array(rig.vertices * 9), m = new Float64Array(9);
  for (let v = 0; v < rig.vertices; v++) {
    m.fill(0);
    for (let k = 0; k < 4; k++) { const d = D[rig.from[v * 4 + k]], w = rig.skinWeight[v * 4 + k]; for (let i = 0; i < 9; i++) m[i] += w * d[i]; }
    const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
    out.set([A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((x) => x / det), v * 9);
  }
  return (rig.unpose = out);
}

/** A decoded person in the rest pose: { positions, joints (64), scale }, metres, soles at y = 0, as tall as the DNA says when standing. */
export function restBody(rig, body, person) {
  const P = shapeVertices(body, person.shape), J = restJoints(rig, person.sex, person.shape);
  let floor = Infinity, top = -Infinity;
  for (let i = 1; i < P.length; i += 3) { floor = Math.min(floor, P[i]); top = Math.max(top, P[i]); }
  const scale = person.height / (top - floor);
  // Sculpt umbilical anatomy in true metric standing space before unposing so standing and rest meshes agree to sub-0.15 mm
  for (let i = 0; i < P.length; i += 3) { P[i] *= scale; P[i + 1] = (P[i + 1] - floor) * scale; P[i + 2] *= scale; }
  sculptBellyButton(P, person);
  const invScale = 1 / scale;
  for (let i = 0; i < P.length; i += 3) { P[i] *= invScale; P[i + 1] = P[i + 1] * invScale + floor; P[i + 2] *= invScale; }
  // where the standing pose moved each joint: the shift of every bone, P - D J
  const stood = [];
  rig.parents.forEach((p, j) => {
    const d = p < 0 ? J[j] : apply(rig.standing[p], J[j].map((x, c) => x - J[p][c]));
    stood.push(p < 0 ? d : d.map((x, c) => x + stood[p][c]));
  });
  const on = rig.standing.map((_, d) => (d < J.length ? d : rig.joints.indexOf(rig.helpers[d - J.length].on)));
  const shift = rig.standing.map((D, d) => { const r = apply(D, J[on[d]]); return stood[on[d]].map((x, c) => x - r[c]); });
  const M = unposeMatrices(rig);
  floor = Infinity;
  for (let v = 0; v < rig.vertices; v++) {
    let x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    for (let k = 0; k < 4; k++) { const t = shift[rig.from[v * 4 + k]], w = rig.skinWeight[v * 4 + k]; x -= w * t[0]; y -= w * t[1]; z -= w * t[2]; }
    const o = v * 9;
    P[v * 3] = (M[o] * x + M[o + 1] * y + M[o + 2] * z) * scale;
    P[v * 3 + 1] = (M[o + 3] * x + M[o + 4] * y + M[o + 5] * z) * scale;
    P[v * 3 + 2] = (M[o + 6] * x + M[o + 7] * y + M[o + 8] * z) * scale;
    floor = Math.min(floor, P[v * 3 + 1]);
  }
  for (let i = 1; i < P.length; i += 3) P[i] -= floor;
  return { positions: P, joints: J.map((j) => [j[0] * scale, j[1] * scale - floor, j[2] * scale]), scale };
}

const _q = new THREE.Quaternion(), _t = new THREE.Quaternion(), _t2 = new THREE.Quaternion();

/** Turn of `q` about the unit axis `a`, applied before the rest of it, in (-pi, pi]. */
export function twistOf(q, a) {
  const s = q.x * a.x + q.y * a.y + q.z * a.z;
  return Math.abs(s) + Math.abs(q.w) < 1e-9 ? 0 : 2 * Math.atan2(q.w < 0 ? -s : s, Math.abs(q.w));
}
/**
 * Turn of a limb about its own length. Measured from the rest pose, this angle has no value where the limb points opposite to its rest
 * direction, and jumps around there: for an arm that is up and across the head, where dancers do go. So beyond 60 degrees from rest the
 * reference moves to `home`, whose opposite no arm can reach (up and in behind the back).
 */
function limbTwist(axis, home) {
  if (!home) return (q) => eased(twistOf(q, axis));
  const toHome = new THREE.Quaternion().setFromUnitVectors(home.along, home.to), back = toHome.clone().invert(), a = axis.clone().applyQuaternion(toHome), d = new THREE.Vector3(), r = new THREE.Quaternion();
  return (q) => {
    const swing = d.copy(home.along).applyQuaternion(q).angleTo(home.along), far = twistOf(r.copy(q).multiply(back), a), w = smoothstep(110 * DEG, 60 * DEG, swing);
    if (!w) return eased(far);
    const near = twistOf(q, axis);
    return eased(far + w * Math.atan2(Math.sin(near - far), Math.cos(near - far)));
  };
}
// An arm cannot turn half way round: near there, let the helpers go back to their bone before the angle wraps.
const eased = (t) => t * smoothstep(180 * DEG, 130 * DEG, Math.abs(t));

/** Bones for one body. `joints`: the 64 rest joints of `restBody`. */
export function buildRig(rig, joints) {
  const at = (j) => joints[rig.joints.indexOf(j)];
  const J22 = BONES.map((b) => at(rig.joints.find((j) => bipName(j) === b.name)));
  const { root, bones: core } = buildSkeleton(J22);
  const bones = core.slice(), byName = Object.fromEntries(core.map((b) => [b.name, b]));
  const add = (name, parent, local = [0, 0, 0]) => {
    const b = new THREE.Bone(); b.name = name; b.position.set(...local); parent.add(b);
    bones[rig.names.indexOf(name)] = byName[name] = b;
    return b;
  };
  const boneOf = (j) => byName[j] ?? byName[bipName(j)];
  for (const j of rig.extra) {
    const p = rig.joints[rig.parents[rig.joints.indexOf(j)]];
    if (j.endsWith('_elbow')) add(j, byName[bipName(j)]);
    else add(j, boneOf(p), at(j).map((x, c) => x - at(p)[c]));
  }
  const axis = Object.fromEntries(rig.joints.map((j, i) => [j, new THREE.Vector3(...rig.axes[i])]));
  const chains = [];
  for (const side of ['left', 'right']) for (const on of ['arm', 'elbow', 'leg', 'knee']) {
    const j = `${side}_${on}`, helpers = rig.helpers.filter((h) => h.on === j);
    const along = new THREE.Vector3(...at(`${side}_${{ arm: 'elbow', elbow: 'hand', leg: 'knee', knee: 'foot' }[on]}`)).sub(new THREE.Vector3(...at(j))).normalize();
    const home = on === 'arm' ? { along, to: new THREE.Vector3(side === 'left' ? 0.45 : -0.45, -0.35, 0.82).normalize() } : null;
    chains.push({ kind: on, axis: axis[j], turn: limbTwist(axis[j], home), bone: byName[bipName(j)], next: byName[bipName(`${side}_${{ elbow: 'hand', knee: 'foot' }[on]}`)],
      hinge: byName[j] ?? null, helpers: helpers.map((h) => ({ share: h.share, bone: add(h.name, boneOf(j)) })) });
  }
  root.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);
  skeleton.calculateInverses();

  function solve() {
    for (const { kind, axis: a, turn: twist, bone, next, hinge, helpers } of chains) {
      if (kind === 'elbow') {
        const turn = twistOf(bone.quaternion, a);
        hinge.quaternion.setFromAxisAngle(a, -turn);
        _q.setFromAxisAngle(a, turn).multiply(next.quaternion); // the hand as the bending elbow sees it
        const t = twistOf(_q, a);
        for (const h of helpers) h.bone.quaternion.setFromAxisAngle(a, t * h.share);
      } else if (kind === 'knee') {
        const t = twistOf(next.quaternion, a);
        for (const h of helpers) h.bone.quaternion.setFromAxisAngle(a, t * h.share);
      } else {
        const t = twist(bone.quaternion);
        for (const h of helpers) h.bone.quaternion.setFromAxisAngle(a, t * (h.share - 1));
      }
    }
  }

  const fingers = {};
  for (const side of ['left', 'right']) fingers[side] = FINGERS.map((f) => [1, 2, 3].map((i) => {
    const j = `${side}_hand_${f}_${i}`, x = rig.fingers[j];
    const flex = new THREE.Vector3(...x.flex), spread = new THREE.Vector3(...x.spread);
    const ortho = new THREE.Vector3().crossVectors(flex, spread).normalize();
    return { bone: byName[j], flex, spread, ortho };
  }));
  /**
   * Hand shape. `curl`: 0 relaxed, 1 fist, -1 flat; one number or one per finger, thumb first. `spread`: 0 relaxed, 1 fanned out.
   * Joints stay inside FINGER_LIMITS.
   */
  const FIST_CASCADE = [0, -2.0, 0, 2.0, 3.0];
  const FIST_CONVERGE = [0, -8.5, -2.0, 5.5, 8.0];
  const THUMB_FIST_FLEX = [26, 42, 58];
  function setHand(side, { curl = 0, spread = 0 } = {}) {
    const sSign = side === 'left' ? 1 : -1;
    const spClamped = clamp(spread, -1, 1.5);
    fingers[side].forEach((chain, f) => {
      const c = clamp(Array.isArray(curl) ? curl[f] : curl, -1, 1), L = f ? FINGER_LIMITS.finger : FINGER_LIMITS.thumb;
      const fistT = Math.max(0, c), fistCurve = c >= 0 ? c * (0.62 + 0.38 * c) : c, restW = 1 - c * c;
      chain.forEach(({ bone, flex, spread: away, ortho }, i) => {
        if (!f) {
          // Thumb: natural resting CMC adduction & pronation settle the scan's wide-splayed thumb softly
          // beside the radial index border at c = 0, fading to flat at c = -1 and full fist wrap at c = 1.
          const relaxed = L.relaxed[i];
          const fistAngle = THUMB_FIST_FLEX[i];
          const angle = c >= 0 ? relaxed + (fistAngle - relaxed) * fistCurve : relaxed * (1 + c);
          bone.quaternion.setFromAxisAngle(flex, clamp(angle, -L.ext[i], L.flex[i]) * DEG);
          if (!i) {
            const oppDeg = clamp(-20 * restW * clamp(1 - Math.max(0, spClamped), 0, 1) - 4 * fistT + 10 * spClamped * (1 - 0.7 * fistT), -L.spread, L.spread);
            const pronDeg = -22 * restW - 40 * fistT;
            bone.quaternion.premultiply(_t.setFromAxisAngle(away, oppDeg * sSign * DEG));
            bone.quaternion.multiply(_t2.setFromAxisAngle(ortho, pronDeg * sSign * DEG));
          }
        } else {
          // 4 fingers: gentle circular MCP/PIP/DIP resting cascade without PIP clawing, softly grouped at
          // spread = 0, converging to the scaphoid in a fist (c = 1).
          const relaxed = L.relaxed[i] * (0.75 + 0.2 * (f - 1));
          const cascade = FIST_CASCADE[f];
          const fistAngle = Math.min(L.flex[i], L.fist[i] + (i === 0 ? cascade : i === 1 ? cascade * 0.45 : 0));
          const angle = c >= 0 ? relaxed + (fistAngle - relaxed) * fistCurve : relaxed * (1 + c);
          bone.quaternion.setFromAxisAngle(flex, clamp(angle, -L.ext[i], L.flex[i]) * DEG);
          if (!i) {
            const spAngle = spClamped >= 0 ? -1.4 * restW * (1 - Math.min(1, spClamped * 1.5)) + 8.5 * spClamped : -1.4 * restW + 2.4 * spClamped;
            const openSpread = (2.5 - f) * spAngle * (1 - 0.85 * fistT);
            const fistConv = FIST_CONVERGE[f] * fistT;
            const totalSp = clamp(openSpread + fistConv, -L.spread, L.spread);
            bone.quaternion.multiply(_t.setFromAxisAngle(away, totalSp * sSign * DEG));
          }
        }
      });
    });
  }
  /** Gaze relative to the head, radians: yaw to the body's left, pitch up. */
  function setGaze(yaw = 0, pitch = 0) {
    for (const side of ['left', 'right']) byName[`${side}_eye`].quaternion.setFromEuler(new THREE.Euler(
      -clamp(pitch, -EYE_LIMITS.down * DEG, EYE_LIMITS.up * DEG), clamp(yaw, -EYE_LIMITS.side * DEG, EYE_LIMITS.side * DEG), 0, 'YXZ'));
  }
  setHand('left'); setHand('right');
  return { root, bones, byName, boneOf, skeleton, joints: J22, solve, setHand, setGaze };
}

/** Finds the skin nearest to a point among the vertices that follow one of the 22 bones. */
function skinFinder(rig, positions, cell = 0.02) { // larger cells for cloth that hangs away from the skin
  const all = (positions._grids ??= {}), grids = (all[cell] ??= new Map());
  const grid = (b) => {
    let info = grids.get(b);
    if (!info) {
      let minIx = Infinity, maxIx = -Infinity, minIy = Infinity, maxIy = -Infinity, minIz = Infinity, maxIz = -Infinity;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
      const verts = [], coords = [];
      const ci = rig.coarseIndex, cw = rig.coarseWeight;
      for (let v = 0; v < rig.vertices; v++) {
        const v4 = v * 4;
        for (let k = 0; k < 4; k++) {
          if (ci[v4 + k] === b && cw[v4 + k] > 0.05) {
            const v3 = v * 3, vx = positions[v3], vy = positions[v3 + 1], vz = positions[v3 + 2];
            if (vx < minX) minX = vx;
            if (vx > maxX) maxX = vx;
            if (vy < minY) minY = vy;
            if (vy > maxY) maxY = vy;
            if (vz < minZ) minZ = vz;
            if (vz > maxZ) maxZ = vz;
            const ix = Math.floor(vx / cell);
            const iy = Math.floor(vy / cell);
            const iz = Math.floor(vz / cell);
            if (ix < minIx) minIx = ix;
            if (ix > maxIx) maxIx = ix;
            if (iy < minIy) minIy = iy;
            if (iy > maxIy) maxIy = iy;
            if (iz < minIz) minIz = iz;
            if (iz > maxIz) maxIz = iz;
            verts.push(v);
            coords.push(ix, iy, iz);
          }
        }
      }
      if (!verts.length) {
        info = { empty: true };
      } else {
        const nx = maxIx - minIx + 1, ny = maxIy - minIy + 1, nz = maxIz - minIz + 1, nyz = ny * nz;
        if (nx * nyz <= 131072) {
          const cells = new Array(nx * nyz);
          for (let m = 0; m < verts.length; m++) {
            const idx = (coords[m * 3] - minIx) * nyz + (coords[m * 3 + 1] - minIy) * nz + (coords[m * 3 + 2] - minIz);
            if (cells[idx]) cells[idx].push(verts[m]); else cells[idx] = [verts[m]];
          }
          info = { empty: false, minX, maxX, minY, maxY, minZ, maxZ, minIx, maxIx, minIy, maxIy, minIz, maxIz, cells, nyz, nz, map: null };
        } else {
          const map = new Map();
          for (let m = 0; m < verts.length; m++) {
            const key = (coords[m * 3] + 200) * 1048576 + (coords[m * 3 + 1] + 200) * 1024 + coords[m * 3 + 2] + 200;
            if (map.has(key)) map.get(key).push(verts[m]); else map.set(key, [verts[m]]);
          }
          info = { empty: false, minX, maxX, minY, maxY, minZ, maxZ, minIx, maxIx, minIy, maxIy, minIz, maxIz, cells: null, nyz: 0, nz: 0, map };
        }
      }
      grids.set(b, info);
    }
    return info;
  };
  const maxReach2 = (14 * cell) ** 2;
  const far = (v, x, y, z) => {
    const dx = positions[v * 3] - x, dy = positions[v * 3 + 1] - y, dz = positions[v * 3 + 2] - z;
    return dx * dx + dy * dy + dz * dz;
  };
  const nearest = (b, x, y, z, maxD2 = Infinity) => {
    const g = grid(b);
    if (g.empty) return -1;
    const bx = x < g.minX ? g.minX - x : x > g.maxX ? x - g.maxX : 0;
    const by = y < g.minY ? g.minY - y : y > g.maxY ? y - g.maxY : 0;
    const bz = z < g.minZ ? g.minZ - z : z > g.maxZ ? z - g.maxZ : 0;
    const boxD2 = bx * bx + by * by + bz * bz;
    if (boxD2 >= maxD2 || boxD2 > maxReach2) return -1;
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell);
    if (cx + 14 < g.minIx || cx - 14 > g.maxIx || cy + 14 < g.minIy || cy - 14 > g.maxIy || cz + 14 < g.minIz || cz - 14 > g.maxIz) {
      return -1;
    }
    let best = -1, d2 = maxD2;
    const { minIx, maxIx, minIy, maxIy, minIz, maxIz, cells, nyz, nz, map } = g;
    const look = (i, j, k) => {
      const ix = Math.floor((x + i * cell) / cell);
      if (ix < minIx || ix > maxIx) return;
      const iy = Math.floor((y + j * cell) / cell);
      if (iy < minIy || iy > maxIy) return;
      const iz = Math.floor((z + k * cell) / cell);
      if (iz < minIz || iz > maxIz) return;
      const c = cells
        ? cells[(ix - minIx) * nyz + (iy - minIy) * nz + (iz - minIz)]
        : map.get((ix + 200) * 1048576 + (iy + 200) * 1024 + iz + 200);
      if (c) {
        for (let m = 0; m < c.length; m++) {
          const v = c[m], d = far(v, x, y, z);
          if (d < d2) { d2 = d; best = v; }
        }
      }
    };
    const rStart = Math.max(0, minIx - cx - 1, cx - maxIx - 1, minIy - cy - 1, cy - maxIy - 1, minIz - cz - 1, cz - maxIz - 1);
    for (let r = rStart; r < 14; r++) { // shells of cells, outwards
      if (d2 < Infinity && r > 0 && ((r - 1) * cell) ** 2 > d2) break;
      const iLo = Math.max(-r, minIx - cx - 1), iHi = Math.min(r, maxIx - cx + 1);
      const jLo = Math.max(-r, minIy - cy - 1), jHi = Math.min(r, maxIy - cy + 1);
      const kLo = Math.max(-r, minIz - cz - 1), kHi = Math.min(r, maxIz - cz + 1);
      if (iLo > iHi || jLo > jHi || kLo > kHi) continue;
      for (let i = iLo; i <= iHi; i++) {
        const ai = i < 0 ? -i : i;
        for (let j = jLo; j <= jHi; j++) {
          const aj = j < 0 ? -j : j;
          if ((ai > aj ? ai : aj) === r) {
            for (let k = kLo; k <= kHi; k++) look(i, j, k);
          } else {
            if (-r >= kLo && -r <= kHi) look(i, j, -r);
            if (r >= kLo && r <= kHi) look(i, j, r);
          }
        }
      }
    }
    return best;
  };
  /** The nearest over several bones, -1 if none is within reach. */
  const among = (bones, x, y, z) => {
    let best = -1, bestD = Infinity;
    for (let i = 0; i < bones.length; i++) {
      const v = nearest(bones[i], x, y, z, bestD);
      if (v >= 0) {
        bestD = far(v, x, y, z);
        best = v;
      }
    }
    return best;
  };
  return { nearest, among };
}

const HIPS = [BONE.Bip01_Pelvis, BONE.Bip01_L_Thigh, BONE.Bip01_R_Thigh];
/**
 * Let a skirt follow the legs. The wardrobe gives the cloth at most 60 % of a thigh's swing, which a full thigh walks out of. Here each
 * half goes with its leg as far as the skin behind it does, and the middle hangs between the two.
 */
export function hangSkirt(rig, positions, garment, hips) {
  const SI = garment.getAttribute('skinIndex'), SW = garment.getAttribute('skinWeight'), P = garment.getAttribute('position'), { among } = skinFinder(rig, positions, 0.06);
  for (let i = 0; i < P.count; i++) {
    const x = P.getX(i), y = P.getY(i), z = P.getZ(i);
    if (y > hips + 0.08) continue;
    let other = 0;
    for (let k = 0; k < 4; k++) if (!HIPS.includes(SI.getComponent(i, k))) other += SW.getComponent(i, k);
    if (other > 0.01) continue;
    const v = among(HIPS, x, y, z);
    let pelvis = 0;
    if (v >= 0) for (let k = 0; k < 4; k++) if (!/Thigh|Calf|Foot|Toe/.test(BONES[rig.coarseIndex[v * 4 + k]].name)) pelvis += rig.coarseWeight[v * 4 + k];
    const left = smoothstep(-0.035, 0.035, x), w = [pelvis, (1 - pelvis) * left, (1 - pelvis) * (1 - left), 0];
    for (let k = 0; k < 4; k++) { SI.setComponent(i, k, HIPS[k] ?? 0); SW.setComponent(i, k, w[k]); }
  }
}
/** Draw the hem of a shirt in, so that the waistband at height `waist` closes over it. */
export function tuckIn(rig, rest, garment, waist, size) {
  const P = garment.getAttribute('position'), { among } = skinFinder(rig, rest.positions, 0.06), bones = [BONE.Bip01_Pelvis, BONE.Bip01_Spine, BONE.Bip01_L_Thigh, BONE.Bip01_R_Thigh];
  for (let i = 0; i < P.count; i++) {
    const w = 1 - smoothstep(waist - 0.01 * size, waist + 0.045 * size, P.getY(i));
    if (!w || Math.abs(P.getX(i)) > 0.45) continue;
    const v = among(bones, P.getX(i), P.getY(i), P.getZ(i));
    if (v < 0) continue;
    const q = [0, 1, 2].map((k) => rest.positions[v * 3 + k] + 0.002 * rest.normals[v * 3 + k]);
    P.setXYZ(i, P.getX(i) + w * (q[0] - P.getX(i)), P.getY(i) + w * (q[1] - P.getY(i)), P.getZ(i) + w * (q[2] - P.getZ(i)));
  }
}

/**
 * Move a garment from the 22 bones to the full skeleton: each of its weights is divided the way the nearest skin divides that bone,
 * so cloth and skin twist together. `only`: the points to do, all if left out.
 */
export function followSkin(rig, positions, garment, only = null) {
  const SI = garment.getAttribute('skinIndex'), SW = garment.getAttribute('skinWeight'), P = garment.getAttribute('position');
  const { nearest } = skinFinder(rig, positions);
  const isSplit = new Uint8Array(256);
  for (let i = BONES.length; i < rig.coarse.length; i++) {
    if (!rig.names[i].endsWith('_eye')) isSplit[rig.coarse[i]] = 1;
  }
  const totB = new Int32Array(20), totW = new Float64Array(20);
  const addWeight = (len, bone, weight) => {
    for (let m = 0; m < len; m++) {
      if (totB[m] === bone) { totW[m] += weight; return len; }
    }
    totB[len] = bone;
    totW[len] = weight;
    return len + 1;
  };
  const rSI = rig.skinIndex, rSW = rig.skinWeight, rCoarse = rig.coarse;
  for (let c = 0, n = only?.length ?? P.count; c < n; c++) {
    const i = only ? only[c] : c;
    let len = 0;
    const px = P.getX(i), py = P.getY(i), pz = P.getZ(i);
    for (let k = 0; k < 4; k++) {
      const w = SW.getComponent(i, k), b = SI.getComponent(i, k);
      if (w <= 0) continue;
      const v = isSplit[b] ? nearest(b, px, py, pz) : -1;
      if (v < 0) { len = addWeight(len, b, w); continue; }
      let sum = 0;
      const v4 = v * 4;
      for (let q = 0; q < 4; q++) if (rCoarse[rSI[v4 + q]] === b) sum += rSW[v4 + q];
      for (let q = 0; q < 4; q++) {
        const f = rSI[v4 + q], s = rSW[v4 + q];
        if (s > 0 && rCoarse[f] === b) len = addWeight(len, f, (w * s) / sum);
      }
    }
    // Stable partial selection sort for top 4 weights
    const topN = len < 4 ? len : 4;
    let sum = 0;
    for (let a = 0; a < topN; a++) {
      let best = a;
      for (let m = a + 1; m < len; m++) {
        if (totW[m] > totW[best]) best = m;
      }
      if (best !== a) {
        const tb = totB[best], tw = totW[best];
        for (let m = best; m > a; m--) { totB[m] = totB[m - 1]; totW[m] = totW[m - 1]; }
        totB[a] = tb; totW[a] = tw;
      }
      sum += totW[a];
    }
    const invSum = 1 / (sum || 1);
    for (let k = 0; k < 4; k++) {
      SI.setComponent(i, k, k < topN ? totB[k] : 0);
      SW.setComponent(i, k, k < topN ? totW[k] * invSum : 0);
    }
  }
  SI.needsUpdate = SW.needsUpdate = true;
}
