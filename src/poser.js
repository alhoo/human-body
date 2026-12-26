// Places a body by where its hips, feet and hands are: the common ground of the exercises (squat.js, lunge.js, curl.js, pushUp.js).
//
// Everything is worked out in metres in a frame that stands on the floor: +x the person's left, +y up, +z forward. `q` holds how each bone is
// turned from the rest pose and `at` where its joint is; `show` puts the result on the actor.

import * as THREE from 'three';
import { weighBody } from './bodyMass.js';
import { hanging } from './gaitAngles.js';
import { BONES } from './vendor/bases.js';
import { clamp } from './vendor/geometry.js';

export const DEG = Math.PI / 180, X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
export const id = (n) => BONES.findIndex((b) => b.name === `Bip01_${n}`);
const B = BONES.length, PARENT = BONES.map((b) => b.parent);
export const SIDES = [['L', 1, 'left'], ['R', -1, 'right']].map(([s, m, side]) => ({ s, m, side, thigh: id(`${s}_Thigh`), calf: id(`${s}_Calf`), foot: id(`${s}_Foot`), toe: id(`${s}_Toe0`), clavicle: id(`${s}_Clavicle`), arm: id(`${s}_UpperArm`), fore: id(`${s}_Forearm`), hand: id(`${s}_Hand`) }));

/** A curve through values at 0, 1/n, ... 1. */
export const curve = (values) => (d) => { const n = values.length - 1, f = clamp(d, 0, 1) * n, i = Math.min(n - 1, Math.floor(f)), u = f - i, g = (k) => values[clamp(i + k, 0, n)]; return g(0) + 0.5 * u * (g(1) - g(-1) + u * (2 * g(-1) - 5 * g(0) + 4 * g(1) - g(2) + u * (3 * (g(0) - g(1)) + g(2) - g(-1)))); };
/** From 0 to 1, starting and stopping without a jerk. */
export const ease = (u) => { const x = clamp(u, 0, 1); return x * x * x * (10 - 15 * x + 6 * x * x); };
/** 0 at the start, 1 at the far end: `seconds` = [there, wait, back, wait]. */
export const thereAndBack = (seconds) => { const period = seconds.reduce((a, b) => a + b, 0), [go, stay, back] = seconds; return (t) => { let u = ((t % period) + period) % period; if (u < go) return ease(u / go); if ((u -= go) < stay) return 1; return (u -= stay) < back ? 1 - ease(u / back) : 0; }; };

/** `held`: weights in the hands, [{ side: 'L' | 'R', kg, at }], `at` in the rest pose. They count for the balance. */
export function createPoser(actor, { mass = actor.character._gaitBody?.mass ?? weighBody(actor.character), held = [] } = {}) {
  const { character, root, scaleFactor } = actor, J = character.host.joints, V = (i) => new THREE.Vector3(...J[i]), hang = hanging(J), bones = character.bones.slice(0, B), knuckle = (side, f) => character.human.byName[`${side}_hand_${f}_1`], knuckleOf = (side, f) => knuckle(side, f).position;
  const offset = BONES.map((_, i) => (PARENT[i] < 0 ? V(i) : V(i).sub(V(PARENT[i]))));
  const skin = (character.garments?.find((m) => m.name === 'shoes') ?? character.meshes.body), P = skin.geometry.getAttribute('position'); let floor = Infinity, heel = Infinity, tip = -Infinity;
  for (let i = 0; i < P.count; i++) floor = Math.min(floor, P.getY(i)); for (let i = 0; i < P.count; i++) if (P.getY(i) < floor + 0.012) { heel = Math.min(heel, P.getZ(i)); tip = Math.max(tip, P.getZ(i)); }
  const total = mass.weight + held.reduce((t, h) => t + h.kg, 0), points = [...mass.parts.flatMap((p) => p.points.map((x) => ({ bone: p.bone, kg: x[3], at: x }))), ...held.map((h) => ({ bone: id(`${h.side}_Hand`), kg: h.kg, at: h.at }))].map((p) => ({ bone: p.bone, share: p.kg / total, at: new THREE.Vector3(p.at[0], p.at[1], p.at[2]).sub(V(p.bone)) }));
  const legs = SIDES.map((l) => [V(l.thigh).distanceTo(V(l.calf)), V(l.calf).distanceTo(V(l.foot))]), arms = SIDES.map((l) => [V(l.arm).distanceTo(V(l.fore)), V(l.fore).distanceTo(V(l.hand))]);
  // hands: along the forearm, along the hand to the middle knuckle, out of the palm; `turn` brings the palm of a hanging arm to the thigh
  const palms = SIDES.map(({ m, hand, fore, side, s }) => {
    const along = V(hand).sub(V(fore)).normalize(), out = new THREE.Vector3().crossVectors(knuckleOf(side, 'index'), knuckleOf(side, 'pinky')).multiplyScalar(-m).normalize(), hung = out.clone().applyQuaternion(hang[`${s}_Forearm`]), ahead = knuckleOf(side, 'middle').clone(), thumb = character.human.byName[`${side}_hand_thumb_2`].position.clone().add(character.human.byName[`${side}_hand_thumb_3`].position).cross(out).normalize().negate();
    return { along, out, ahead, thumb, across: new THREE.Vector3().subVectors(knuckleOf(side, 'pinky'), knuckleOf(side, 'index')).normalize(), turn: Math.atan2(hung.z, -m * hung.x) * m };
  });

  const q = Array.from({ length: B }, () => new THREE.Quaternion()), at = Array.from({ length: B }, () => new THREE.Vector3()), _q = new THREE.Quaternion(), _u = new THREE.Vector3(), _f = new THREE.Vector3(), _n = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _m = new THREE.Matrix4(), _v = new THREE.Vector3();
  const place = (b) => at[b].copy(offset[b]).applyQuaternion(q[PARENT[b]]).add(at[PARENT[b]]);
  const along = (b, from, to, hung) => { _y.subVectors(from, to).normalize(); _z.crossVectors(_n, _y); q[b].setFromRotationMatrix(_m.makeBasis(_n, _y, _z)).multiply(hung); };
  /** Middle joint of a limb from `H` to `A`, bent towards `towards`; leaves the hinge in _n. -> how far A is out of reach */
  function bend(H, A, up, low, towards, joint, sign) {
    _u.subVectors(A, H); const far = _u.length(), d = Math.min(far, (up + low) * 0.9995); _u.normalize(); _f.copy(towards).addScaledVector(_u, -towards.dot(_u)).normalize();
    const x = (d * d + up * up - low * low) / (2 * d), h = Math.sqrt(Math.max(0, up * up - x * x)); joint.copy(H).addScaledVector(_u, x).addScaledVector(_f, h); _n.crossVectors(_f, _u).multiplyScalar(sign); return far - d;
  }

  const self = {
    J, V, q, at, hang, palms, offset, legs, arms, floor, heel, tip, total, mass, skin, points, place,
    hipMid: V(SIDES[0].thigh).add(V(SIDES[1].thigh)).multiplyScalar(0.5).sub(V(0)), hipHalf: V(SIDES[0].thigh).sub(V(SIDES[1].thigh)).x / 2, ankle: V(SIDES[0].foot).y - floor,
    /** The trunk: `turns` = [[bone name, angle about +x], ...] from the pelvis up; `hip` is the middle between the hip joints. */
    trunk(turns, hip) { for (const [n, a] of turns) q[id(n)].setFromAxisAngle(X, a); at[0].copy(self.hipMid).applyQuaternion(q[0]).negate().add(hip); for (const [n] of turns) if (n !== 'Pelvis') place(id(n)); },
    /** A leg from the hip to an ankle, the knee towards `towards`; foot and toes turned as given. -> metres the ankle is out of reach */
    leg(k, ankle, foot, toes, towards) {
      const { s, thigh, calf, foot: f, toe } = SIDES[k], H = place(thigh), A = at[f].copy(ankle), short = bend(H, A, legs[k][0], legs[k][1], towards, at[calf], 1);
      along(thigh, H, at[calf], hang[`${s}_Thigh`]); along(calf, at[calf], A, hang[`${s}_Calf`]); q[f].copy(foot); q[toe].copy(toes); place(toe); return short;
    },
    /** Collarbone and shoulder: `forward` and `up` in radians, from the chest. */
    shoulder(k, forward, up = 0) { const { m, clavicle, arm } = SIDES[k]; q[clavicle].copy(q[id('Spine2')]).multiply(_q.setFromAxisAngle(Y, -m * forward)); if (up) q[clavicle].multiply(_q.setFromAxisAngle(Z, m * up)); place(clavicle); place(arm); },
    /** An arm that hangs freely: `out` turns it from straight down, the elbow bends by `elbow`, the palm turns by `twist` from facing the thigh, on the left backwards (down, once the arm is raised) when positive. */
    freeArm(k, out, elbow, twist) {
      const { s, arm, fore, hand } = SIDES[k], turn = palms[k].turn + twist, bent = _q.setFromAxisAngle(X, -elbow).premultiply(out).multiply(hang[`${s}_Forearm`]).clone();
      q[arm].copy(out).multiply(hang[`${s}_UpperArm`]); place(fore); q[fore].copy(bent).multiply(_q.setFromAxisAngle(palms[k].along, turn * 0.5)); place(hand); q[hand].copy(bent).multiply(_q.setFromAxisAngle(palms[k].along, turn));
    },
    /** An arm from the shoulder to a hand that is held in place, the elbow towards `towards`. */
    fixedArm(k, wrist, turned, towards) {
      const { s, arm, fore, hand } = SIDES[k], H = at[arm], A = at[hand].copy(wrist); bend(H, A, arms[k][0], arms[k][1], towards, at[fore], -1);
      along(arm, H, at[fore], hang[`${s}_UpperArm`]); along(fore, at[fore], A, hang[`${s}_Forearm`]); q[hand].copy(turned);
      const r = q[fore].clone().invert().multiply(turned), a = palms[k].along; q[fore].multiply(_q.setFromAxisAngle(a, Math.atan2(r.x * a.x + r.y * a.y + r.z * a.z, r.w))); // half of the hand's turn about the forearm
    },
    /** How a hand is turned that lies flat, fingers towards the heading (radians from +z to the outside). */
    flatHand(k, heading) {
      const p = palms[k], m = SIDES[k].m, from = new THREE.Matrix4(), to = new THREE.Matrix4(), basis = (M, ahead, out) => { const e = out.clone().normalize(), a = ahead.clone().addScaledVector(e, -ahead.dot(e)).normalize(); return M.makeBasis(a, e, new THREE.Vector3().crossVectors(a, e)); };
      basis(from, p.ahead, p.out); basis(to, new THREE.Vector3(m * Math.sin(heading), 0, Math.cos(heading)), new THREE.Vector3(0, -1, 0)); return new THREE.Quaternion().setFromRotationMatrix(to.multiply(from.transpose()));
    },
    /** The balance point of body and weights. */
    balance(out = [0, 0, 0]) { out.fill(0); for (const p of points) { _v.copy(p.at).applyQuaternion(q[p.bone]).add(at[p.bone]); out[0] += p.share * _v.x; out[1] += p.share * _v.y; out[2] += p.share * _v.z; } return out; },
    /**
     * Puts the pose on the actor, `shift` metres along x and z under the root. `fingers`: curl of thumb to little finger, for both hands or as [left, right]. `thumbs`:
     * how far each thumb is laid out of the way of the palm, in radians. */
    show(shiftX, shiftZ, fingers, spread = -0.5, thumbs = null) {
      const { group } = character, back = new THREE.Quaternion(); _v.copy(at[0]).sub(V(0)); _v.x -= shiftX; _v.z -= shiftZ; _v.multiplyScalar(scaleFactor);
      group.parent.updateWorldMatrix(true, false); _m.compose(_v, back, new THREE.Vector3(1, 1, 1)); new THREE.Matrix4().copy(group.parent.matrixWorld).invert().multiply(root.matrixWorld).multiply(_m).decompose(group.position, group.quaternion, _v); group.scale.setScalar(scaleFactor);
      for (let b = 0; b < B; b++) bones[b].quaternion.copy(PARENT[b] < 0 ? q[b] : back.copy(q[PARENT[b]]).invert().multiply(q[b]));
      SIDES.forEach(({ side, m }, k) => { character.human.setHand(side, { curl: Array.isArray(fingers[0]) ? fingers[k] : fingers, spread }); if (thumbs) knuckle(side, 'thumb').quaternion.premultiply(_q.setFromAxisAngle(palms[k].thumb, thumbs[k])); const limb = actor.rig?.limbs?.find((x) => x.side === m); if (limb) limb.footLift = undefined; });
      root.updateMatrixWorld(true); character.human.solve(); root.updateMatrixWorld(true);
    },
    /** Points of the skin of the pose that is shown, in the root's frame in metres; `which` are numbers of vertices. */
    skinAt(which, mesh = character.meshes.body) {
      const G = mesh.geometry.getAttribute('position'), unit = root.scale.x * scaleFactor, here = _m.compose(root.position, root.quaternion, new THREE.Vector3(1, 1, 1)).invert().clone().multiply(mesh.matrixWorld); mesh.skeleton.update();
      return which.map((i) => mesh.applyBoneTransform(i, _v.fromBufferAttribute(G, i)).applyMatrix4(here).divideScalar(unit).toArray());
    },
    /** Numbers of the skin's vertices that follow one of the named bones for more than half. */
    skinOf(test, mesh = character.meshes.body) {
      const I = mesh.geometry.getAttribute('skinIndex'), W = mesh.geometry.getAttribute('skinWeight'), on = mesh.skeleton.bones.map((b) => test(b.name)), out = [];
      for (let v = 0; v < I.count; v++) { let w = 0; for (let k = 0; k < 4; k++) if (on[I.getComponent(v, k)]) w += W.getComponent(v, k); if (w > 0.5) out.push(v); } return out;
    },
  };
  return self;
}
