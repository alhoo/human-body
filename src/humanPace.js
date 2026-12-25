// Holds a dance to the speed of human joints.
//
// Some routines ask for more than a body can do: the salsa turns an upper arm at 6000 degrees per second where it changes sides, and a
// thigh at 2000. Recorded salsa dancers peak at about 1000 and 850 (tools/human-body/gait/dance.py, 30 takes of the CMU set). One loop
// is posed once and every joint that is too fast gets its turn spread over more time, only there and only as much as needed; the rest
// stays as it was. Feet that stand keep their place and no sole goes through the floor: the leg is bent again to reach. An arm that
// jumped from one side of the body to the other now goes around it instead of through.
import * as THREE from 'three';
import { BONE, BONES } from './vendor/bases.js';

/** Highest speed of each part against the one it hangs from in a take of a recorded dancer, degrees per second. */
export const HUMAN_PEAK = { chest: 552, head: 862, 'upper arm': 1038, forearm: 709, thigh: 842, calf: 962, foot: 1128 };
const id = (n) => BONE[`Bip01_${n}`], DEG = Math.PI / 180, B = 22, PARENT = BONES.map((b) => b.parent);
const CHAINS = [[['Spine', 'Spine1', 'Spine2'], 'chest'], [['Neck', 'Head'], 'head'], ...['L', 'R'].flatMap((s) => [[[`${s}_Clavicle`, `${s}_UpperArm`], 'upper arm'], [[`${s}_Forearm`], 'forearm'], [[`${s}_Hand`], 'forearm'], [[`${s}_Thigh`], 'thigh'], [[`${s}_Calf`], 'calf'], [[`${s}_Foot`], 'foot'], [[`${s}_Toe0`], 'foot']])]
  .map(([names, part]) => ({ bones: names.map(id), part }));
const LEGS = ['L', 'R'].map((s) => ({ thigh: id(`${s}_Thigh`), calf: id(`${s}_Calf`), foot: id(`${s}_Foot`), toe: id(`${s}_Toe0`) }));
const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };

/**
 * `sample(t)` poses the actor at `t` seconds of a loop of `seconds`. Returns { apply(t), speeds() }: `apply` poses the loop at human
 * speed. `margin`: how far under the recorded peak to stay.
 */
export function createPace(actor, { seconds, sample, rate = 120, margin = 0.88 }) {
  const { character, root } = actor, bones = character.bones.slice(0, B), group = character.group, N = Math.round(seconds * rate), dt = seconds / N, wrap = (i) => ((i % N) + N) % N;
  const Q = bones.map(() => Array.from({ length: N }, () => new THREE.Quaternion())), P = Array.from({ length: N }, () => new THREE.Vector3()), O = Array.from({ length: N }, () => new THREE.Quaternion()), rest = bones.map((b) => b.position.clone());
  group.updateWorldMatrix(true, true); rest[0].copy(group.worldToLocal(bones[0].getWorldPosition(new THREE.Vector3()))); // the body is lifted inside its group by the soles of the shoes
  // the body hangs in the rig, which a routine may move too: places are kept relative to the ground the actor stands on
  const _m = new THREE.Matrix4(), _n = new THREE.Matrix4(), _w = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
  const ground = () => { root.updateWorldMatrix(true, false); return _m.copy(root.matrixWorld).invert(); };
  function stand(place, turn) { group.parent.updateWorldMatrix(true, false); _n.copy(group.parent.matrixWorld).invert().multiply(root.matrixWorld).multiply(_m.compose(place, turn, one)); _n.decompose(group.position, group.quaternion, _w); }
  for (let i = 0; i < N; i++) {
    sample(i * dt); ground(); group.updateWorldMatrix(true, false); _n.multiplyMatrices(_m, group.matrixWorld).decompose(P[i], O[i], _w);
    for (let b = 0; b < B; b++) { Q[b][i].copy(bones[b].quaternion); if (i && Q[b][i].dot(Q[b][i - 1]) < 0) Q[b][i].set(-Q[b][i].x, -Q[b][i].y, -Q[b][i].z, -Q[b][i].w); }
  }
  const k = group.scale.x, w = bones.map(() => new THREE.Quaternion()), at = bones.map(() => new THREE.Vector3()), _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _q = new THREE.Quaternion(), _r = new THREE.Quaternion(), _s = new THREE.Quaternion();
  const chainAt = (c, i, out) => { out.copy(Q[c.bones[0]][i]); for (let j = 1; j < c.bones.length; j++) out.multiply(Q[c.bones[j]][i]); return out; };
  function speeds(c, out = new Float64Array(N)) { const a = _q, b = _r; for (let i = 0; i < N; i++) { chainAt(c, wrap(i - 1), a); chainAt(c, wrap(i + 1), b); out[i] = a.angleTo(b) / DEG / (2 * dt); } return out; }
  /** Bones of a frame in the space of the actor, without touching the scene. */
  function forward(i, list) { for (const b of list) { if (PARENT[b] < 0) { w[b].copy(O[i]).multiply(Q[b][i]); at[b].copy(rest[b]).multiplyScalar(k).applyQuaternion(O[i]).add(P[i]); } else { w[b].copy(w[PARENT[b]]).multiply(Q[b][i]); at[b].copy(rest[b]).multiplyScalar(k).applyQuaternion(w[PARENT[b]]).add(at[PARENT[b]]); } } }

  // where each foot stood, and when
  const legBones = [0, ...LEGS.flatMap((l) => [l.thigh, l.calf, l.foot, l.toe])], stood = LEGS.map(() => ({ at: [], turn: [], toe: [], still: new Float64Array(N) }));
  for (let i = 0; i < N; i++) { forward(i, legBones); LEGS.forEach((l, j) => { stood[j].at.push(at[l.foot].clone()); stood[j].turn.push(w[l.foot].clone()); stood[j].toe.push(w[l.toe].clone()); }); }
  for (const s of stood) {
    const low = Math.min(...s.at.map((p) => p.y)), raw = s.at.map((p, i) => (p.y < low + 0.05 * k ? 1 : 0) * (1 - smooth(0.12, 0.45, s.at[wrap(i + 1)].distanceTo(s.at[wrap(i - 1)]) / (2 * dt * k))));
    for (let i = 0; i < N; i++) { let a = 0, b = 0; for (let d = -5; d <= 5; d++) { const g = 6 - Math.abs(d); a += g * raw[wrap(i + d)]; b += g; } s.still[i] = a / b; }
  }

  function calm() {
    const v = new Float64Array(N), touch = new Float64Array(N), next = Array.from({ length: N }, () => new THREE.Quaternion()); let changed = 0;
    for (const c of CHAINS) {
      const most = HUMAN_PEAK[c.part] * margin;
      for (let round = 0; round < 120; round++) {
        speeds(c, v); touch.fill(0); let any = false;
        for (let i = 0; i < N; i++) if (v[i] > most) { any = true; for (let d = -8; d <= 8; d++) { const j = wrap(i + d); touch[j] = Math.max(touch[j], 1 - Math.abs(d) / 9); } }
        if (!any) break; changed++;
        for (const b of c.bones) {
          const q = Q[b];
          for (let i = 0; i < N; i++) { if (!touch[i]) continue; const o = next[i].set(0, 0, 0, 0); for (let d = -4; d <= 4; d++) { const p = q[wrap(i + d)], g = (5 - Math.abs(d)) * (p.dot(q[i]) < 0 ? -1 : 1); o.set(o.x + g * p.x, o.y + g * p.y, o.z + g * p.z, o.w + g * p.w); } o.normalize(); }
          for (let i = 0; i < N; i++) if (touch[i]) q[i].slerp(next[i], touch[i]);
        }
      }
    }
    return changed;
  }
  // the skin or shoe under each foot, a point per 2 x 2 cm, from the ankle or the toe joint
  const mesh = character.garments?.find((m) => m.name === 'shoes') ?? character.meshes.body, skin = mesh.geometry.getAttribute('position'), J = character.host.joints, cells = new Map(); let floor = Infinity;
  for (let i = 0; i < skin.count; i++) floor = Math.min(floor, skin.getY(i));
  for (let i = 0; i < skin.count; i++) { if (skin.getY(i) > floor + 0.03) continue; const key = `${skin.getX(i) > 0},${Math.round(skin.getX(i) / 0.02)},${Math.round(skin.getZ(i) / 0.02)}`, old = cells.get(key); if (old === undefined || skin.getY(i) < skin.getY(old)) cells.set(key, i); }
  const soles = LEGS.map((l, j) => [...cells.values()].filter((i) => skin.getX(i) > 0 === (j === 0)).map((i) => { const b = skin.getZ(i) > J[l.toe][2] ? l.toe : l.foot; return { toe: b === l.toe, p: new THREE.Vector3(skin.getX(i) - J[b][0], skin.getY(i) - J[b][1], skin.getZ(i) - J[b][2]).multiplyScalar(k) }; }));
  const toeAt = new THREE.Vector3(), _v = new THREE.Vector3();
  /** How far a foot turned like this, with its ankle at `goal`, is under the floor. */
  function sunk(j, goal, turnFoot, turnToe) {
    toeAt.copy(rest[LEGS[j].toe]).multiplyScalar(k).applyQuaternion(turnFoot).add(goal); let y = 0;
    for (const s of soles[j]) y = Math.min(y, s.toe ? _v.copy(s.p).applyQuaternion(turnToe).y + toeAt.y : _v.copy(s.p).applyQuaternion(turnFoot).y + goal.y);
    return -y;
  }

  // arms: swung out to the side where the slower way would lead through the body, and back in just as gently
  const volume = actor.rig?.userData?.syncAvatar?.bodyVolume, invMat = new THREE.Matrix4(), invQuat = new THREE.Quaternion();
  function pose(i) { stand(P[i], O[i]); for (let b = 0; b < B; b++) bones[b].quaternion.copy(Q[b][i]); root.updateMatrixWorld(true); }
  function around() {
    if (!volume) return 0;
    let moved = 0; const inside = (arm) => { let d = 0; for (const x of arm.points) d = Math.max(d, volume.depth(x.place(x.p).applyMatrix4(invMat), _v, -x.r)); return d / k; };
    volume.arms.forEach((arm, j) => {
      const b = id(`${j ? 'R' : 'L'}_UpperArm`);
      // three ways out, each a turn of the upper arm in the frame of its collarbone: to the side, forwards, backwards
      const ways = [new THREE.Vector3(0, 0, j ? -1 : 1), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(1, 0, 0)], need = ways.map(() => new Float64Array(N)), any = new Uint8Array(N);
      for (let i = 0; i < N; i++) {
        pose(i); invMat.copy(root.matrixWorld).invert(); root.getWorldQuaternion(invQuat).invert(); volume.refresh(invMat, invQuat);
        if (inside(arm) < 0.006) continue;
        const keep = _s.copy(Q[b][i]).clone(); any[i] = 1; moved++;
        ways.forEach((way, n) => { let deg = 6; for (; deg <= 72; deg += 6) { bones[b].quaternion.copy(keep).premultiply(_q.setFromAxisAngle(way, deg * DEG)); bones[b].updateMatrixWorld(true); if (inside(arm) < 0.003) break; } need[n][i] = deg; });
      }
      // one way for a whole passage, the one that asks for least
      const R = Math.round(0.1 * rate), begun = any.indexOf(1); if (begun < 0) return;
      for (let i = 0; i < N;) {
        if (!any[wrap(begun + i)]) { i++; continue; }
        let end = i, gap = 0; for (let d = i; d < N && gap <= 2 * R; d++) { if (any[wrap(begun + d)]) { end = d; gap = 0; } else gap++; }
        const most = ways.map((_, n) => { let m = 0; for (let d = i; d <= end; d++) m = Math.max(m, need[n][wrap(begun + d)]); return m; }), n = most.indexOf(Math.min(...most)), turn = new Float64Array(end - i + 1 + 4 * R);
        const wide = turn.map((_, x) => { let m = 0; for (let d = -R; d <= R; d++) { const f = x - 2 * R + d; if (f >= 0 && f <= end - i) m = Math.max(m, need[n][wrap(begun + i + f)]); } return m; });
        turn.forEach((_, x) => { let a = 0, c = 0; for (let d = -R; d <= R; d++) { const g = R + 1 - Math.abs(d); a += g * (wide[x + d] ?? 0); c += g; } const f = wrap(begun + i + x - 2 * R); if (a) Q[b][f].premultiply(_q.setFromAxisAngle(ways[n], (a * DEG) / c)); });
        i = end + 1;
      }
    });
    return moved;
  }

  /** Bend the legs so that standing feet are where they stood and none is under the floor. */
  function plant() {
    for (let i = 0; i < N; i++) {
      forward(i, legBones);
      LEGS.forEach((l, j) => {
        const s = stood[j], keep = s.still[i], hip = at[l.thigh], knee = at[l.calf], foot = at[l.foot], goal = _a.copy(foot).lerp(s.at[i], keep);
        const turnFoot = _s.copy(w[l.foot]).slerp(s.turn[i], keep).clone(), turnToe = _s.copy(w[l.toe]).slerp(s.toe[i], keep).clone(), under = sunk(j, goal, turnFoot, turnToe);
        if (keep < 0.001 && under < 1e-4) return;
        goal.y += under;
        const upper = hip.distanceTo(knee), lower = knee.distanceTo(foot);
        const want = Math.min(goal.distanceTo(hip), (upper + lower) * 0.9999), now = foot.distanceTo(hip), bend = (d) => Math.acos(Math.min(1, Math.max(-1, (upper * upper + lower * lower - d * d) / (2 * upper * lower))));
        // the knee first, about its own axis, then the whole leg towards the goal
        _b.subVectors(knee, hip).cross(_c.subVectors(foot, knee)); if (_b.lengthSq() < 1e-12) _b.set(1, 0, 0).applyQuaternion(w[l.thigh]); _b.normalize();
        w[l.calf].premultiply(_q.setFromAxisAngle(_b, bend(now) - bend(want)));
        _c.copy(rest[l.foot]).multiplyScalar(k).applyQuaternion(w[l.calf]).add(knee).sub(hip).normalize(); _q.setFromUnitVectors(_c, goal.sub(hip).normalize());
        w[l.thigh].premultiply(_q); w[l.calf].premultiply(_q);
        Q[l.thigh][i].copy(w[PARENT[l.thigh]]).invert().multiply(w[l.thigh]); Q[l.calf][i].copy(w[l.thigh]).invert().multiply(w[l.calf]);
        Q[l.foot][i].copy(w[l.calf]).invert().multiply(turnFoot); Q[l.toe][i].copy(turnFoot).invert().multiply(turnToe);
      });
    }
  }
  const before = Object.fromEntries(CHAINS.map((c) => [c.bones.map((b) => BONES[b].name.slice(6)).join('+'), Math.max(...speeds(c))]));
  for (let round = 0; round < 14; round++) { const n = calm(); if (!around() && !n && round) break; plant(); }
  const after = Object.fromEntries(CHAINS.map((c) => [c.bones.map((b) => BONES[b].name.slice(6)).join('+'), Math.max(...speeds(c))]));

  return {
    seconds, before, after,
    apply(t) {
      const f = (((t / seconds) % 1) + 1) % 1 * N, i = Math.floor(f) % N, j = wrap(i + 1), u = f - Math.floor(f);
      stand(_a.lerpVectors(P[i], P[j], u), _q.slerpQuaternions(O[i], O[j], u));
      for (let b = 0; b < B; b++) bones[b].quaternion.slerpQuaternions(Q[b][i], Q[b][j], u);
      root.updateMatrixWorld(true); character.human.solve();
    },
  };
}
