// Act 3, 0:32-0:38. One mole, one pair of scissors, and then the camera walks over skin and lips and into an eye.
import { SKIN_TONES } from '../../../src/vendor/params.js';
import { getSkinAtlas } from '../../../src/skinMarks.js';
import { V, bump, clamp, ease, lerp } from '../cast.js';
import { name } from '../titles.js';

export const look = { paper: '#92b3a6', keyI: 4.5, skyI: 0.58, env: 0.28, from: [-0.62, 0.58, 0.72] };
export const grade = { exposure: 0.99 };
const SNIP = 33.87;
/** Light that grazes the skin: it shows every pore and line. */
const RAKING = { from: [-0.95, 0.42, 0.34], keyI: 5.1, skyI: 0.48, env: 0.26 };
/** Soft frontal beauty light for the eye macro: clean socket skin and bright cornea catchlight without harsh crease shadow blotches. */
const EYE = { from: [-0.36, 0.48, 0.90], keyI: 3.9, skyI: 1.15, hemiI: 0.15, env: 0.42, rim: 0.45, softness: 0.14 };

export function build({ THREE, people, cast, set }) {
  const p = cast({ kind: 'woman', seed: 24, age: 26, height: 1.7, bmi: 20.8, skinMarks: false, params: { skin: SKIN_TONES[2], hair: { style: 'bun', color: '#6b3f24' }, eyes: '#3c6648' }, outfit: { top: { type: 'tanktop', color: '#f3efe6' }, bottom: { type: 'tights', color: '#2a4a44' }, shoes: { type: 'none' } } });
  const { scissors, mole } = set.props, atlas = getSkinAtlas(people), P = p.c.rest.positions, F = people.faces;
  // a spot on the outside of the left shoulder for the mole, and one below it for a cafe-au-lait birthmark
  const near = (x, y, z) => { let best = 0, d = Infinity; for (let i = 0; i < atlas.nTris; i++) { if (atlas.triRegion[i] < 0) continue; const a = F[i * 3] * 3, e = (P[a] - x) ** 2 + (P[a + 1] - y) ** 2 + (P[a + 2] - z) ** 2; if (e < d) { d = e; best = i; } } return best; };
  let hero = 0; for (let i = 0; i < atlas.nTris; i++) { const a = F[i * 3] * 3; if (atlas.triRegion[i] >= 0 && P[a] > 0.18 && P[a] < 0.25 && P[a + 1] > 1.24 && P[a + 1] < 1.31 && P[a + 2] > 0) { hero = i; break; } }
  const h = F[hero * 3] * 3, brown = near(P[h] + 0.004, P[h + 1] - 0.03, P[h + 2] - 0.012), bary = [0.34, 0.33, 0.33], birthmarks = [{ triangle: brown, bary, kind: 'cafeAuLait' }];
  const before = { moleCount: 22, beautyMark: true, birthmarks, moles: [{ triangle: hero, bary, kind: 'intradermal', radius: 0.0044, elevation: 0.0015, melanin: 1.75 }] }, after = { ...before, moles: [] };
  const mark = p.c.setSkinMarks(before).moles.find((m) => m.triangle === hero), spot = { position: [...mark.position], normal: [...mark.normal] }; let cut = false, wound = null;
  const snip = (on) => { if (on === cut) return; cut = on; p.c.setSkinMarks(on ? after : before); p.c.damages.clear(); if (on) wound = [].concat(p.c.damages.add({ type: 'light_wound', position: spot.position, normal: spot.normal, radiusU: 0.0042, radiusV: 0.0038, severity: 0.72, stage: 0.16 }))[0]; };
  const M = new THREE.Matrix4(), X = V(), Y = V(), at = () => p.skin(spot.position, spot.normal);

  function update(t, s) {
    snip(t >= SNIP); if (cut) p.c.damages.update(wound, { stage: lerp(0.16, 1, ease(34.0, 34.95, t)) });
    const wince = bump(t, SNIP + 0.1, 0.24), happy = ease(34.5, 35.3, t);
    p.place(0, 0, 0.1).begin(t * 0.6); p.set('L_UpperArm', -4, 12, -24).set('L_Forearm', -14, 0, 0).turn('Spine2', 0, -14, 0); p.look(V(0.03, p.at('Head').y + 0.1, 1.5), 1, { head: 0.92, roll: -4 * happy, yaw: 3 * (1 - happy) });
    p.end(t, { smile: 0.2 + 0.5 * happy, cheekRaise: 0.35 * happy, blinkL: 0.95 * wince, lidTighten: 0.5 * wince, noseWrinkle: 0.6 * wince, outerBrow: 0.35 * happy }, { sing: t > 36.14 && t < 37.14 ? 0.55 : t > 34.2 ? 1 : 0, blinks: t > 36.6 ? 0 : 0.9 });

    const q = at(); scissors.visible = t < 34.85; mole.visible = cut && t < 34.9;
    X.crossVectors(V(0, 1, 0), q.normal).normalize().negate(); X.addScaledVector(V(0, 1, 0), 0.32).normalize(); X.addScaledVector(q.normal, -X.dot(q.normal)).normalize(); Y.crossVectors(q.normal, X);
    const away = 0.075 * (1 - ease(32.1, 32.75, t)) + 0.1 * ease(34.3, 34.8, t), snap = (a) => ease(a - 0.09, a, t) * (1 - ease(a + 0.05, a + 0.17, t)), shut = Math.max(snap(32.9), snap(33.15), ease(SNIP - 0.1, SNIP, t) * (1 - ease(SNIP + 0.35, SNIP + 0.6, t))), open = lerp(0.36, 0.015, shut);
    scissors.quaternion.setFromRotationMatrix(M.makeBasis(X, Y, q.normal)); scissors.position.copy(q.point).addScaledVector(q.normal, 0.0024).addScaledVector(X, -0.0125 - away).addScaledVector(q.normal, away * 0.35); scissors.scale.setScalar(1); scissors.userData.A.rotation.z = open; scissors.userData.B.rotation.z = -open;
    const f = Math.max(0, t - SNIP) * 0.5; mole.position.copy(q.point).addScaledVector(q.normal, 0.002 + 0.075 * f).addScaledVector(X, 0.035 * f).add(V(0, 0.24 * f - 0.5 * 0.9 * f * f, 0)); mole.quaternion.setFromEuler(new THREE.Euler(f * 17, f * 9, f * 13)); mole.scale.setScalar(1.05);
  }
  return { update, p, at };
}

export const shots = [
  { id: 'mole', a: 32.04, moments: 2, samples: 28, cam: (t, u, A) => { const q = A.at(), d = lerp(0.25, 0.17, ease(0, 1, u)), dir = q.normal.clone().add(V(lerp(0.1, 0.2, u), 0.24, 0.3)).normalize(); return { pos: q.point.clone().addScaledVector(dir, d).toArray(), at: q.point.clone().add(V(0.004, -0.004, 0)).toArray(), focus: q.point.toArray(), fov: 24, lens: 0.0028, radius: 0.16, light: q.point.toArray(), hand: 0.5, shake: 0.0012 * bump(t, SNIP + 0.03, 0.05) }; } },
  // the healed spot
  { id: 'dermis', a: 34.24, moments: 1, samples: 30, look: RAKING, cam: (t, u, A) => { const q = A.at(), dir = q.normal.clone().add(V(lerp(0.3, 0.05, u), 0.2, 0.35)).normalize(); return { pos: q.point.clone().addScaledVector(dir, lerp(0.15, 0.105, ease(0, 1, u))).toArray(), at: q.point.toArray(), focus: q.point.toArray(), fov: 25, lens: 0.0016, radius: 0.14, light: q.point.toArray(), hand: 0.35 }; } },
  // along the cheek, close enough for pores and fine lines, with the light from the side
  { id: 'pores', a: 35.14, moments: 1, samples: 32, look: RAKING, cam: (t, u, A) => { const at = A.p.face(lerp(0.044, 0.034, u), lerp(0.046, 0.036, u), 0.086), pos = A.p.face(lerp(0.085, 0.07, u), lerp(0.056, 0.044, u), lerp(0.205, 0.19, u)); return { pos: pos.toArray(), at: at.toArray(), focus: at.toArray(), fov: 24, lens: 0.0008, radius: 0.16, light: at.toArray(), hand: 0.25 }; } },
  // the lips
  { id: 'lips', a: 36.14, moments: 1, samples: 32, look: RAKING, cam: (t, u, A) => { const at = A.p.face(0.004, -0.004, 0.104), pos = A.p.face(lerp(0.05, 0.03, u), 0.004, lerp(0.225, 0.212, u)); return { pos: pos.toArray(), at: at.toArray(), focus: at.toArray(), fov: 25, lens: 0.0007, radius: 0.15, light: at.toArray(), hand: 0.25 }; } },
  // and into the eye
  { id: 'eye', a: 37.14, moments: 1, samples: 30, look: EYE, cam: (t, u, A) => { const z = ease(37.12, 38.1, t), eye = A.p.by.left_eye.getWorldPosition(V()).add(V(0, 0.0015, 0.011)), pos = eye.clone().add(V(lerp(0.03, 0.01, z), lerp(0.0, 0.004, z), lerp(0.3, 0.064, z))); return { pos: pos.toArray(), at: eye.toArray(), focus: eye.toArray(), fov: 22, lens: lerp(0.003, 0.0011, z), radius: lerp(0.42, 0.28, z), light: eye.toArray(), hand: 0.35 }; } },
];

name(32.2, 33.7, 'Moles, freckles, birthmarks', 'human-body/skinMarks'); name(35.2, 37.05, 'Skin down to the pores', 'human-body/faceLook'); name(37.2, 38.1, 'Iris, cornea, catchlight', 'human-body/faceExpression');
