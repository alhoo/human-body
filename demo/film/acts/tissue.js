// Act 6, 0:52-1:00. What is under the skin: the simulated soft tissue, tetrahedron by tetrahedron, a cut through the organs, and satin in slow motion.
import * as T3 from 'three';
import { fitAnatomy, loadAnatomy } from '../../../src/anatomy.js';
import { rigAnatomy } from '../../../src/anatomyRig.js';
import { createAnatomyView } from '../../../src/anatomyView.js';
import { GENE, sampleDNA } from '../../../src/dna.js';
import { poseIdle } from '../../../src/motion.js';
import { SKIN_TONES } from '../../../src/vendor/params.js';
import { loadBakedDanceStage } from '../../bakedDanceStage.js';
import { V, clamp, ease, lerp, shadows } from '../cast.js';
import { name } from '../titles.js';

export const look = { paper: '#19354d', keyI: 4.7, skyI: 0.54, env: 0.42, rim: 0.65, rimWarm: 1.35, glowI: 22, from: [-0.78, 0.60, 0.58] };
export const grade = { exposure: 1.03, bloom: 0.16 };
export const solves = true; // the dancer is worked out on the processor, vertex by vertex: see ../between.js

/** A body whose tissues can be seen: `show` layers, `slice` at a share of its depth (null: whole). */
export async function anatomyBody(people, parent, { kind, seed, bmi, height, strength, sex = 'male', quick = false }) {
  const { createHuman } = await import('../../../src/character.js'), dna = sampleDNA(seed).slice(); dna[GENE.region] = 1; dna[GENE.strength] = strength; if (kind === 'man') dna[GENE.breast] = -0.9;
  const actor = createHuman(people, { parent, kind, dna, seed, age: 31, height, bmi, params: { skin: SKIN_TONES[4], hair: { style: 'buzz', color: '#2b1e16' } }, outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } } }); actor.root.scale.setScalar(1 / actor.scaleFactor);
  const c = actor.character, inside = fitAnatomy(people, await loadAnatomy(sex), c.person, { quick }), move = rigAnatomy(people.rig, inside, c.human), view = createAnatomyView(people, inside, move); c.human.root.parent.add(view.group); view.bindFat(c.skeleton);
  c.group.traverse((o) => { if (o.isMesh && !view.group.children.includes(o)) o.visible = false; }); for (const m of view.materials) m.clipShadows = true; for (const m of [view.mesh, view.fat]) { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; }
  const knife = new T3.Plane(), home = new T3.Plane(), P = inside.rest.positions; let lo = 9, hi = -9; for (let i = 2; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); } let key = '';
  return { actor, c, view, show(...layers) { const k = layers.join(); if (k !== key) { key = k; view.show(new Set(layers)); } }, solve() { actor.root.updateMatrixWorld(true); move.solve(); },
    slice(share) { for (const m of view.materials) if (Boolean(m.clippingPlanes?.length) !== (share !== null)) { m.clippingPlanes = share === null ? null : [knife]; m.needsUpdate = true; } if (share === null) { view.cut(null); return; } const at = lo + (hi - lo) * share + 1e-5; view.cut({ axis: 2, at, pitch: 0.0013, posed: true }); home.setComponents(0, 0, -1, at); knife.copy(home).applyMatrix4(c.human.root.parent.matrixWorld); } };
}

// the dancer's own clock: for each shot, when it starts, the second of the dance it starts with, and how fast she dances (1: as she was simulated)
const CLOCK = { tets: [51.7, 1.525, 0.5], glutes: [53.2, 4.705, 0.53], ounce: [54.5, 6.48, 0.375], slice: [56.1, 8.77, 0], spin: [57.1, 0.75, 0.8] };
const dance = (t, id) => { const [a, from, speed] = CLOCK[id]; return from + Math.max(0, t - a) * speed; };

export async function build({ people, group, cast }) {
  const stage = new T3.Group(), clinic = new T3.Group(); group.add(stage, clinic);
  const long = new T3.Group(), short = new T3.Group(); stage.add(long, short); const baked = await loadBakedDanceStage(people, long); if (!baked) throw new Error('demo/dance/out is missing: bake the dance first (demo/dance/README.md)'); shadows(baked.left);
  // the satin shot is a dance of its own, simulated apart (demo/dance/swing.js)
  const swing = await loadBakedDanceStage(people, short, { dance: 'swing' }); if (!swing) throw new Error('demo/dance/out/swing is missing: bake it (demo/dance/README.md)'); shadows(swing.left); swing.setMode({ dress: 'satin', under: 'bikini', showCut: false });
  const man = await anatomyBody(people, clinic, { kind: 'man', seed: 33, bmi: 24.6, height: 1.8, strength: 0.85 }); man.show('muscles', 'bones', 'organs', 'filling');

  // the tetrahedra of the solver across the body (now including breast & glute volumes), drawn slightly shrunken and coloured by displacement from the bones
  const { rest, nodes, moved } = baked.lattice, all = baked.lattice.tets, tets = Int32Array.from({ length: all.length / 4 }, (_, e) => e).filter((e) => { const y = (rest[all[e * 4] * 3 + 1] + rest[all[e * 4 + 1] * 3 + 1] + rest[all[e * 4 + 2] * 3 + 1] + rest[all[e * 4 + 3] * 3 + 1]) / 4; return y < 1.43; }).reduce((out, e) => { for (let k = 0; k < 4; k++) out.push(all[e * 4 + k]); return out; }, []), n = tets.length / 4, P = new Float32Array(n * 36), C = new Float32Array(n * 36), geo = new T3.BufferGeometry(); geo.setAttribute('position', new T3.BufferAttribute(P, 3).setUsage(T3.DynamicDrawUsage)); geo.setAttribute('color', new T3.BufferAttribute(C, 3).setUsage(T3.DynamicDrawUsage));
  const above = new T3.Plane(V(0, 1, 0), 0), below = new T3.Plane(V(0, -1, 0), 0), cells = new T3.Mesh(geo, new T3.MeshPhysicalMaterial({ vertexColors: true, flatShading: true, roughness: 0.42, clearcoat: 0.3, side: T3.DoubleSide, clippingPlanes: [below], clipShadows: true })); cells.frustumCulled = false; cells.castShadow = cells.receiveShadow = true; baked.left.add(cells);
  const FACE = [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3], cool = new T3.Color('#8fd0bd'), warm = new T3.Color('#ff8a3d'), q = new Float32Array(12);
  const solids = () => { for (let e = 0; e < n; e++) { let x = 0, y = 0, z = 0, m = 0; for (let k = 0; k < 4; k++) { const o = tets[e * 4 + k] * 3; q[k * 3] = nodes[o]; q[k * 3 + 1] = nodes[o + 1]; q[k * 3 + 2] = nodes[o + 2]; x += q[k * 3] / 4; y += q[k * 3 + 1] / 4; z += q[k * 3 + 2] / 4; m += Math.hypot(moved[o], moved[o + 1], moved[o + 2]) / 4; } const h = clamp(m / 0.028), r = lerp(cool.r, warm.r, h), g = lerp(cool.g, warm.g, h), b = lerp(cool.b, warm.b, h); for (let k = 0; k < 12; k++) { const i = e * 36 + k * 3, o = FACE[k] * 3; P[i] = x + 0.8 * (q[o] - x); P[i + 1] = y + 0.8 * (q[o + 1] - y); P[i + 2] = z + 0.8 * (q[o + 2] - z); C[i] = r; C[i + 1] = g; C[i + 2] = b; } } geo.attributes.position.needsUpdate = geo.attributes.color.needsUpdate = true; };
  const skins = new Set(); baked.left.traverse((o) => { if (o.isMesh && o !== cells && o !== baked.satin) for (const m of [].concat(o.material)) skins.add(m); }); for (const m of skins) { m.clippingPlanes = [above]; m.needsUpdate = true; }
  // the highest blocks at her neck: skin gives way up to there and no higher, or her head would float when she dips
  const collar = [...new Set(tets)].filter((o) => rest[o * 3 + 1] > 1.40 && rest[o * 3 + 1] < 1.425 && Math.abs(rest[o * 3]) < 0.055), neck = () => collar.reduce((low, o) => Math.min(low, nodes[o * 3 + 1]), Infinity) - 0.004;
  let mode = ''; const camera = new T3.PerspectiveCamera(); let hips = V();

  function update(t, s) {
    const slice = s.id === 'slice', satin = s.id === 'spin'; stage.visible = !slice; clinic.visible = slice; long.visible = !satin; short.visible = satin;
    if (slice) { const u = (t - 56.12) / 0.98; man.actor.root.position.set(0, 0, 0); man.actor.root.rotation.y = lerp(-0.34, 0.12, ease(0, 1, u)); poseIdle(man.actor, t); const c = man.c.human; for (const [b, x, z] of [['L_UpperArm', 10, -26], ['R_UpperArm', 10, 26], ['L_Forearm', -8, 0], ['R_Forearm', -8, 0]]) c.byName[`Bip01_${b}`].quaternion.setFromEuler(new T3.Euler(x * T3.MathUtils.DEG2RAD, 0, z * T3.MathUtils.DEG2RAD, 'YXZ')); c.solve(); man.solve(); man.slice(lerp(0.86, 0.5, ease(0.02, 0.8, u))); return; }
    if (satin) { const at = s.cam(t, (t - s.a) / (s.b - s.a), { hips: () => hips }); camera.position.set(...at.pos); swing.update(dance(t, s.id), camera); return; }
    if (mode !== s.id) {
      mode = s.id;
      const inBikini = s.id === 'tets' || s.id === 'glutes' || s.id === 'ounce';
      baked.setMode({ dress: inBikini ? 'bikini' : 'satin', showCut: s.id === 'ounce', cutAxis: s.id === 'ounce' ? 'sag' : 'cor', apart: 0.48, cutYaw: s.id === 'ounce' ? -1.45 : 0.1, yaw: s.id === 'glutes' ? Math.PI - 0.28 : 0 });
    }
    const at = s.cam(t, 0, { hips: () => hips }); camera.position.set(...at.pos); const { hipX, hipZ } = baked.update(dance(t, s.id), camera); hips = V(hipX, 0.95, hipZ);
    // from the feet up to the chin during `tets`, skin gives way to the 3D neo-Hookean lattice; `glutes` shows pure bare skin & bikini gluteus maximus shake
    const h = s.id === 'tets' ? lerp(-0.05, neck(), ease(52.15, 53.05, t)) : -1; above.constant = -h; below.constant = h; cells.visible = h > -0.04; if (cells.visible) solids();
  }
  return { update, hips: () => hips };
}

export const shots = [
  { id: 'tets', a: 51.7, moments: 3, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.62, 0.35, u), lerp(1.16, 1.24, u), lerp(2.9, 2.35, ease(0.15, 1, u))], at: [-0.22, lerp(1.06, 1.18, ease(0.15, 1, u)), 0.04], focus: [0, 1.22, 0.16], fov: 32, lens: 0.011, radius: 1.4 }) },
  { id: 'glutes', a: 53.2, moments: 3, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.34, 0.24, u), lerp(0.92, 0.96, u), lerp(1.85, 1.62, ease(0.1, 1, u))], at: [-0.14, 0.92, 0.02], focus: [0, 0.90, 0.10], fov: 30, lens: 0.010, radius: 1.2 }) },
  { id: 'ounce', a: 54.5, moments: 3, samples: 24, cam: (t, u) => ({ pos: [lerp(0.15, -0.35, u), 1.10, lerp(3.4, 3.15, u)], at: [-0.32, 0.98, 0], focus: [0, 1.08, 0.08], fov: 33, lens: 0.012, radius: 1.6 }) },
  { id: 'slice', a: 56.1, moments: 1, samples: 26, cam: (t, u) => ({ pos: [lerp(-0.25, 0.1, u), 1.44, lerp(1.95, 1.75, u)], at: [-0.2, 1.4, 0], focus: [0, 1.4, 0.06], fov: 27, lens: 0.006, radius: 1 }) },
  { id: 'spin', a: 57.1, moments: 5, samples: 25, cam: (t, u) => ({ pos: [lerp(-0.7, 0.45, u), lerp(0.72, 0.98, u), lerp(3.75, 3.3, ease(0, 1, u))], at: [-0.28, lerp(0.86, 0.9, u), 0], focus: [0, 1, 0.15], fov: 34, lens: 0.014, radius: 1.6 }) },
];

name(51.85, 53.15, 'Soft tissue, solved in 3D', 'demo/dance  neo-Hookean tetrahedra'); name(53.25, 54.42, 'Gluteus maximus in motion', 'demo/dance  volumetric soft tissue'); name(54.6, 56.02, 'Inside, while it moves', 'human-body/section'); name(56.2, 57.05, 'Organs, muscles, bones', 'human-body/anatomy'); name(57.35, 59.7, 'Satin and hair that swing', 'demo/dance  human-body/hairMotion');
