// node --no-warnings --test test/collision-trauma.test.mjs
// Quantitative verification for per-person tissue survival forces (skin, tendons, muscles, bones),
// moving vehicle collisions (sedan vs SUV, speed monotonicity), vertical drop axial shockwaves,
// dynamic breaking mechanics, high-energy wounds, live game stepping, and 3D anatomy trauma colors.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createGait, loadGait } from '../src/gait.js';
import { poseIdle } from '../src/motion.js';
import { fitAnatomy, parseAnatomy } from '../src/anatomy.js';
import { rigAnatomy } from '../src/anatomyRig.js';
import { createAnatomyView } from '../src/anatomyView.js';
import {
  BONE_SPECS,
  MUSCLE_SPECS,
  TENDON_SPECS,
  measureTissueStrengths,
} from '../src/tissueStrength.js';
import {
  createImpactWorld,
  createRagdoll,
  createVehicleCollider,
  measureBody,
  rampAt,
  startOf,
} from '../src/ragdoll.js';
import { woundsFromImpacts } from '../src/impactWounds.js';

const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
const CLOTHED_WOMAN = { top: { type: 'none' }, bottom: { type: 'shorts' }, shoes: { type: 'sneakers' } };

const youngWoman = createHuman(people, { kind: 'woman', seed: 19, age: 26, height: 1.70, bmi: 21.5, outfit: CLOTHED_WOMAN });
youngWoman.root.scale.setScalar(1 / youngWoman.scaleFactor);

const seniorWoman = createHuman(people, { kind: 'woman', seed: 19, age: 80, height: 1.64, bmi: 21.5, outfit: CLOTHED_WOMAN });
seniorWoman.root.scale.setScalar(1 / seniorWoman.scaleFactor);

const athleticMan = createHuman(people, { kind: 'man', seed: 11, age: 28, height: 1.88, bmi: 24.0, muscleTone: 0.9, outfit: BARE });
athleticMan.root.scale.setScalar(1 / athleticMan.scaleFactor);

const petiteWoman = createHuman(people, { kind: 'woman', seed: 23, age: 28, height: 1.56, bmi: 20.0, outfit: BARE });
petiteWoman.root.scale.setScalar(1 / petiteWoman.scaleFactor);

function standSample(actor, { y = 0, yaw = 0 } = {}) {
  return () => {
    actor.root.position.set(0, y, 0);
    actor.root.rotation.set(0, yaw, 0);
    actor.character.group.position.set(0, 0, 0);
    actor.character.group.quaternion.identity();
    poseIdle(actor, 0);
    actor.root.updateMatrixWorld(true);
  };
}

function runCarCrash(actor, { kind = 'sedan', speedKmh = 40, duration = 1.0, strengthOptions = {} } = {}) {
  const car = createVehicleCollider({
    id: 'car',
    kind,
    speedKmh,
    position: [-0.35, 0, 0],
    direction: [1, 0, 0],
    brakeDecel: 7.5,
    brakeOnHit: true,
  });
  return {
    car,
    sim: createRagdoll(actor, {
      people,
      duration,
      colliders: [car],
      strengthOptions,
      sampleBeforeTrip: standSample(actor, { y: 0, yaw: 0 }),
    }),
  };
}

test('measureTissueStrengths: all 4 categories, DNA scaling, multipliers, and anatomy tissue coverage', () => {
  const youngS = measureTissueStrengths(youngWoman.character);
  const seniorS = measureTissueStrengths(seniorWoman.character);
  const manS = measureTissueStrengths(athleticMan.character);
  const smallS = measureTissueStrengths(petiteWoman.character);

  // All 4 categories exist and are positive finite
  assert.ok(youngS.skin.maxForceAt({ area: 0.0004 }) > 0);
  for (const dict of [youngS.bones, youngS.tendons, youngS.muscles]) {
    const entries = Object.values(dict);
    assert.ok(entries.length >= 15);
    for (const e of entries) {
      assert.ok(Number.isFinite(e.maxForceN) && e.maxForceN > 500, `${e.id}: ${e.maxForceN}`);
    }
  }

  // Elderly thresholds are lower than young adult across all 4 categories
  assert.ok(seniorS.skin.bareBonySplitPa < youngS.skin.bareBonySplitPa);
  assert.ok(seniorS.bones.left_femur.maxForceN < youngS.bones.left_femur.maxForceN);
  assert.ok(seniorS.tendons.left_achilles.maxForceN < youngS.tendons.left_achilles.maxForceN);
  assert.ok(seniorS.muscles.left_quadriceps.maxForceN < youngS.muscles.left_quadriceps.maxForceN);

  // Tall athletic male thresholds exceed petite female
  assert.ok(manS.bones.left_femur.maxForceN > smallS.bones.left_femur.maxForceN);
  assert.ok(manS.tendons.left_patellar_quad.maxForceN > smallS.tendons.left_patellar_quad.maxForceN);
  assert.ok(manS.muscles.left_quadriceps.maxForceN > smallS.muscles.left_quadriceps.maxForceN);

  // Custom multipliers scale accurately
  const doubled = measureTissueStrengths(youngWoman.character, { scale: 2, boneScale: 1.5 });
  assert.ok(Math.abs(doubled.bones.left_femur.maxForceN / youngS.bones.left_femur.maxForceN - 3.0) < 0.02);
  assert.ok(Math.abs(doubled.tendons.left_achilles.maxForceN / youngS.tendons.left_achilles.maxForceN - 2.0) < 0.02);

  // Every anatomyTissues entry exists verbatim in both male and female anatomy JSONs
  for (const sex of ['male', 'female']) {
    const json = JSON.parse(fs.readFileSync(new URL(`../model/anatomy-${sex}.json`, import.meta.url)));
    const names = new Set(json.tissues.map((t) => t.name));
    for (const spec of [...BONE_SPECS, ...TENDON_SPECS, ...MUSCLE_SPECS]) {
      for (const name of spec.anatomyTissues) {
        assert.ok(names.has(name), `Missing "${name}" from ${spec.id} in anatomy-${sex}.json`);
      }
    }
  }
});

test('baseline 3.3 m/s track fall causes bruises/grazes without breaking bones', async () => {
  const gait = await loadGait(async (f) => JSON.parse(fs.readFileSync(new URL(`../model/${f}`, import.meta.url))));
  const run = createGait(gait, youngWoman, { seed: 19 }).run(3.3, { origin: { t: 5, x: 0, z: 0, yaw: Math.PI / 2 } });
  const running = (s) => {
    const q = run.path(s);
    youngWoman.root.position.set(q.x, 0, q.z);
    youngWoman.root.rotation.set(0, q.yaw, 0);
    youngWoman.character.group.position.set(0, 0, 0);
    youngWoman.character.group.quaternion.identity();
    run.pose(s);
    youngWoman.root.updateMatrixWorld(true);
  };
  running(5);
  const by = youngWoman.character.human.byName;
  const foot = by.Bip01_L_Foot.getWorldPosition(new THREE.Vector3()).x > by.Bip01_R_Foot.getWorldPosition(new THREE.Vector3()).x ? 'L_Foot' : 'R_Foot';
  const toe = by[`Bip01_${foot.replace('Foot', 'Toe0')}`].getWorldPosition(new THREE.Vector3()).x + 0.07;
  const fall = createRagdoll(youngWoman, {
    people,
    duration: 1.3,
    ground: rampAt(toe + 0.18),
    snag: { segment: foot, at: youngWoman.character.host.joints[youngWoman.character.bones.findIndex((b) => b.name === `Bip01_${foot.replace('Foot', 'Toe0')}`)], dir: [1, 0, 0], force: 1500, until: 0.32 },
    sampleBeforeTrip: (d) => running(5 + d),
  });
  assert.equal(fall.trauma.summary.brokenBoneCount, 0, `unexpected fractures: ${fall.trauma.summary.brokenBoneIds}`);
  assert.equal(fall.trauma.summary.functional.canWalk, true);
  assert.ok(woundsFromImpacts(fall.impacts, { trauma: fall.trauma }).some((w) => w.type === 'bruise'));
});

test('16 km/h gentle bumper tap causes no fractures, while 50 km/h sedan breaks bones/tendons/muscles/skin and decelerates car', () => {
  const { sim: gentle } = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 16, duration: 0.75 });
  assert.equal(gentle.trauma.summary.brokenBoneCount, 0, `16 km/h broke: ${gentle.trauma.summary.brokenBoneIds}`);
  assert.equal(gentle.trauma.summary.functional.canWalk, true);

  const { car, sim: severe } = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 50, duration: 0.9 });
  const sum = severe.trauma.summary;
  assert.ok(sum.peakForceN > 4000, `peak force ${sum.peakForceN} N too low`);
  assert.ok(sum.brokenBoneCount >= 1, '50 km/h sedan should fracture at least one bone');
  assert.ok(
    severe.trauma.bones.left_tibia_fibula.broken || severe.trauma.bones.left_femur.broken || severe.trauma.bones.pelvis.broken || severe.trauma.bones.right_tibia_fibula.broken,
    `expected lower-limb fracture, got ${sum.brokenBoneIds}`,
  );
  assert.ok(sum.brokenTendonCount >= 1, '50 km/h sedan should rupture at least one tendon/ligament');
  assert.ok(sum.brokenMuscleCount >= 1, '50 km/h sedan should tear/crush at least one muscle');
  assert.ok(sum.brokenSkinPatchCount >= 1, '50 km/h sedan should split skin');
  assert.equal(sum.functional.canWalk, false);

  // Finite-mass car loses momentum from impact + braking
  const endCar = severe.colliderAt('car', 0.5);
  assert.ok(endCar && endCar.hit, 'car recorded impact');
  assert.ok(endCar.velocity[0] < car.velocity[0], `car speed did not drop: ${endCar.velocity[0]} vs ${car.velocity[0]}`);
});

test('sedan crash severity scales monotonically across 20 < 40 < 60 km/h', () => {
  const s20 = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 20, duration: 0.85 }).sim.trauma.summary;
  const s40 = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 40, duration: 0.85 }).sim.trauma.summary;
  const s60 = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 60, duration: 0.85 }).sim.trauma.summary;

  assert.ok(s20.peakForceN < s40.peakForceN, `peakForce 20 (${s20.peakForceN}) >= 40 (${s40.peakForceN})`);
  assert.ok(s40.peakForceN < s60.peakForceN, `peakForce 40 (${s40.peakForceN}) >= 60 (${s60.peakForceN})`);
  assert.ok(s20.headPeakG <= s40.headPeakG && s40.headPeakG <= s60.headPeakG, `headPeakG: ${s20.headPeakG}, ${s40.headPeakG}, ${s60.headPeakG}`);
  assert.ok(s20.hic15 <= s40.hic15 && s40.hic15 <= s60.hic15, `hic15: ${s20.hic15}, ${s40.hic15}, ${s60.hic15}`);
});

test('SUV high-front geometry shifts load higher onto femur/pelvis/rib_cage compared to sedan', () => {
  const sedan = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 45, duration: 0.65 }).sim.trauma;
  const suv = runCarCrash(youngWoman, { kind: 'suv', speedKmh: 45, duration: 0.65 }).sim.trauma;
  const highLoad = (t) => t.bones.left_femur.peakForceN + t.bones.pelvis.peakForceN + t.bones.rib_cage.peakForceN;
  assert.ok(
    highLoad(suv) > highLoad(sedan),
    `SUV high-body load (${highLoad(suv).toFixed(0)} N) should exceed sedan (${highLoad(sedan).toFixed(0)} N)`,
  );
});

test('5.5 m vertical feet-first drop fractures lower-limb/axial bones via transmitted joint reaction force', () => {
  const drop = createRagdoll(youngWoman, {
    people,
    duration: 1.5,
    reflex: 0.5,
    brace: 0.25,
    sampleBeforeTrip: standSample(youngWoman, { y: 5.5, yaw: 0 }),
  });
  const lowerBroken = ['left_foot_bones', 'right_foot_bones', 'left_tibia_fibula', 'right_tibia_fibula', 'left_femur', 'right_femur', 'pelvis', 'lumbar_spine']
    .some((id) => drop.trauma.bones[id]?.broken);
  assert.ok(lowerBroken, `5.5 m drop expected axial/lower fracture, got ${drop.trauma.summary.brokenBoneIds}`);
});

test('high-energy crash wounds apply cleanly to character.damages with deep tissue exposure', () => {
  const { sim } = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 55, duration: 0.9 });
  const wounds = woundsFromImpacts(sim.impacts, { trauma: sim.trauma });
  assert.ok(wounds.length >= 4, `expected >= 4 wounds, got ${wounds.length}`);
  assert.ok(wounds.some((w) => w.type === 'flesh_wound'), 'expected at least one deep flesh_wound laceration');
  assert.ok(wounds.some((w) => w.type === 'bruise'), 'expected at least one bruise/hematoma');

  const c = youngWoman.character;
  c.damages.clear();
  c.damages.add(wounds);
  const active = c.damages.list();
  assert.equal(active.length, Math.min(32, wounds.length));

  const exposed = active.filter((l) => l.type === 'flesh_wound' && l.exposedTissue?.layer);
  assert.ok(exposed.length >= 1, 'expected deep flesh_wound exposing subsurface layer');
  assert.ok(
    exposed.some((l) => ['subcutaneous_fat', 'muscle', 'tendon', 'aponeurosis', 'bone', 'dermis'].includes(l.exposedTissue.layer)),
    `unexpected exposed layers: ${exposed.map((e) => e.exposedTissue.layer)}`,
  );

  // Verify zero NaNs in deformed skin vertex buffer
  const pos = c.meshes.body.geometry.getAttribute('position').array;
  for (let i = 0; i < pos.length; i++) {
    assert.ok(Number.isFinite(pos[i]), `NaN/Inf at body pos[${i}]`);
  }
  c.damages.clear();
});

test('live game createImpactWorld stepping is deterministic and anatomyView.setTrauma highlights & restores colors', () => {
  const body = measureBody(people, youngWoman.character);
  const start = startOf(youngWoman, body, standSample(youngWoman, { y: 0, yaw: 0 }));

  const wA = createImpactWorld(body, start);
  const wB = createImpactWorld(body, start);
  wA.applyImpulse('L_Calf', [420, 40, 0]);
  wB.applyImpulse('L_Calf', [420, 40, 0]);
  for (let i = 0; i < 6; i++) {
    wA.step(1 / 60);
    wB.step(1 / 60);
  }
  assert.deepEqual(wA.getCurrentPose(), wB.getCurrentPose());
  assert.ok(wA.trauma().summary.peakForceN > 0);
  assert.ok(Number.isFinite(wA.trauma().summary.headPeakG));

  // Anatomy trauma highlighting & exact bit-identical restore on null
  const json = JSON.parse(fs.readFileSync(new URL('../model/anatomy-female.json', import.meta.url)));
  const buf = fs.readFileSync(new URL('../model/anatomy-female.bin', import.meta.url));
  const atlas = parseAnatomy(json, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const inside = fitAnatomy(people, atlas, youngWoman.character.person, { quick: true });
  const move = rigAnatomy(people.rig, inside, youngWoman.character.human);
  const view = createAnatomyView(people, inside, move);

  const colorAttr = view.mesh.geometry.getAttribute('color');
  const baseline = new Uint8Array(colorAttr.array);

  const { sim } = runCarCrash(youngWoman, { kind: 'sedan', speedKmh: 50, duration: 0.7 });
  view.setTrauma(sim.trauma);
  let changed = 0;
  for (let i = 0; i < baseline.length; i++) if (colorAttr.array[i] !== baseline[i]) changed++;
  assert.ok(changed > 100, `expected trauma vertex colors to change, changed=${changed}`);

  view.setTrauma(null);
  assert.deepEqual(new Uint8Array(colorAttr.array), baseline, 'setTrauma(null) must restore baseline vertex colors bit-identically');
  view.dispose();
});
