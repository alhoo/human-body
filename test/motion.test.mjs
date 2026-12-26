// node --test test/motion.test.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createArmClearance } from '../src/armClearance.js';
import {
  MOCAP_DANCES,
  PROCEDURAL_DANCES,
  createMotionClip,
  loadDanceClip,
  poseDanceProcedural,
  poseIdle,
  poseSitIdle,
  sampleClipFromPoser,
} from '../src/motion.js';
import * as THREE from 'three';

function assertFiniteSkeleton(actor, label) {
  const p = actor.character.group.position;
  assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z), `${label}: root position finite`);
  for (const [name, bone] of Object.entries(actor.character.human.byName)) {
    const q = bone.quaternion;
    const len = Math.hypot(q.x, q.y, q.z, q.w);
    assert.ok(Number.isFinite(len) && Math.abs(len - 1) < 1e-3, `${label}: ${name} quaternion unit & finite (${len})`);
  }
}

const sharedActor = createHuman(people, {
  seed: 7,
  kind: 'woman',
  age: 28,
  params: { hair: { style: 'bald', color: '#3b281c' } },
});

test('poseIdle produces smooth finite breathing motion', () => {
  poseIdle(sharedActor, 0);
  assertFiniteSkeleton(sharedActor, 'idle t=0');
  const q0 = sharedActor.character.human.byName.Bip01_Spine1.quaternion.clone();

  poseIdle(sharedActor, 1.1);
  assertFiniteSkeleton(sharedActor, 'idle t=1.1');
  const q1 = sharedActor.character.human.byName.Bip01_Spine1.quaternion.clone();
  assert.ok(q0.angleTo(q1) > 1e-3, 'spine moves gently during breathing');
});

test('poseSitIdle flexes hips and knees into seated posture', () => {
  poseSitIdle(sharedActor, 0.4);
  assertFiniteSkeleton(sharedActor, 'sit');
  const hip = sharedActor.character.human.byName.Bip01_L_Thigh.quaternion;
  const knee = sharedActor.character.human.byName.Bip01_L_Calf.quaternion;
  assert.ok(Math.abs(hip.x) > 0.5, 'hip is significantly flexed');
  assert.ok(Math.abs(knee.x) > 0.5, 'knee is significantly flexed');
});

test('poseDanceProcedural loops cleanly for all built-in procedural routines', () => {
  for (const [name, spec] of Object.entries(PROCEDURAL_DANCES)) {
    poseDanceProcedural(sharedActor, name, 0);
    assertFiniteSkeleton(sharedActor, `${name} start`);
    const p0 = sharedActor.character.group.position.clone();
    const q0 = sharedActor.character.human.byName.Bip01_Pelvis.quaternion.clone();

    poseDanceProcedural(sharedActor, name, spec.seconds * 0.25);
    assertFiniteSkeleton(sharedActor, `${name} quarter`);
    const qMid = sharedActor.character.human.byName.Bip01_Pelvis.quaternion.clone();
    assert.ok(q0.angleTo(qMid) > 0.05, `${name} moves pelvis`);

    poseDanceProcedural(sharedActor, name, spec.seconds);
    const pEnd = sharedActor.character.group.position;
    const qEnd = sharedActor.character.human.byName.Bip01_Pelvis.quaternion;
    assert.ok(p0.distanceTo(pEnd) < 1e-4, `${name} root position loops`);
    assert.ok(q0.angleTo(qEnd) < 1e-3, `${name} pelvis orientation loops`);
  }
});

test('sampleClipFromPoser and createMotionClip round-trip motion JSON format', () => {
  const seconds = PROCEDURAL_DANCES.stepBounce.seconds;
  const clip = sampleClipFromPoser(sharedActor, {
    seconds,
    fps: 15,
    source: 'mocap-test',
    poseAt: (t) => poseDanceProcedural(sharedActor, 'stepBounce', t),
  });
  assert.equal(clip.source, 'mocap-test');
  assert.equal(clip.fps, 15);
  assert.equal(clip.bones.Bip01_Pelvis.length, Math.round(seconds * 15));

  const player = createMotionClip(clip, sharedActor);
  assert.equal(player.frameCount, Math.round(seconds * 15));
  const phase = player.apply(seconds * 0.25);
  assert.ok(Math.abs(phase - 0.25) < 1e-5);
  assertFiniteSkeleton(sharedActor, 'clip t=0.25*L');
  const qSample = sharedActor.character.human.byName.Bip01_Pelvis.quaternion.clone();

  player.apply(seconds * 0.75);
  assertFiniteSkeleton(sharedActor, 'clip t=0.75*L');
  assert.ok(qSample.angleTo(sharedActor.character.human.byName.Bip01_Pelvis.quaternion) > 0.05);
});

const readClipFile = async (file) => fs.readFileSync(new URL(`../model/clips/${file}`, import.meta.url), 'utf8');

test('all bundled Shuffle and Salsa clips load via loadDanceClip and loop cleanly', async () => {
  const names = Object.keys(MOCAP_DANCES);
  assert.ok(names.includes('shuffle') && names.includes('salsa'));
  assert.equal(names.length, 6);

  for (const name of names) {
    const clip = await loadDanceClip(name, readClipFile);
    assert.equal(clip.id, name);
    assert.equal(clip.source, 'mocap');
    assert.equal(Object.keys(clip.bones).length, 22, `${name}: 22 Bip01 bone tracks`);
    assert.ok(clip.refLegLen > 0.6 && clip.refLegLen < 1.2, `${name}: valid refLegLen`);

    const player = createMotionClip(clip, sharedActor);
    assert.equal(player.bones.length, 22);

    // Sample start, quarter, mid, and end to verify unit quaternions & seamless loop
    player.apply(0);
    assertFiniteSkeleton(sharedActor, `${name} t=0`);
    const p0 = sharedActor.character.group.position.clone();
    const q0 = sharedActor.character.human.byName.Bip01_Pelvis.quaternion.clone();

    player.apply(clip.duration * 0.25);
    assertFiniteSkeleton(sharedActor, `${name} t=0.25*L`);
    const qMid = sharedActor.character.human.byName.Bip01_Pelvis.quaternion.clone();
    assert.ok(q0.angleTo(qMid) > 0.02 || p0.distanceTo(sharedActor.character.group.position) > 0.02, `${name}: animates`);

    // End of clip smoothly approaches start
    player.apply(clip.duration - 1 / clip.fps);
    assertFiniteSkeleton(sharedActor, `${name} t=end`);
    const pEnd = sharedActor.character.group.position;
    const qEnd = sharedActor.character.human.byName.Bip01_Pelvis.quaternion;
    assert.ok(p0.distanceTo(pEnd) < 0.08, `${name}: loop root jump < 8 cm (${p0.distanceTo(pEnd).toFixed(4)} m)`);
    assert.ok(q0.angleTo(qEnd) < 0.25, `${name}: loop pelvis angle jump < 0.25 rad (${q0.angleTo(qEnd).toFixed(4)})`);
  }
});

test('bundled shuffle and salsa keep grounded soles and low arm penetration across builds', async () => {
  const tallMan = createHuman(people, {
    seed: 102,
    kind: 'man',
    age: 28,
    height: 1.88,
    bmi: 24,
    outfit: { top: { type: 'tee' }, bottom: { type: 'jeans' }, shoes: { type: 'sneakers' } },
    params: { hair: { style: 'bald', color: '#2b2019' }, beard: 'none' },
  });
  const armVolMan = createArmClearance(tallMan.character, tallMan.scaleFactor);
  const invMat = new THREE.Matrix4();
  const invQuat = new THREE.Quaternion();
  const v = new THREE.Vector3();

  for (const [name, actor, checkVol] of [
    ['shuffle', tallMan, armVolMan],
    ['salsa', sharedActor, null],
  ]) {
    const clip = await loadDanceClip(name, readClipFile);
    const player = createMotionClip(clip, actor);
    const mesh = actor.character.garments?.find((m) => m.name === 'shoes') ?? actor.character.meshes.body;
    const P = mesh.geometry.attributes.position;
    const soleIdx = [];
    for (let i = 0; i < P.count; i++) {
      if (P.getY(i) < 0.04) soleIdx.push(i);
    }
    const step = Math.max(1, Math.floor(soleIdx.length / 40));
    const probes = soleIdx.filter((_, i) => i % step === 0);

    let minYAll = Infinity, maxMinY = -Infinity, maxArmMm = 0;
    const invRoot = new THREE.Matrix4();
    const kInv = 1 / (actor.scaleFactor || 1);
    for (let f = 0; f < clip.rootPosition.length; f += 8) {
      player.apply(f / clip.fps);
      invRoot.copy(actor.root.matrixWorld).invert();
      actor.character.skeleton.update();
      let minY = Infinity;
      for (const vi of probes) {
        mesh.getVertexPosition(vi, v).applyMatrix4(mesh.matrixWorld).applyMatrix4(invRoot);
        if (v.y * kInv < minY) minY = v.y * kInv;
      }
      minYAll = Math.min(minYAll, minY);
      maxMinY = Math.max(maxMinY, minY);
      if (checkVol) {
        invMat.copy(actor.root.matrixWorld).invert();
        actor.root.getWorldQuaternion(invQuat).invert();
        checkVol.refresh(invMat, invQuat);
        maxArmMm = Math.max(maxArmMm, checkVol.armDepth(invMat) * kInv * 1000);
      }
    }
    assert.ok(minYAll > -0.025, `${name}: sole stays above -25 mm (got ${(minYAll * 1000).toFixed(1)} mm)`);
    assert.ok(maxMinY < 0.045, `${name}: grounded sole stays below 45 mm (got ${(maxMinY * 1000).toFixed(1)} mm)`);
    if (checkVol) {
      assert.ok(maxArmMm < 12, `${name}: arm penetration < 12 mm (got ${maxArmMm.toFixed(1)} mm)`);
    }
  }
  tallMan.dispose();
});
