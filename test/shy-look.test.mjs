// node --test test/shy-look.test.mjs
// Quantitative verification of "The look and the shy beat" on `human-body`:
// guarded stance, soft-focus rest, eye-leads-head tracking with plausible clamping,
// brow lift then blink, cheek blush redness delta, shoulder lift & torso hunch,
// all 7 shy beat stages, graceful fallback without face channels, and diverse builds.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createFaceExpression } from '../src/faceExpression.js';
import {
  SHY_BEAT_DURATION,
  SHY_BEAT_STAGES,
  createShyLook,
  evaluateShyBeat,
  poseGuardedStance,
} from '../src/shyLook.js';
import {
  SHY_BEAT_DURATION as ROOT_SHY_DUR,
  createShyLook as rootCreateShyLook,
} from '../src/index.js';

const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;
const none = { type: 'none' };

function makeActor({ kind = 'woman', seed = 17, age = 27, bmi = 21.4, skin = '#e6c2ab' } = {}) {
  const actor = createHuman(people, {
    kind,
    seed,
    age,
    bmi,
    outfit: { top: none, bottom: none, shoes: none },
    params: {
      skin,
      hair: { style: 'bald', color: '#4a3122' },
      beard: 'none',
      eyes: '#4a3120',
    },
  });
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  return actor;
}

function combinedEuler(byName) {
  const e = new THREE.Euler(0, 0, 0, 'YXZ');
  const q = new THREE.Quaternion();
  q.multiplyQuaternions(byName.Bip01_Neck.quaternion, byName.Bip01_Head.quaternion);
  e.setFromQuaternion(q, 'YXZ');
  return e;
}

function spineFlexX(byName) {
  const e = new THREE.Euler(0, 0, 0, 'YXZ');
  let sum = 0;
  for (const name of ['Bip01_Spine', 'Bip01_Spine1', 'Bip01_Spine2']) {
    e.setFromQuaternion(byName[name].quaternion, 'YXZ');
    sum += e.x;
  }
  return sum;
}

function clavicleLiftZ(byName) {
  const eL = new THREE.Euler().setFromQuaternion(byName.Bip01_L_Clavicle.quaternion, 'YXZ');
  const eR = new THREE.Euler().setFromQuaternion(byName.Bip01_R_Clavicle.quaternion, 'YXZ');
  return { leftZ: eL.z, rightZ: eR.z };
}

function measureCheekRedness(character, baseColors) {
  const head = character.meshes.head;
  const col = head.geometry.getAttribute('color').array;
  const pos = head.geometry.getAttribute('position').array;
  const lm = character.host.landmarks;
  const eyeY = lm.eyeY;
  const s = lm.H / 0.223;
  let sumDiff = 0;
  let count = 0;
  for (let i = 0; i < col.length / 3; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (Math.abs(Math.abs(x) - 0.039 * s) < 0.015 * s && Math.abs(y - (eyeY - 0.023 * s)) < 0.012 * s && z > lm.nose[2] - 0.045 * s) {
      const r0 = baseColors[i * 3], g0 = baseColors[i * 3 + 1];
      const r1 = col[i * 3], g1 = col[i * 3 + 1];
      sumDiff += (r1 - g1) - (r0 - g0);
      count++;
    }
  }
  return count > 0 ? sumDiff / count : 0;
}

function checkUnitQuats(byName) {
  for (const [name, bone] of Object.entries(byName)) {
    const q = bone.quaternion;
    assert.ok(Number.isFinite(q.x) && Number.isFinite(q.y) && Number.isFinite(q.z) && Number.isFinite(q.w), `${name} quaternion finite`);
    assert.ok(Math.abs(q.length() - 1) < 1e-4, `${name} quaternion unit length (${q.length()})`);
  }
}

test('public exports match module exports', () => {
  assert.equal(ROOT_SHY_DUR, SHY_BEAT_DURATION);
  assert.equal(rootCreateShyLook, createShyLook);
  assert.equal(SHY_BEAT_STAGES.length, 7);
});

test('Look: starts in slightly guarded stance soft-focused to the side with neutral expression', () => {
  const actor = makeActor();
  const ctrl = createShyLook(people, actor, { side: -1, mode: 'idle' });
  const st = ctrl.update(0);
  const by = actor.character.human.byName;

  assert.equal(st.mode, 'idle');
  assert.ok(st.headYaw < -0.08, `head starts soft-focused slightly right (${st.headYaw.toFixed(3)} rad)`);
  assert.ok(st.eyeYaw < -0.06, `eyes start soft-focused slightly right (${st.eyeYaw.toFixed(3)} rad)`);
  assert.equal(st.blush, 0, 'no blush before noticing viewer');
  assert.equal(st.smile, 0, 'no smile before noticing viewer');
  assert.ok(spineFlexX(by) > 0.02, 'guarded stance keeps slight forward spine tone');
  checkUnitQuats(by);
  ctrl.dispose();
  actor.dispose();
});

test('Look: eyes lead head on viewer step change and head turn clamps to plausible range', () => {
  const actor = makeActor();
  const ctrl = createShyLook(people, actor, { side: -1, mode: 'look', autoNotice: false });
  ctrl.setTarget([0, 1.55, 1.5]);
  for (let i = 0; i < 60; i++) ctrl.update(1 / 60);

  // Step viewer strongly to actor's left (+X)
  const yawBefore = ctrl.state.headYaw + ctrl.state.eyeYaw;
  ctrl.setTarget([1.2, 1.55, 1.5]);
  const goalYaw = Math.atan2(1.2, 1.5);

  // Advance 0.12 s: eyes should arrive > 70% while head is still < 40%
  for (let i = 0; i < 7; i++) ctrl.update(0.12 / 7);
  const eyeProgress = (ctrl.state.headYaw + ctrl.state.eyeYaw - yawBefore) / (goalYaw - yawBefore);
  const headProgress = ctrl.state.headYaw / goalYaw;
  assert.ok(eyeProgress > 0.70, `eyes snap rapidly (${(eyeProgress * 100).toFixed(1)}% in 0.12 s)`);
  assert.ok(headProgress < 0.40, `head lags behind eyes (${(headProgress * 100).toFixed(1)}% in 0.12 s)`);

  // Advance 1.4 s: head catches up and local eye yaw settles near center
  for (let i = 0; i < 84; i++) ctrl.update(1 / 60);
  assert.ok(Math.abs(ctrl.state.headYaw - goalYaw) < 0.14, `head catches up to viewer (${(ctrl.state.headYaw * RAD).toFixed(1)}° vs ${(goalYaw * RAD).toFixed(1)}°)`);
  assert.ok(Math.abs(ctrl.state.eyeYaw) < 0.14, `local eye yaw returns near center (${(ctrl.state.eyeYaw * RAD).toFixed(1)}°)`);

  // Extreme viewer angles (90° and 135°): head turn strictly clamped <= 42°
  for (const [x, z] of [[2.0, 0.0], [1.5, -1.5], [-2.0, 0.0], [-1.5, -1.5]]) {
    ctrl.setTarget([x, 1.55, z]);
    for (let i = 0; i < 90; i++) ctrl.update(1 / 60);
    const comb = combinedEuler(actor.character.human.byName);
    assert.ok(Math.abs(comb.y) * RAD <= 42.0, `head+neck yaw clamped (${(comb.y * RAD).toFixed(1)}°) for target [${x},${z}]`);
    checkUnitQuats(actor.character.human.byName);
  }
  ctrl.dispose();
  actor.dispose();
});

test('Look: small brow lift on first notice then blink, settling into shy smile, lowered lids, faint blush, lifted shoulders & hunch', () => {
  const actor = makeActor();
  const face = createFaceExpression(people, actor.character);
  const baseCol = new Float32Array(actor.character.meshes.head.geometry.getAttribute('color').array);
  const ctrl = createShyLook(people, actor, { side: -1, mode: 'look', faceExpression: face });
  ctrl.setTarget([0, 1.55, 1.4]);

  let browPeak = 0, browPeakT = 0;
  let blinkPeak = 0, blinkPeakT = 0;
  const dt = 0.01;
  for (let i = 0; i < 120; i++) {
    const st = ctrl.update(dt);
    const t = (i + 1) * dt;
    if (st.browLift > browPeak) { browPeak = st.browLift; browPeakT = t; }
    if (st.blink > blinkPeak) { blinkPeak = st.blink; blinkPeakT = t; }
  }
  assert.ok(browPeak > 0.25 && browPeak < 0.50, `small brow lift peaked at ${browPeak.toFixed(2)}`);
  assert.ok(blinkPeak > 0.85, `blink closed cleanly (${blinkPeak.toFixed(2)})`);
  assert.ok(blinkPeakT > browPeakT + 0.15, `blink (${blinkPeakT.toFixed(2)}s) follows brow lift (${browPeakT.toFixed(2)}s)`);

  // Settle steady Look
  for (let i = 0; i < 120; i++) ctrl.update(1 / 60);
  const st = ctrl.state;
  const by = actor.character.human.byName;
  assert.ok(st.smile > 0.25 && (st.weights.lipPart ?? 0) === 0, `steady Look has closed-lip shy smile (${st.smile.toFixed(2)})`);
  assert.ok(st.lidOpen < -0.1 && st.blink > 0.05, `lids lowered a little (lidOpen=${st.lidOpen.toFixed(2)}, droop=${st.blink.toFixed(2)})`);
  assert.ok(st.blush > 0.15 && st.blush < 0.45, `faint blush (${st.blush.toFixed(2)})`);
  assert.ok(measureCheekRedness(actor.character, baseCol) > 0.002, 'faint blush increases cheek vertex redness');

  // Compare clavicle lift & spine hunch against relaxed stance
  const lookClav = clavicleLiftZ(by);
  const lookSpine = spineFlexX(by);
  poseGuardedStance(actor, 0, { guard: 0.35, shoulderLift: 0, torsoHunch: 0, side: -1 });
  const baseClav = clavicleLiftZ(by);
  const baseSpine = spineFlexX(by);
  assert.ok(lookClav.leftZ > baseClav.leftZ + 0.02, 'left clavicle lifts slightly during Look');
  assert.ok(lookClav.rightZ < baseClav.rightZ - 0.02, 'right clavicle lifts slightly during Look');
  assert.ok(lookSpine > baseSpine + 0.04, 'torso hunches slightly during Look');
  ctrl.dispose();
  actor.dispose();
});

test('Shy Beat: all 7 stages verified quantitatively including blush deepening, smile dip, sneak glance & warmest smile', () => {
  const actor = makeActor();
  const face = createFaceExpression(people, actor.character);
  const baseCol = new Float32Array(actor.character.meshes.head.geometry.getAttribute('color').array);
  const ctrl = createShyLook(people, actor, { side: -1, mode: 'look', faceExpression: face });
  ctrl.setTarget([0, 1.55, 1.4]);
  for (let i = 0; i < 180; i++) ctrl.update(1 / 60);
  const lookRedness = measureCheekRedness(actor.character, baseCol);
  const lookClav = clavicleLiftZ(actor.character.human.byName);

  // Stage 1: eyes snap to viewer, single brow lift peaks and fades
  const s1Samples = [];
  for (let u = 0; u <= 0.70; u += 0.02) s1Samples.push(evaluateShyBeat(u, { side: -1 }));
  assert.ok(s1Samples[8].eyeContact > 0.9, 'Stage 1 eyes snap quickly to viewer');
  assert.ok(s1Samples[8].headContact < s1Samples[8].eyeContact, 'Stage 1 head lags behind eyes');
  const s1BrowMax = Math.max(...s1Samples.map((s) => s.browLift));
  assert.ok(s1BrowMax > 0.40 && s1Samples.at(-1).browLift < 0.05, `Stage 1 brow lifts once (${s1BrowMax.toFixed(2)}) and fades`);

  // Stage 2: eye contact held, smile builds monotonically
  let prevSmile = -1;
  let stage2Max = 0;
  for (let u = 0.72; u <= 1.90; u += 0.06) {
    const s = evaluateShyBeat(u, { side: -1 });
    assert.ok(s.eyeContact > 0.98, 'Stage 2 holds eye contact');
    assert.ok(s.smile >= prevSmile - 1e-6, `Stage 2 smile builds monotonically at u=${u.toFixed(2)}`);
    prevSmile = s.smile;
    stage2Max = Math.max(stage2Max, s.smile);
  }
  assert.ok(stage2Max > 0.50, `Stage 2 smile builds strongly (${stage2Max.toFixed(2)})`);

  // Stage 3: break contact, drop eyes to floor on side, bashful tilt, raised shoulders, deeper blush
  const s3 = ctrl.seekBeat(2.90);
  const s3Redness = measureCheekRedness(actor.character, baseCol);
  const s3Clav = clavicleLiftZ(actor.character.human.byName);
  assert.equal(s3.stage, 3);
  assert.ok(s3.eyeYaw < -0.05 || s3.headYaw < -0.10, 'Stage 3 looks toward right side');
  assert.ok(s3.eyePitch < -0.05 && s3.headPitch < -0.10, 'Stage 3 drops gaze and tucks chin down');
  assert.ok(s3.headRoll > 0.10, `Stage 3 bashful head tilt toward away side (${s3.headRoll.toFixed(3)} rad)`);
  assert.ok(s3Clav.leftZ > lookClav.leftZ + 0.05, 'Stage 3 shoulders rise significantly higher than Look');
  assert.ok(s3.blush > 0.80 && s3Redness > lookRedness * 2.0, `Stage 3 blush deepens (${s3.blush.toFixed(2)}, redness ${s3Redness.toFixed(4)} vs ${lookRedness.toFixed(4)})`);

  // Stage 4: smile dips then returns as shy smile, lids lowered further than Look
  const s4Samples = [];
  for (let u = 3.15; u <= 4.15; u += 0.05) s4Samples.push(evaluateShyBeat(u, { side: -1 }));
  const s4Min = Math.min(...s4Samples.map((s) => s.smile));
  const s4End = s4Samples.at(-1).smile;
  assert.ok(s4Min < stage2Max - 0.25, `Stage 4 smile dips cleanly (${s4Min.toFixed(2)} < ${stage2Max.toFixed(2)})`);
  assert.ok(s4End > s4Min + 0.14, `Stage 4 smile recovers as shy smile (${s4End.toFixed(2)})`);
  assert.ok(s4Samples.at(-1).lidOpen < -0.25 && s4Samples.at(-1).lidDroop > 0.18, 'Stage 4 lids lower further than Look');

  // Stage 5: sneak one glance back with a blink, then look away again
  const s5Before = evaluateShyBeat(4.15, { side: -1 });
  const s5Peek = evaluateShyBeat(4.46, { side: -1 });
  const s5After = evaluateShyBeat(5.02, { side: -1 });
  assert.ok(s5Before.eyeContact < 0.05, 'Stage 5 starts averted');
  assert.ok(s5Peek.eyeContact > 0.85 && s5Peek.headContact < 0.25, 'Stage 5 sneaks eye glance while head stays tucked');
  assert.ok(s5Peek.blink > 0.85, `Stage 5 blinks during sneak glance (${s5Peek.blink.toFixed(2)})`);
  assert.ok(s5After.eyeContact < 0.05 && s5After.eyeAway > 0.95, 'Stage 5 looks away again');

  // Stage 6: hold look away while head tilt & shoulders settle slowly; smile is warmest here
  const s6Start = evaluateShyBeat(5.08, { side: -1 });
  const s6End = evaluateShyBeat(6.42, { side: -1 });
  assert.ok(s6End.eyeAway > 0.95 && s6End.eyeContact < 0.05, 'Stage 6 holds look away');
  assert.ok(Math.abs(s6End.headRoll) < Math.abs(s6Start.headRoll) * 0.55, 'Stage 6 head tilt settles slowly');
  assert.ok(s6End.shoulderLift < s6Start.shoulderLift * 0.55, 'Stage 6 shoulders settle slowly');
  let stage6Max = 0;
  for (let u = 5.05; u <= 6.45; u += 0.05) stage6Max = Math.max(stage6Max, evaluateShyBeat(u, { side: -1 }).smile);
  assert.ok(stage6Max > stage2Max + 0.10, `Stage 6 warmest smile (${stage6Max.toFixed(2)}) exceeds Stage 2 (${stage2Max.toFixed(2)})`);
  assert.ok(stage6Max > s4End + 0.15, `Stage 6 warmest smile (${stage6Max.toFixed(2)}) exceeds Stage 4 (${s4End.toFixed(2)})`);

  // Stage 7: relaxes everything cleanly back to neutral
  const s7 = ctrl.seekBeat(SHY_BEAT_DURATION);
  assert.equal(s7.stage, 7);
  assert.equal(s7.blush, 0);
  assert.equal(s7.smile, 0);
  assert.equal(s7.shoulderLift, 0);
  assert.equal(s7.torsoHunch, 0);
  assert.equal(s7.headRoll, 0);
  assert.equal(s7.eyeYaw, 0);

  ctrl.dispose();
  actor.dispose();
});

test('Graceful fallback without face channels: head, eyes, shoulders and torso animate cleanly with zero face edits', () => {
  const actor = makeActor();
  const restHeadPos = new Float32Array(actor.character.meshes.head.geometry.getAttribute('position').array);
  const restHeadCol = new Float32Array(actor.character.meshes.head.geometry.getAttribute('color').array);

  // Case A: people = null (rig without face channel support)
  const noFaceCtrl = createShyLook(null, actor, { side: 1, mode: 'look' });
  assert.equal(noFaceCtrl.hasFaceChannels, false);
  noFaceCtrl.setTarget([0.5, 1.55, 1.4]);
  for (let i = 0; i < 60; i++) noFaceCtrl.update(1 / 60);
  const s3 = noFaceCtrl.seekBeat(2.85);
  assert.equal(s3.hasFaceChannels, false);
  assert.ok(s3.shoulderLift > 0.80 && s3.torsoHunch > 0.75, 'posture still animates without face channels');
  assert.ok(s3.headRoll < -0.10, 'bashful tilt animates cleanly on opposite side (+1 left)');

  const afterHeadPos = actor.character.meshes.head.geometry.getAttribute('position').array;
  const afterHeadCol = actor.character.meshes.head.geometry.getAttribute('color').array;
  assert.deepEqual(afterHeadPos, restHeadPos, 'head vertices untouched without face channels');
  assert.deepEqual(afterHeadCol, restHeadCol, 'head vertex colors untouched without face channels');
  noFaceCtrl.dispose();

  // Case B: live toggle off via setFaceChannels(false) restores neutral face colors
  const toggleCtrl = createShyLook(people, actor, { side: -1, mode: 'look' });
  const neutralAfterFaceInitCol = new Float32Array(actor.character.meshes.head.geometry.getAttribute('color').array);
  assert.equal(toggleCtrl.hasFaceChannels, true);
  toggleCtrl.seekBeat(2.85);
  toggleCtrl.setFaceChannels(false);
  assert.equal(toggleCtrl.hasFaceChannels, false);
  toggleCtrl.seekBeat(5.90);
  assert.deepEqual(actor.character.meshes.head.geometry.getAttribute('color').array, neutralAfterFaceInitCol, 'disabling face channels restores neutral colors');
  toggleCtrl.dispose();
  actor.dispose();
});

test('Anatomical sanity across diverse adult builds (woman BMI 21 & heavier man BMI 31)', () => {
  for (const spec of [
    { kind: 'woman', seed: 11, age: 25, bmi: 21.0 },
    { kind: 'man', seed: 42, age: 38, bmi: 31.2 },
  ]) {
    const actor = makeActor(spec);
    const ctrl = createShyLook(people, actor, { side: -1, mode: 'look' });
    ctrl.setTarget([0, 1.55, 1.5]);
    for (const t of [0.2, 1.5, 2.85, 3.6, 4.46, 5.9, 7.6]) {
      ctrl.seekBeat(t);
      const by = actor.character.human.byName;
      checkUnitQuats(by);

      // Verify elbows and hands stay outside torso center core during peak shoulder lift & hunch
      const sp1 = new THREE.Vector3();
      const lElb = new THREE.Vector3();
      const rElb = new THREE.Vector3();
      by.Bip01_Spine1.getWorldPosition(sp1);
      by.Bip01_L_Forearm.getWorldPosition(lElb);
      by.Bip01_R_Forearm.getWorldPosition(rElb);
      assert.ok(lElb.x > sp1.x + 0.14, `${spec.kind} left elbow clears torso at t=${t}s (dx=${(lElb.x - sp1.x).toFixed(3)})`);
      assert.ok(rElb.x < sp1.x - 0.14, `${spec.kind} right elbow clears torso at t=${t}s (dx=${(rElb.x - sp1.x).toFixed(3)})`);
    }
    ctrl.dispose();
    actor.dispose();
  }
});
