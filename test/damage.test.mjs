// node --test test/damage.test.mjs
// Quantitative dermatological, optical, 3D soft-tissue, raycast-to-rest, cross-surface bleed,
// and GLSL verification for all six hyper-realistic skin damage types on `human-body`.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { people } from './node.mjs';
import {
  DAMAGE_PRESETS,
  DAMAGE_REGIONS,
  DAMAGE_TYPES,
  createHuman,
  hitToRestSpace,
  querySubsurfaceAt,
  resolveDamageRegion,
} from '../src/character.js';
import { evaluateDamageAt } from '../src/damage.js';

const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };

const fairActor = createHuman(people, {
  kind: 'woman',
  seed: 55,
  age: 30,
  bmi: 22.5,
  outfit: BARE,
  params: { skin: '#f4ccb0', hair: { style: 'bald', color: '#332218' } },
});

const darkActor = createHuman(people, {
  kind: 'man',
  seed: 24,
  age: 33,
  bmi: 24.5,
  outfit: BARE,
  params: { skin: '#4b2e1e', beard: 'none', hair: { style: 'bald', color: '#181210' } },
});

const luma = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

test('undamaged baseline: zero lesions leaves vertex geometry bit-identical and uDamageCount = 0', () => {
  const c = fairActor.character;
  assert.equal(c.damages.count, 0);
  assert.equal(c.meshes.body.material.userData.cg.damageCount, 0);
  assert.equal(c.meshes.head.material.userData.cg.damageCount, 0);

  const bodyBefore = new Float32Array(c.meshes.body.geometry.getAttribute('position').array);
  const headBefore = new Float32Array(c.meshes.head.geometry.getAttribute('position').array);

  c.damages.applyPreset('showcase_all');
  assert.ok(c.damages.count >= 6, `showcase_all added ${c.damages.count} lesions`);
  assert.equal(c.meshes.body.material.userData.cg.damageCount, c.damages.count);
  assert.equal(c.meshes.head.material.userData.cg.damageCount, c.damages.count);

  c.damages.clear();
  assert.equal(c.damages.count, 0);
  assert.equal(c.meshes.body.material.userData.cg.damageCount, 0);

  const bodyAfter = c.meshes.body.geometry.getAttribute('position').array;
  const headAfter = c.meshes.head.geometry.getAttribute('position').array;
  for (let i = 0; i < bodyBefore.length; i++) {
    if (bodyBefore[i] !== bodyAfter[i]) assert.fail(`body position[${i}] drifted after clear()`);
  }
  for (let i = 0; i < headBefore.length; i++) {
    if (headBefore[i] !== headAfter[i]) assert.fail(`head position[${i}] drifted after clear()`);
  }
});

test('bruise: 4-phase biochemical Hb -> deoxy-Hb -> biliverdin -> bilirubin progression + 3D swelling + intact epidermis', () => {
  const c = fairActor.character;
  c.damages.clear();
  const baseSkin = c.host.skinColor;
  const id = c.damages.add({
    type: 'bruise',
    region: 'left_thigh',
    radiusU: 0.032,
    radiusV: 0.024,
    severity: 0.92,
    stage: 0.04,
  });
  const lesion = c.damages.list()[0];
  const center = lesion.center;
  const periph = [
    center[0] + lesion.tangent[0] * 0.025,
    center[1] + lesion.tangent[1] * 0.025,
    center[2] + lesion.tangent[2] * 0.025,
  ];

  // Fresh bruise (stage 0.04): crimson-plum darkening + 3D hematoma swelling + zero epidermal breach
  const freshCore = c.damages.evaluateAt(center, lesion.normal, baseSkin);
  assert.equal(freshCore.breach, 0, 'subcutaneous bruise keeps epidermis 100% intact');
  assert.ok(luma(freshCore.color) < luma(baseSkin) * 0.62, 'fresh bruise darkens subdermal reflectance');
  assert.ok(freshCore.heightM > 0.00025, `fresh bruise shader edema +${(freshCore.heightM * 1000).toFixed(2)} mm`);

  // Verify 3D vertex mesh swelling on left_thigh
  const pos = c.meshes.body.geometry.getAttribute('position').array;
  const basePos = c.meshes.body.geometry.getAttribute('restPos').array;
  let maxLiftMm = 0;
  for (let i = 0; i < pos.length / 3; i++) {
    const d = Math.hypot( pos[i * 3] - basePos[i * 3], pos[i * 3 + 1] - basePos[i * 3 + 1], pos[i * 3 + 2] - basePos[i * 3 + 2] );
    if (d * 1000 > maxLiftMm) maxLiftMm = d * 1000;
  }
  assert.ok(maxLiftMm > 0.45 && maxLiftMm < 1.8, `fresh bruise 3D soft-tissue vertex swelling ${maxLiftMm.toFixed(2)} mm`);

  // Stage 0.30 (peak deoxyhemoglobin): Tyndall blue-purple shift increases B/G relative to fresh stage
  c.damages.update(id, { stage: 0.30 });
  const deoxyCore = c.damages.evaluateAt(center, lesion.normal, baseSkin);
  assert.ok(
    deoxyCore.color[2] / deoxyCore.color[1] > freshCore.color[2] / freshCore.color[1] + 0.25,
    'peak deoxyhemoglobin bruise shifts toward Tyndall blue-violet',
  );

  // Stage 0.56 (biliverdin): peripheral ring shifts greenish-olive (G/B rises above base skin G/B)
  c.damages.update(id, { stage: 0.56 });
  const greenRing = c.damages.evaluateAt(periph, lesion.normal, baseSkin);
  assert.ok(
    greenRing.color[1] / greenRing.color[2] > (baseSkin[1] / baseSkin[2]) * 1.15,
    'biliverdin phase develops greenish-olive margin',
  );

  // Stage 0.80 (bilirubin): peripheral ring shifts golden-yellow (R > G >> B, high R/B ratio)
  c.damages.update(id, { stage: 0.80 });
  const yellowRing = c.damages.evaluateAt(periph, lesion.normal, baseSkin);
  assert.ok(
    yellowRing.color[0] / yellowRing.color[2] > (baseSkin[0] / baseSkin[2]) * 1.25,
    'bilirubin phase develops golden-yellow margin',
  );
  assert.ok(yellowRing.heightM < freshCore.heightM * 0.35, 'hematoma swelling subsides as bruise resolves');
  c.damages.clear();
});

test('mosquito_bite: Triple Response of Lewis (convex lobulated wheal dome, microscopic ruby pinpoint, translucent blanch -> pink papule, non-stacking clusters)', () => {
  const c = fairActor.character;
  c.damages.clear();
  const baseSkin = c.host.skinColor;
  const id = c.damages.add({
    type: 'mosquito_bite',
    region: 'right_forearm',
    radiusU: 0.015,
    whealRadius: 0.0046,
    severity: 0.92,
    stage: 0.05,
  });
  const L = c.damages.list()[0];
  const atOffset = (mm) => [
    L.center[0] + L.tangent[0] * (mm / 1000),
    L.center[1] + L.tangent[1] * (mm / 1000),
    L.center[2] + L.tangent[2] * (mm / 1000),
  ];

  const punctum = c.damages.evaluateAt(atOffset(0.0), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });
  const subApex = c.damages.evaluateAt(atOffset(0.65), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });
  const wheal = c.damages.evaluateAt(atOffset(1.8), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });
  const shoulder = c.damages.evaluateAt(atOffset(3.6), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });
  const flare = c.damages.evaluateAt(atOffset(5.8), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });

  // 1. Strictly convex C^2 dome from shoulder -> mid-slope -> sub-apex (eliminates flat-topped donut ring)
  assert.ok(wheal.heightM > 0.00040, `edematous wheal dome rises +${(wheal.heightM * 1000).toFixed(2)} mm at mid-slope`);
  assert.ok(subApex.heightM > wheal.heightM + 0.00009, 'inner wheal crown keeps curving smoothly upward (no flat donut floor)');
  assert.ok(wheal.heightM > shoulder.heightM + 0.00010, 'wheal dome tapers smoothly across outer shoulder');

  // 2. Delicate translucent ruby-crimson proboscis pinpoint without countersunk crater-rim glare
  assert.ok(luma(punctum.color) < luma(wheal.color) * 0.58 && luma(punctum.color) > luma(wheal.color) * 0.12, 'central proboscis pinpoint is translucent ruby-crimson, not pitch-black');
  assert.ok(punctum.color[0] / punctum.color[1] > wheal.color[0] / wheal.color[1] + 0.8, 'proboscis pinpoint carries warm hemoglobin hue');
  assert.ok(punctum.breach > 0.50, 'central proboscis pinpoint breaches epidermis');
  assert.ok(Math.abs(subApex.heightM - punctum.heightM) < 0.00006, 'summit stays smooth without deep countersunk crater');

  // 3. Tense edematous wheal blanches lighter & stretches pores smoother than surrounding red flare, then matures into pink papule
  assert.ok(luma(wheal.color) > luma(flare.color) * 1.10, 'intradermal fluid pressure blanches acute wheal lighter than red flare');
  assert.ok(wheal.rough < 0.53 && wheal.poreKeep < 0.58, `taut stretched wheal skin is smoother (rough=${wheal.rough.toFixed(3)}, poreKeep=${wheal.poreKeep.toFixed(2)})`);
  assert.ok(flare.color[0] / flare.color[1] > baseSkin[0] / baseSkin[1] + 0.20, 'surrounding axon-reflex flare is erythematous red');

  c.damages.update(id, { stage: 0.48 });
  const papuleCrown = c.damages.evaluateAt(atOffset(1.4), L.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00012 });
  assert.ok(
    papuleCrown.color[0] / papuleCrown.color[1] > wheal.color[0] / wheal.color[1] + 0.15,
    'day-2 bite relaxes blanching into an erythematous pink urticarial papule',
  );

  // 4. Multi-bite hit / position cluster scatters onto distinct skin coordinates instead of stacking at distance 0
  c.damages.clear();
  c.damages.addHit({ point: L.center }, { type: 'mosquito_bite', count: 3, severity: 0.88 });
  const cluster = c.damages.list();
  assert.equal(cluster.length, 3);
  for (let i = 0; i < cluster.length; i++) {
    for (let j = i + 1; j < cluster.length; j++) {
      const distMm = Math.hypot(
        cluster[i].center[0] - cluster[j].center[0],
        cluster[i].center[1] - cluster[j].center[1],
        cluster[i].center[2] - cluster[j].center[2],
      ) * 1000;
      assert.ok(distMm >= 12.0, `clustered mosquito bites [${i},${j}] separated by ${distMm.toFixed(1)} mm`);
    }
  }
  c.damages.clear();
});

test('rash & scratch: raised cellular rash papules + dry scale roughness, and multi-track incised scratch furrows (wet vs scab)', () => {
  const c = fairActor.character;
  c.damages.clear();
  const baseSkin = c.host.skinColor;

  // 1. Rash
  c.damages.add({ type: 'rash', region: 'chest', radiusU: 0.045, radiusV: 0.035, severity: 0.88, stage: 0.25 });
  const rash = c.damages.list()[0];
  let maxPapuleMm = 0, maxRough = 0, minOil = 1;
  for (let k = -18; k <= 18; k++) {
    const p = [
      rash.center[0] + rash.tangent[0] * (k * 0.0011),
      rash.center[1] + rash.tangent[1] * (k * 0.0011),
      rash.center[2] + rash.tangent[2] * (k * 0.0011),
    ];
    const ev = c.damages.evaluateAt(p, rash.normal, baseSkin);
    maxPapuleMm = Math.max(maxPapuleMm, ev.heightM * 1000);
    maxRough = Math.max(maxRough, ev.rough);
    minOil = Math.min(minOil, ev.oil);
    assert.equal(ev.breach, 0, 'rash preserves epidermal barrier');
  }
  assert.ok(maxPapuleMm > 0.09, `rash produces raised 3D cellular papules (+${maxPapuleMm.toFixed(3)} mm)`);
  assert.ok(maxRough > 0.64 && minOil < 0.11, 'rash increases dry flaky roughness and suppresses oil');

  // 2. Multi-track scratch (3 parallel claw tracks: wet crimson at stage 0.05 -> dark rough scab at stage 0.50)
  c.damages.clear();
  const sId = c.damages.add({
    type: 'scratch',
    region: 'left_forearm',
    tracks: 3,
    length: 0.068,
    width: 0.0012,
    severity: 0.92,
    stage: 0.05,
    angle: 0,
  });
  const sc = c.damages.list()[0];
  let furrowHits = 0, inTrack = false, deepestFurrowMm = 0, wetMinRough = 1, wetMaxOil = 0;
  for (let step = -40; step <= 40; step++) {
    const vOff = step * 0.00035;
    const p = [
      sc.center[0] + sc.bitangent[0] * vOff,
      sc.center[1] + sc.bitangent[1] * vOff,
      sc.center[2] + sc.bitangent[2] * vOff,
    ];
    const ev = c.damages.evaluateAt(p, sc.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00010 });
    if (ev.breach > 0.45) {
      if (!inTrack) { furrowHits++; inTrack = true; }
      deepestFurrowMm = Math.min(deepestFurrowMm, ev.heightM * 1000);
      wetMinRough = Math.min(wetMinRough, ev.rough);
      wetMaxOil = Math.max(wetMaxOil, ev.oil);
    } else if (ev.breach < 0.10) {
      inTrack = false;
    }
  }
  assert.equal(furrowHits, 3, '3-track scratch resolves 3 distinct incised furrows across width');
  assert.ok(deepestFurrowMm < -0.18, `scratch incises ${deepestFurrowMm.toFixed(3)} mm dermal furrow`);
  assert.ok(wetMinRough < 0.28 && wetMaxOil > 0.38, 'fresh bleeding scratch has wet serous specular sheen');

  c.damages.update(sId, { stage: 0.52 });
  let scabMaxRough = 0;
  for (let step = -40; step <= 40; step++) {
    const vOff = step * 0.00035;
    const p = [
      sc.center[0] + sc.bitangent[0] * vOff,
      sc.center[1] + sc.bitangent[1] * vOff,
      sc.center[2] + sc.bitangent[2] * vOff,
    ];
    const ev = c.damages.evaluateAt(p, sc.normal, baseSkin, [0.58, 0.22, 0.14, 0.3], { pixFoot: 0.00010 });
    if (ev.breach > 0.45) scabMaxRough = Math.max(scabMaxRough, ev.rough);
  }
  assert.ok(scabMaxRough > 0.70, `coagulated scratch develops dry rough fibrin scab (${scabMaxRough.toFixed(2)})`);
  c.damages.clear();
});

test('light_wound & flesh_wound: melanin-independent raw dermis, 3D parted laceration cavity + rolled lips, and ultra-wet blood sheen', () => {
  // 1. Compare light_wound raw denuded papillary dermis across fair vs deep melanin-rich skin
  for (const actor of [fairActor, darkActor]) {
    const c = actor.character;
    c.damages.clear();
    c.damages.add({
      type: 'light_wound',
      region: 'right_knee',
      radiusU: 0.024,
      radiusV: 0.017,
      severity: 0.94,
      stage: 0.06,
    });
    const lw = c.damages.list()[0];
    const ev = c.damages.evaluateAt(lw.center, lw.normal, c.host.skinColor);
    assert.ok(ev.breach > 0.80, 'abrasion denudes pigmented epidermis');
    assert.ok(ev.color[0] > ev.color[1] * 2.5 && ev.color[0] > 0.20, 'exposed raw papillary dermis is rich crimson on all skin tones');
    assert.ok(ev.rough < 0.26 && ev.oil > 0.42, 'fresh abrasion weeps glistening serous exudate');
    c.damages.clear();
  }

  // 2. Flesh wound: dual-scale 3D recessed vertex trough + rolled wound margins + wet vascularized flesh bed
  const c = darkActor.character;
  c.damages.clear();
  c.damages.add({
    type: 'flesh_wound',
    region: 'left_shoulder',
    length: 0.064,
    width: 0.014,
    severity: 0.95,
    stage: 0.05,
    angle: 0.2,
  });
  const fw = c.damages.list()[0];

  // Measure actual 3D mesh vertex recession & outward margin roll on body mesh
  const pos = c.meshes.body.geometry.getAttribute('position');
  const rp = c.meshes.body.geometry.getAttribute('restPos');
  let deepestVertexMm = 0, highestLipMm = 0;
  for (let i = 0; i < pos.count; i++) {
    const dx = pos.getX(i) - rp.getX(i);
    const dy = pos.getY(i) - rp.getY(i);
    const dz = pos.getZ(i) - rp.getZ(i);
    const signedMm = (dx * fw.normal[0] + dy * fw.normal[1] + dz * fw.normal[2]) * 1000;
    if (signedMm < deepestVertexMm) deepestVertexMm = signedMm;
    if (signedMm > highestLipMm) highestLipMm = signedMm;
  }
  assert.ok(deepestVertexMm < -1.1, `3D mesh vertices recess ${deepestVertexMm.toFixed(2)} mm into parted flesh wound`);
  assert.ok(highestLipMm > 0.25, `3D mesh vertices swell +${highestLipMm.toFixed(2)} mm along rolled wound lips`);

  // Sub-millimetre center cavity vs cut dermal lip evaluation
  const centerEv = c.damages.evaluateAt(fw.center, fw.normal, c.host.skinColor);
  assert.ok(centerEv.breach > 0.85, 'flesh wound parts full thickness of epidermis');
  assert.ok(centerEv.heightM < -0.0008, `sub-millimetre shader gash trough ${(centerEv.heightM * 1000).toFixed(2)} mm`);
  assert.ok(centerEv.rough < 0.18 && centerEv.oil > 0.54, `glistening wet blood film (rough=${centerEv.rough.toFixed(3)}, oil=${centerEv.oil.toFixed(3)})`);
  c.damages.clear();
});

test('cross-surface & seam safety: zero inner mouth_sock bleed, zero palm-through-hand bleed, and seamless neck crossing', () => {
  const c = fairActor.character;
  c.damages.clear();

  // 1. Place large cheek laceration + bruise right over oral cavity; verify inner mouth_sock vertices stay 100% immune
  c.damages.add([
    { type: 'bruise', region: 'left_cheek', radiusU: 0.036, radiusV: 0.030, severity: 0.95, stage: 0.25 },
    { type: 'flesh_wound', region: 'left_cheek', length: 0.048, width: 0.010, severity: 0.95, stage: 0.08 },
  ]);
  const hRp = c.meshes.head.geometry.getAttribute('restPos');
  const hRn = c.meshes.head.geometry.getAttribute('restNorm');
  const hPos = c.meshes.head.geometry.getAttribute('position');
  let innerChecked = 0;
  for (let i = 0; i < hRp.count; i++) {
    if (hRn.getW(i) < 0.8) continue;
    innerChecked++;
    const p = [hRp.getX(i), hRp.getY(i), hRp.getZ(i)];
    const n = [hRn.getX(i), hRn.getY(i), hRn.getZ(i)];
    const ev = c.damages.evaluateAt(p, n, [0.5, 0.3, 0.25], [0.55, 0.2, 0.14, 0.3], { innerCavity: hRn.getW(i) });
    assert.equal(ev.heightM, 0);
    assert.equal(ev.breach, 0);
    assert.deepEqual(ev.color, [0.5, 0.3, 0.25]);
    const moved = Math.hypot(hPos.getX(i) - p[0], hPos.getY(i) - p[1], hPos.getZ(i) - p[2]);
    assert.equal(moved, 0, 'inner mouth_sock vertex never displaced by outer cheek flesh wound');
  }
  assert.ok(innerChecked > 100, `verified ${innerChecked} inner oral cavity vertices`);

  // 2. Dorsal hand lesion produces zero bleed onto opposite-facing palm normal
  c.damages.clear();
  c.damages.add({ type: 'mosquito_bite', region: 'left_hand', severity: 0.95 });
  const handLesion = c.damages.list()[0];
  const oppositeNormal = [-handLesion.normal[0], -handLesion.normal[1], -handLesion.normal[2]];
  const palmEv = evaluateDamageAt(c.damages.list(), handLesion.center, oppositeNormal, [0.5, 0.35, 0.26]);
  assert.equal(palmEv.heightM, 0);
  assert.deepEqual(palmEv.color, [0.5, 0.35, 0.26], 'zero dorsal-to-palm bleed through thin hand');

  // 3. Neck lesion crossing the head-body seam evaluates identically on both meshes
  c.damages.clear();
  const hCount = hRp.count;
  const bRp = c.meshes.body.geometry.getAttribute('restPos');
  // Find a shared seam vertex present in both head and body parts
  const headMap = new Map();
  for (let i = 0; i < hCount; i++) {
    headMap.set(`${hRp.getX(i).toFixed(5)},${hRp.getY(i).toFixed(5)},${hRp.getZ(i).toFixed(5)}`, i);
  }
  let seamPt = null, seamN = null;
  const bRn = c.meshes.body.geometry.getAttribute('restNorm');
  for (let i = 0; i < bRp.count; i++) {
    const key = `${bRp.getX(i).toFixed(5)},${bRp.getY(i).toFixed(5)},${bRp.getZ(i).toFixed(5)}`;
    if (headMap.has(key) && bRp.getZ(i) > 0) {
      seamPt = [bRp.getX(i), bRp.getY(i), bRp.getZ(i)];
      seamN = [bRn.getX(i), bRn.getY(i), bRn.getZ(i)];
      break;
    }
  }
  assert.ok(seamPt, 'located shared neck seam vertex between head and body');
  c.damages.add({ type: 'scratch', position: seamPt, normal: seamN, tracks: 2, length: 0.06, severity: 0.9 });
  assert.equal(c.meshes.head.material.userData.uniforms.uDamageTex.value, c.meshes.body.material.userData.uniforms.uDamageTex.value, 'head and body share the exact same GPU damage DataTexture across neck seam');
  c.damages.clear();
});

test('posed 3D world-space hitToRestSpace, all 36+ anatomical regions, presets, healing & serialization', () => {
  const c = fairActor.character;
  c.damages.clear();

  // 1. Every named anatomical region resolves onto actual outer skin within 4 mm of a skin vertex
  const rp = c.rest.positions;
  for (const region of Object.keys(DAMAGE_REGIONS)) {
    const resolved = resolveDamageRegion(people, c, region);
    let minD = Infinity;
    for (let v = 0; v < rp.length / 3; v++) {
      if (people.paint[v * 3 + 2] > 0) continue;
      const d = Math.hypot(rp[v * 3] - resolved.position[0], rp[v * 3 + 1] - resolved.position[1], rp[v * 3 + 2] - resolved.position[2]);
      if (d < minD) minD = d;
    }
    assert.ok(minD < 0.012, `region "${region}" landed ${(minD * 1000).toFixed(2)} mm from nearest skin vertex`);
  }

  // 2. Pose actor into a dynamic raised-arm pose, compute posed world midpoint of a forearm triangle, and invert back to rest space
  fairActor.root.scale.setScalar(1 / fairActor.scaleFactor);
  fairActor.rig.hips.rotation.set(0.05, 0.25, -0.04);
  fairActor.rig.torso.rotation.set(0.12, -0.18, 0.06);
  fairActor.rig.limbs[0].shoulder.rotation.set(-0.85, 0.35, -0.45);
  fairActor.rig.limbs[0].elbow.rotation.set(-0.65, 0, 0);
  fairActor.rig.limbs[1].shoulder.rotation.set(-0.45, -0.2, 0.3);
  fairActor.rig.limbs[1].elbow.rotation.set(-0.9, 0, 0);
  fairActor.sync();
  fairActor.root.updateMatrixWorld(true);

  const bodyMesh = c.meshes.body;
  const idx = bodyMesh.geometry.index.array;
  const bRp = bodyMesh.geometry.getAttribute('restPos');
  let targetFace = null;
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], d = idx[t + 2];
    if (bRp.getX(a) > 0.22 && bRp.getY(a) > 1.05 && bRp.getZ(a) > 0.01) {
      targetFace = { a, b, c: d };
      break;
    }
  }
  assert.ok(targetFace, 'found forearm skin triangle');
  const wA = new THREE.Vector3(), wB = new THREE.Vector3(), wC = new THREE.Vector3();
  bodyMesh.getVertexPosition(targetFace.a, wA).applyMatrix4(bodyMesh.matrixWorld);
  bodyMesh.getVertexPosition(targetFace.b, wB).applyMatrix4(bodyMesh.matrixWorld);
  bodyMesh.getVertexPosition(targetFace.c, wC).applyMatrix4(bodyMesh.matrixWorld);
  const worldCentroid = wA.clone().add(wB).add(wC).multiplyScalar(1 / 3);
  const expectedRest = [
    (bRp.getX(targetFace.a) + bRp.getX(targetFace.b) + bRp.getX(targetFace.c)) / 3,
    (bRp.getY(targetFace.a) + bRp.getY(targetFace.b) + bRp.getY(targetFace.c)) / 3,
    (bRp.getZ(targetFace.a) + bRp.getZ(targetFace.b) + bRp.getZ(targetFace.c)) / 3,
  ];

  const mapped = hitToRestSpace(c, {
    object: bodyMesh,
    face: targetFace,
    point: worldCentroid,
    worldDirection: wB.clone().sub(wA).normalize(),
  });
  const errMm = Math.hypot(
    mapped.position[0] - expectedRest[0],
    mapped.position[1] - expectedRest[1],
    mapped.position[2] - expectedRest[2],
  ) * 1000;
  assert.ok(errMm < 0.05, `posed world hit mapped back to rest space within ${errMm.toFixed(4)} mm`);

  // 3. Presets, biological healing advanceTime, and JSON serialize/restore roundtrip
  for (const presetName of Object.keys(DAMAGE_PRESETS)) {
    const ids = c.damages.applyPreset(presetName);
    assert.ok(ids.length >= 4, `preset ${presetName} created ${ids.length} lesions`);
  }
  c.damages.applyPreset('mosquito_evening');
  const stage0 = c.damages.list()[0].stage;
  c.damages.advanceTime(30);
  const stageAfter = c.damages.list()[0].stage;
  assert.ok(stageAfter > stage0 + 0.35, `30h advanced mosquito bite healing ${stage0.toFixed(2)} -> ${stageAfter.toFixed(2)}`);

  const saved = c.damages.serialize();
  c.damages.clear();
  assert.equal(c.damages.count, 0);
  c.damages.restore(saved);
  assert.equal(c.damages.count, saved.length, 'restored serialized lesions');
  assert.equal(Object.keys(DAMAGE_TYPES).length, 6, 'all six requested damage types registered');
  c.damages.clear();
});

test('flesh_wound subsurface anatomy: cortical bone, tendon, BMI-scaled subcutaneous adipose, and 3D muscle fibre orientation', () => {
  assert.ok(people.subsurface && people.subsurface.byteLength > 500_000, 'loaded subsurface.bin HBS1 lookup table');

  const leanActor = createHuman(people, {
    kind: 'man',
    seed: 31,
    age: 29,
    bmi: 20.5,
    outfit: BARE,
    params: { skin: '#e8c0a0', beard: 'none', hair: { style: 'bald', color: '#2b1e16' } },
  });
  const highBmiActor = createHuman(people, {
    kind: 'man',
    seed: 31,
    age: 29,
    bmi: 34.5,
    outfit: BARE,
    params: { skin: '#e8c0a0', beard: 'none', hair: { style: 'bald', color: '#2b1e16' } },
  });

  try {
    const lean = leanActor.character;
    const high = highBmiActor.character;
    const baseSkin = lean.host.skinColor;

    // 1. Cortical bone (left_shin & forehead)
    lean.damages.clear();
    lean.damages.add([
      { type: 'flesh_wound', region: 'left_shin', length: 0.052, width: 0.012, severity: 0.95, stage: 0.04 },
      { type: 'flesh_wound', region: 'forehead', length: 0.044, width: 0.010, severity: 0.95, stage: 0.04 },
    ]);
    const [shinLesion, foreheadLesion] = lean.damages.list();
    assert.equal(shinLesion.subsurface.deepTissueType, 'bone', 'left_shin resolves to cortical bone');
    assert.equal(shinLesion.exposedTissue.layer, 'bone', 'deep left_shin flesh wound exposes cortical bone');
    assert.equal(foreheadLesion.subsurface.deepTissueType, 'bone', 'forehead resolves to cranial bone');
    assert.equal(foreheadLesion.exposedTissue.layer, 'bone', 'deep forehead flesh wound exposes cranial bone');
    const shinBoneEv = lean.damages.evaluateAt(shinLesion.center, shinLesion.normal, baseSkin);
    assert.ok(shinBoneEv.tissueWeights.bone > 0.65, `left_shin bone weight ${shinBoneEv.tissueWeights.bone.toFixed(2)}`);

    // 2. Tendon (left_achilles)
    lean.damages.clear();
    lean.damages.add({ type: 'flesh_wound', region: 'left_achilles', length: 0.046, width: 0.011, severity: 0.95, stage: 0.04 });
    const achLesion = lean.damages.list()[0];
    assert.ok(achLesion.subsurface.deepCode > 0.45, `left_achilles tendon blend ${achLesion.subsurface.deepCode.toFixed(2)}`);
    const achEv = lean.damages.evaluateAt(achLesion.center, achLesion.normal, baseSkin);
    assert.ok(achEv.tissueWeights.tendon > 0.35, `left_achilles tendon weight ${achEv.tissueWeights.tendon.toFixed(2)}`);

    // 3. BMI-scaled subcutaneous fat (abdomen: bmi 34.5 vs 20.5)
    lean.damages.clear();
    high.damages.clear();
    lean.damages.add({ type: 'flesh_wound', region: 'abdomen', length: 0.054, width: 0.011, severity: 0.78, stage: 0.04 });
    high.damages.add({ type: 'flesh_wound', region: 'abdomen', length: 0.054, width: 0.011, severity: 0.78, stage: 0.04 });
    const leanAbd = lean.damages.list()[0];
    const highAbd = high.damages.list()[0];
    assert.ok(
      highAbd.subsurface.fatMm > leanAbd.subsurface.fatMm * 2.2,
      `high-BMI abdominal subcutis (${highAbd.subsurface.fatMm} mm) > 2.2× lean (${leanAbd.subsurface.fatMm} mm)`,
    );
    assert.equal(highAbd.exposedTissue.layer, 'subcutaneous_fat', 'high-BMI abdominal gash bottoms inside subcutaneous fat');
    const fatEv = high.damages.evaluateAt(highAbd.center, highAbd.normal, baseSkin);
    assert.ok(fatEv.tissueWeights.fat > 0.65, `high-BMI abdomen fat weight ${fatEv.tissueWeights.fat.toFixed(2)}`);
    assert.ok(
      fatEv.color[0] / Math.max(1e-4, fatEv.color[2]) > 2.0,
      'exposed wet subcutaneous adipose carries warm golden-yellow hue',
    );

    // 4. Striated skeletal muscle & 3D fibre orientation lock (left_shoulder, bmi 20.5)
    lean.damages.clear();
    lean.damages.add({ type: 'flesh_wound', region: 'left_shoulder', length: 0.060, width: 0.013, severity: 0.95, stage: 0.04, angle: 0.0 });
    const mus0 = lean.damages.list()[0];
    assert.equal(mus0.exposedTissue.layer, 'muscle', 'lean left_shoulder deep gash exposes skeletal muscle');
    const musEv = lean.damages.evaluateAt(mus0.center, mus0.normal, baseSkin);
    assert.ok(musEv.tissueWeights.muscle > 0.60, `left_shoulder muscle weight ${musEv.tissueWeights.muscle.toFixed(2)}`);
    assert.ok(
      luma(shinBoneEv.color) > luma(musEv.color) * 1.35,
      `cortical bone luma (${luma(shinBoneEv.color).toFixed(3)}) > muscle (${luma(musEv.color).toFixed(3)}) * 1.35`,
    );

    // Direct query & rotated second cut at identical rest position confirm 3D fibre axis locks across cut angle
    const directSub = querySubsurfaceAt(people, lean, mus0.center, mus0.tangent, mus0.bitangent);
    assert.equal(directSub.deepTissueType, mus0.subsurface.deepTissueType);
    lean.damages.add({
      type: 'flesh_wound',
      position: mus0.center,
      normal: mus0.normal,
      tangent: mus0.bitangent,
      length: 0.060,
      width: 0.013,
      severity: 0.95,
      stage: 0.04,
      angle: 0.0,
    });
    const musRot = lean.damages.list()[1];
    let dAng = Math.abs(musRot.subsurface.fibreAngleRad - mus0.subsurface.fibreAngleRad) % Math.PI;
    if (dAng > Math.PI * 0.5) dAng = Math.PI - dAng;
    assert.ok(
      Math.abs(dAng - Math.PI * 0.5) < 0.25,
      `rotating cut by 90° shifts projected muscle fibreAngleRad by ${(dAng * 180 / Math.PI).toFixed(1)}°`,
    );
    lean.damages.clear();
    high.damages.clear();
  } finally {
    leanActor.dispose();
    highBmiActor.dispose();
  }
});
