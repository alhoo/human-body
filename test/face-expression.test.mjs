// node --test experiments/human-body/face-expression.test.mjs
// Quantitative verification of the anatomical FACS facial expression rig, dental arches,
// inner oral-cavity shading, cornea-safe spherical blinks, 3D lash/brow lockstep, and the
// 15-second musical dance performance score.

import test from 'node:test';
import assert from 'node:assert/strict';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { danceExpressionAt } from '../demo/dance/expression.js';
import { WHO } from '../demo/dance/choreography.js';

const none = { type: 'none' };
const actor = createHuman(people, {
  ...WHO,
  outfit: { top: none, bottom: none, shoes: none },
  params: {
    skin: '#c88f68',
    face: { petiteChin: true },
    hair: { style: 'bald', color: '#88674a' }, // bald skips 30k scalp hair build for fast unit testing
    lipTint: '#a14b48',
    eyes: '#442817',
  },
});
const c = actor.character;
const P0 = new Float32Array(c.rest.positions);

// Build headFrom mapping identical to dance/page.js
const same = new Map();
for (let v = 0; v < P0.length / 3; v++) {
  same.set(`${Math.fround(P0[v * 3])},${Math.fround(P0[v * 3 + 1])},${Math.fround(P0[v * 3 + 2])}`, v);
}
const headPosArr = c.meshes.head.geometry.getAttribute('position').array;
const headFrom = Int32Array.from(
  { length: headPosArr.length / 3 },
  (_, i) => same.get(`${headPosArr[i * 3]},${headPosArr[i * 3 + 1]},${headPosArr[i * 3 + 2]}`) ?? -1,
);
const headColorBefore = new Float32Array(c.meshes.head.geometry.getAttribute('color').array);
const face = createFaceExpression(people, c, P0, { headMesh: c.meshes.head, headFrom });

test('oral cavity & dental arches: inner mouth_sock shaded dark with zero outer-face bleed, scalloped upper & lower teeth built', () => {
  assert.ok(c.meshes.teeth?.isSkinnedMesh, 'teeth SkinnedMesh attached to character');
  assert.ok(c.meshes.teeth.geometry.index.count / 3 > 1200, 'upper + lower dental arches & lingual backdrop built');

  // Build exact +Z outer-surface occlusion check across all skin triangles
  const F = people.faces, paint = people.paint;
  const frontTris = [];
  for (let t = 0; t < F.length; t += 3) {
    const a = F[t], b = F[t + 1], d = F[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[d * 3 + 2] > 0) continue;
    if (P0[a * 3 + 1] < 1.48) continue;
    frontTris.push([
      P0[a * 3], P0[a * 3 + 1], P0[a * 3 + 2],
      P0[b * 3], P0[b * 3 + 1], P0[b * 3 + 2],
      P0[d * 3], P0[d * 3 + 1], P0[d * 3 + 2],
    ]);
  }
  const maxZAt = (x, y) => {
    let best = -9;
    for (const tr of frontTris) {
      const det = (tr[3] - tr[0]) * (tr[7] - tr[1]) - (tr[6] - tr[0]) * (tr[4] - tr[1]);
      if (Math.abs(det) < 1e-12) continue;
      const u = ((x - tr[0]) * (tr[7] - tr[1]) - (tr[6] - tr[0]) * (y - tr[1])) / det;
      if (u < -1e-5) continue;
      const v = ((tr[3] - tr[0]) * (y - tr[1]) - (x - tr[0]) * (tr[4] - tr[1])) / det;
      if (v < -1e-5 || u + v > 1 + 1e-5) continue;
      best = Math.max(best, tr[2] + u * (tr[5] - tr[2]) + v * (tr[8] - tr[2]));
    }
    return best;
  };

  const headCol = c.meshes.head.geometry.getAttribute('color').array;
  let outerChanged = 0, innerDarkened = 0;
  for (let hi = 0; hi < headFrom.length; hi++) {
    const bv = headFrom[hi];
    const dCol = Math.abs(headCol[hi * 3] - headColorBefore[hi * 3])
      + Math.abs(headCol[hi * 3 + 1] - headColorBefore[hi * 3 + 1])
      + Math.abs(headCol[hi * 3 + 2] - headColorBefore[hi * 3 + 2]);
    if (dCol <= 1e-6) continue;
    const x = P0[bv * 3], y = P0[bv * 3 + 1], z = P0[bv * 3 + 2];
    const behind = maxZAt(x, y) - z;
    if (behind < 0.0018) outerChanged++;
    if (headCol[hi * 3] < 0.04 && headColorBefore[hi * 3] > 0.15) innerDarkened++;
  }
  assert.equal(outerChanged, 0, 'zero oral-cavity shading bleed onto any unoccluded outer face vertex');
  assert.ok(innerDarkened > 120, `shaded ${innerDarkened} interior mouth_sock vertices into deep oral occlusion`);
});

test('FACS smile, TMJ jaw opening, and asymmetric smirk: clean lip separation, lower-arch rotation, and no inner-sock poke-through', () => {
  const out = new Float32Array(P0.length);

  // 1. Neutral zero weights reproduce rest skin identically
  face.apply({}, out);
  let maxZeroDiff = 0;
  for (let i = 0; i < P0.length; i++) maxZeroDiff = Math.max(maxZeroDiff, Math.abs(out[i] - P0[i]));
  assert.ok(maxZeroDiff < 1e-6, `neutral apply() preserves rest skin (${maxZeroDiff})`);

  // 2. Duchenne smile + parted jaw
  const teethPos = c.meshes.teeth.geometry.getAttribute('position');
  const upperIncisorY0 = teethPos.getY(30);
  const lowerIncisorY0 = teethPos.getY(face.teeth.lowerStart + 30);

  face.apply({ smileL: 0.82, smileR: 0.82, jawOpen: 0.18, lipPart: 0.45 }, out);

  // Upper teeth stay fixed on maxilla; lower teeth rotate down & back around TMJ
  assert.ok(Math.abs(teethPos.getY(30) - upperIncisorY0) < 1e-6, 'upper maxillary teeth stay anchored to skull');
  const lowerDropMm = (lowerIncisorY0 - teethPos.getY(face.teeth.lowerStart + 30)) * 1000;
  assert.ok(lowerDropMm > 3.2 && lowerDropMm < 6.5, `lower mandibular teeth drop ${lowerDropMm.toFixed(2)} mm around TMJ`);

  // Mouth corners pull outward (+|X|), upward (+Y), and wrap backward (-Z)
  let cornerDx = 0, cornerDy = 0, cornerDz = 0, cn = 0;
  let midUpY = 0, upN = 0, midLoY = 0, loN = 0;
  for (const v of people.rig.lips) {
    const dx0 = P0[v * 3] - face.mouthMidX;
    if (dx0 > 0.016) {
      cornerDx += out[v * 3] - P0[v * 3];
      cornerDy += out[v * 3 + 1] - P0[v * 3 + 1];
      cornerDz += out[v * 3 + 2] - P0[v * 3 + 2];
      cn++;
    }
    if (Math.abs(dx0) < 0.004) {
      if (P0[v * 3 + 1] > face.mouthY + 0.003) { midUpY += out[v * 3 + 1] - P0[v * 3 + 1]; upN++; }
      if (P0[v * 3 + 1] < face.mouthY - 0.003) { midLoY += out[v * 3 + 1] - P0[v * 3 + 1]; loN++; }
    }
  }
  assert.ok(cn > 3 && upN > 2 && loN > 2);
  assert.ok((cornerDx / cn) * 1000 > 2.4, `left corner widens +${((cornerDx / cn) * 1000).toFixed(2)} mm`);
  assert.ok((cornerDy / cn) * 1000 > 3.2, `left corner lifts +${((cornerDy / cn) * 1000).toFixed(2)} mm`);
  assert.ok((cornerDz / cn) * 1000 < -2.0, `left corner wraps ${((cornerDz / cn) * 1000).toFixed(2)} mm around cheek`);
  const lipPartGapMm = ((midUpY / upN) - (midLoY / loN)) * 1000;
  assert.ok(lipPartGapMm > 4.2 && lipPartGapMm < 11.0, `lips part cleanly by ${lipPartGapMm.toFixed(2)} mm`);

  // 3. Asymmetric sassy smirk + dimpler + jawSide: verify inner dark cavity vertices stay behind outer cheek/chin skin
  face.apply({ smileL: 0.78, smileR: 0.36, dimplerL: 0.45, jawOpen: 0.08, jawSide: 0.14, lipPart: 0.30 }, out);
  const headCol = c.meshes.head.geometry.getAttribute('color').array;
  let pokeThrough = 0;
  for (let hi = 0; hi < headFrom.length; hi++) {
    if (headCol[hi * 3] > 0.04 || headColorBefore[hi * 3] < 0.15) continue; // only dark inner mouth_sock verts
    const bv = headFrom[hi];
    const ix = out[bv * 3], iy = out[bv * 3 + 1], iz = out[bv * 3 + 2];
    if (iy > face.mouthY - 0.004 && iy < face.mouthY + 0.004 && Math.abs(ix - face.mouthMidX) < face.mouthHalfW * 0.92) continue; // open mouth aperture
    // Find nearest outer-skin vertex in (x, y) within 3.5 mm and verify outer skin sits in front (+Z)
    let maxOuterZ = -9;
    for (let hj = 0; hj < headFrom.length; hj++) {
      if (headCol[hj * 3] < 0.08) continue;
      const ov = headFrom[hj];
      if (Math.hypot(out[ov * 3] - ix, out[ov * 3 + 1] - iy) < 0.0038) {
        maxOuterZ = Math.max(maxOuterZ, out[ov * 3 + 2]);
      }
    }
    if (maxOuterZ > -1 && iz > maxOuterZ + 0.0004) pokeThrough++;
  }
  assert.equal(pokeThrough, 0, 'zero inner mouth_sock vertices poke through outer cheek or chin skin');

  // 4. Verify teeth & lingual curtain never poke through outer cheek/chin skin across the dance (including t = 4.9s smirk)
  for (const tSample of [0.2, 2.0, 4.9, 6.88, 11.8]) {
    face.apply(danceExpressionAt(tSample), out);
    const tp = c.meshes.teeth.geometry.getAttribute('position');
    let teethPoke = 0;
    for (let ti = 0; ti < tp.count; ti++) {
      const tx = tp.getX(ti), ty = tp.getY(ti), tz = tp.getZ(ti);
      // Skip teeth visible inside the central parted lip opening
      if (Math.abs(tx - face.mouthMidX) < face.mouthHalfW * 0.90 && ty > face.mouthY - 0.0055 && ty < face.mouthY + 0.0050) continue;
      let maxSkinZ = -9;
      for (let hj = 0; hj < headFrom.length; hj++) {
        if (headCol[hj * 3] < 0.08) continue;
        const ov = headFrom[hj];
        if (Math.hypot(out[ov * 3] - tx, out[ov * 3 + 1] - ty) < 0.0040) {
          maxSkinZ = Math.max(maxSkinZ, out[ov * 3 + 2]);
        }
      }
      if (maxSkinZ > -1 && tz > maxSkinZ - 0.0003) teethPoke++;
    }
    assert.equal(teethPoke, 0, `zero teeth/curtain vertices poke through outer cheek/chin at t=${tSample}s`);
  }
});

test('eyelids, lashes & brows: spherical cornea-safe blink, vertical lid-gaze coupling, and rigid-length 3D brow lift', () => {
  const out = new Float32Array(P0.length);
  const apL = c.eyeApertures.find((e) => e.side > 0);
  const sc = apL.sphereCenter;

  const lashesPos = c.meshes.lashes.geometry.getAttribute('position');
  const browsPos = c.meshes.brows.geometry.getAttribute('position');
  face.apply({}, out);
  const lashRestY = Float32Array.from({ length: lashesPos.count }, (_, i) => lashesPos.getY(i));
  const browRest = new Float32Array(browsPos.array);

  // 1. Full blink: upper lid descends around convex cornea without clipping inside eyeball radius
  face.apply({ blinkL: 1.0, blinkR: 1.0 }, out);
  let minCentralLidRadius = 9, lashDropMaxMm = 0;
  for (let v = 0; v < out.length / 3; v++) {
    if (people.paint[v * 3 + 2] > 0) continue;
    if (Math.abs(P0[v * 3] - apL.center[0]) < 0.005 && P0[v * 3 + 1] > apL.center[1] && P0[v * 3 + 1] < apL.center[1] + 0.006 && P0[v * 3 + 2] > apL.frontZ - 0.001) {
      const r = Math.hypot(out[v * 3] - sc[0], out[v * 3 + 1] - sc[1], out[v * 3 + 2] - sc[2]);
      minCentralLidRadius = Math.min(minCentralLidRadius, r);
    }
  }
  for (let i = 0; i < lashesPos.count; i++) {
    lashDropMaxMm = Math.max(lashDropMaxMm, (lashRestY[i] - lashesPos.getY(i)) * 1000);
  }
  assert.ok(minCentralLidRadius > apL.radius + 0.0010, `closed eyelid clears eyeball sphere by +${((minCentralLidRadius - apL.radius) * 1000).toFixed(2)} mm`);
  assert.ok(lashDropMaxMm > 5.0, `3D upper eyelashes sweep downward by ${lashDropMaxMm.toFixed(2)} mm on blink`);

  // 2. Vertical lid-gaze coupling: looking down lowers upper lid compared to looking up
  const outUp = new Float32Array(P0.length), outDn = new Float32Array(P0.length);
  face.apply({ gazePitch: 0.08 }, outUp);
  face.apply({ gazePitch: -0.16 }, outDn);
  let lidTrackSum = 0, lidN = 0;
  for (let v = 0; v < P0.length / 3; v++) {
    if (people.paint[v * 3 + 2] > 0) continue;
    if (Math.abs(P0[v * 3] - apL.center[0]) < 0.004 && Math.abs(P0[v * 3 + 1] - apL.upper[apL.upper.length >> 1][1]) < 0.0015 && P0[v * 3 + 2] > apL.frontZ - 0.001) {
      lidTrackSum += outUp[v * 3 + 1] - outDn[v * 3 + 1];
      lidN++;
    }
  }
  assert.ok(lidN > 0 && (lidTrackSum / lidN) * 1000 > 1.5, `upper eyelid tracks vertical gaze by ${((lidTrackSum / lidN) * 1000).toFixed(2)} mm`);

  // 3. 3D Eyebrow lift preserves individual hair length (root-anchored, zero rubber stretching)
  face.apply({ innerBrowL: 0.8, outerBrowL: 0.9 }, out);
  let maxBrowLiftMm = 0;
  for (let i = 0; i < browsPos.count; i++) {
    if (browRest[i * 3] > 0) {
      maxBrowLiftMm = Math.max(maxBrowLiftMm, (browsPos.getY(i) - browRest[i * 3 + 1]) * 1000);
    }
  }
  assert.ok(maxBrowLiftMm > 4.2, `3D left eyebrow hairs lift +${maxBrowLiftMm.toFixed(2)} mm`);
  const idx = c.meshes.brows.geometry.index.array;
  let maxSegLenDelta = 0;
  for (let t = 0; t < idx.length; t += 6) {
    const a = idx[t], b = idx[t + 2];
    const d0 = Math.hypot(browRest[b * 3] - browRest[a * 3], browRest[b * 3 + 1] - browRest[a * 3 + 1], browRest[b * 3 + 2] - browRest[a * 3 + 2]);
    const d1 = Math.hypot(browsPos.getX(b) - browsPos.getX(a), browsPos.getY(b) - browsPos.getY(a), browsPos.getZ(b) - browsPos.getZ(a));
    maxSegLenDelta = Math.max(maxSegLenDelta, Math.abs(d1 - d0));
  }
  assert.ok(maxSegLenDelta < 1e-6, 'individual 3D eyebrow hair segments preserve exact rest length');
});

test('15-second dance facial performance: occasional eye contact, bashful shy-outs, coy peek & seamless loop', () => {
  const e0 = danceExpressionAt(0.0);
  const eEnd = danceExpressionAt(14.9999);
  for (const k of ['smileL', 'smileR', 'jawOpen', 'lipPart', 'outerBrowL', 'headRoll', 'headPitch', 'eyeContact', 'shyYaw', 'shyPitch', 'blush']) {
    assert.ok(Math.abs(e0[k] - eEnd[k]) < 1e-3, `${k} loops seamlessly across 15s boundary (${e0[k]} vs ${eEnd[k]})`);
  }

  // Verify eye contact is occasional (~35..58% of the 15s dance), never constant staring
  let contactSum = 0;
  const N = 300;
  for (let i = 0; i < N; i++) contactSum += danceExpressionAt((i / N) * 15).eyeContact;
  const contactShare = contactSum / N;
  assert.ok(contactShare > 0.34 && contactShare < 0.58, `occasional eye contact duty cycle ${(contactShare * 100).toFixed(1)}%`);

  const openContact = danceExpressionAt(0.35);
  const shy1 = danceExpressionAt(1.55);
  const coyPeek = danceExpressionAt(2.28);
  const shimmyContact = danceExpressionAt(2.90);
  const shy2 = danceExpressionAt(4.35);
  const freezeContact = danceExpressionAt(6.84);
  const postFreezeShy = danceExpressionAt(8.10);
  const postDanceShy = danceExpressionAt(14.15);
  const whipBlink = danceExpressionAt(4.623);

  // Direct eye-contact moments
  assert.ok(openContact.eyeContact > 0.92, 'opening stance makes warm eye contact');
  assert.ok(shimmyContact.eyeContact > 0.92 && shimmyContact.jawOpen > 0.08, 'mid-shimmy reconnects with open Duchenne smile');
  assert.ok(freezeContact.eyeContact > 0.95 && freezeContact.outerBrowL > 0.78 && freezeContact.smileL > 0.78, 'freezePose holds beaming eye contact with eyebrow flash');

  // Bashful shy-out episodes: eyes break away downward & aside, lips tuck softer/closed, inner brow & blush warm up
  for (const [label, s, dir] of [['shy1', shy1, -1], ['shy2', shy2, 1], ['postFreezeShy', postFreezeShy, -1], ['postDanceShy', postDanceShy, 1]]) {
    assert.ok(s.eyeContact < 0.08 && s.shyAmount > 0.92, `${label} breaks eye contact (${s.eyeContact.toFixed(3)})`);
    assert.ok(Math.sign(s.shyYaw) === dir && Math.abs(s.shyYaw) > 0.20, `${label} averts gaze horizontally (${s.shyYaw.toFixed(3)} rad)`);
    assert.ok(s.shyPitch < -0.12, `${label} drops gaze bashfully downward (${s.shyPitch.toFixed(3)} rad)`);
    assert.ok(s.blush > 0.65, `${label} warms malar cheek blush (${s.blush.toFixed(2)})`);
  }
  assert.ok(postFreezeShy.jawOpen < freezeContact.jawOpen * 0.40 && postFreezeShy.lipPart < freezeContact.lipPart * 0.45, 'shying out of freezePose tucks open grin into a demure closed-lip smile');
  assert.ok(postFreezeShy.headPitch > freezeContact.headPitch + 0.03, 'shying out dips chin bashfully downward');

  // Coy peek-back: eyes re-engage camera (~2.28s) slightly before head/chin finish untucking
  assert.ok(coyPeek.eyeContact > 0.85 && coyPeek.headPitch > shimmyContact.headPitch + 0.012, 'eyes lead head on coy upward peek through lashes');
  assert.ok(whipBlink.blinkL > 0.95, `hair-whip blink closes completely (${whipBlink.blinkL.toFixed(3)})`);
});
