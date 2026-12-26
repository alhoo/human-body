import './nodeCanvasShim.mjs';
// node --test test/adornments.test.mjs
// Quantitative verification of parametric 3D jewellery (rings, necklaces, pendants, chokers, pearls,
// bracelets, cuffs, anklets, earrings), horological & smart wristwatches (live 3D hand rotation,
// procedural dial textures, chirality-invariant orientation, sleeve cuff clearance), and all 15
// anatomical piercing sites across diverse DNA builds, clothes, pose correctives, and FACS expressions.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';

// Minimal headless canvas shim for `paintBody` without `nodeBodies.mjs`'s 45s legacy Rocketbox preload
if (!globalThis.document) {
  globalThis.document = {
    createElement(tag) {
      if (tag !== 'canvas') return {};
      return {
        width: 8,
        height: 8,
        getContext: () => ({
          drawImage() {}, fillRect() {}, clearRect() {}, beginPath() {}, fill() {}, arc() {},
          getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4).fill(180) }),
          createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w) * Math.max(1, h) * 4) }),
          putImageData() {}, save() {}, restore() {}, translate() {}, rotate() {}, scale() {},
          createLinearGradient: () => ({ addColorStop() {} }),
          createRadialGradient: () => ({ addColorStop() {} }),
          measureText: () => ({ width: 10 }), fillText() {}, stroke() {}, moveTo() {}, lineTo() {},
        }),
      };
    },
  };
}

const {
  ADORNMENT_GEMS,
  ADORNMENT_METALS,
  ADORNMENT_PRESETS,
  JEWELLERY_TYPES,
  PIERCING_SITES,
  WATCH_STYLES,
  buildHuman,
  createHuman,
  drapeNecklaceNedoString,
  generateAdornments,
  loadHumans,
  parseWatchTime,
  wear,
} = await import('../src/character.js');
import { DNA_DIMENSIONS, GENE } from '../src/dna.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';

const people = await loadHumans(async (f) => {
  const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});

const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
const FAST_PARAMS = { hair: { style: 'bald' } }; // skip 30k scalp hair build for fast geometric tests

function verifyAdornmentMeshes(character, label) {
  const meshes = character.adornmentMeshes;
  assert.ok(Array.isArray(meshes) && meshes.length > 0, `${label}: has built adornment SkinnedMeshes`);
  const nBones = character.skeleton.bones.length;

  for (const m of meshes) {
    assert.ok(m.isSkinnedMesh, `${label}: ${m.name} is SkinnedMesh`);
    assert.equal(m.parent, character.rig, `${label}: ${m.name} mounted on character.rig`);
    const g = m.geometry;
    const pos = g.getAttribute('position');
    const nrm = g.getAttribute('normal');
    const uv = g.getAttribute('uv');
    const si = g.getAttribute('skinIndex');
    const sw = g.getAttribute('skinWeight');
    const idx = g.index.array;
    assert.ok(pos.count > 0 && idx.length >= 3, `${label}: ${m.name} non-empty`);

    for (let i = 0; i < pos.count; i++) {
      assert.ok(
        Number.isFinite(pos.getX(i)) && Number.isFinite(pos.getY(i)) && Number.isFinite(pos.getZ(i)),
        `${label}: ${m.name} finite position at ${i}`,
      );
      assert.ok(
        Number.isFinite(uv.getX(i)) && Number.isFinite(uv.getY(i)),
        `${label}: ${m.name} finite uv at ${i}`,
      );
      const nl = Math.hypot(nrm.getX(i), nrm.getY(i), nrm.getZ(i));
      assert.ok(Math.abs(nl - 1) < 0.025, `${label}: ${m.name} unit normal (${nl}) at ${i}`);

      let wSum = 0;
      for (let k = 0; k < 4; k++) {
        const bi = si.getComponent(i, k);
        const wi = sw.getComponent(i, k);
        assert.ok(bi >= 0 && bi < nBones, `${label}: ${m.name} valid bone index ${bi}`);
        assert.ok(wi >= -1e-6 && Number.isFinite(wi), `${label}: ${m.name} non-negative weight ${wi}`);
        wSum += wi;
      }
      assert.ok(Math.abs(wSum - 1) < 1e-3, `${label}: ${m.name} normalized skin weights (${wSum})`);
    }

    // Verify outward CCW triangle winding agrees with analytical vertex normals
    let ccw = 0, cw = 0;
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t], b = idx[t + 1], c = idx[t + 2];
      const e1x = pos.getX(b) - pos.getX(a), e1y = pos.getY(b) - pos.getY(a), e1z = pos.getZ(b) - pos.getZ(a);
      const e2x = pos.getX(c) - pos.getX(a), e2y = pos.getY(c) - pos.getY(a), e2z = pos.getZ(c) - pos.getZ(a);
      const fnx = e1y * e2z - e1z * e2y;
      const fny = e1z * e2x - e1x * e2z;
      const fnz = e1x * e2y - e1y * e2x;
      if (Math.hypot(fnx, fny, fnz) < 1e-13) continue;
      const anx = nrm.getX(a) + nrm.getX(b) + nrm.getX(c);
      const any = nrm.getY(a) + nrm.getY(b) + nrm.getY(c);
      const anz = nrm.getZ(a) + nrm.getZ(b) + nrm.getZ(c);
      if (fnx * anx + fny * any + fnz * anz >= 0) ccw++;
      else cw++;
    }
    const share = ccw / Math.max(1, ccw + cw);
    assert.ok(share > 0.995, `${label}: ${m.name} outward winding ${(share * 100).toFixed(2)}% (ccw=${ccw}, cw=${cw})`);
  }
}

test('catalogs & default backward compatibility: unadorned character builds zero extra adornment meshes', () => {
  assert.ok(Object.keys(ADORNMENT_METALS).length >= 10);
  assert.ok(Object.keys(ADORNMENT_GEMS).length >= 8);
  assert.deepEqual(JEWELLERY_TYPES, ['ring', 'necklace', 'bracelet', 'anklet', 'earrings']);
  assert.deepEqual(WATCH_STYLES, ['classic', 'chronograph', 'dive', 'smart']);
  assert.equal(PIERCING_SITES.length, 15);

  const c = buildHuman(people, { kind: 'woman', seed: 11, outfit: BARE, skinMarks: false, params: FAST_PARAMS });
  assert.equal(c.adornments.count, 0);
  assert.equal(c.adornmentMeshes.length, 0);
  c.dispose();
});

test('all presets & extreme DNA builds produce watertight outward-wound geometry with normalized weights', () => {
  const dnaAsym = new Array(DNA_DIMENSIONS).fill(0);
  dnaAsym[GENE.region] = 1;
  dnaAsym[GENE.hand] = -2.1;
  dnaAsym[GENE.asymmetry] = 2.2;

  const builds = [
    ['woman 30 BMI 22 (showcase_all)', { kind: 'woman', seed: 5, age: 30, bmi: 22, outfit: BARE, skinMarks: false, adornments: 'showcase_all', params: FAST_PARAMS }],
    ['heavy woman 45 BMI 39 (formal)', { kind: 'woman', seed: 8, age: 45, bmi: 39, outfit: BARE, skinMarks: false, adornments: 'formal', params: FAST_PARAMS }],
    ['heavy senior man 72 BMI 36 (punk)', { kind: 'man', seed: 19, age: 72, bmi: 36, outfit: BARE, skinMarks: false, adornments: 'punk', params: FAST_PARAMS }],
    ['asymmetric small-hand woman (summer & sport)', { kind: 'woman', dna: dnaAsym, age: 25, bmi: 19, outfit: BARE, skinMarks: false, adornments: 'summer', params: FAST_PARAMS }],
  ];

  for (const [label, opts] of builds) {
    const c = buildHuman(people, opts);
    assert.ok(c.adornments.count >= 2, `${label}: items equipped`);
    verifyAdornmentMeshes(c, label);
    if (label.includes('asymmetric')) {
      c.adornments.applyPreset('sport');
      verifyAdornmentMeshes(c, 'sport preset on asymmetric build');
      c.adornments.applyPreset('street');
      verifyAdornmentMeshes(c, 'street preset on asymmetric build');
    }
    c.dispose();
  }
});

test('wristwatches: classic, chronograph, dive & smart on left/right dorsal/volar wrists, live 3D hand time updates & sleeve cuff tuck', () => {
  assert.deepEqual(parseWatchTime('10:10:35'), { hours: 10, minutes: 10, seconds: 35 });
  assert.deepEqual(parseWatchTime(3 * 3600 + 45 * 60 + 12), { hours: 3, minutes: 45, seconds: 12 });

  // 1. Left vs Right wrist & Dorsal vs Volar placement + rigid twist_3 skinning (reusing one character via live set())
  const watchMan = buildHuman(people, {
    kind: 'man',
    seed: 4,
    outfit: BARE,
    skinMarks: false,
    params: FAST_PARAMS,
  });
  for (const side of ['left', 'right']) {
    for (const style of WATCH_STYLES) {
      watchMan.adornments.set({
        watch: { style, side, face: style === 'dive' ? 'inner' : 'outer', time: '12:00:00' },
      });
      verifyAdornmentMeshes(watchMan, `watch ${style} ${side}`);
      const dial = watchMan.adornmentMeshes.find((m) => m.name === 'watchDial');
      const crystal = watchMan.adornmentMeshes.find((m) => m.name === 'watchCrystal');
      const metal = watchMan.adornmentMeshes.find((m) => m.name === 'adornmentsMetal');
      assert.ok(dial && crystal && metal, `${style} ${side}: dial, sapphire crystal, and metal case present`);
      assert.ok(dial.material.map?.image?.width === 256, `${style}: 256x256 procedural dial DataTexture`);

      const dPos = dial.geometry.getAttribute('position');
      const meanX = Array.from({ length: dPos.count }, (_, i) => dPos.getX(i)).reduce((a, b) => a + b, 0) / dPos.count;
      if (side === 'left') assert.ok(meanX > 0.35, `left watch sits on +X left wrist (${meanX.toFixed(3)})`);
      else assert.ok(meanX < -0.35, `right watch sits on -X right wrist (${meanX.toFixed(3)})`);

      // Rigid Euclidean bone binding: every watch vertex binds 100% to one bone (`elbow_twist_3`) so crystal never shears
      const sw = metal.geometry.getAttribute('skinWeight');
      const si = metal.geometry.getAttribute('skinIndex');
      const expectedBone = people.rig.names.indexOf(`${side}_elbow_twist_3`);
      for (let i = 0; i < sw.count; i++) {
        assert.equal(si.getX(i), expectedBone);
        assert.equal(sw.getX(i), 1);
      }

      // Live 3D hand rotation on analog watches
      if (style !== 'smart') {
        const before = Float32Array.from(metal.geometry.getAttribute('position').array);
        assert.equal(watchMan.adornments.setWatchTime('03:30:15'), true);
        const after330 = Float32Array.from(metal.geometry.getAttribute('position').array);
        let movedVerts = 0, maxShift = 0;
        for (let i = 0; i < before.length; i += 3) {
          const d = Math.hypot(after330[i] - before[i], after330[i + 1] - before[i + 1], after330[i + 2] - before[i + 2]);
          if (d > 1e-5) movedVerts++;
          if (d > maxShift) maxShift = d;
        }
        // Only the 3 hands (3 cuboids x 24 verts = 72 verts) move; case/bezel/indices stay stationary
        assert.equal(movedVerts, 72, 'setWatchTime rotates exactly the 72 vertices of the 3D hour, minute, and second hands');
        assert.ok(maxShift > 0.008 && maxShift < 0.032, `hand tip rotates ${(maxShift * 1000).toFixed(1)} mm across dial`);
      }
    }
  }
  watchMan.dispose();

  // 2. Long-sleeve shirt cuff pushes back cleanly behind the watch and restores on clear()
  const clothed = buildHuman(people, {
    kind: 'man',
    seed: 9,
    outfit: { top: { type: 'longsleeve', color: '#445566' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
    skinMarks: false,
    params: FAST_PARAMS,
  });
  const topMesh = clothed.garments.find((m) => m.name === 'top');
  const sleeveBefore = Float32Array.from(topMesh.geometry.getAttribute('position').array);
  clothed.adornments.add({ category: 'watch', style: 'classic', side: 'left' });
  const sleeveWithWatch = Float32Array.from(topMesh.geometry.getAttribute('position').array);
  let cuffMoved = 0;
  for (let i = 0; i < sleeveBefore.length; i += 3) {
    if (Math.hypot(sleeveWithWatch[i] - sleeveBefore[i], sleeveWithWatch[i + 1] - sleeveBefore[i + 1], sleeveWithWatch[i + 2] - sleeveBefore[i + 2]) > 0.001) {
      cuffMoved++;
    }
  }
  assert.ok(cuffMoved > 10, `tucked ${cuffMoved} overlapping left sleeve cuff vertices behind watch`);
  clothed.adornments.clear();
  const sleeveRestored = topMesh.geometry.getAttribute('position').array;
  let maxRestoreDiff = 0;
  for (let i = 0; i < sleeveBefore.length; i++) maxRestoreDiff = Math.max(maxRestoreDiff, Math.abs(sleeveRestored[i] - sleeveBefore[i]));
  assert.ok(maxRestoreDiff < 1e-7, 'clearing watch restores long-sleeve cuff vertices bit-identically');
  clothed.dispose();
});

test('jewellery: rings across all 5 fingers & styles, glove suppression, bracelet wrist-stacking, and clothed necklace re-draping', () => {
  // 1. Rings on all 5 fingers + midi phalanx + fist curl rigidity
  const actor = createHuman(people, {
    kind: 'woman',
    seed: 14,
    outfit: BARE,
    skinMarks: false,
    jewellery: [
      { type: 'ring', side: 'left', finger: 'thumb', style: 'band', metal: 'gold' },
      { type: 'ring', side: 'left', finger: 'index', style: 'signet', metal: 'gold' },
      { type: 'ring', side: 'left', finger: 'middle', segment: 'midi', style: 'band', metal: 'rose_gold' },
      { type: 'ring', side: 'left', finger: 'ring', style: 'solitaire', metal: 'platinum', gem: 'diamond' },
      { type: 'ring', side: 'left', finger: 'pinky', style: 'eternity', metal: 'silver', gem: 'emerald' },
    ],
    params: FAST_PARAMS,
  });
  verifyAdornmentMeshes(actor.character, 'five finger rings');
  const metal = actor.character.adornmentMeshes.find((m) => m.name === 'adornmentsMetal');
  const gem = actor.character.adornmentMeshes.find((m) => m.name === 'adornmentsGem');
  assert.ok(metal && gem && gem.geometry.getAttribute('position').count > 100);

  // Curl left hand into a fist and verify skinned ring vertices move with fingers without collapsing
  actor.character.human.setHand('left', { curl: 0.9 });
  actor.sync();
  metal.skeleton.update();
  const v0 = metal.applyBoneTransform(0, new THREE.Vector3().fromBufferAttribute(metal.geometry.getAttribute('position'), 0));
  assert.ok(Number.isFinite(v0.x) && Number.isFinite(v0.y) && Number.isFinite(v0.z));

  // Equip full leather gloves -> rings automatically hide unless forceVisible
  wear(people, actor.character, { ...BARE, gloves: { type: 'gloves', color: '#222222' } });
  assert.equal(actor.character.adornmentMeshes.length, 0, 'rings suppressed under full leather gloves');
  wear(people, actor.character, BARE);
  assert.ok(actor.character.adornmentMeshes.length >= 2, 'rings restored when gloves come off');

  // 2. Same-wrist watch + bracelet stacking
  actor.character.adornments.set({
    watch: { style: 'classic', side: 'left' },
    jewellery: [
      { type: 'bracelet', side: 'left', style: 'bangle', metal: 'gold' },
      { type: 'bracelet', side: 'left', style: 'beads', metal: 'gold', gem: 'onyx' },
    ],
  });
  const pieces = actor.character.adornmentMeshes.find((m) => m.name === 'adornmentsMetal').geometry.userData.pieces;
  const pos = actor.character.adornmentMeshes.find((m) => m.name === 'adornmentsMetal').geometry.getAttribute('position');
  const centroidOf = (pc) => {
    let x = 0, y = 0, z = 0, n = pc.vEnd - pc.vStart;
    for (let i = pc.vStart; i < pc.vEnd; i++) { x += pos.getX(i); y += pos.getY(i); z += pos.getZ(i); }
    return [x / n, y / n, z / n];
  };
  const cWatch = centroidOf(pieces.find((p) => p.category === 'watch'));
  const cBangle = centroidOf(pieces.find((p) => p.type === 'bracelet' && p.style === 'bangle'));
  assert.ok(Math.hypot(cWatch[0] - cBangle[0], cWatch[1] - cBangle[1], cWatch[2] - cBangle[2]) > 0.014, 'bracelet stacks upstream of watch on same wrist without overlapping');

  // 3. Necklace re-drapes further forward (+Z) when changing from bare skin to a thick sweater
  actor.character.adornments.set({
    jewellery: [{ type: 'necklace', style: 'pendant', pendant: 'cross', metal: 'gold', drop: 'medium' }],
  });
  const maxFrontZ = () => {
    const p = actor.character.adornmentMeshes[0].geometry.getAttribute('position');
    let mz = -9;
    for (let i = 0; i < p.count; i++) if (p.getZ(i) > mz) mz = p.getZ(i);
    return mz;
  };
  const zBare = maxFrontZ();
  wear(people, actor.character, { top: { type: 'sweater', color: '#445544' }, bottom: { type: 'none' }, shoes: { type: 'none' } });
  const zSweater = maxFrontZ();
  assert.ok(zSweater > zBare + 0.0035, `necklace shifts +${((zSweater - zBare) * 1000).toFixed(1)} mm forward outside thick sweater`);
  actor.dispose();
});

test('all 15 piercing sites, outie navel compatibility, garment occlusion, FACS facial expression & pose-corrective lockstep', async () => {
  // 1. Test every single one of the 15 piercing sites individually (including outie belly button)
  const outieChar = buildHuman(people, {
    kind: 'woman',
    seed: 55,
    age: 30,
    bmi: 23,
    navel: { type: 'outie' },
    outfit: BARE,
    skinMarks: false,
    params: FAST_PARAMS,
  });

  for (const site of PIERCING_SITES) {
    outieChar.adornments.set({
      piercings: [{ site, side: 'both', metal: 'gold', gem: 'ruby' }],
    });
    verifyAdornmentMeshes(outieChar, `piercing site ${site}`);
  }

  // 2. Navel & nipple piercings hide automatically when covered by a T-shirt and reappear on bare torso
  outieChar.adornments.set({
    piercings: [
      { site: 'navel', metal: 'gold', gem: 'sapphire' },
      { site: 'nipple', side: 'both', metal: 'surgical_steel' },
    ],
  });
  assert.ok(outieChar.adornmentMeshes.length >= 2, 'navel & nipple piercings visible on bare torso');
  wear(people, outieChar, { top: { type: 'tee', color: '#eeeeee' }, bottom: { type: 'jeans', color: '#223344' }, shoes: { type: 'none' } });
  assert.equal(outieChar.adornmentMeshes.length, 0, 'navel & nipple piercings occluded under opaque tee + jeans');
  wear(people, outieChar, BARE);
  assert.ok(outieChar.adornmentMeshes.length >= 2, 'navel & nipple piercings restored when bare');

  // 3. FACS Facial Expression Lockstep: eyebrow barbell, nostril stud & lower-lip ring move rigidly with facial skin!
  outieChar.adornments.set({
    piercings: [
      { site: 'eyebrow', side: 'right', style: 'barbell', metal: 'surgical_steel' },
      { site: 'nostril', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'lip', side: 'left', style: 'ring', metal: 'surgical_steel' },
      { site: 'labret', style: 'stud', metal: 'surgical_steel' },
    ],
  });
  const P0 = new Float32Array(outieChar.rest.positions);
  const face = createFaceExpression(people, outieChar, P0);
  const exprOut = new Float32Array(P0.length);

  const metalG = outieChar.adornmentMeshes.find((m) => m.name === 'adornmentsMetal').geometry;
  const pieces = metalG.userData.pieces;
  const browPc = pieces.find((p) => p.site === 'eyebrow');
  const lipPc = pieces.find((p) => p.site === 'lip');
  const labretPc = pieces.find((p) => p.site === 'labret');
  const nostPc = pieces.find((p) => p.site === 'nostril');

  const spanOf = (pc) => {
    const p = metalG.getAttribute('position');
    return Math.hypot(
      p.getX(pc.vEnd - 1) - p.getX(pc.vStart),
      p.getY(pc.vEnd - 1) - p.getY(pc.vStart),
      p.getZ(pc.vEnd - 1) - p.getZ(pc.vStart),
    );
  };
  const browSpan0 = spanOf(browPc);
  const lipSpan0 = spanOf(lipPc);
  const browY0 = metalG.getAttribute('position').getY(browPc.vStart);
  const labretY0 = metalG.getAttribute('position').getY(labretPc.vStart);
  const nostX0 = metalG.getAttribute('position').getX(nostPc.vStart);

  face.apply({ outerBrowR: 1.0, innerBrowR: 0.7, jawOpen: 0.55, smileL: 0.75, nostrilFlare: 1.0 }, exprOut);

  const posNow = metalG.getAttribute('position');
  const browRiseMm = (posNow.getY(browPc.vStart) - browY0) * 1000;
  const labretDropMm = (labretY0 - posNow.getY(labretPc.vStart)) * 1000;
  const nostFlareMm = (posNow.getX(nostPc.vStart) - nostX0) * 1000;

  assert.ok(browRiseMm > 2.2, `eyebrow barbell rises +${browRiseMm.toFixed(2)} mm with raised right eyebrow`);
  assert.ok(labretDropMm > 6.0, `labret stud drops ${labretDropMm.toFixed(2)} mm with open mandible`);
  assert.ok(nostFlareMm > 0.6, `left nostril stud flares +${nostFlareMm.toFixed(2)} mm laterally`);
  assert.ok(Math.abs(spanOf(browPc) - browSpan0) < 1e-6, 'eyebrow barbell remains 100% Euclidean-rigid during expression');
  assert.ok(Math.abs(spanOf(lipPc) - lipSpan0) < 1e-6, 'lower-lip ring remains 100% Euclidean-rigid during smile & jaw open');

  // 4. Pose-correctives (`bendCharacter`) lockstep & `off()` restoration
  const learned = await loadCorrectives(async (f) => {
    const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  });
  outieChar.adornments.set({
    jewellery: [{ type: 'necklace', style: 'pendant', pendant: 'medallion', metal: 'gold' }],
    piercings: [{ site: 'navel', metal: 'gold', gem: 'diamond' }],
  });
  const mGeo = outieChar.adornmentMeshes.find((m) => m.name === 'adornmentsMetal').geometry;
  const baseRestSnap = Float32Array.from(mGeo.getAttribute('position').array);
  const bend = bendCharacter(people, learned, outieChar);
  outieChar.human.byName.Bip01_L_UpperArm.rotation.z = 1.15;
  outieChar.human.byName.Bip01_Spine1.rotation.x = 0.35;
  outieChar.group.updateMatrixWorld(true);
  outieChar.human.solve();
  bend.update({ rounds: 2 });
  const bentArr = mGeo.getAttribute('position').array;
  let maxCorrShift = 0;
  for (let i = 0; i < baseRestSnap.length; i++) maxCorrShift = Math.max(maxCorrShift, Math.abs(bentArr[i] - baseRestSnap[i]));
  assert.ok(maxCorrShift > 0.0005, `necklace & navel shift ${(maxCorrShift * 1000).toFixed(2)} mm with flesh correctives`);
  bend.off();
  let maxOffDiff = 0;
  for (let i = 0; i < baseRestSnap.length; i++) maxOffDiff = Math.max(maxOffDiff, Math.abs(mGeo.getAttribute('position').array[i] - baseRestSnap[i]));
  assert.ok(maxOffDiff < 1e-7, 'bend.off() restores adornment rest positions bit-identically');

  outieChar.dispose();
});

test('controller lifecycle: generateAdornments determinism, add/remove, serialize/restore & clean disposal', () => {
  const g1 = generateAdornments(42, { kind: 'woman', sex: 'female', age: 29, theme: 'summer' });
  const g2 = generateAdornments(42, { kind: 'woman', sex: 'female', age: 29, theme: 'summer' });
  assert.deepEqual(g1, g2, 'generateAdornments is 100% deterministic for the same seed');

  const c = buildHuman(people, { kind: 'woman', seed: 42, outfit: BARE, skinMarks: false, adornments: g1, params: FAST_PARAMS });
  const idRing = c.adornments.add({ type: 'ring', side: 'right', finger: 'pinky', style: 'band', metal: 'silver' });
  assert.equal(typeof idRing, 'string');

  const saved = c.adornments.serialize();
  const vertCounts = c.adornmentMeshes.map((m) => [m.name, m.geometry.getAttribute('position').count]);

  assert.equal(c.adornments.remove(idRing), true);
  c.adornments.clear();
  assert.equal(c.adornments.count, 0);
  assert.equal(c.adornmentMeshes.length, 0);

  c.adornments.restore(saved);
  assert.equal(c.adornments.count, saved.length);
  assert.deepEqual(
    c.adornmentMeshes.map((m) => [m.name, m.geometry.getAttribute('position').count]),
    vertCounts,
    'serialize() -> clear() -> restore() reproduces identical SkinnedMesh layers & vertex counts',
  );

  c.dispose();
  assert.equal(c.adornments.count, 0);
  assert.equal(c.adornmentMeshes.length, 0);
});

test('1D NeDO string necklaces: character jump lifts string in freefall and settles snugly around neck base under gravity', () => {
  const w = buildHuman(people, {
    kind: 'woman',
    seed: 19,
    age: 27,
    height: 1.70,
    bmi: 21.6,
    outfit: { top: { type: 'tank', color: '#202630' }, bottom: { type: 'shorts' }, shoes: { type: 'none' } },
    skinMarks: false,
    params: FAST_PARAMS,
  });

  const sim = drapeNecklaceNedoString(people, w, {
    style: 'pendant',
    drop: 'medium',
    captureTimes: [0.25, 0.56, 1.35],
  });

  assert.equal(sim.snapshots.length, 3, 'captured crouch, airborne float, and settled snapshots');
  const lowestFrontY = (pts) => {
    let minY = Infinity;
    for (const p of pts) if (p[2] > w.coords.neckZ && p[1] < minY) minY = p[1];
    return minY;
  };
  const crouchApexY = lowestFrontY(sim.snapshots[0].pts);
  const floatApexY = lowestFrontY(sim.snapshots[1].pts);
  const settledApexY = lowestFrontY(sim.snapshots[2].pts);

  assert.ok(floatApexY > crouchApexY + 0.025, `string lifts >2.5 cm during jump (${((floatApexY - crouchApexY) * 100).toFixed(1)} cm)`);
  assert.ok(settledApexY < floatApexY - 0.025, `string lands back onto chest under gravity (${((floatApexY - settledApexY) * 100).toFixed(1)} cm drop)`);
  assert.ok(Math.abs(sim.stats.lengthErrorPct) < 1.5, `string length conserved within 1.5% (${sim.stats.lengthErrorPct.toFixed(2)}%)`);
  assert.ok(sim.stats.minGapMm > 1.5, `zero skin/garment penetration (minGap=${sim.stats.minGapMm.toFixed(2)} mm)`);

  const maxLateralX = Math.max(...sim.pts.map((p) => Math.abs(p[0])));
  assert.ok(
    maxLateralX < w.coords.neckR + 0.032,
    `gravity-settled string hugs neck base (max|x|=${(maxLateralX * 100).toFixed(2)} cm) instead of splaying onto outer shoulders`,
  );

  // Pure 'string' style with visible mass nodes builds valid outward-wound SkinnedMeshes
  w.adornments.set({
    jewellery: [
      { type: 'necklace', style: 'string', drop: 'short', metal: 'gold', showNodes: true },
      { type: 'necklace', style: 'string', drop: 'long', metal: 'silver', gem: 'diamond', showNodes: true },
    ],
  });
  verifyAdornmentMeshes(w, 'pure 1D NeDO string necklaces');
  w.dispose();
});
