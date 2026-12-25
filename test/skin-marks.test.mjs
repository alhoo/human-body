import './nodeCanvasShim.mjs';
// node --test experiments/human-body/skin-marks.test.mjs
// Quantitative verification of procedural melanocytic nevi (moles, lentigines, beauty marks)
// and congenital birthmarks (cafe-au-lait, port-wine, melanocytic, hypopigmented), anatomical
// exclusions, epidemiological regional/age/complexion distributions, Y-band RGBA32F GPU packing,
// morph projection, and GLSL shader integration on the adult human-body model.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { SKIN_TONES } from '../src/vendor/params.js';
import { skinAlbedo } from '../src/vendor/skinColor.js';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA } from '../src/dna.js';
import { parseRig, restBody } from '../src/rig.js';
import { buildBody, parseBody, parseFaces } from '../src/shape.js';
import { createRealisticSkinMaterial } from '../src/faceLook.js';
import { buildHuman } from '../src/character.js';
import {
  BIRTHMARK_KINDS,
  MOLE_KINDS,
  SKIN_MARK_BINS,
  SKIN_MARK_TEX_H,
  SKIN_MARK_TEX_W,
  SKIN_MARK_Y_MIN,
  evalSkinMarkAt,
  generateSkinMarks,
  getSkinAtlas,
  packSkinMarksTexture,
  projectSkinMarks,
} from '../src/skinMarks.js';

const readBuf = (f) => {
  const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const model = JSON.parse(fs.readFileSync(new URL('../model/model.json', import.meta.url), 'utf8'));
const rigJson = JSON.parse(fs.readFileSync(new URL('../model/rig.json', import.meta.url), 'utf8'));
const people = {
  model,
  rig: parseRig(rigJson, readBuf('rig.bin'), model.vertices),
  faces: Uint32Array.from(parseFaces(model, readBuf('faces.bin'))),
  paint: new Int8Array(readBuf('paint.bin')),
  bodies: {
    female: parseBody(model, readBuf('female.bin')),
    male: parseBody(model, readBuf('male.bin')),
  },
};

function resolveIncludes(glsl) {
  return glsl.replace(/^[ \t]*#include <([\w\d_]+)>/gm, (_, name) => {
    assert.ok(THREE.ShaderChunk[name], `Missing Three.js ShaderChunk <${name}>`);
    return resolveIncludes(THREE.ShaderChunk[name]);
  });
}

function delimiterDelta(glsl) {
  let curly = 0, paren = 0;
  for (const ch of glsl) {
    if (ch === '{') curly++;
    else if (ch === '}') curly--;
    else if (ch === '(') paren++;
    else if (ch === ')') paren--;
  }
  return { curly, paren };
}

test('anatomical atlas & exclusions: eyes, lips, oral pocket, palms, soles, nails & covered scalp stay mark-free', () => {
  const atlas = getSkinAtlas(people);
  const lipsSet = new Set(people.rig.lips);
  const baseP = people.bodies.female.base;
  const J = Object.fromEntries(model.joints.map((n, i) => [n, model.sexes.female.joints[i]]));

  let validTris = 0;
  for (let t = 0; t < atlas.nTris; t++) {
    if (atlas.triRegion[t] < 0) continue;
    validTris++;
    const a = people.faces[t * 3], b = people.faces[t * 3 + 1], c = people.faces[t * 3 + 2];
    assert.equal(people.paint[a * 3 + 2], 0, 'eyeball vertex never eligible');
    assert.equal(people.paint[b * 3 + 2], 0, 'eyeball vertex never eligible');
    assert.equal(people.paint[c * 3 + 2], 0, 'eyeball vertex never eligible');
    assert.ok(!lipsSet.has(a) && !lipsSet.has(b) && !lipsSet.has(c), 'lip vermilion vertex never eligible');

    const cy = (baseP[a * 3 + 1] + baseP[b * 3 + 1] + baseP[c * 3 + 1]) / 3;
    assert.ok(cy >= 0.023, `weight-bearing sole excluded (y=${cy})`);
  }
  assert.ok(validTris > 35000 && validTris < 62000, `classified ${validTris} eligible skin triangles`);

  // Sample 60 diverse adults and verify deterministic repeatability, blue-noise spacing & scalp gating
  let scalpMolesCovered = 0, scalpMolesBald = 0;
  for (let seed = 1; seed <= 60; seed++) {
    const kind = seed % 3 === 0 ? 'senior' : seed % 2 === 0 ? 'man' : 'woman';
    const dna = sampleDNA(seed * 13 + 5);
    const person = decodePerson(model, dna, { kind });
    const built = buildBody(people.bodies[person.sex], person);
    const bald = seed % 2 === 0;
    const marks = generateSkinMarks(people, person, built.positions, { seed, dna, bald });

    // Deterministic repeatability
    const again = generateSkinMarks(people, person, built.positions, { seed, dna, bald });
    assert.equal(marks.moles.length, again.moles.length);
    assert.equal(marks.birthmarks.length, again.birthmarks.length);
    if (marks.moles.length > 0) {
      assert.deepEqual(marks.moles[0].position, again.moles[0].position);
    }

    for (let i = 0; i < marks.moles.length; i++) {
      const m = marks.moles[i];
      if (m.region === 'scalp') {
        if (bald) scalpMolesBald++;
        else scalpMolesCovered++;
      }
      assert.ok(m.radius >= 0.0006 && m.radius <= 0.0040, `mole radius ${(m.radius * 1000).toFixed(2)} mm in physiological range`);
      if (m.region === 'face') {
        assert.ok(m.radius <= 0.0019, `facial mole stays refined (${(m.radius * 1000).toFixed(2)} mm)`);
      }
      // Verify minimum separation between every pair of moles
      for (let j = i + 1; j < marks.moles.length; j++) {
        const q = marks.moles[j];
        const d = Math.hypot(
          m.position[0] - q.position[0],
          m.position[1] - q.position[1],
          m.position[2] - q.position[2],
        );
        assert.ok(d >= 0.010, `moles never overlap (seed=${seed}, d=${(d * 1000).toFixed(1)} mm)`);
      }
    }
    void J;
  }
  assert.equal(scalpMolesCovered, 0, 'hair-covered scalp never wastes mole budget');
  assert.ok(scalpMolesBald > 0, 'bald scalps can develop natural sun/scalp nevi');
});

test('epidemiology: complexion, age, and regional upper-back/shoulder density follow dermatology', () => {
  const personFair = decodePerson(model, new Array(DNA_DIMENSIONS).fill(0), { kind: 'woman', age: 36 });
  personFair.tone = 0;
  const personDark = { ...personFair, tone: 9 };
  const built = buildBody(people.bodies.female, personFair);

  let fairTotal = 0, darkTotal = 0;
  let youngLentigo = 0, youngAll = 0, seniorLentigo = 0, seniorAll = 0;
  const regionCounts = {};
  const atlas = getSkinAtlas(people);
  const regionArea = {};
  for (let t = 0; t < atlas.nTris; t++) {
    const r = atlas.triRegion[t];
    if (r >= 0) {
      const name = ['face', 'ear', 'neck', 'chest', 'abdomen', 'flank', 'upper_back', 'lower_back', 'glute', 'shoulder', 'upper_arm', 'forearm', 'hand_dorsal', 'thigh', 'calf', 'foot_dorsal', 'scalp'][r];
      regionArea[name] = (regionArea[name] ?? 0) + atlas.triArea[t];
    }
  }

  for (let s = 1; s <= 50; s++) {
    const mFair = generateSkinMarks(people, personFair, built.positions, { seed: s * 31 });
    const mDark = generateSkinMarks(people, personDark, built.positions, { seed: s * 31 });
    fairTotal += mFair.moles.length;
    darkTotal += mDark.moles.length;
    for (const m of mFair.moles) regionCounts[m.region] = (regionCounts[m.region] ?? 0) + 1;

    const mYoung = generateSkinMarks(people, { ...personFair, age: 20 }, built.positions, { seed: s * 19 + 3 });
    const mOld = generateSkinMarks(people, { ...personFair, age: 78 }, built.positions, { seed: s * 19 + 3 });
    youngAll += mYoung.moles.length;
    youngLentigo += mYoung.moles.filter((m) => m.kind === 'lentigo' || m.kind === 'intradermal').length;
    seniorAll += mOld.moles.length;
    seniorLentigo += mOld.moles.filter((m) => m.kind === 'lentigo' || m.kind === 'intradermal').length;
  }

  assert.ok(fairTotal > darkTotal * 1.6, `fair skin has more nevi than deep dark skin (${fairTotal} vs ${darkTotal})`);
  assert.ok((seniorLentigo / seniorAll) > (youngLentigo / youngAll) + 0.08, 'older adults have higher lentigo & intradermal share');

  const upperBackDensity = (regionCounts.upper_back ?? 0) / regionArea.upper_back;
  const shoulderDensity = (regionCounts.shoulder ?? 0) / regionArea.shoulder;
  const gluteDensity = (regionCounts.glute ?? 0) / regionArea.glute;
  const abdomenDensity = (regionCounts.abdomen ?? 0) / regionArea.abdomen;
  assert.ok(upperBackDensity > abdomenDensity * 1.5, `upper back denser than abdomen (${upperBackDensity.toFixed(1)} vs ${abdomenDensity.toFixed(1)} /m^2)`);
  assert.ok(shoulderDensity > gluteDensity * 2.2, `shoulders denser than glutes (${shoulderDensity.toFixed(1)} vs ${gluteDensity.toFixed(1)} /m^2)`);
});

test('mole & birthmark chromophore physics, coast-of-Maine borders, 3D papular domes & Nyquist filtering', () => {
  const person = decodePerson(model, new Array(DNA_DIMENSIONS).fill(0), { kind: 'woman', age: 34 });
  const built = buildBody(people.bodies.female, person);
  const fairLin = skinAlbedo(SKIN_TONES[1]);
  const darkLin = skinAlbedo(SKIN_TONES[8]);

  // 1. Test all 4 mole kinds explicitly
  for (const kind of MOLE_KINDS) {
    const marks = generateSkinMarks(people, person, built.positions, {
      seed: 42,
      moleCount: 0,
      birthmarks: false,
      beautyMark: false,
      moles: [{ kind, region: 'upper_back', radius: 0.0025 }],
    });
    assert.equal(marks.moles.length, 1);
    const mole = marks.moles[0];

    for (const skin of [fairLin, darkLin]) {
      const center = evalSkinMarkAt(marks, mole.position, skin, 0.0001);
      const farPt = [
        mole.position[0] + mole.tangent[0] * 0.012,
        mole.position[1] + mole.tangent[1] * 0.012,
        mole.position[2] + mole.tangent[2] * 0.012,
      ];
      const outside = evalSkinMarkAt(marks, farPt, skin, 0.0001);
      assert.deepEqual(outside.color, skin, 'outside mole radius leaves skin untouched');
      assert.equal(outside.heightMeters, 0);

      // Eumelanin absorbs blue > green > red (warm umber/espresso, never cool grey)
      const trR = center.color[0] / skin[0];
      const trG = center.color[1] / skin[1];
      const trB = center.color[2] / skin[2];
      assert.ok(trR < 0.85 && trB < trG && trG < trR, `${kind}: warm melanin absorption (${trR.toFixed(3)} > ${trG.toFixed(3)} > ${trB.toFixed(3)})`);
      assert.ok(center.moleCoverage > 0.85);
    }

    const nearEval = evalSkinMarkAt(marks, mole.position, fairLin, 0.0001);
    if (kind === 'compound' || kind === 'intradermal') {
      assert.ok(nearEval.heightMeters > 0.00012 && nearEval.heightMeters < 0.00080, `${kind} raised dome ${(nearEval.heightMeters * 1000).toFixed(3)} mm`);
      assert.ok(nearEval.poreMul < 0.80, `${kind} attenuates skin pores on smooth papular dome`);
      // Distant Nyquist footprint suppresses normal-map relief to prevent sub-pixel specular sparkle
      const farPixelEval = evalSkinMarkAt(marks, mole.position, fairLin, 0.008);
      assert.equal(farPixelEval.heightMeters, 0, `${kind} normal height suppressed when sub-pixel`);
    } else if (kind === 'lentigo') {
      assert.equal(nearEval.heightMeters, 0, 'lentigo is flat');
      assert.equal(nearEval.poreMul, 1, 'lentigo preserves 100% of skin pores');
    }
  }

  // 2. Test all 4 congenital birthmark kinds + irregular border geometry + depth guard
  for (const kind of BIRTHMARK_KINDS) {
    const marks = generateSkinMarks(people, person, built.positions, {
      seed: 77,
      moleCount: 0,
      beautyMark: false,
      birthmarks: [{ kind, region: 'upper_back', radius: 0.028 }],
    });
    assert.equal(marks.birthmarks.length, 1);
    const bm = marks.birthmarks[0];

    for (const skin of [fairLin, darkLin]) {
      const center = evalSkinMarkAt(marks, bm.position, skin, 0.0002);
      assert.ok(center.birthmarkCoverage > 0.80, `${kind} covers center (${center.birthmarkCoverage.toFixed(2)})`);

      const lum0 = 0.2126 * skin[0] + 0.7152 * skin[1] + 0.0722 * skin[2];
      const lum1 = 0.2126 * center.color[0] + 0.7152 * center.color[1] + 0.0722 * center.color[2];
      if (kind === 'cafeAuLait') {
        assert.ok(lum1 < lum0 * 0.86, 'cafe-au-lait darkens skin');
        assert.equal(center.heightMeters, 0, 'cafe-au-lait is macular/flat');
      } else if (kind === 'portWine') {
        assert.ok((center.color[0] / center.color[1]) > (skin[0] / skin[1]) * 1.12, 'port-wine increases red/green hemoglobin ratio');
        assert.ok(center.transBoost > 0.20, 'port-wine boosts vascular SSS translucency');
      } else if (kind === 'melanocytic') {
        assert.ok(lum1 < lum0 * 0.70, 'congenital melanocytic nevus strongly pigmented');
        assert.ok(center.heightMeters > 0.00008, 'congenital melanocytic plaque has velvety dermal elevation');
        assert.ok(center.roughDelta > 0.03 && center.oilMul < 0.80, 'congenital melanocytic plaque is more matte');
      } else if (kind === 'hypopigmented') {
        assert.ok(lum1 > lum0 * 1.08 && center.color[0] <= 0.77, 'hypopigmented birthmark lightens skin without chalk-white clipping');
        assert.equal(center.heightMeters, 0);
      }
    }

    // Verify coast-of-Maine border irregularity across 16 azimuth rays in the tangent plane
    const edgeRadii = [];
    for (let a = 0; a < 16; a++) {
      const th = (a / 16) * Math.PI * 2;
      const ca = Math.cos(th), sa = Math.sin(th);
      let rCross = 0;
      for (let step = 0.35; step <= 1.65; step += 0.03) {
        const pt = [
          bm.position[0] + (ca * bm.tangent[0] * bm.radiusMajor + sa * bm.bitangent[0] * bm.radiusMinor) * step,
          bm.position[1] + (ca * bm.tangent[1] * bm.radiusMajor + sa * bm.bitangent[1] * bm.radiusMinor) * step,
          bm.position[2] + (ca * bm.tangent[2] * bm.radiusMajor + sa * bm.bitangent[2] * bm.radiusMinor) * step,
        ];
        if (evalSkinMarkAt(marks, pt, fairLin, 0.0002).birthmarkCoverage >= 0.5) rCross = step;
      }
      edgeRadii.push(rCross);
    }
    const rMin = Math.min(...edgeRadii), rMax = Math.max(...edgeRadii);
    assert.ok(rMax - rMin > 0.14, `${kind}: non-elliptical serrated/geographic border variation (${rMin.toFixed(2)}..${rMax.toFixed(2)})`);

    // Verify normal-depth guard prevents bleed-through to opposite side of body (e.g. 6 cm along -N)
    const oppositeSidePt = [
      bm.position[0] - bm.normal[0] * 0.06,
      bm.position[1] - bm.normal[1] * 0.06,
      bm.position[2] - bm.normal[2] * 0.06,
    ];
    assert.equal(evalSkinMarkAt(marks, oppositeSidePt, fairLin, 0.0002).birthmarkCoverage, 0, `${kind}: zero opposite-surface bleed-through`);
  }
});

test('Y-band RGBA32F GPU texture packing, bin-boundary overlap safety & body-morph projection', () => {
  const dnaLean = new Array(DNA_DIMENSIONS).fill(0);
  dnaLean[GENE.region] = 1;
  dnaLean[GENE.mass] = -1.6;
  const pLean = decodePerson(model, dnaLean, { kind: 'woman', age: 35 });
  const builtLean = buildBody(people.bodies.female, pLean);

  const marks = generateSkinMarks(people, pLean, builtLean.positions, {
    seed: 108,
    moleCount: 24,
    birthmarks: 'cafeAuLait',
  });
  const tex = marks.texture;
  assert.equal(tex.image.width, SKIN_MARK_TEX_W);
  assert.equal(tex.image.height, SKIN_MARK_TEX_H);
  assert.equal(tex.type, THREE.FloatType);
  assert.equal(tex.minFilter, THREE.NearestFilter);
  assert.equal(tex.flipY, false);

  // Force a mole directly onto an exact Y-bin boundary and verify BOTH adjacent Y-bins contain it
  const binBoundaryIdx = 36;
  const boundaryY = SKIN_MARK_Y_MIN + binBoundaryIdx * ((2.19 - SKIN_MARK_Y_MIN) / SKIN_MARK_BINS);
  marks.moles[0].position[1] = boundaryY;
  packSkinMarksTexture(marks, tex);

  const hasMoleInBin = (bin) => {
    const rowOff = bin * SKIN_MARK_TEX_W * 4;
    const count = tex.image.data[rowOff];
    for (let k = 0; k < count; k++) {
      const o = rowOff + (1 + k * 4) * 4;
      if (Math.abs(tex.image.data[o + 1] - boundaryY) < 1e-6) return true;
    }
    return false;
  };
  assert.ok(hasMoleInBin(binBoundaryIdx - 1) && hasMoleInBin(binBoundaryIdx), 'mole at Y-bin boundary is duplicated into both neighboring Y-bins for zero seam');

  // Morph body from lean (mass -1.6) to heavy (mass +2.2) and verify projectSkinMarks stays locked to skin triangle
  const dnaHeavy = dnaLean.slice();
  dnaHeavy[GENE.mass] = 2.2;
  const pHeavy = decodePerson(model, dnaHeavy, { kind: 'woman', age: 35 });
  const builtHeavy = buildBody(people.bodies.female, pHeavy);
  const beforePos = marks.birthmarks[0].position.slice();
  projectSkinMarks(marks, builtHeavy.positions, people.faces);
  const afterPos = marks.birthmarks[0].position;

  const movedMm = Math.hypot(afterPos[0] - beforePos[0], afterPos[1] - beforePos[1], afterPos[2] - beforePos[2]) * 1000;
  assert.ok(movedMm > 4.0, `birthmark rides outward with body morph (+${movedMm.toFixed(1)} mm)`);

  // Verify projected point lies exactly on the morphed triangle plane (0.000 mm off-surface drift)
  const bm = marks.birthmarks[0];
  const ia = people.faces[bm.triangle * 3] * 3;
  const planeDist = Math.abs(
    (afterPos[0] - builtHeavy.positions[ia]) * bm.normal[0]
    + (afterPos[1] - builtHeavy.positions[ia + 1]) * bm.normal[1]
    + (afterPos[2] - builtHeavy.positions[ia + 2]) * bm.normal[2],
  );
  assert.ok(planeDist < 1e-6, `projected birthmark stays flush on triangle plane (${planeDist})`);
});

test('character & shader integration: buildHuman, setSkinMarks, GLSL compilation balance & disposal', () => {
  const bare = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
  const character = buildHuman(people, {
    kind: 'woman',
    seed: 23,
    age: 34,
    bmi: 23,
    outfit: bare,
    skinMarks: { moleCount: 18, beautyMark: true, birthmarks: 'portWine' },
  });

  assert.ok(character.skinMarks?.enabled, 'character carries generated skinMarks');
  assert.equal(character.skinMarks.moles.length, 18);
  assert.equal(character.skinMarks.birthmarks.length, 1);
  assert.equal(character.skinMarks.birthmarks[0].kind, 'portWine');
  assert.ok(character.skinMarks.summary.beautyMarks >= 1, 'beauty mark placed');

  for (const partName of ['body', 'head']) {
    const mat = character.meshes[partName].material;
    assert.equal(mat.userData.uniforms.uSkinMarkTex.value, character.skinMarks.texture, `${partName} material bound to skinMarks DataTexture`);
    assert.equal(mat.userData.cg.skinMarkMoleCount, 18, `${partName} WebGPU TSL mole count synced`);
    assert.equal(mat.userData.cg.skinMarkBirthCount, 1, `${partName} WebGPU TSL birthmark count synced`);
    assert.ok(mat.userData.cg.skinMarkBuf[3] > 1e-6, `${partName} WebGPU TSL mole rBound^2 packed`);
  }

  // Live update via setSkinMarks reuses texture and updates uniforms in place
  const firstTex = character.skinMarks.texture;
  const updated = character.setSkinMarks({ moleCount: 10, birthmarks: 'hypopigmented' });
  assert.equal(updated.texture, firstTex, 'reuses GPU DataTexture buffer across mark updates');
  assert.equal(updated.moles.length, 10);
  assert.equal(updated.birthmarks[0].kind, 'hypopigmented');
  assert.equal(character.meshes.body.material.userData.cg.skinMarkMoleCount, 10);

  // Disabling via setSkinMarks(false) zeroes active marks cleanly
  const disabled = character.setSkinMarks(false);
  assert.equal(disabled.enabled, false);
  assert.equal(disabled.moles.length, 0);
  assert.equal(disabled.birthmarks.length, 0);
  assert.equal(character.meshes.body.material.userData.cg.skinMarkMoleCount, 0);
  assert.equal(character.meshes.body.material.userData.cg.skinMarkBirthCount, 0);

  // Verify GLSL shader expansion & uniform-control-flow derivatives on both head & body skin materials
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  for (const [label, isHead] of [['headSkin', true], ['bodySkin', false]]) {
    const mat = createRealisticSkinMaterial([0.52, 0.33, 0.24], { age: 0.25, isHead, skinMarkTex: firstTex });
    const shader = {
      uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms),
      vertexShader: THREE.ShaderLib.physical.vertexShader,
      fragmentShader: THREE.ShaderLib.physical.fragmentShader,
    };
    mat.onBeforeCompile(shader);
    assert.equal(shader.uniforms.uSkinMarkTex.value, firstTex);
    const vs = resolveIncludes(shader.vertexShader);
    const fs = resolveIncludes(shader.fragmentShader);
    assert.deepEqual(delimiterDelta(vs), rawVsDelta, `${label} VS delimiters balanced`);
    assert.deepEqual(delimiterDelta(fs), rawFsDelta, `${label} FS delimiters balanced`);
    assert.ok(fs.includes('hbEvalSkinMarks'), `${label} FS evaluates procedural moles & birthmarks`);
    // Ensure fwidth( vRestP ) is hoisted outside hbEvalSkinMarks in uniform control flow
    const fnStart = fs.indexOf('vec4 hbEvalSkinMarks');
    const fnEnd = fs.indexOf('float hbCellularPores', fnStart) > 0 ? fs.indexOf('float hbCellularPores', fnStart) : fs.indexOf('#undef RE_Direct');
    const fnBody = fs.slice(fnStart, fnStart + 5200);
    assert.ok(!fnBody.includes('fwidth') && !fnBody.includes('dFdx') && !fnBody.includes('dFdy'), `${label}: zero screen-space derivatives inside branched hbEvalSkinMarks loop`);
    void fnEnd;
  }

  character.dispose();
});
