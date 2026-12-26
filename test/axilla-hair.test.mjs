// node --no-warnings --test test/axilla-hair.test.mjs
// Quantitative verification of realistic axilla (underarm) hair support:
// DNA decoding, bilateral geodesic fossa mapping & containment, root anchoring, non-penetration,
// exact per-strand bone weights, anisotropic & skin GLSL shader integrity, live style switching,
// sleeve occlusion, and arm abduction + WASM joint corrective lockstep.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import {
  AXILLA_APEX_LEFT,
  AXILLA_APEX_RIGHT,
  AXILLA_HAIR_STYLES,
  buildHuman,
  createHuman,
  wear,
} from '../src/character.js';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA } from '../src/dna.js';
import { decodeAxillaHair, resolveAxillaHairColor } from '../src/axillaHair.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';

const read = (f) => fs.readFileSync(new URL(f, import.meta.url));
const model = JSON.parse(read('../model/model.json'));
const learned = await loadCorrectives(async (f) => {
  const b = read(`../model/${f}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});

const FAST = { hair: { style: 'bald' } };
const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };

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

test('DNA decoding: preserves 47-gene contract, excludes children, supports all 6 styles and physiological scaling', () => {
  assert.equal(DNA_DIMENSIONS, 47);
  assert.deepEqual(AXILLA_HAIR_STYLES, ['natural', 'trimmed', 'stubble', 'shaved', 'sparse', 'none']);

  // Children never receive adult axilla hair
  for (let seed = 1; seed <= 60; seed++) {
    const child = decodePerson(model, sampleDNA(seed), { kind: 'child' });
    assert.equal(child.shape, null);
    assert.equal(child.axillaHair, null);
    assert.equal(decodeAxillaHair(child), null);
  }

  // Deterministic across repeated calls and leaves shape untouched
  for (let seed = 1; seed <= 25; seed++) {
    const dna = sampleDNA(seed);
    const p1 = decodePerson(model, dna, { kind: seed % 2 ? 'woman' : 'man' });
    const p2 = decodePerson(model, dna, { kind: seed % 2 ? 'woman' : 'man' });
    assert.deepEqual(p1.axillaHair, p2.axillaHair);
    assert.deepEqual(p1.shape, p2.shape);
    assert.ok(AXILLA_HAIR_STYLES.includes(p1.axillaHair.style));
  }

  // All 6 styles decode cleanly; invalid style throws RangeError
  const pMan = decodePerson(model, sampleDNA(17), { kind: 'man', age: 30 });
  for (const style of AXILLA_HAIR_STYLES) {
    const cfg = decodeAxillaHair(pMan, null, style);
    assert.equal(cfg.style, style);
  }
  assert.equal(decodeAxillaHair(pMan, null, false).style, 'none');
  assert.throws(() => decodeAxillaHair(pMan, null, 'braided'), RangeError);

  // Sex differences averaged across 200 seeds (male denser, longer, thicker, wider than female)
  let mDens = 0, fDens = 0, mLen = 0, fLen = 0, mThick = 0, fThick = 0;
  for (let s = 1; s <= 200; s++) {
    const dna = sampleDNA(s * 7 + 3);
    dna[GENE.region] = 1;
    const pm = decodeAxillaHair(decodePerson(model, dna, { kind: 'man', age: 28 }), dna, 'natural');
    const pf = decodeAxillaHair(decodePerson(model, dna, { kind: 'woman', age: 28 }), dna, 'natural');
    mDens += pm.density; fDens += pf.density;
    mLen += pm.length; fLen += pf.length;
    mThick += pm.thickness; fThick += pf.thickness;
  }
  assert.ok(mDens > fDens * 1.15, `male density (${(mDens / 200).toFixed(2)}) > female (${(fDens / 200).toFixed(2)})`);
  assert.ok(mLen > fLen * 1.15, `male length (${(mLen / 200 * 1000).toFixed(1)}mm) > female (${(fLen / 200 * 1000).toFixed(1)}mm)`);
  assert.ok(mThick > fThick * 1.15, `male thickness > female thickness`);

  // Age greying & thinning
  const young = decodeAxillaHair(decodePerson(model, sampleDNA(9), { kind: 'man', age: 25 }), sampleDNA(9), 'natural');
  const senior = decodeAxillaHair(decodePerson(model, sampleDNA(9), { kind: 'man', age: 82 }), sampleDNA(9), 'natural');
  assert.equal(young.greyShare, 0);
  assert.ok(senior.greyShare > 0.15, `senior greyShare=${senior.greyShare.toFixed(2)}`);
  assert.ok(senior.density < young.density, 'senior density thins with age');

  // Blonde scalp hair shifts slightly darker than pure platinum
  const blondeAx = resolveAxillaHairColor({ hair: { color: '#d8c8a4' } }, { style: 'natural' });
  const platLum = 0.2126 * new THREE.Color('#d8c8a4').r + 0.7152 * new THREE.Color('#d8c8a4').g + 0.0722 * new THREE.Color('#d8c8a4').b;
  const axLum = 0.2126 * blondeAx.r + 0.7152 * blondeAx.g + 0.0722 * blondeAx.b;
  assert.ok(axLum < platLum, `blonde axilla (${axLum.toFixed(3)}) darker than scalp (${platLum.toFixed(3)})`);
});

test('anatomical geometry & containment across lean, average, and heavy women and men', () => {
  const builds = [
    ['woman-lean', { kind: 'woman', seed: 5, age: 24, bmi: 18.5 }],
    ['woman-avg', { kind: 'woman', seed: 17, age: 30, bmi: 22.5 }],
    ['woman-heavy', { kind: 'woman', seed: 29, age: 40, bmi: 35.0 }],
    ['man-lean', { kind: 'man', seed: 7, age: 25, bmi: 19.0 }],
    ['man-avg', { kind: 'man', seed: 19, age: 32, bmi: 24.0 }],
    ['man-heavy', { kind: 'man', seed: 31, age: 44, bmi: 36.5 }],
  ];

  for (const [label, opts] of builds) {
    const ch = buildHuman(people, { ...opts, axillaHair: 'natural', outfit: BARE, params: FAST });
    const ah = ch.axillaHair;
    assert.ok(ah.mesh && ah.strandCount >= 300, `${label}: built ${ah.strandCount} strands`);

    const P = ch.rest.positions;
    const N = ch.rest.normals;
    const pos = ah.mesh.geometry.getAttribute('position');
    const { count, anchorIdx, anchorBary, strandVerts } = ah.anchors;

    const pL = [P[AXILLA_APEX_LEFT * 3], P[AXILLA_APEX_LEFT * 3 + 1], P[AXILLA_APEX_LEFT * 3 + 2]];
    const pR = [P[AXILLA_APEX_RIGHT * 3], P[AXILLA_APEX_RIGHT * 3 + 1], P[AXILLA_APEX_RIGHT * 3 + 2]];
    const lArm = ch.rest.joints[people.rig.joints.indexOf('left_arm')];
    const rArm = ch.rest.joints[people.rig.joints.indexOf('right_arm')];

    let maxRootErrMm = 0;
    let minNonRootClearMm = Infinity;
    let maxStandOffMm = 0;
    let leftCount = 0, rightCount = 0;

    for (let s = 0; s < count; s++) {
      const i3 = s * 3;
      const v0 = anchorIdx[i3], v1 = anchorIdx[i3 + 1], v2 = anchorIdx[i3 + 2];
      const b0 = anchorBary[i3], b1 = anchorBary[i3 + 1], b2 = anchorBary[i3 + 2];
      const rx = b0 * P[v0 * 3] + b1 * P[v1 * 3] + b2 * P[v2 * 3];
      const ry = b0 * P[v0 * 3 + 1] + b1 * P[v1 * 3 + 1] + b2 * P[v2 * 3 + 1];
      const rz = b0 * P[v0 * 3 + 2] + b1 * P[v1 * 3 + 2] + b2 * P[v2 * 3 + 2];
      let nx = b0 * N[v0 * 3] + b1 * N[v1 * 3] + b2 * N[v2 * 3];
      let ny = b0 * N[v0 * 3 + 1] + b1 * N[v1 * 3 + 1] + b2 * N[v2 * 3 + 1];
      let nz = b0 * N[v0 * 3 + 2] + b1 * N[v1 * 3 + 2] + b2 * N[v2 * 3 + 2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      if (rx > 0) leftCount++; else rightCount++;

      // Containment: never leak to front chest, back scapula, or upper deltoid cap above shoulder joint
      const apex = rx > 0 ? pL : pR;
      const shY = rx > 0 ? lArm[1] : rArm[1];
      assert.ok(Math.abs(rz - apex[2]) < 0.068, `${label}: no chest/back leak (dz=${Math.abs(rz - apex[2]).toFixed(3)})`);
      assert.ok(ry < shY - 0.008, `${label}: no upper deltoid leak (ry=${ry.toFixed(3)}, shY=${shY.toFixed(3)})`);

      const vStart = strandVerts[s * 2];
      const vEnd = strandVerts[s * 2 + 1];
      // Root midpoint (seated -0.18 mm inside skin along -n)
      const mx0 = 0.5 * (pos.getX(vStart) + pos.getX(vStart + 1));
      const my0 = 0.5 * (pos.getY(vStart) + pos.getY(vStart + 1));
      const mz0 = 0.5 * (pos.getZ(vStart) + pos.getZ(vStart + 1));
      const rootErr = Math.hypot(mx0 - rx, my0 - ry, mz0 - rz) * 1000;
      if (rootErr > maxRootErrMm) maxRootErrMm = rootErr;

      // Non-root ring midpoints strictly outside local skin tangent plane (>= 0.15 mm)
      for (let v = vStart + 2; v < vEnd; v += 2) {
        const mx = 0.5 * (pos.getX(v) + pos.getX(v + 1));
        const my = 0.5 * (pos.getY(v) + pos.getY(v + 1));
        const mz = 0.5 * (pos.getZ(v) + pos.getZ(v + 1));
        const hMm = ((mx - rx) * nx + (my - ry) * ny + (mz - rz) * nz) * 1000;
        if (hMm < minNonRootClearMm) minNonRootClearMm = hMm;
        if (hMm > maxStandOffMm) maxStandOffMm = hMm;
      }
    }

    assert.ok(leftCount >= 120 && rightCount >= 120, `${label}: bilateral balance (${leftCount} L / ${rightCount} R)`);
    assert.ok(maxRootErrMm < 0.5, `${label}: roots anchored (${maxRootErrMm.toFixed(3)} mm < 0.5 mm)`);
    assert.ok(minNonRootClearMm >= 0.15, `${label}: non-root points clear skin (${minNonRootClearMm.toFixed(3)} mm >= 0.15 mm)`);
    assert.ok(maxStandOffMm < 22.0, `${label}: bounded rest stand-off (${maxStandOffMm.toFixed(2)} mm)`);

    ch.dispose();
  }
});

test('mesh, skinning & shader integrity: SkinnedMesh, uniform strand weights, balanced GLSL & valid skinParam', () => {
  const ch = buildHuman(people, { kind: 'man', seed: 17, age: 30, bmi: 23.5, axillaHair: 'natural', outfit: BARE, params: FAST });
  const mesh = ch.meshes.axillaHair;
  assert.ok(mesh && mesh.isSkinnedMesh, 'axillaHair is a SkinnedMesh');
  assert.equal(mesh.parent, ch.rig, 'axillaHair mounted on character.rig');
  assert.ok(!(ch.hairMeshes || []).includes(mesh), 'axillaHair is NOT placed inside character.hairMeshes');

  const g = mesh.geometry;
  const pos = g.getAttribute('position');
  const nrm = g.getAttribute('normal');
  const si = g.getAttribute('skinIndex');
  const sw = g.getAttribute('skinWeight');
  const nBones = ch.skeleton.bones.length;

  for (let i = 0; i < pos.count; i++) {
    assert.ok(Number.isFinite(pos.getX(i)) && Number.isFinite(pos.getY(i)) && Number.isFinite(pos.getZ(i)));
    const nl = Math.hypot(nrm.getX(i), nrm.getY(i), nrm.getZ(i));
    assert.ok(Math.abs(nl - 1) < 0.02, `unit normal (${nl}) at ${i}`);
    let sum = 0;
    for (let k = 0; k < 4; k++) {
      const bi = si.getComponent(i, k);
      const wi = sw.getComponent(i, k);
      assert.ok(bi >= 0 && bi < nBones, `valid bone index ${bi}`);
      assert.ok(wi >= -1e-6 && Number.isFinite(wi));
      sum += wi;
    }
    assert.ok(Math.abs(sum - 1) < 1e-3, `normalized skinWeight (${sum}) at ${i}`);
  }

  // Every vertex within a strand shares identical (skinIndex, skinWeight) -> zero rubbery stretch
  const { count, strandVerts } = ch.axillaHair.anchors;
  for (let s = 0; s < count; s++) {
    const vStart = strandVerts[s * 2];
    const vEnd = strandVerts[s * 2 + 1];
    for (let v = vStart + 1; v < vEnd; v++) {
      for (let k = 0; k < 4; k++) {
        assert.equal(si.getComponent(v, k), si.getComponent(vStart, k), `strand ${s} identical bone index`);
        assert.equal(sw.getComponent(v, k), sw.getComponent(vStart, k), `strand ${s} identical bone weight`);
      }
    }
  }

  // Body axillaCoord & skinParam bounds
  const bodyG = ch.meshes.body.geometry;
  const axC = bodyG.getAttribute('axillaCoord');
  const sp = bodyG.getAttribute('skinParam');
  assert.ok(axC && axC.count === bodyG.getAttribute('position').count && axC.itemSize === 4, 'body has vec4 axillaCoord');
  let activeAx = 0;
  for (let i = 0; i < axC.count; i++) {
    assert.ok(Number.isFinite(axC.getX(i)) && Number.isFinite(axC.getY(i)) && Number.isFinite(axC.getW(i)));
    if (axC.getW(i) > 0.01) activeAx++;
    assert.ok(sp.getX(i) >= 0.16 && sp.getX(i) <= 0.92, `skinParam.x roughness=${sp.getX(i)}`);
    assert.ok(sp.getZ(i) >= 0.02 && sp.getZ(i) <= 0.65, `skinParam.z oil=${sp.getZ(i)}`);
  }
  assert.ok(activeAx >= 80 && activeAx < 900, `localized axillaCoord mask (${activeAx} vertices)`);

  // Balanced GLSL delimiters and hoisted uniform derivative on both body & axillaHair materials
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  for (const [label, mat] of [['body', ch.meshes.body.material], ['axillaHair', mesh.material]]) {
    const shader = {
      uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms),
      vertexShader: THREE.ShaderLib.physical.vertexShader,
      fragmentShader: THREE.ShaderLib.physical.fragmentShader,
    };
    mat.onBeforeCompile(shader);
    const vs = resolveIncludes(shader.vertexShader);
    const fs = resolveIncludes(shader.fragmentShader);
    assert.deepEqual(delimiterDelta(vs), rawVsDelta, `${label} VS delimiters balanced`);
    assert.deepEqual(delimiterDelta(fs), rawFsDelta, `${label} FS delimiters balanced`);
    if (label === 'body') {
      const fnIdx = fs.indexOf('vec4 hbEvalAxillaDetail');
      const fwIdx = fs.indexOf('fwidth( axC.xy )', fnIdx);
      const retIdx = fs.indexOf('if ( aMask < 0.005 ) return', fnIdx);
      assert.ok(fnIdx > 0 && fwIdx > fnIdx && fwIdx < retIdx, 'fwidth(axC.xy) hoisted into uniform control flow');
    }
  }

  ch.dispose();
});

test('live style switching, blunt vs pointed tip ratios, uniform updates, and sleeve occlusion', () => {
  const ch = buildHuman(people, { kind: 'man', seed: 17, age: 30, axillaHair: 'natural', outfit: BARE, params: FAST });
  const u = ch.meshes.body.material.userData.uniforms;

  const seq = ['natural', 'trimmed', 'stubble', 'shaved', 'sparse', 'none', 'natural'];
  const tipRatios = {};
  const stipples = {};
  for (const style of seq) {
    ch.setAxillaHair(style);
    assert.equal(ch.axillaHair.config.style, style);
    tipRatios[style] = ch.axillaHair.tipWidthRatio;
    stipples[style] = u.uAxillaStyle.value.x;
    if (style === 'shaved' || style === 'none') {
      assert.equal(ch.meshes.axillaHair, undefined, `${style}: no 3D strand mesh`);
      assert.equal(ch.axillaHair.strandCount, 0);
    } else {
      assert.ok(ch.meshes.axillaHair && ch.axillaHair.strandCount > 0, `${style}: built strands`);
    }
  }
  assert.ok(tipRatios.natural < 0.25, `natural pointed tip (${tipRatios.natural})`);
  assert.ok(tipRatios.trimmed > tipRatios.natural * 3.0, `trimmed blunt tip (${tipRatios.trimmed})`);
  assert.ok(tipRatios.stubble > tipRatios.trimmed, `stubble bluntest tip (${tipRatios.stubble})`);
  assert.ok(stipples.stubble > stipples.shaved && stipples.shaved > stipples.sparse && stipples.none === 0,
    `follicle stipple ordering: stubble=${stipples.stubble.toFixed(2)}, shaved=${stipples.shaved.toFixed(2)}, sparse=${stipples.sparse.toFixed(2)}, none=${stipples.none.toFixed(2)}`);

  // Clothing sleeve occlusion via wear()
  for (const topType of ['none', 'tank']) {
    wear(people, ch, { top: { type: topType }, bottom: { type: 'none' }, shoes: { type: 'none' } });
    assert.equal(ch.meshes.axillaHair.visible, true, `${topType}: axillaHair visible`);
  }
  for (const topType of ['tee', 'hoodie', 'longsleeve']) {
    wear(people, ch, { top: { type: topType }, bottom: { type: 'none' }, shoes: { type: 'none' } });
    assert.equal(ch.meshes.axillaHair.visible, false, `${topType}: axillaHair occluded by sleeve`);
  }

  ch.dispose();
});

test('arm abduction (45 -> 90 -> 145 deg) + WASM joint correctives keep arc length and root lockstep', () => {
  const actor = createHuman(people, {
    seed: 17,
    kind: 'man',
    age: 30,
    bmi: 24,
    axillaHair: 'natural',
    outfit: BARE,
    params: FAST,
  });
  const c = actor.character;
  const bend = bendCharacter(people, learned, c);
  const mesh = c.meshes.axillaHair;
  const pos = mesh.geometry.getAttribute('position');
  const { count, anchorIdx, anchorBary, strandVerts, basePos } = c.axillaHair.anchors;

  // Measure rest strand arc lengths
  const arcLenOf = (arr, s) => {
    const vStart = strandVerts[s * 2];
    const vEnd = strandVerts[s * 2 + 1];
    let total = 0;
    let px = 0.5 * (arr[vStart * 3] + arr[(vStart + 1) * 3]);
    let py = 0.5 * (arr[vStart * 3 + 1] + arr[(vStart + 1) * 3 + 1]);
    let pz = 0.5 * (arr[vStart * 3 + 2] + arr[(vStart + 1) * 3 + 2]);
    for (let v = vStart + 2; v < vEnd; v += 2) {
      const mx = 0.5 * (arr[v * 3] + arr[(v + 1) * 3]);
      const my = 0.5 * (arr[v * 3 + 1] + arr[(v + 1) * 3 + 1]);
      const mz = 0.5 * (arr[v * 3 + 2] + arr[(v + 1) * 3 + 2]);
      total += Math.hypot(mx - px, my - py, mz - pz);
      px = mx; py = my; pz = mz;
    }
    return total;
  };
  const restArcs = Array.from({ length: count }, (_, s) => arcLenOf(basePos, s));

  const baseQ = c.human.byName.Bip01_L_UpperArm.quaternion.clone();
  const baseC = c.human.byName.Bip01_L_Clavicle.quaternion.clone();
  const qRot = new THREE.Quaternion();
  const Z = new THREE.Vector3(0, 0, 1);

  for (const abdDeg of [45, 90, 145]) {
    const dDeg = abdDeg - 45;
    c.human.byName.Bip01_L_UpperArm.quaternion.copy(baseQ).premultiply(qRot.setFromAxisAngle(Z, dDeg * Math.PI / 180));
    c.human.byName.Bip01_L_Clavicle.quaternion.copy(baseC).premultiply(qRot.setFromAxisAngle(Z, Math.max(0, dDeg * 0.22) * Math.PI / 180));
    c.human.solve();
    actor.root.updateMatrixWorld(true);
    bend.update({ rounds: 2 });

    const before = bend.core.before;
    const P0 = c.rest.positions;
    let maxArcDriftPct = 0;
    let maxRootTrackErrMm = 0;
    for (let s = 0; s < count; s++) {
      const lNow = arcLenOf(pos.array, s);
      const drift = Math.abs(lNow / restArcs[s] - 1) * 100;
      if (drift > maxArcDriftPct) maxArcDriftPct = drift;

      const i3 = s * 3;
      const v0 = anchorIdx[i3] * 3, v1 = anchorIdx[i3 + 1] * 3, v2 = anchorIdx[i3 + 2] * 3;
      const b0 = anchorBary[i3], b1 = anchorBary[i3 + 1], b2 = anchorBary[i3 + 2];
      const dx = b0 * (before[v0] - P0[v0]) + b1 * (before[v1] - P0[v1]) + b2 * (before[v2] - P0[v2]);
      const dy = b0 * (before[v0 + 1] - P0[v0 + 1]) + b1 * (before[v1 + 1] - P0[v1 + 1]) + b2 * (before[v2 + 1] - P0[v2 + 1]);
      const dz = b0 * (before[v0 + 2] - P0[v0 + 2]) + b1 * (before[v1 + 2] - P0[v1 + 2]) + b2 * (before[v2 + 2] - P0[v2 + 2]);

      const vStart = strandVerts[s * 2];
      const ex = (pos.array[vStart * 3] - basePos[vStart * 3]) - dx;
      const ey = (pos.array[vStart * 3 + 1] - basePos[vStart * 3 + 1]) - dy;
      const ez = (pos.array[vStart * 3 + 2] - basePos[vStart * 3 + 2]) - dz;
      const errMm = Math.hypot(ex, ey, ez) * 1000;
      if (errMm > maxRootTrackErrMm) maxRootTrackErrMm = errMm;
    }

    assert.ok(maxArcDriftPct < 0.1, `abd=${abdDeg}: arc length drift ${maxArcDriftPct.toFixed(4)}% < 0.1%`);
    assert.ok(maxRootTrackErrMm < 0.05, `abd=${abdDeg}: root tracks corrective skin (${maxRootTrackErrMm.toFixed(4)} mm < 0.05 mm)`);
  }

  // bend.off() restores rest positions bit-identically
  bend.off();
  let maxRestoreDiff = 0;
  for (let i = 0; i < pos.array.length; i++) {
    const d = Math.abs(pos.array[i] - basePos[i]);
    if (d > maxRestoreDiff) maxRestoreDiff = d;
  }
  assert.equal(maxRestoreDiff, 0, 'bend.off() restores axillaHair rest positions bit-identically');

  actor.dispose();
});
