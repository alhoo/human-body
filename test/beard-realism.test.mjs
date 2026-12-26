// node --test test/beard-realism.test.mjs
// Quantitative verification of realistic 3D facial hair: all 10 styles & aliases, live setBeard()
// switching, strict exterior-surface follicle filtering (zero oral-cavity/lip/nostril/eye leakage),
// regional anatomy (moustache, Van Dyke gap, mutton chops chin clearance, sub-labial hollows),
// dermal 5-o'clock shadow & clean-shaven restoration, age-coupled salt-and-pepper greying,
// shader GLSL balance, mipmap-preserved fiber atlas, hat/hairMotion compatibility, collar draping,
// and live FACS jaw/lip expression lockstep.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { people } from './node.mjs';
import { buildHuman, createHuman, wear } from '../src/character.js';
import {
  BEARDS,
  BEARD_STYLES,
  MOUSTACHES,
  MOUSTACHE_STYLES,
  beardClumpTexture,
  createBeardStrandMaterial,
  measureBeardContext,
  normalizeBeard,
  normalizeMoustache,
} from '../src/beardLook.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { createHairMotion } from '../src/hairMotion.js';

const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
const BALD = { hair: { style: 'bald', color: '#201814' } };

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

function beardMeshesOf(character) {
  return (character.hairMeshes ?? []).filter((m) => /^beard/.test(m.name));
}

function verifyBeardMeshIntegrity(character, label, expectCards) {
  const bMeshes = beardMeshesOf(character);
  if (!expectCards) {
    assert.equal(bMeshes.length, 0, `${label}: expected zero 3D beard meshes`);
    return bMeshes;
  }
  assert.ok(bMeshes.length >= 1, `${label}: expected >= 1 3D beard mesh`);
  const nBones = character.skeleton.bones.length;
  for (const m of bMeshes) {
    assert.ok(m.isSkinnedMesh, `${label}: ${m.name} is SkinnedMesh`);
    assert.equal(m.userData.isBeard, true, `${label}: ${m.name} tagged userData.isBeard`);
    assert.ok(m.customDepthMaterial?.map, `${label}: ${m.name} carries alpha-tested customDepthMaterial`);
    assert.equal(m.castShadow, true, `${label}: ${m.name} casts shadow`);
    assert.equal(m.receiveShadow, true, `${label}: ${m.name} receives shadow`);
    const g = m.geometry;
    for (const attr of ['position', 'normal', 'uv', 'color', 'beardTang', 'skinIndex', 'skinWeight']) {
      const a = g.getAttribute(attr);
      assert.ok(a && a.count > 0, `${label}: ${m.name} has attribute ${attr}`);
      for (let i = 0; i < a.array.length; i++) {
        assert.ok(Number.isFinite(a.array[i]), `${label}: ${m.name} ${attr}[${i}] finite`);
      }
    }
    const si = g.getAttribute('skinIndex');
    for (let i = 0; i < si.array.length; i++) {
      assert.ok(si.array[i] < nBones, `${label}: ${m.name} skinIndex in bounds`);
    }
    assert.ok(g.userData.beardBind?.count > 0, `${label}: ${m.name} carries beardBind metadata`);
  }
  return bMeshes;
}

function strandRootsOf(character, mesh) {
  const bind = mesh.geometry.userData.beardBind;
  const P = character.rest.positions;
  const roots = [];
  for (let i = 0; i < bind.count; i++) {
    const i0 = bind.tri[i * 3], i1 = bind.tri[i * 3 + 1], i2 = bind.tri[i * 3 + 2];
    const b0 = bind.bary[i * 3], b1 = bind.bary[i * 3 + 1], b2 = bind.bary[i * 3 + 2];
    roots.push({
      x: P[i0 * 3] * b0 + P[i1 * 3] * b1 + P[i2 * 3] * b2,
      y: P[i0 * 3 + 1] * b0 + P[i1 * 3 + 1] * b1 + P[i2 * 3 + 1] * b2,
      z: P[i0 * 3 + 2] * b0 + P[i1 * 3 + 2] * b1 + P[i2 * 3 + 2] * b2,
      tri: [i0, i1, i2],
      zone: bind.zone[i],
      len: bind.len[i],
      vStart: bind.vStart[i],
      vCount: bind.vCount[i],
    });
  }
  return roots;
}

test('styles, aliases, object config, and live setBeard() switching', () => {
  const allStyles = ['none', 'shadow', 'stubble', 'short', 'moustache', 'goatee', 'vanDyke', 'mutton', 'full', 'long'];
  assert.deepEqual(Object.keys(BEARDS).sort(), [...allStyles].sort());
  assert.deepEqual(Object.keys(BEARD_STYLES).sort(), [...allStyles].sort());

  // Aliases normalize cleanly
  assert.equal(normalizeBeard('mustache').style, 'moustache');
  assert.equal(normalizeBeard('vandyke').style, 'vanDyke');
  assert.equal(normalizeBeard('van_dyke').style, 'vanDyke');
  assert.equal(normalizeBeard('sideburns').style, 'mutton');
  assert.equal(normalizeBeard('chops').style, 'mutton');
  assert.equal(normalizeBeard('heavy').style, 'long');
  assert.equal(normalizeBeard('yeard').style, 'long');
  assert.equal(normalizeBeard('5oclock').style, 'shadow');
  assert.equal(normalizeBeard('boxed').style, 'short');
  assert.equal(normalizeBeard('trimmed').style, 'short');
  assert.equal(normalizeBeard(false).enabled, false);
  assert.equal(normalizeBeard('none').enabled, false);

  // Build across all 10 styles
  const man = buildHuman(people, { kind: 'man', seed: 19, age: 31, outfit: BARE, beard: 'none', params: BALD });
  for (const style of allStyles) {
    man.setBeard(style);
    assert.equal(man.params.beard, style);
    assert.equal(man.beard.style, style);
    verifyBeardMeshIntegrity(man, style, BEARD_STYLES[style].hasCards);
  }

  // Live switching sequence full -> stubble -> goatee -> none
  man.setBeard({ style: 'full', length: 1.2, density: 1.1, curl: 0.4 });
  verifyBeardMeshIntegrity(man, 'switch-full', true);
  man.setBeard('stubble');
  assert.equal(beardMeshesOf(man).length, 1);
  assert.equal(beardMeshesOf(man)[0].name, 'beardStubble');
  man.setBeard('goatee');
  verifyBeardMeshIntegrity(man, 'switch-goatee', true);
  man.setBeard('none');
  verifyBeardMeshIntegrity(man, 'switch-none', false);
  man.dispose();

  // Top-level beard option with alias
  const aliased = buildHuman(people, { kind: 'man', seed: 22, age: 35, outfit: BARE, beard: 'vandyke', params: BALD });
  assert.equal(aliased.params.beard, 'vanDyke');
  verifyBeardMeshIntegrity(aliased, 'top-level-vandyke', true);
  aliased.dispose();
});

test('anatomy: zero cavity/lip/nostril/eye leakage, style geometry, hollows, bald taper, and collar drape', () => {
  const lipsSet = new Set(people.rig.lips);

  // 1. Full beard checks
  const man = buildHuman(people, {
    kind: 'man',
    seed: 24,
    age: 34,
    beard: 'full',
    outfit: { top: { type: 'turtleneck', color: '#2b323d' }, bottom: { type: 'jeans', color: '#223042' }, shoes: { type: 'none' } },
    params: BALD,
  });
  const ctx = measureBeardContext(people, man);
  const fullMain = beardMeshesOf(man).find((m) => m.name === 'beard');
  const fullRoots = strandRootsOf(man, fullMain);
  assert.ok(fullRoots.length > 800, `full beard roots: ${fullRoots.length}`);

  let badLeak = 0;
  let hollowCount = 0;
  let soulCount = 0;
  let chinLenSum = 0, chinN = 0, sbLenSum = 0, sbN = 0;
  const hollowX = 0.56 * ctx.mouthHalfW;
  const hollowY = ctx.loLipY(ctx.mouthMidX + hollowX) - 0.0055 * ctx.k;
  for (const rt of fullRoots) {
    // Zero roots on excluded vertices (mouth_sock, lips, eyeballs, nostril interior)
    for (const vi of rt.tri) {
      if (ctx.isExcluded[vi] || lipsSet.has(vi) || people.paint[vi * 3 + 2] > 0) badLeak++;
    }
    const adxM = Math.abs(rt.x - ctx.mouthMidX);
    if (adxM < ctx.mouthHalfW * 1.01 && rt.y < ctx.upLipY(rt.x) + 0.0005 * ctx.k && rt.y > ctx.loLipY(rt.x) - 0.0005 * ctx.k) {
      badLeak++;
    }
    if (adxM < ctx.mouthHalfW * 1.0 && rt.y > ctx.ySubnasale(rt.x) + 0.0005 * ctx.k) {
      badLeak++;
    }
    if (Math.hypot((adxM - hollowX) / (0.006 * ctx.k), (rt.y - hollowY) / (0.004 * ctx.k)) < 1.0) hollowCount++;
    if (adxM < 0.006 * ctx.k && rt.y < ctx.loLipY(rt.x) - 0.001 * ctx.k && rt.y > ctx.mouthY - 0.018 * ctx.k) soulCount++;
    if (adxM < 0.018 * ctx.k && rt.y < ctx.chinY + 0.020 * ctx.k && rt.y > ctx.chinY - 0.012 * ctx.k) {
      chinLenSum += rt.len; chinN++;
    }
    if (Math.abs(rt.x - ctx.xMid) > 0.056 * ctx.k && rt.y > ctx.earY - 0.012 * ctx.k) {
      sbLenSum += rt.len; sbN++;
    }
  }
  assert.equal(badLeak, 0, 'zero follicles on mouth_sock, vermilion lips, eyeballs, or above subnasale');
  assert.ok(soulCount > hollowCount, `sub-labial hollows sparser than soul patch (soul=${soulCount}, hollow=${hollowCount})`);
  assert.ok(chinN > 20 && sbN > 10 && chinLenSum / chinN > (sbLenSum / sbN) * 1.8, 'chin strands markedly longer than sideburns');

  // Verify collar drape over turtleneck + cardigan without error
  wear(people, man, { top: { type: 'cardigan', color: '#4c5d52', open: 0.78 }, inner: { type: 'shirt', color: '#e6e1d6' }, bottom: { type: 'trousers', color: '#2f333a' }, shoes: { type: 'none' } });
  verifyBeardMeshIntegrity(man, 'full-cardigan', true);

  // 2. Moustache: strictly between upLipY and subnasale, tips clear of central mouthY
  man.setBeard('moustache');
  const stacheMesh = beardMeshesOf(man).find((m) => m.name === 'beard');
  const stacheRoots = strandRootsOf(man, stacheMesh);
  const stachePos = stacheMesh.geometry.getAttribute('position');
  let stacheBad = 0;
  for (const rt of stacheRoots) {
    if (rt.y > ctx.ySubnasale(rt.x) + 0.0018 * ctx.k || rt.y < ctx.mouthY - 0.012 * ctx.k) stacheBad++;
    if (Math.abs(rt.x - ctx.mouthMidX) < ctx.mouthHalfW * 0.96 && rt.y < ctx.upLipY(rt.x) + 0.0002 * ctx.k) stacheBad++;
    for (let k = 0; k < rt.vCount; k++) {
      const vi = rt.vStart + k;
      const px = stachePos.getX(vi), py = stachePos.getY(vi);
      if (Math.abs(px - ctx.mouthMidX) < ctx.mouthHalfW * 0.88 && py < ctx.mouthY - 0.0005 * ctx.k) stacheBad++;
    }
  }
  assert.equal(stacheBad, 0, 'moustache roots stay between upper lip and subnasale and tips clear oral fissure');

  // 3. Van Dyke has zero follicles in lateral oral-commissure connector gap; goatee populates connectors
  const countConnectors = (style) => {
    man.setBeard(style);
    const m = beardMeshesOf(man).find((x) => x.name === 'beard');
    return strandRootsOf(man, m).filter((rt) => {
      const adxM = Math.abs(rt.x - ctx.mouthMidX);
      return adxM > ctx.mouthHalfW + 0.002 * ctx.k && adxM < ctx.mouthHalfW + 0.009 * ctx.k
        && rt.y < ctx.mouthY - 0.003 * ctx.k && rt.y > ctx.mouthY - 0.018 * ctx.k;
    }).length;
  };
  const vdConn = countConnectors('vanDyke');
  const goateeConn = countConnectors('goatee');
  assert.equal(vdConn, 0, `vanDyke keeps connector gap clear (${vdConn})`);
  assert.ok(goateeConn > 12, `goatee populates oral-commissure connectors (${goateeConn})`);

  // 4. Mutton chops keep central chin follicle-free while populating sideburns & cheeks
  man.setBeard('mutton');
  const muttonRoots = strandRootsOf(man, beardMeshesOf(man).find((m) => m.name === 'beard'));
  const muttonChin = muttonRoots.filter((rt) => Math.abs(rt.x - ctx.mouthMidX) < 0.012 * ctx.k && rt.y < ctx.mouthY - 0.005 * ctx.k).length;
  assert.equal(muttonChin, 0, `mutton chops keep central chin free (${muttonChin})`);
  assert.ok(muttonRoots.length > 400, 'mutton chops populate cheeks/sideburns');

  man.dispose();
});

test('dermal follicle bed: shadow/stubble/short/full darken head & upper-neck body skin and restore cleanly on none', () => {
  const clean = buildHuman(people, { kind: 'man', seed: 33, age: 29, outfit: BARE, beard: 'none', params: BALD });
  const hCol0 = new Float32Array(clean.meshes.head.geometry.getAttribute('color').array);
  const hSp0 = new Float32Array(clean.meshes.head.geometry.getAttribute('skinParam').array);
  const bCol0 = new Float32Array(clean.meshes.body.geometry.getAttribute('color').array);
  const bSp0 = new Float32Array(clean.meshes.body.geometry.getAttribute('skinParam').array);
  const ctx = measureBeardContext(people, clean);

  const chinHeadIdx = [];
  const hp = clean.meshes.head.geometry.getAttribute('position');
  for (let i = 0; i < hp.count; i++) {
    if (Math.abs(hp.getX(i) - ctx.mouthMidX) < 0.015 * ctx.k && hp.getY(i) < ctx.chinY + 0.018 * ctx.k && hp.getY(i) > ctx.chinY - 0.004 * ctx.k && hp.getZ(i) > ctx.chinZ - 0.025 * ctx.k) {
      chinHeadIdx.push(i);
    }
  }
  const neckBodyIdx = [];
  const bp = clean.meshes.body.geometry.getAttribute('position');
  for (let i = 0; i < bp.count; i++) {
    if (Math.abs(bp.getX(i) - ctx.xMid) < 0.024 * ctx.k && bp.getY(i) > ctx.chinY - 0.032 * ctx.k && bp.getZ(i) > ctx.chinZ - 0.040 * ctx.k) {
      neckBodyIdx.push(i);
    }
  }
  assert.ok(chinHeadIdx.length > 5, 'matched chin vertices on head');
  assert.ok(neckBodyIdx.length > 3, 'matched sub-rimY upper-neck vertices on body');

  for (const style of ['shadow', 'stubble', 'short', 'full']) {
    clean.setBeard(style);
    const hc = clean.meshes.head.geometry.getAttribute('color');
    const hs = clean.meshes.head.geometry.getAttribute('skinParam');
    let dLum = 0, dRough = 0, dOil = 0;
    for (const i of chinHeadIdx) {
      dLum += (hc.getX(i) + hc.getY(i) + hc.getZ(i)) - (hCol0[i * 3] + hCol0[i * 3 + 1] + hCol0[i * 3 + 2]);
      dRough += hs.getX(i) - hSp0[i * 4];
      dOil += hs.getZ(i) - hSp0[i * 4 + 2];
    }
    assert.ok(dLum / chinHeadIdx.length < -0.05, `${style} darkens chin skin (${(dLum / chinHeadIdx.length).toFixed(3)})`);
    assert.ok(dRough / chinHeadIdx.length > 0.04, `${style} raises follicle bed roughness`);
    assert.ok(dOil / chinHeadIdx.length < -0.02, `${style} lowers specular oil sheen`);

    if (style === 'full') {
      const bc = clean.meshes.body.geometry.getAttribute('color');
      let bdLum = 0;
      for (const i of neckBodyIdx) {
        bdLum += (bc.getX(i) + bc.getY(i) + bc.getZ(i)) - (bCol0[i * 3] + bCol0[i * 3 + 1] + bCol0[i * 3 + 2]);
      }
      assert.ok(bdLum / neckBodyIdx.length < -0.02, `full beard shades sub-rimY upper neck (${(bdLum / neckBodyIdx.length).toFixed(3)})`);
    }
  }

  // Clean-shaven restoration matches baseline within 1e-6
  clean.setBeard('none');
  const hcAfter = clean.meshes.head.geometry.getAttribute('color').array;
  const hsAfter = clean.meshes.head.geometry.getAttribute('skinParam').array;
  const bcAfter = clean.meshes.body.geometry.getAttribute('color').array;
  const bsAfter = clean.meshes.body.geometry.getAttribute('skinParam').array;
  let maxErr = 0;
  for (let i = 0; i < hCol0.length; i++) maxErr = Math.max(maxErr, Math.abs(hcAfter[i] - hCol0[i]));
  for (let i = 0; i < hSp0.length; i++) maxErr = Math.max(maxErr, Math.abs(hsAfter[i] - hSp0[i]));
  for (let i = 0; i < bCol0.length; i++) maxErr = Math.max(maxErr, Math.abs(bcAfter[i] - bCol0[i]));
  for (let i = 0; i < bSp0.length; i++) maxErr = Math.max(maxErr, Math.abs(bsAfter[i] - bSp0[i]));
  assert.ok(maxErr < 1e-6, `setBeard('none') restores pristine skin within ${maxErr}`);
  clean.dispose();
});

test('age-coupled salt-and-pepper greying, texture mipmaps, and balanced GLSL shader expansion', () => {
  const colorStats = (character) => {
    const col = beardMeshesOf(character).find((m) => m.name === 'beard').geometry.getAttribute('color');
    let sum = 0, sum2 = 0, n = col.count;
    for (let i = 0; i < n; i++) {
      const l = 0.2126 * col.getX(i) + 0.7152 * col.getY(i) + 0.0722 * col.getZ(i);
      sum += l; sum2 += l * l;
    }
    const mean = sum / n;
    return { mean, sd: Math.sqrt(Math.max(0, sum2 / n - mean * mean)) };
  };

  const young = buildHuman(people, { kind: 'man', seed: 41, age: 24, outfit: BARE, beard: { style: 'full', color: '#1b1410' }, params: BALD });
  const older = buildHuman(people, { kind: 'man', seed: 41, age: 64, outfit: BARE, beard: { style: 'full', color: '#1b1410' }, params: BALD });
  const sY = colorStats(young);
  const sO = colorStats(older);
  assert.ok(sO.mean > sY.mean * 2.0, `64yo dark beard auto-greys (mean ${sO.mean.toFixed(3)} vs 24yo ${sY.mean.toFixed(3)})`);
  assert.ok(sO.sd > sY.sd * 2.0, `64yo salt-and-pepper has higher luma variance (sd ${sO.sd.toFixed(3)} vs ${sY.sd.toFixed(3)})`);

  // Explicit grey overrides
  older.setBeard({ style: 'full', color: '#1b1410', grey: 0 });
  const sNoGrey = colorStats(older);
  older.setBeard({ style: 'full', color: '#1b1410', grey: 0.75 });
  const sHeavyGrey = colorStats(older);
  assert.ok(Math.abs(sNoGrey.mean - sY.mean) < 0.01, 'grey:0 disables auto-greying');
  assert.ok(sHeavyGrey.mean > sO.mean, 'grey:0.75 increases silver strand share');
  young.dispose();
  older.dispose();

  // Texture mipmap & clear tip border check
  const tex = beardClumpTexture();
  assert.equal(tex.image.width, 512);
  assert.equal(tex.image.height, 512);
  assert.ok(tex.mipmaps.length >= 10 && tex.mipmaps.at(-1).width === 1);
  let tipOpaque = 0;
  const lastRow = (512 - 1) * 512 * 4;
  for (let x = 0; x < 512; x++) if (tex.image.data[lastRow + x * 4 + 3] > 16) tipOpaque++;
  assert.equal(tipOpaque, 0, 'beard fiber atlas tapers strictly to alpha=0 before v=1.0');

  // Shader expansion balance check
  const rawVs = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFs = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  const { mat } = createBeardStrandMaterial({ alphaTest: 0.25, kind: 'test' });
  const shader = {
    uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms),
    vertexShader: THREE.ShaderLib.physical.vertexShader,
    fragmentShader: THREE.ShaderLib.physical.fragmentShader,
  };
  mat.onBeforeCompile(shader);
  assert.deepEqual(delimiterDelta(resolveIncludes(shader.vertexShader)), rawVs, 'beard VS delimiters balanced');
  assert.deepEqual(delimiterDelta(resolveIncludes(shader.fragmentShader)), rawFs, 'beard FS delimiters balanced');
  mat.dispose();
});

test('hat preservation, hairMotion safety, and FACS expression jaw/lip lockstep', () => {
  // 1. Hat preserves 3D beard while suppressing scalp hair; hairMotion returns null on bald bearded man
  const baldMan = createHuman(people, { kind: 'man', seed: 12, age: 40, outfit: BARE, beard: 'full', params: BALD });
  wear(people, baldMan.character, { top: { type: 'tee', color: '#334455' }, bottom: { type: 'jeans', color: '#223344' }, shoes: { type: 'none' }, hat: { type: 'beanie', color: '#445566' } });
  assert.ok(baldMan.character.garments.some((g) => g.name === 'hat'));
  verifyBeardMeshIntegrity(baldMan.character, 'bald-beanie', true);
  assert.equal(createHairMotion(people, baldMan.character), null, 'createHairMotion safely skips beard-only character');

  // 2. FACS expression lockstep (both with explicit outPositions and omitted outPositions)
  const c = baldMan.character;
  const P0 = new Float32Array(c.rest.positions);
  const face = createFaceExpression(people, c, P0);
  const mainBeard = beardMeshesOf(c).find((m) => m.name === 'beard');
  const posAttr = mainBeard.geometry.getAttribute('position');
  const restCopy = new Float32Array(mainBeard.geometry.userData.beardBind.restPos);
  const roots = strandRootsOf(c, mainBeard);
  const ctx = measureBeardContext(people, c);

  const out = new Float32Array(P0.length);
  face.apply({ jawOpen: 0.65, smile: 0.85, lipPart: 0.5 }, out);

  // Chin roots track deformed chin skin downward & backward around TMJ while preserving short segment length
  let chinDropSum = 0, chinDropN = 0, maxSegDelta = 0;
  for (const rt of roots) {
    const adxM = Math.abs(rt.x - ctx.mouthMidX);
    if (adxM < 0.015 * ctx.k && rt.y < ctx.chinY + 0.018 * ctx.k && rt.y > ctx.chinY - 0.008 * ctx.k) {
      const r0y = 0.5 * (restCopy[rt.vStart * 3 + 1] + restCopy[(rt.vStart + 1) * 3 + 1]);
      const r1y = 0.5 * (posAttr.getY(rt.vStart) + posAttr.getY(rt.vStart + 1));
      chinDropSum += r0y - r1y;
      chinDropN++;
    }
    // Check segment rigidity for short/medium non-hanging strands
    if (rt.len <= 0.030) {
      const pairs = rt.vCount >> 1;
      for (let p = 0; p < pairs - 1; p++) {
        const a = rt.vStart + p * 2, b = a + 2;
        const d0 = Math.hypot(restCopy[b * 3] - restCopy[a * 3], restCopy[b * 3 + 1] - restCopy[a * 3 + 1], restCopy[b * 3 + 2] - restCopy[a * 3 + 2]);
        const d1 = Math.hypot(posAttr.getX(b) - posAttr.getX(a), posAttr.getY(b) - posAttr.getY(a), posAttr.getZ(b) - posAttr.getZ(a));
        maxSegDelta = Math.max(maxSegDelta, Math.abs(d1 - d0));
      }
    }
  }
  assert.ok(chinDropN > 15 && (chinDropSum / chinDropN) * 1000 > 5.0, `chin beard drops ${((chinDropSum / chinDropN) * 1000).toFixed(2)} mm with jaw`);
  assert.ok(maxSegDelta < 0.00025, `short/medium beard segment delta ${(maxSegDelta * 1000).toFixed(4)} mm < 0.25 mm`);

  // Verify omitted outPositions still updates beard live
  const yAfterWithOut = posAttr.getY(roots[0].vStart);
  face.apply({});
  const yNeutral = posAttr.getY(roots[0].vStart);
  face.apply({ jawOpen: 0.65, smile: 0.85, lipPart: 0.5 });
  const yAfterNoOut = posAttr.getY(roots[0].vStart);
  assert.ok(Math.abs(yAfterNoOut - yAfterWithOut) < 1e-6, 'face.apply(weights) without outPositions syncs beard identically');
  assert.ok(Math.abs(yNeutral - restCopy[roots[0].vStart * 3 + 1]) < 1e-6, 'neutral expression restores exact beard rest position');

  baldMan.dispose();

  // 3. Long-haired bearded man: createHairMotion simulates scalp hair and leaves beard meshes untouched
  const longMan = createHuman(people, {
    kind: 'man',
    seed: 15,
    age: 35,
    outfit: BARE,
    beard: 'short',
    params: { hair: { style: 'long', color: '#2b1e16' } },
  });
  const hm = createHairMotion(people, longMan.character, { guides: 48, rate: 60 });
  assert.ok(hm, 'createHairMotion runs for long-haired bearded man');
  const beardList = beardMeshesOf(longMan.character);
  assert.ok(beardList.length >= 1 && beardList.every((m) => m.visible), 'beard meshes stay visible and owned outside hairMotion');
  hm.dispose();
  longMan.dispose();
});

test('independent moustaches: all 10 styles, aliases, beardstache, chin-curtain, geometry & FACS', () => {
  const mStyles = ['none', 'shadow', 'stubble', 'natural', 'chevron', 'pencil', 'handlebar', 'walrus', 'horseshoe', 'english'];
  assert.deepEqual(Object.keys(MOUSTACHES).sort(), [...mStyles].sort());
  assert.deepEqual(Object.keys(MOUSTACHE_STYLES).sort(), [...mStyles].sort());

  // Aliases
  assert.equal(normalizeMoustache('mustache').style, 'natural');
  assert.equal(normalizeMoustache('classic').style, 'natural');
  assert.equal(normalizeMoustache(true).style, 'natural');
  assert.equal(normalizeMoustache('imperial').style, 'english');
  assert.equal(normalizeMoustache('biker').style, 'horseshoe');
  assert.equal(normalizeMoustache('fumanchu').style, 'horseshoe');
  assert.equal(normalizeMoustache('fu_manchu').style, 'horseshoe');
  assert.equal(normalizeMoustache('fu-manchu').style, 'horseshoe');
  assert.equal(normalizeMoustache('5oclock').style, 'shadow');
  assert.equal(normalizeMoustache(false).enabled, false);
  assert.equal(normalizeMoustache('none').enabled, false);
  assert.equal(normalizeMoustache(0, { style: 'full', enabled: true }).style, 'none');

  // Moustache-only names passed to normalizeBeard map to beard: 'moustache' + sub-style
  for (const ms of ['chevron', 'pencil', 'handlebar', 'walrus', 'english']) {
    const nb = normalizeBeard(ms);
    assert.equal(nb.style, 'moustache', `normalizeBeard('${ms}').style === 'moustache'`);
    assert.equal(nb.moustacheConfig.style, ms, `normalizeBeard('${ms}').moustacheConfig.style === '${ms}'`);
  }

  // Standalone build across all 10 moustache styles + live setMoustache / setMustache
  const man = buildHuman(people, { kind: 'man', seed: 27, age: 33, outfit: BARE, beard: 'none', moustache: 'none', params: BALD });
  const ctx = measureBeardContext(people, man);
  for (const ms of mStyles) {
    man.setMoustache(ms);
    assert.equal(man.moustache.style, ms);
    assert.equal(man.params.moustache, ms);
    verifyBeardMeshIntegrity(man, `moustache-${ms}`, MOUSTACHE_STYLES[ms].hasCards);
  }
  man.setMustache('chevron');
  assert.equal(man.moustache.style, 'chevron');
  man.dispose();

  // Standalone top-level moustache option (and US spelling alias)
  const standalone = buildHuman(people, { kind: 'man', seed: 28, age: 30, outfit: BARE, moustache: 'handlebar', params: BALD });
  const sCtx = measureBeardContext(people, standalone);
  assert.equal(standalone.beard.style, 'none');
  assert.equal(standalone.moustache.style, 'handlebar');
  verifyBeardMeshIntegrity(standalone, 'standalone-handlebar', true);

  // Handlebar geometry: wide wings + upward tip curl
  const hbMesh = beardMeshesOf(standalone).find((m) => m.name === 'beard');
  const hbPos = hbMesh.geometry.getAttribute('position');
  let hbMinX = Infinity, hbMaxX = -Infinity;
  let hbMidMinY = Infinity, hbTipMaxY = -Infinity;
  for (let i = 0; i < hbPos.count; i++) {
    const px = hbPos.getX(i), py = hbPos.getY(i);
    hbMinX = Math.min(hbMinX, px);
    hbMaxX = Math.max(hbMaxX, px);
    const adx = Math.abs(px - sCtx.mouthMidX);
    if (adx > sCtx.mouthHalfW * 0.85 && adx < sCtx.mouthHalfW * 1.25) {
      hbMidMinY = Math.min(hbMidMinY, py);
    }
    if (adx > sCtx.mouthHalfW * 1.25) {
      hbTipMaxY = Math.max(hbTipMaxY, py);
    }
  }
  const hbSpan = hbMaxX - hbMinX;
  assert.ok(hbSpan > 2 * sCtx.mouthHalfW * 1.25, `handlebar span ${(hbSpan * 1000).toFixed(1)} mm > 1.25x mouth width`);
  assert.ok(hbTipMaxY > hbMidMinY + 0.002, `handlebar tip curls upward (${((hbTipMaxY - hbMidMinY) * 1000).toFixed(2)} mm)`);

  // FACS smile lifts handlebar wings
  const hbRestY = new Float32Array(hbPos.count);
  for (let i = 0; i < hbPos.count; i++) hbRestY[i] = hbPos.getY(i);
  const hbFace = createFaceExpression(people, standalone, new Float32Array(standalone.rest.positions));
  hbFace.apply({ jawOpen: 0.6, smile: 0.7, lipPart: 0.5 });
  let wingLiftSum = 0, wingLiftN = 0;
  for (let i = 0; i < hbPos.count; i++) {
    if (Math.abs(hbPos.getX(i) - sCtx.mouthMidX) > sCtx.mouthHalfW * 1.20) {
      wingLiftSum += hbPos.getY(i) - hbRestY[i];
      wingLiftN++;
    }
  }
  assert.ok(wingLiftN > 20 && (wingLiftSum / wingLiftN) > 0.001, `handlebar wings lift on smile (${((wingLiftSum / Math.max(1, wingLiftN)) * 1000).toFixed(2)} mm)`);
  standalone.dispose();

  // Beardstache: { beard: 'stubble', moustache: 'chevron' } emits BOTH beardStubble and beard+beardFine
  const bsMan = buildHuman(people, { kind: 'man', seed: 31, age: 34, outfit: BARE, beard: 'stubble', moustache: 'chevron', params: BALD });
  const bCtx = measureBeardContext(people, bsMan);
  const bsNames = beardMeshesOf(bsMan).map((m) => m.name).sort();
  assert.deepEqual(bsNames, ['beard', 'beardFine', 'beardStubble'], `beardstache emits all 3 meshes (${bsNames.join(', ')})`);

  // setBeard re-derives auto-coupled moustache only when not explicit, preserves explicit moustache
  bsMan.setBeard('full');
  assert.equal(bsMan.moustache.style, 'chevron', 'explicit moustache preserved across setBeard');
  bsMan.setMoustache(null);
  assert.equal(bsMan.moustache.style, 'natural', 'setMoustache(null) re-couples to full beard');
  bsMan.setBeard('stubble');
  assert.equal(bsMan.moustache.style, 'stubble', 'auto-coupled moustache follows setBeard');

  // Chin-curtain: { beard: 'full', moustache: 'none' } has zero upper-lip (zone === 0) follicles
  bsMan.setBeard('full');
  bsMan.setMoustache('none');
  const ccRoots = beardMeshesOf(bsMan).flatMap((m) => strandRootsOf(bsMan, m));
  const ccUpperLip = ccRoots.filter((rt) => rt.zone === 0).length;
  assert.equal(ccUpperLip, 0, `chin-curtain has 0 upper-lip zone-0 follicles (${ccUpperLip})`);

  // English moustache span > 2 * mouthHalfW * 1.30
  bsMan.setBeard('none');
  bsMan.setMoustache('english');
  const engPos = beardMeshesOf(bsMan).find((m) => m.name === 'beard').geometry.getAttribute('position');
  let engMinX = Infinity, engMaxX = -Infinity;
  for (let i = 0; i < engPos.count; i++) {
    engMinX = Math.min(engMinX, engPos.getX(i));
    engMaxX = Math.max(engMaxX, engPos.getX(i));
  }
  assert.ok((engMaxX - engMinX) > 2 * bCtx.mouthHalfW * 1.30, `english span ${((engMaxX - engMinX) * 1000).toFixed(1)} mm > 1.30x mouth width`);

  // Pencil moustache: bare upper philtrum + central philtrum gap
  bsMan.setMoustache('pencil');
  const penRoots = strandRootsOf(bsMan, beardMeshesOf(bsMan).find((m) => m.name === 'beard'));
  const penCenterGap = penRoots.filter((rt) => Math.abs(rt.x - bCtx.mouthMidX) < 0.0008 * bCtx.k).length;
  const penUpperBare = penRoots.filter((rt) => rt.y > bCtx.upLipY(rt.x) + 0.0068 * bCtx.k).length;
  assert.equal(penCenterGap, 0, `pencil maintains crisp central philtrum gap (${penCenterGap})`);
  assert.equal(penUpperBare, 0, `pencil leaves upper philtrum bare (${penUpperBare})`);

  // Horseshoe moustache: lateral pipes populated + central chin empty
  bsMan.setMoustache('horseshoe');
  const hsRoots = strandRootsOf(bsMan, beardMeshesOf(bsMan).find((m) => m.name === 'beard'));
  const hsPipes = hsRoots.filter((rt) => {
    const adxM = Math.abs(rt.x - bCtx.mouthMidX);
    return adxM > bCtx.mouthHalfW + 0.001 * bCtx.k && rt.y < bCtx.mouthY - 0.006 * bCtx.k;
  }).length;
  const hsCentralChin = hsRoots.filter((rt) => Math.abs(rt.x - bCtx.mouthMidX) < bCtx.mouthHalfW * 0.65 && rt.y < bCtx.mouthY - 0.008 * bCtx.k).length;
  assert.ok(hsPipes > 25, `horseshoe populates lateral pipes (${hsPipes})`);
  assert.equal(hsCentralChin, 0, `horseshoe keeps central chin clear (${hsCentralChin})`);

  // Walrus moustache: lower overhang than natural + clears open mouth during FACS speech/jawOpen
  bsMan.setMoustache('natural');
  const natPos = beardMeshesOf(bsMan).find((m) => m.name === 'beard').geometry.getAttribute('position');
  let natMinY = Infinity;
  for (let i = 0; i < natPos.count; i++) {
    if (Math.abs(natPos.getX(i) - bCtx.mouthMidX) < bCtx.mouthHalfW * 0.85) natMinY = Math.min(natMinY, natPos.getY(i));
  }
  bsMan.setMoustache('walrus');
  const walMesh = beardMeshesOf(bsMan).find((m) => m.name === 'beard');
  const walPos = walMesh.geometry.getAttribute('position');
  let walMinY = Infinity;
  for (let i = 0; i < walPos.count; i++) {
    if (Math.abs(walPos.getX(i) - bCtx.mouthMidX) < bCtx.mouthHalfW * 0.85) walMinY = Math.min(walMinY, walPos.getY(i));
  }
  assert.ok(walMinY < natMinY - 0.002, `walrus overhangs lower than natural (${((natMinY - walMinY) * 1000).toFixed(2)} mm lower)`);

  const walFace = createFaceExpression(people, bsMan, new Float32Array(bsMan.rest.positions));
  walFace.apply({ jawOpen: 0.6, smile: 0.7, lipPart: 0.5 });
  let walOpenBad = 0;
  const walRoots = strandRootsOf(bsMan, walMesh);
  for (const rt of walRoots) {
    if (rt.zone !== 0) continue;
    for (let k = 0; k < rt.vCount; k++) {
      const vi = rt.vStart + k;
      if (Math.abs(walPos.getX(vi) - bCtx.mouthMidX) < bCtx.mouthHalfW * 0.85 && walPos.getY(vi) < bCtx.mouthY + 0.0010 * bCtx.k) {
        walOpenBad++;
      }
    }
  }
  assert.equal(walOpenBad, 0, `walrus tips clear open mouth under jawOpen/lipPart (${walOpenBad})`);
  bsMan.dispose();
});
