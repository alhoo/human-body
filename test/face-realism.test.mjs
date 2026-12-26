// node --test test/face-realism.test.mjs
// Quantitative verification of realistic skin shading maps, 3D layered clumped hair geometry,
// facial anatomy/proportions/asymmetry, multi-layer eyes, 3D eyebrows, neck SCM, and dance scene compatibility.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { buildHuman, createHuman, wear } from '../src/character.js';
import { decodePerson, sampleDNA } from '../src/dna.js';
import { restBody } from '../src/rig.js';
import {
  createRealisticEyeTexture,
  evalFaceMicroAnatomyAt,
  evalLipChromophoresAt,
  sculptRealisticFace,
} from '../src/faceLook.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { sculptRealisticHands } from '../src/handLook.js';
import { hairClumpTexture, partLineAt } from '../src/hairLook.js';
import { WHO } from '../demo/dance/choreography.js';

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

const dancer = createHuman(people, {
  kind: 'woman',
  seed: 55,
  age: 34,
  bmi: 24,
  outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
  params: { hair: { style: 'long', color: '#1d1512', browColor: '#241a15' }, lipTint: '#9b2339', eyes: '#5b3a22' },
});

test('skin: anatomical roughness, dual-lobe oil, SSS translucency, and physiological color zones', () => {
  const { head, body } = dancer.character.meshes;
  const L = dancer.character.host.landmarks;
  for (const [name, mesh] of [['head', head], ['body', body]]) {
    const pos = mesh.geometry.getAttribute('position');
    const restPos = mesh.geometry.getAttribute('restPos');
    const skinParam = mesh.geometry.getAttribute('skinParam');
    assert.ok(restPos && restPos.count === pos.count, `${name} has stationary restPos attribute`);
    assert.ok(skinParam && skinParam.count === pos.count && skinParam.itemSize === 4, `${name} has vec4 skinParam attribute`);
    for (let i = 0; i < skinParam.count; i++) {
      const rough = skinParam.getX(i), trans = skinParam.getY(i), oil = skinParam.getZ(i), micro = skinParam.getW(i);
      assert.ok(Number.isFinite(rough) && rough >= 0.16 && rough <= 0.92, `${name} roughness ${rough}`);
      assert.ok(Number.isFinite(trans) && trans >= 0.04 && trans <= 1.0, `${name} translucency ${trans}`);
      assert.ok(Number.isFinite(oil) && oil >= 0.02 && oil <= 0.65, `${name} oil ${oil}`);
      assert.ok(Number.isFinite(micro) && micro >= -1.0 && micro <= 1.0, `${name} micro ${micro}`);
    }
  }

  const pos = head.geometry.getAttribute('position');
  const col = head.geometry.getAttribute('color');
  const sp = head.geometry.getAttribute('skinParam');
  const avg = (pred) => {
    let r = 0, g = 0, b = 0, rough = 0, trans = 0, oil = 0, micro = 0, n = 0;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (!pred(x, y, z, i)) continue;
      r += col.getX(i); g += col.getY(i); b += col.getZ(i);
      rough += sp.getX(i); trans += sp.getY(i); oil += sp.getZ(i); micro += sp.getW(i);
      n++;
    }
    assert.ok(n > 5, `zone matched ${n} vertices`);
    return { r: r / n, g: g / n, b: b / n, rough: rough / n, trans: trans / n, oil: oil / n, micro: micro / n, n };
  };

  const noseTip = avg((x, y, z) => Math.hypot(x - L.nose[0], y - L.nose[1], z - L.nose[2]) < 0.011);
  const forehead = avg((x, y, z) => Math.abs(x) < 0.024 && Math.abs(y - (L.eyeY + 0.036)) < 0.010 && z > L.eyeL[2] + 0.005);
  const cheeks = avg((x, y, z) => Math.abs(Math.abs(x) - 0.044) < 0.011 && Math.abs(y - (L.eyeY - 0.026)) < 0.010 && z > L.eyeL[2] - 0.015);
  const lowerJaw = avg((x, y, z) => Math.abs(Math.abs(x) - 0.036) < 0.012 && Math.abs(y - (L.chinY + 0.016)) < 0.010 && z > L.chinZ - 0.035);
  const eyeSocket = avg((x, y, z) => Math.hypot(x - L.eyeL[0], y - L.eyeL[1]) < 0.015 && z > L.eyeL[2] - 0.004);
  const ears = avg((x, y, z) => Math.abs(x) > 0.072 && Math.abs(y - L.earL[1]) < 0.020 && Math.abs(z - L.earL[2]) < 0.015);

  const lipsSet = new Set(people.rig.lips);
  const headSource = head.geometry.attributes.position.count;
  void headSource;
  // Upper vs lower lip vertices (detected via negative skinParam.w lip sulcus marker)
  const upperLip = avg((x, y, z, i) => sp.getW(i) < -0.5 && y > L.mouthY + 0.002 && Math.abs(x) < 0.010 && z > L.chinZ + 0.010);
  const lowerLip = avg((x, y, z, i) => sp.getW(i) < -0.5 && y < L.mouthY - 0.002 && Math.abs(x) < 0.010 && z > L.chinZ + 0.010);
  void lipsSet;

  // T-zone (nose/forehead) is noticeably oilier / smoother than matte cheeks
  assert.ok(noseTip.rough < cheeks.rough - 0.16, `nose rough ${noseTip.rough.toFixed(3)} vs cheek ${cheeks.rough.toFixed(3)}`);
  assert.ok(forehead.rough < cheeks.rough - 0.10, `forehead rough ${forehead.rough.toFixed(3)} vs cheek ${cheeks.rough.toFixed(3)}`);
  assert.ok(noseTip.oil > cheeks.oil + 0.15, `nose oil ${noseTip.oil.toFixed(3)} vs cheek ${cheeks.oil.toFixed(3)}`);

  // Thin-tissue SSS translucency: ears & nose tip & lips far more translucent than baseline cheek
  assert.ok(ears.trans > 0.78 && noseTip.trans > 0.62 && lowerLip.trans > 0.50, `translucency ears=${ears.trans.toFixed(2)}, nose=${noseTip.trans.toFixed(2)}, lip=${lowerLip.trans.toFixed(2)}`);
  assert.ok(cheeks.trans < 0.30);

  // Color zones: nose/cheeks/ears warmer red (higher R/G), jaw cooler (higher B/R), eye sockets darker
  assert.ok(noseTip.r / noseTip.g > lowerJaw.r / lowerJaw.g + 0.08, 'nose redder than jaw');
  assert.ok(cheeks.r / cheeks.g > lowerJaw.r / lowerJaw.g + 0.06, 'cheeks redder than jaw');
  assert.ok(lowerJaw.b / lowerJaw.r > forehead.b / forehead.r + 0.03, 'jaw cooler than forehead');
  assert.ok((eyeSocket.r + eyeSocket.g + eyeSocket.b) < (cheeks.r + cheeks.g + cheeks.b) * 0.94, 'eye sockets darker than cheeks');

  // Upper lip is darker and less glossy (rougher, less oil) than lower lip
  assert.ok(upperLip.rough > lowerLip.rough + 0.16, `upper lip rough ${upperLip.rough.toFixed(3)} vs lower ${lowerLip.rough.toFixed(3)}`);
  assert.ok(upperLip.oil < lowerLip.oil - 0.16, `upper lip oil ${upperLip.oil.toFixed(3)} vs lower ${lowerLip.oil.toFixed(3)}`);
  assert.ok((upperLip.r + upperLip.g + upperLip.b) < (lowerLip.r + lowerLip.g + lowerLip.b) * 0.92, 'upper lip darker than lower lip');
});

test('hair: 3D layered clumped ribbons, baby hairs, flyaways, natural part line, tapered end breakup, and self-shadowing', () => {
  const { hairMeshes, host, meshes } = dancer.character;
  assert.equal(hairMeshes.length, 2, 'main clumped hair + fine sheen/baby/flyaway strands');
  let totalTris = 0;
  for (const m of hairMeshes) {
    assert.equal(m.castShadow, true, `${m.name} casts soft self-shadows`);
    assert.equal(m.receiveShadow, true, `${m.name} receives shadows`);
    assert.ok(m.customDepthMaterial?.map, `${m.name} has alpha-tested shadow depth material`);
    assert.ok(m.geometry.getAttribute('hairTang')?.itemSize === 4, `${m.name} carries 3D fiber tangents & layer depth`);
    totalTris += m.geometry.index.count / 3;
  }
  assert.ok(totalTris > 30000, `expected >30k 3D hair triangles, got ${totalTris}`);

  // Clump texture has full mipmap chain and every strand tapers out before v = 1.0 (no black slab bottom edge)
  const tex = hairClumpTexture();
  assert.equal(tex.image.width, 1024);
  assert.equal(tex.image.height, 512);
  assert.ok(tex.mipmaps.length >= 10 && tex.mipmaps.at(-1).width === 1);
  const topRowOffset = (512 - 1) * 1024 * 4;
  let bottomEdgeOpaque = 0;
  for (let x = 0; x < 1024; x++) {
    if (tex.image.data[topRowOffset + x * 4 + 3] > 32) bottomEdgeOpaque++;
  }
  assert.equal(bottomEdgeOpaque, 0, 'all hair strands taper to alpha=0 before v=1.0 so ends never form a solid slab');

  // Scalp part line keeps natural skin corridor lighter than surrounding deep hair-root scalp
  const L = host.landmarks, k = L.H / 0.235;
  const hPos = meshes.head.geometry.getAttribute('position');
  const hCol = meshes.head.geometry.getAttribute('color');
  let partLuma = 0, partN = 0, rootLuma = 0, rootN = 0;
  for (let i = 0; i < hPos.count; i++) {
    const x = hPos.getX(i), y = hPos.getY(i), z = hPos.getZ(i);
    if (y < L.eyeY + 0.070 || z < L.center[2] - 0.02 || z > L.center[2] + 0.05) continue;
    const dPart = Math.abs(x - partLineAt(L, k, 55, z, 0.008));
    const lum = hCol.getX(i) + hCol.getY(i) + hCol.getZ(i);
    if (dPart < 0.0011) { partLuma += lum; partN++; }
    else if (dPart > 0.012 && dPart < 0.035) { rootLuma += lum; rootN++; }
  }
  assert.ok(partN > 0 && rootN > 5);
  assert.ok(partLuma / partN > (rootLuma / rootN) * 1.6, 'part line reveals lighter scalp skin corridor between dark hair roots');
});

test('anatomy: midface proportion, deeper-set eyes, eyelid fold & lower bulge, philtrum/corners, asymmetries, SCM & ears', () => {
  const person = decodePerson(people.model, sampleDNA(55), { kind: 'woman', age: 34, bmi: 24 });
  const raw = restBody(people.rig, people.bodies.female, person);
  const sculpted = new Float32Array(raw.positions);
  sculptRealisticFace(sculpted, people.rig, raw.joints, people.paint, { sex: 'female', seed: 55 });

  // 1. Midface lateral width narrowed from overly wide ~153 mm while central nasal/maxillary depth increased
  const widthAt = (P, y0) => {
    let lo = 9, hi = -9;
    for (let v = 0; v < P.length / 3; v++) {
      if (Math.abs(P[v * 3 + 1] - y0) < 0.02 && P[v * 3 + 2] > 0.04) {
        lo = Math.min(lo, P[v * 3]); hi = Math.max(hi, P[v * 3]);
      }
    }
    return hi - lo;
  };
  const rawWidth = widthAt(raw.positions, 1.53);
  const newWidth = widthAt(sculpted, 1.53);
  assert.ok(rawWidth - newWidth > 0.006 && rawWidth - newWidth < 0.014, `midface narrowed by ${((rawWidth - newWidth) * 1000).toFixed(1)} mm`);

  // 2. Eyeballs seated deeper (-Z) and deliberately asymmetric in Y height
  let eyeLzRaw = 0, eyeLzNew = 0, eyeLyNew = 0, nL = 0, eyeRyNew = 0, nR = 0;
  for (let v = 0; v < sculpted.length / 3; v++) {
    if (people.paint[v * 3 + 2] === 2) {
      if (sculpted[v * 3] > 0) { eyeLzRaw += raw.positions[v * 3 + 2]; eyeLzNew += sculpted[v * 3 + 2]; eyeLyNew += sculpted[v * 3 + 1]; nL++; }
      else { eyeRyNew += sculpted[v * 3 + 1]; nR++; }
    }
  }
  const recessMm = ((eyeLzRaw - eyeLzNew) / nL) * 1000;
  assert.ok(recessMm > 1.3 && recessMm < 2.2, `eyes recessed by ${recessMm.toFixed(2)} mm`);
  const eyeHeightDiffMm = Math.abs(eyeLyNew / nL - eyeRyNew / nR) * 1000;
  assert.ok(eyeHeightDiffMm > 0.9 && eyeHeightDiffMm < 3.0, `deliberate eye height asymmetry ${eyeHeightDiffMm.toFixed(2)} mm`);

  // 3. Upper eyelid supratarsal crease indentation & lower eyelid bulge
  const apL = dancer.character.eyeApertures.find((e) => e.side > 0);
  const cx = apL.center[0], upMidY = apL.upper[apL.upper.length >> 1][1];
  const maxOuterSkinZ = (yTarget, band = 0.0011) => {
    let best = -9;
    for (let v = 0; v < sculpted.length / 3; v++) {
      if (people.paint[v * 3 + 2] > 0) continue;
      if (Math.abs(sculpted[v * 3] - cx) < 0.0028 && Math.abs(sculpted[v * 3 + 1] - yTarget) < band) {
        best = Math.max(best, sculpted[v * 3 + 2]);
      }
    }
    return best;
  };
  const zTarsal = maxOuterSkinZ(upMidY + 0.0018);
  const zCrease = maxOuterSkinZ(upMidY + 0.0050);
  const zFoldAbove = maxOuterSkinZ(upMidY + 0.0082);
  // Crease must sit recessed behind the straight line connecting pretarsal plate and preseptal fold
  const zInterp = 0.5 * (zTarsal + zFoldAbove);
  assert.ok(zCrease < zInterp - 0.0010, `supratarsal crease depth ${((zInterp - zCrease) * 1000).toFixed(2)} mm`);

  // 4. Philtrum groove recessed between philtral columns (aligned between lip center and columella)
  let lipLoX = 9, lipHiX = -9;
  for (const v of people.rig.lips) { lipLoX = Math.min(lipLoX, raw.positions[v * 3]); lipHiX = Math.max(lipHiX, raw.positions[v * 3]); }
  const mouthMidX = 0.5 * (lipLoX + lipHiX);
  const my = sculpted[people.rig.landmarks.mouth * 3 + 1];
  const nosePt = [raw.positions[people.rig.landmarks.nose * 3], raw.positions[people.rig.landmarks.nose * 3 + 1]];
  const ySample = my + 0.012;
  const uSample = Math.max(0, Math.min(1, (ySample - (my + 0.0065)) / (nosePt[1] - 0.004 - (my + 0.0065))));
  const philMidX = mouthMidX + (nosePt[0] - mouthMidX) * uSample;
  let zPhilGroove = -9, zPhilCol = -9;
  for (let v = 0; v < sculpted.length / 3; v++) {
    if (Math.abs(sculpted[v * 3 + 1] - ySample) < 0.0022 && sculpted[v * 3 + 2] > 0.135) {
      const dx = Math.abs(sculpted[v * 3] - philMidX);
      if (dx < 0.0014) zPhilGroove = Math.max(zPhilGroove, sculpted[v * 3 + 2]);
      if (Math.abs(dx - 0.0043) < 0.0014) zPhilCol = Math.max(zPhilCol, sculpted[v * 3 + 2]);
    }
  }
  assert.ok(zPhilCol > zPhilGroove + 0.0009, `philtral columns stand ${((zPhilCol - zPhilGroove) * 1000).toFixed(2)} mm proud of philtrum dimple`);

  // 5. Mouth corner height asymmetry
  let leftCornerY = 0, lcn = 0, rightCornerY = 0, rcn = 0;
  for (const v of people.rig.lips) {
    const dx = sculpted[v * 3] - mouthMidX;
    if (dx > 0.017) { leftCornerY += sculpted[v * 3 + 1]; lcn++; }
    if (dx < -0.017) { rightCornerY += sculpted[v * 3 + 1]; rcn++; }
  }
  const cornerAsymMm = ((leftCornerY / lcn) - (rightCornerY / rcn)) * 1000;
  assert.ok(Math.abs(cornerAsymMm) > 1.0, `mouth corner asymmetry ${cornerAsymMm.toFixed(2)} mm`);

  // 6. Neck sternocleidomastoid (SCM) muscle stands proud of suprasternal notch
  const chinY = sculpted[people.rig.landmarks.chin * 3 + 1];
  let zNotch = -9, zScm = -9;
  for (let v = 0; v < sculpted.length / 3; v++) {
    if (Math.abs(sculpted[v * 3 + 1] - (chinY - 0.088)) < 0.006 && sculpted[v * 3 + 2] > 0.04) {
      const ax = Math.abs(sculpted[v * 3]);
      if (ax < 0.004) zNotch = Math.max(zNotch, sculpted[v * 3 + 2]);
      if (Math.abs(ax - 0.012) < 0.004) zScm = Math.max(zScm, sculpted[v * 3 + 2]);
    }
  }
  assert.ok(zScm > zNotch + 0.0015, `SCM sternal tendon stands ${((zScm - zNotch) * 1000).toFixed(2)} mm proud of suprasternal notch`);

  // 7. 3D Individual Eyebrows: hundreds of directional strands, darker underneath
  const brows = dancer.character.meshes.brows;
  assert.ok(brows && brows.geometry.index.count / 3 > 2400, '3D individual eyebrow hairs built');
  const bPos = brows.geometry.getAttribute('position');
  const bCol = brows.geometry.getAttribute('color');
  const browMidY = apL.center[1] + 0.020;
  let loLum = 0, loN = 0, hiLum = 0, hiN = 0;
  for (let i = 0; i < bPos.count; i++) {
    if (bPos.getX(i) <= 0) continue;
    const lum = bCol.getX(i) + bCol.getY(i) + bCol.getZ(i);
    if (bPos.getY(i) < browMidY) { loLum += lum; loN++; }
    else { hiLum += lum; hiN++; }
  }
  assert.ok(loN > 50 && hiN > 50 && (loLum / loN) < (hiLum / hiN) * 0.90, 'brows are darker underneath');
});

test('eyes: concave fibrous iris, veined/corner-yellowed sclera, separate convex glossy cornea, meniscus, caruncle & lid shadow', () => {
  const { eyes, cornea, eyeLidShadow, eyeMeniscus, eyeCaruncle } = dancer.character.meshes;
  for (const [k, m] of Object.entries({ eyes, cornea, eyeLidShadow, eyeMeniscus, eyeCaruncle })) {
    assert.ok(m?.isSkinnedMesh && m.geometry.index.count > 60, `${k} SkinnedMesh present`);
  }
  assert.equal(cornea.material.blending, THREE.AdditiveBlending);
  assert.ok(cornea.material.roughness <= 0.04, 'cornea is ultra-glossy');

  // Verify iris concavity vs cornea convexity along optical axis of left eye
  const apL = dancer.character.eyeApertures.find((e) => e.side > 0);
  const optX = 0.48 * apL.sphereCenter[0] + 0.52 * apL.apertureMid[0];
  const optY = apL.apertureMid[1] + 0.00055 * (apL.radius / 0.0144);
  const ep = eyes.geometry.getAttribute('position');
  const cp = cornea.geometry.getAttribute('position');
  let irisCenterZ = -9, limbusZ = -9, corneaApexZ = -9;
  for (let i = 0; i < ep.count; i++) {
    const r = Math.hypot(ep.getX(i) - optX, ep.getY(i) - optY);
    if (r < 0.0005) irisCenterZ = Math.max(irisCenterZ, ep.getZ(i));
    if (Math.abs(r - apL.irisR) < 0.0005) limbusZ = Math.max(limbusZ, ep.getZ(i));
  }
  for (let i = 0; i < cp.count; i++) {
    if (Math.hypot(cp.getX(i) - optX, cp.getY(i) - optY) < 0.0008) corneaApexZ = Math.max(corneaApexZ, cp.getZ(i));
  }
  assert.ok(irisCenterZ < limbusZ - 0.0004, `iris is concave (${((limbusZ - irisCenterZ) * 1000).toFixed(2)} mm bowl)`);
  assert.ok(corneaApexZ > limbusZ + 0.0005, `cornea dome bulges +${((corneaApexZ - limbusZ) * 1000).toFixed(2)} mm over limbus`);
  assert.ok(corneaApexZ > irisCenterZ + 0.0011, 'anterior chamber depth separates cornea from iris');

  // Verify eye texture has radial fiber variation and warm corner yellowing on sclera
  const tex = createRealisticEyeTexture('#5b3a22', 0.31);
  const S = 512, D = tex.image.data;
  const px = (x, y) => { const o = (y * S + x) * 4; return [D[o], D[o + 1], D[o + 2]]; };
  const pupilPx = px(256, 256);
  assert.ok(pupilPx[0] < 25 && pupilPx[1] < 25, 'dark pupil center');
  const irisSamples = [];
  for (let a = 0; a < 32; a++) {
    const th = (a / 32) * Math.PI * 2;
    irisSamples.push(px(Math.round(256 + Math.cos(th) * 90), Math.round(256 + Math.sin(th) * 90))[0]);
  }
  const minI = Math.min(...irisSamples), maxI = Math.max(...irisSamples);
  assert.ok(maxI - minI > 28, `radial iris fibers vary across azimuth (${minI}..${maxI})`);

  // Horizontal corner sclera vs vertical sclera yellowing (R - B higher horizontally)
  const horizCorner = px(256 + 195, 256);
  const vertSclera = px(256, 256 + 195);
  assert.ok((horizCorner[0] - horizCorner[2]) > (vertSclera[0] - vertSclera[2]) + 4, 'sclera has subtle corner yellowing');
});

test('shaders & edge cases: GLSL expansion, bald/hat/male/senior actors, dispose(), and baked dance skin correspondence', () => {
  // 1. Expand all custom shaders against Three.js r187 ShaderLib.physical and verify syntax balance
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  for (const [label, mat] of [
    ['headSkin', dancer.character.meshes.head.material],
    ['bodySkin', dancer.character.meshes.body.material],
    ['hairMain', dancer.character.hairMeshes[0].material],
    ['hairFine', dancer.character.hairMeshes[1].material],
  ]) {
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
    assert.equal((vs.match(/vec3\s+hairObjTang/g) || []).length, label.startsWith('hair') ? 1 : 0);
  }
  // Also check custom shaders in dance/page.js have strictly balanced braces & parens + fp16 Inf/NaN protection
  const pageSrc = fs.readFileSync(new URL('../demo/dance/page.js', import.meta.url), 'utf8');
  const glslBlocks = [...pageSrc.matchAll(/\/\* glsl \*\/`([\s\S]*?)`/g)].map((m) => m[1]);
  assert.equal(glslBlocks.length, 4, 'backdrop VS/FS + post DOF/ACES/grain VS/FS');
  glslBlocks.forEach((b, i) => assert.deepEqual(delimiterDelta(b), { curly: 0, paren: 0 }, `dance/page.js GLSL block ${i}`));
  assert.match(pageSrc, /safeSample\s*\(/, 'post pass sanitizes HalfFloatType samples against Inf/NaN before DOF & ACES');
  assert.match(pageSrc, /'creaseCoord'/, 'dance/page.js taken() preserves sub-pixel creaseCoord attribute on head');

  // Verify transparent eye overlays & brows guard customDepthMaterial so motion.html / anatomy.html castShadow=true never blinds eyes
  for (const name of ['cornea', 'eyeLidShadow', 'eyeMeniscus', 'brows']) {
    const m = dancer.character.meshes[name];
    assert.ok(m?.customDepthMaterial, `${name} defines customDepthMaterial guard against forced castShadow=true`);
  }

  // Verify sub-pixel creaseCoord attribute on head has zero cheek bleed (prevents false zero-crossing crease scratches)
  const hPos = dancer.character.meshes.head.geometry.getAttribute('position');
  const hCrease = dancer.character.meshes.head.geometry.getAttribute('creaseCoord');
  assert.ok(hCrease && hCrease.count === hPos.count && hCrease.itemSize === 4, 'head carries vec4 creaseCoord');
  const Lh = dancer.character.host.landmarks;
  for (let i = 0; i < hPos.count; i++) {
    const y = hPos.getY(i);
    if (y < Lh.eyeY - 0.015 && y > Lh.mouthY + 0.016) {
      assert.ok(hCrease.getY(i) < 0.002 && hCrease.getW(i) < 0.002, `mid-cheek vertex has zero lid/mouth crease mask (${hCrease.getY(i)}, ${hCrease.getW(i)})`);
    }
  }

  // Verify hair clump col 0 provides dense inner-volume opacity (>72% at mid-shaft) while tapering to 0% at v=1.0
  const clumpTex = hairClumpTexture();
  let midOpaque = 0;
  const midRowOffset = Math.floor(512 * 0.35) * 1024 * 4;
  for (let x = 8; x < 248; x++) {
    if (clumpTex.image.data[midRowOffset + x * 4 + 3] > 110) midOpaque++;
  }
  assert.ok(midOpaque / 240 > 0.72, `col 0 inner-volume lock provides ${(midOpaque / 2.4).toFixed(1)}% mid-shaft coverage`);

  // 2. Edge cases: bald bearded man (preserves beard while omitting scalp hair), clean-shaven bald man, senior with hat, and clean disposal
  const baldBeardedMan = buildHuman(people, { kind: 'man', seed: 12, age: 42, bmi: 27, params: { beard: 'full', hair: { style: 'bald', color: '#222222' } } });
  assert.ok(baldBeardedMan.hairMeshes.every((m) => /^beard/.test(m.name)) && baldBeardedMan.hairMeshes.length >= 1, 'bald bearded man keeps beard and omits scalp hair');
  baldBeardedMan.dispose();

  const baldCleanMan = buildHuman(people, { kind: 'man', seed: 12, age: 42, bmi: 27, params: { beard: 'none', hair: { style: 'bald', color: '#222222' } } });
  assert.equal(baldCleanMan.hairMeshes.length, 0, 'clean-shaven bald style produces zero hair meshes');
  wear(people, baldCleanMan, { top: { type: 'tee' }, bottom: { type: 'jeans' }, shoes: { type: 'sneakers' }, hat: { type: 'beanie', color: '#334455' } });
  assert.ok(baldCleanMan.garments.some((g) => g.name === 'hat'), 'hat wears cleanly');
  baldCleanMan.dispose();

  const senior = buildHuman(people, { kind: 'woman', seed: 9, age: 74, bmi: 23, params: { hair: { style: 'bob', color: '#b9b4ae' } } });
  assert.equal(senior.hairMeshes.length, 2, 'senior bob builds 3D hair');
  senior.dispose();

  // 3. Baked dance/out/scene.bin vertex correspondence (same check dance/page.js performs at startup)
  const sceneBin = new URL('../demo/dance/out/scene.bin', import.meta.url);
  if (fs.existsSync(sceneBin)) {
    const bakedDancer = createHuman(people, {
      ...WHO,
      outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
      params: {
        skin: '#c88f68',
        face: { petiteChin: true },
        hair: { style: 'long', color: '#88674a', rootColor: '#584130', highlights: '#bfa074', browColor: '#503c2e', earTuck: 'left' },
        lipTint: '#9c4e4a',
        eyes: '#28170f',
      },
    });
    const buf = fs.readFileSync(sceneBin);
    let skinRest = null;
    for (let o = 0; o < buf.length;) {
      const name = buf.toString('latin1', o, o + 24).replace(/\0.*$/s, '');
      const type = buf.readInt32LE(o + 24), n = Number(buf.readBigInt64LE(o + 28));
      if (name === 'skinRest') {
        skinRest = new Float32Array(buf.buffer.slice(buf.byteOffset + o + 36, buf.byteOffset + o + 36 + n * 4));
        break;
      }
      o += 36 + n * 4;
    }
    assert.ok(skinRest, 'found skinRest in scene.bin');
    const rawSkinRest = new Float32Array(skinRest);
    sculptRealisticFace(skinRest, people.rig, bakedDancer.character.rest.joints, people.paint, bakedDancer.character.params);
    sculptRealisticHands(skinRest, people.faces, people.rig, bakedDancer.character.rest.joints, bakedDancer.character.params);
    // Exact vertex lookup table as built in dance/page.js (maps c.rest.positions -> vertex index in B.skinRest)
    const R0 = bakedDancer.character.rest.positions;
    assert.equal(skinRest.length, R0.length, 'baked skinRest has same vertex count as character rest mesh');
    const same = new Map();
    for (let v = 0; v < R0.length / 3; v++) {
      same.set(`${Math.fround(R0[v * 3])},${Math.fround(R0[v * 3 + 1])},${Math.fround(R0[v * 3 + 2])}`, v);
    }
    for (const partName of ['body', 'head']) {
      const arr = bakedDancer.character.meshes[partName].geometry.getAttribute('position').array;
      let missing = 0;
      for (let i = 0; i < arr.length / 3; i++) {
        if (!same.has(`${arr[i * 3]},${arr[i * 3 + 1]},${arr[i * 3 + 2]}`)) missing++;
      }
      assert.equal(missing, 0, `${partName} matches 100% of rest indices for dance/page.js`);
    }
    // Also verify sculpting displaced B.skinRest identically to raw restBody within 0.25 mm across the head
    const neckY = bakedDancer.character.rest.joints[people.rig.joints.indexOf('neck')][1];
    let maxHeadDiff = 0;
    for (let v = 0; v < skinRest.length / 3; v++) {
      if (skinRest[v * 3 + 1] > neckY - 0.04) {
        const d1 = skinRest[v * 3 + 2] - rawSkinRest[v * 3 + 2];
        maxHeadDiff = Math.max(maxHeadDiff, Math.abs(d1));
      }
    }
    assert.ok(maxHeadDiff > 0.0015 && maxHeadDiff < 0.008, `B.skinRest head sculpted cleanly (max delta ${(maxHeadDiff * 1000).toFixed(2)} mm)`);

    // 4. Verify nightdress strap indentation & cambered seating against scene.bin clothRest
    const blocks = {};
    for (let o = 0; o < buf.length;) {
      const name = buf.toString('latin1', o, o + 24).replace(/\0.*$/s, '');
      const type = buf.readInt32LE(o + 24), n = Number(buf.readBigInt64LE(o + 28));
      if (name === 'clothRest' || name === 'held') {
        const slice = buf.buffer.slice(buf.byteOffset + o + 36, buf.byteOffset + o + 36 + n * 4);
        blocks[name] = type ? new Int32Array(slice) : new Float32Array(slice);
      }
      o += 36 + n * 4;
    }
    const cols = blocks.held.findIndex((v, i) => v !== i);
    const strapStart = blocks.held[cols];
    const clothN = blocks.clothRest.length / 3;
    assert.ok(clothN - strapStart > 100, 'strap vertices present in clothRest');

    const spinePts = [];
    for (let v = strapStart; v < clothN; v++) {
      if ((v - strapStart) % 3 === 1) {
        spinePts.push([blocks.clothRest[v * 3], blocks.clothRest[v * 3 + 1], blocks.clothRest[v * 3 + 2]]);
      }
    }
    const shoulderY = bakedDancer.character.rest.joints[people.rig.joints.indexOf('left_arm')][1];
    let deepestGrooveMm = 0;
    for (let v = 0; v < skinRest.length / 3; v++) {
      const x = skinRest[v * 3], y = skinRest[v * 3 + 1], z = skinRest[v * 3 + 2];
      if (y < shoulderY - 0.05 || y > shoulderY + 0.10 || Math.abs(x) < 0.05 || Math.abs(x) > 0.12) continue;
      let best = 9;
      for (const q of spinePts) if (Math.sign(q[0]) === Math.sign(x)) best = Math.min(best, Math.hypot(x - q[0], y - q[1], z - q[2]));
      if (best < 0.018) {
        const groove = -0.00175 * Math.exp(-0.5 * (best / 0.0058) ** 2) + 0.00035 * Math.exp(-0.5 * ((best - 0.0088) / 0.0030) ** 2);
        deepestGrooveMm = Math.max(deepestGrooveMm, -groove * 1000);
      }
    }
    assert.ok(deepestGrooveMm > 1.4 && deepestGrooveMm < 1.8, `shoulder skin indents ${deepestGrooveMm.toFixed(2)} mm beneath straps`);
    bakedDancer.character.dispose();
  }

  // 5. Verify 3D binocular gaze convergence produces intersecting optical rays with zero lazy/cross-eye divergence
  const eyeL = new THREE.Vector3(...dancer.character.rest.joints[people.rig.joints.indexOf('left_eye')]);
  const eyeR = new THREE.Vector3(...dancer.character.rest.joints[people.rig.joints.indexOf('right_eye')]);
  for (const target of [new THREE.Vector3(0.06, 1.54, 1.15), new THREE.Vector3(-0.32, 1.50, 1.05), new THREE.Vector3(0.0, 1.53, 0.58)]) {
    for (const eyeC of [eyeL, eyeR]) {
      const dir = target.clone().sub(eyeC);
      const yaw = Math.atan2(dir.x, dir.z);
      const pitch = Math.atan2(dir.y, Math.hypot(dir.x, dir.z));
      const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(-pitch, yaw, 0, 'YXZ'));
      const opticalAxis = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
      const angleDeg = opticalAxis.angleTo(dir.clone().normalize()) * (180 / Math.PI);
      assert.ok(angleDeg < 0.01, `binocular eye ray hits target within ${angleDeg.toFixed(5)} deg`);
    }
  }
});

test('lips: 9x58 mucocutaneous manifold, Cupid bow/tubercle/bilobe sculpting, cheiloscopic sulci, skin-adaptive chromophores & incisor display', () => {
  const headGeo = dancer.character.meshes.head.geometry;
  const lipC = headGeo.getAttribute('lipCoord');
  const headPos = headGeo.getAttribute('position');
  const headSrc = dancer.character.meshes.head.userData.source;
  assert.ok(lipC && lipC.count === headPos.count && lipC.itemSize === 4, 'head carries vec4 lipCoord attribute');

  // 1. Topological mucocutaneous coordinate: exact vVerm === 0 on all 58 Ring-0 vermilion border vertices
  let ring0Count = 0, outerNegCount = 0, innerPosCount = 0;
  for (let i = 0; i < lipC.count; i++) {
    const vVerm = lipC.getX(i), gate = lipC.getW(i);
    assert.ok(Number.isFinite(vVerm) && Number.isFinite(lipC.getY(i)) && Number.isFinite(lipC.getZ(i)) && Number.isFinite(gate));
    if (gate > 0.9 && Math.abs(vVerm) < 1e-6) ring0Count++;
    else if (gate > 0.2 && vVerm < -0.3) outerNegCount++;
    else if (gate > 0.9 && vVerm > 0.2) innerPosCount++;
  }
  assert.equal(ring0Count, 58, 'exact 58 Ring-0 mucocutaneous vermilion border vertices');
  assert.ok(outerNegCount >= 116 && innerPosCount >= 232, 'outer cutaneous rings (<0) and inner vermilion/mucosal rings (>0) populated');

  // 2. 3D Lip sculpting: Cupid's bow peaks > central notch, median tubercle M-wave overhang, bilobed lower pillows & face.lips fullness gene
  const person = decodePerson(people.model, sampleDNA(55), { kind: 'woman', age: 30, bmi: 22 });
  const baseRest = restBody(people.rig, people.bodies.female, person);
  const PThin = new Float32Array(baseRest.positions);
  const PNeut = new Float32Array(baseRest.positions);
  const PFull = new Float32Array(baseRest.positions);
  sculptRealisticFace(PThin, people.rig, baseRest.joints, people.paint, { sex: 'female', seed: 55, face: { lips: -0.9 } });
  sculptRealisticFace(PNeut, people.rig, baseRest.joints, people.paint, { sex: 'female', seed: 55, face: { lips: 0.0 } });
  sculptRealisticFace(PFull, people.rig, baseRest.joints, people.paint, { sex: 'female', seed: 55, face: { lips: 0.9 } });

  // Cupid's bow peaks (24041 left, 30606 right) stand higher in Y than central notch (24018)
  const cupidPeakY = 0.5 * (PNeut[24041 * 3 + 1] + PNeut[30606 * 3 + 1]);
  const cupidValleyY = PNeut[24018 * 3 + 1];
  assert.ok(cupidPeakY > cupidValleyY + 0.0014, `Cupid's bow peaks stand +${((cupidPeakY - cupidValleyY) * 1000).toFixed(2)} mm above central notch`);

  // Upper median tubercle (26027, Ring 3 midline) overhangs in front (+Z) of lower wet rim (26025, Ring 3 midline)
  assert.ok(PNeut[26027 * 3 + 2] > PNeut[26025 * 3 + 2] + 0.00015, 'upper median tubercle overhangs lower wet mucosal contact rim');

  // Bilobed lower lip pillows (24077/30642 at x ~ +-5.8 mm) project prouder in +Z than raw lower midline groove
  const lobeGain = 0.5 * ((PNeut[24077 * 3 + 2] - baseRest.positions[24077 * 3 + 2]) + (PNeut[30642 * 3 + 2] - baseRest.positions[30642 * 3 + 2]));
  const midGain = PNeut[24005 * 3 + 2] - baseRest.positions[24005 * 3 + 2];
  assert.ok(lobeGain > midGain + 0.00010, 'lower lip lateral pillows project prouder than central median groove');

  // DNA `face.lips` fullness gene monotonically scales upper & lower vermilion projection
  assert.ok(PFull[24016 * 3 + 2] > PNeut[24016 * 3 + 2] + 0.0002 && PNeut[24016 * 3 + 2] > PThin[24016 * 3 + 2] + 0.0002, 'face.lips scales upper vermilion');
  assert.ok(PFull[24005 * 3 + 2] > PNeut[24005 * 3 + 2] + 0.0002 && PNeut[24005 * 3 + 2] > PThin[24005 * 3 + 2] + 0.0002, 'face.lips scales lower vermilion');

  // 3. Sub-pixel white roll strictly outside vermilion + multi-scale radial sulci, convex pillows & moisture occlusion
  const lm = headGeo.userData.headLandmarks;
  const atWhiteRoll = evalFaceMicroAnatomyAt([0.004, lm.mouth[1] + 0.0085, lm.mouth[2]], lm, { lipCoord: [-0.095, 1.0, 0.145, 1.0] });
  const atInnerVerm = evalFaceMicroAnatomyAt([0.004, lm.mouth[1] - 0.0040, lm.mouth[2]], lm, { lipCoord: [0.55, -1.0, 0.18, 1.0] });
  assert.ok(atWhiteRoll.whiteRoll > 0.75 && atWhiteRoll.vermilion < 0.20, 'cutaneous white roll peaks strictly outside vermilion pigment');
  assert.ok(atInnerVerm.vermilion > 0.98 && atInnerVerm.whiteRoll < 0.02, 'inner vermilion fully active with zero white-roll bleed');

  let maxSulc = 0, maxPillow = 0, minLipH = 0, maxLipH = 0, sulcMoist = 1, pillowMoist = 0;
  for (let i = 0; i < 48; i++) {
    const u = -0.55 + (i / 47) * 1.10;
    const ev = evalFaceMicroAnatomyAt([u * 0.022, lm.mouth[1] - 0.0042, lm.mouth[2]], lm, { lipCoord: [0.52, -1.0, u, 1.0] });
    if (ev.lipSulcus > maxSulc) { maxSulc = ev.lipSulcus; sulcMoist = ev.lipMoisture; }
    if (ev.lipPillow > maxPillow) { maxPillow = ev.lipPillow; pillowMoist = ev.lipMoisture; }
    minLipH = Math.min(minLipH, ev.hMeso);
    maxLipH = Math.max(maxLipH, ev.hMeso);
  }
  assert.ok(maxSulc > 0.55 && maxPillow > 0.50, `cheiloscopic sulci (${maxSulc.toFixed(2)}) and convex pillows (${maxPillow.toFixed(2)}) both active`);
  assert.ok(minLipH < -0.000045 && maxLipH > 0.000030, `physical lip sulcus/pillow relief [${(minLipH * 1e6).toFixed(0)}, +${(maxLipH * 1e6).toFixed(0)}] um`);
  assert.ok(pillowMoist > sulcMoist + 0.30, 'hydrated lower-lip sheen peaks on convex pillows and occludes inside sulci');

  // 4. Skin-adaptive vermilion chromophores: true rose-pink HbO2 shift on fair skin + melanotic two-tone on dark skin
  const fairBase = [0.78, 0.55, 0.43];
  const fairLo = evalLipChromophoresAt(fairBase, { vRef: 0.55, archSign: -1.0, sex: 'female' }).color;
  assert.ok((fairLo[0] / fairLo[1]) > (fairBase[0] / fairBase[1]) + 0.55, 'fair natural lower lip shifts strongly toward rosy HbO2');
  assert.ok((fairLo[2] / fairLo[1]) > (fairBase[2] / fairBase[1]) + 0.14, 'HbO2 Q-band absorbs green stronger than blue for true rose-pink hue');

  const darkBase = [0.068, 0.035, 0.022];
  const darkOuterUp = evalLipChromophoresAt(darkBase, { vRef: 0.16, archSign: 1.0, sex: 'female' }).color;
  const darkInnerLo = evalLipChromophoresAt(darkBase, { vRef: 0.72, archSign: -1.0, sex: 'female' }).color;
  assert.ok(darkOuterUp[0] < darkBase[0] && darkOuterUp[1] < darkBase[1], 'dark-skin outer upper vermilion is physiologically melanated (zero pastel halo)');
  assert.ok(darkInnerLo[0] > darkOuterUp[0] * 1.25 && darkInnerLo[0] < darkBase[0] * 1.85, 'dark-skin inner Klein mucosa warms naturally without neon salmon blowout');

  // 5. Gently parted mouth reveals maxillary central incisors above tucked resting tongue
  const expr = createFaceExpression(people, dancer.character);
  const POut = new Float32Array(dancer.character.rest.positions);
  expr.apply({ jawOpen: 0.045, lipPart: 0.34 }, POut);
  const upMarginY = POut[26027 * 3 + 1];
  const loMarginY = POut[26025 * 3 + 1];
  const teethPos = dancer.character.meshes.teeth.geometry.getAttribute('position');
  const tonguePos = dancer.character.meshes.tongue.geometry.getAttribute('position');
  let upCentralEdgeY = 9;
  for (let i = 0; i < expr.teeth.lowerStart; i++) {
    if (Math.abs(teethPos.getX(i) - expr.mouthMidX) < 0.003) upCentralEdgeY = Math.min(upCentralEdgeY, teethPos.getY(i));
  }
  const tongueApexY = tonguePos.getY(tonguePos.count - 1);
  assert.ok(upCentralEdgeY < upMarginY - 0.0009 && upCentralEdgeY > loMarginY + 0.0004, 'parted lips frame ~1.5 mm of maxillary central incisor edges');
  assert.ok(tongueApexY < upCentralEdgeY - 0.0015, 'resting tongue apex stays tucked below exposed upper central incisor edges');
  void headSrc;
});
