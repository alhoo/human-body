// node --test experiments/human-body/hand-realism.test.mjs
// Quantitative verification of realistic hand anatomy sculpting, physiological dorsal/palmar skin
// color & roughness calibration, C-infinity GLSL hand creases/micro-skin shader, closed solid 3D
// curved keratin fingernails across diverse DNA/sex/age/BMI, disposal, and dance scene compatibility.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { buildHuman, createHuman } from '../src/character.js';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA } from '../src/dna.js';
import { restBody } from '../src/rig.js';
import { sculptRealisticFace } from '../src/faceLook.js';
import { WHO } from '../demo/dance/choreography.js';
import { createNailTextures, measureHands, sculptRealisticHands } from '../src/handLook.js';

const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
const SIDES = ['left', 'right'];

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

function raycastDorsal(tris, aVal, sVal) {
  let best = -9;
  for (let i = 0; i < tris.length; i++) {
    const [p0, p1, p2] = tris[i];
    const det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
    if (Math.abs(det) < 1e-12) continue;
    const u = ((aVal - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (sVal - p0[1])) / det;
    if (u < -1e-4) continue;
    const v = ((p1[0] - p0[0]) * (sVal - p0[1]) - (aVal - p0[0]) * (p1[1] - p0[1])) / det;
    if (v < -1e-4 || u + v > 1 + 1e-4) continue;
    const h = p0[2] + u * (p1[2] - p0[2]) + v * (p2[2] - p0[2]);
    if (h > best) best = h;
  }
  return best;
}

const dancer = createHuman(people, {
  kind: 'woman',
  seed: 55,
  age: 34,
  bmi: 24,
  outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
  params: { hair: { style: 'long', color: '#1d1512', browColor: '#241a15' }, lipTint: '#9b2339', eyes: '#5b3a22' },
});

test('nails: 10 closed solid 3D curved keratin plates seated conformally with outward winding across sex & DNA', () => {
  const { rig, faces } = people;
  const cases = [
    { label: 'dancer (woman 34)', character: dancer.character, dispose: false },
    { label: 'man (34)', character: buildHuman(people, { kind: 'man', seed: 12, age: 34, bmi: 25 }), dispose: true },
    { label: 'senior woman (74)', character: buildHuman(people, { kind: 'woman', seed: 9, age: 74, bmi: 22 }), dispose: true },
    {
      label: 'small-handed slim woman',
      character: (() => {
        const dna = new Array(DNA_DIMENSIONS).fill(0);
        dna[GENE.region] = 1;
        dna[GENE.hand] = -2.2;
        return buildHuman(people, { kind: 'woman', dna, age: 26, bmi: 19 });
      })(),
      dispose: true,
    },
    {
      label: 'large-handed heavy man',
      character: (() => {
        const dna = new Array(DNA_DIMENSIONS).fill(0);
        dna[GENE.region] = 1;
        dna[GENE.hand] = 2.2;
        return buildHuman(people, { kind: 'man', dna, age: 48, bmi: 34 });
      })(),
      dispose: true,
    },
  ];

  for (const { label, character, dispose } of cases) {
    const nails = character.meshes.fingerNails;
    assert.ok(nails?.isSkinnedMesh, `${label}: fingerNails SkinnedMesh present`);
    assert.equal(nails.castShadow, false, `${label}: nails avoid shadow acne`);
    assert.equal(nails.receiveShadow, true, `${label}: nails receive soft shadows`);

    const nPos = nails.geometry.getAttribute('position');
    const nNrm = nails.geometry.getAttribute('normal');
    const nSI = nails.geometry.getAttribute('skinIndex');
    const nSW = nails.geometry.getAttribute('skinWeight');
    const nIdx = nails.geometry.index.array;
    assert.ok(nPos.count >= 6000 && nIdx.length >= 30000, `${label}: high-resolution 10-nail geometry (${nPos.count} verts)`);

    // Every vertex normal is unit length and finite, and every skin weight sums to 1.0 rigidly on one bone
    for (let i = 0; i < nPos.count; i++) {
      assert.ok(Number.isFinite(nPos.getX(i)) && Number.isFinite(nPos.getY(i)) && Number.isFinite(nPos.getZ(i)));
      const nl = Math.hypot(nNrm.getX(i), nNrm.getY(i), nNrm.getZ(i));
      assert.ok(Math.abs(nl - 1) < 0.02, `${label}: normal length ${nl}`);
      assert.equal(nSW.array[i * 4], 1, `${label}: rigid distal phalanx weight`);
    }

    // Check triangle winding agrees with outward vertex normals across all 10 nails
    let ccw = 0, cw = 0;
    for (let t = 0; t < nIdx.length; t += 3) {
      const a = nIdx[t], b = nIdx[t + 1], c = nIdx[t + 2];
      const e1x = nPos.getX(b) - nPos.getX(a), e1y = nPos.getY(b) - nPos.getY(a), e1z = nPos.getZ(b) - nPos.getZ(a);
      const e2x = nPos.getX(c) - nPos.getX(a), e2y = nPos.getY(c) - nPos.getY(a), e2z = nPos.getZ(c) - nPos.getZ(a);
      const fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
      if (Math.hypot(fnx, fny, fnz) < 1e-12) continue;
      const dot = fnx * nNrm.getX(a) + fny * nNrm.getY(a) + fnz * nNrm.getZ(a);
      if (dot >= 0) ccw++; else cw++;
    }
    assert.ok(cw / Math.max(1, ccw + cw) < 0.01, `${label}: outward CCW winding (${ccw} ccw vs ${cw} cw)`);

    // Verify all 10 distal phalanx bones carry one nail seated conformally above the dorsal nail bed
    // including outer lateral edges (zero overhanging wings!) and symmetric left-right lengths!
    const hands = measureHands(character.rest.positions, faces, rig, character.rest.joints);
    for (const f of FINGERS) {
      const lBed = (hands.left.fingers[f].nailEndAttached - hands.left.fingers[f].nailStart) * 1000;
      const rBed = (hands.right.fingers[f].nailEndAttached - hands.right.fingers[f].nailStart) * 1000;
      assert.ok(Math.abs(lBed - rBed) < 0.9, `${label} ${f}: left/right nail bed length parity (${lBed.toFixed(1)} vs ${rBed.toFixed(1)} mm)`);
    }
    for (const side of SIDES) {
      for (const f of FINGERS) {
        const F = hands[side].fingers[f];
        const sg = F.segs[2];
        const b3 = F.bones[2];
        let count = 0, topSum = 0, topN = 0, botSum = 0, botN = 0, buried = 0, checked = 0, maxClear = -99, clearSum = 0;
        let maxEdgeClear = -99, edgeNoHit = 0;
        for (let i = 0; i < nPos.count; i++) {
          if (nSI.array[i * 4] !== b3) continue;
          count++;
          const dn = nNrm.getX(i) * sg.dorsal[0] + nNrm.getY(i) * sg.dorsal[1] + nNrm.getZ(i) * sg.dorsal[2];
          const dp = [nPos.getX(i) - sg.origin[0], nPos.getY(i) - sg.origin[1], nPos.getZ(i) - sg.origin[2]];
          const al = dp[0] * sg.along[0] + dp[1] * sg.along[1] + dp[2] * sg.along[2];
          const latRaw = dp[0] * sg.side[0] + dp[1] * sg.side[1] + dp[2] * sg.side[2];
          const lat = latRaw - F.cS;
          const h = dp[0] * sg.dorsal[0] + dp[1] * sg.dorsal[1] + dp[2] * sg.dorsal[2];
          if (al > F.nailStart + 0.0005 && al < F.nailEndAttached - 0.0002 && dn > 0.35) {
            const hEdgeSkin = raycastDorsal(F.distTrisRaw, al, latRaw);
            if (hEdgeSkin < -1) edgeNoHit++;
            else maxEdgeClear = Math.max(maxEdgeClear, (h - hEdgeSkin) * 1000);
          }
          if (al > F.nailStart + 0.0025 && al < F.nailEndAttached - 0.0012 && Math.abs(lat) < F.nailWidth * 0.32) {
            if (dn > 0.5) {
              topSum += h; topN++;
              const hSkin = raycastDorsal(F.distTris, al, lat);
              if (hSkin > -1) {
                const clr = (h - hSkin) * 1000;
                checked++;
                clearSum += clr;
                if (clr < -0.05) buried++;
                if (clr > maxClear) maxClear = clr;
              }
            } else if (dn < -0.5) {
              botSum += h; botN++;
            }
          }
        }
        assert.ok(count >= 600, `${label} ${side} ${f}: nail mesh has ${count} verts`);
        assert.ok(topN > 20 && botN > 20, `${label} ${side} ${f}: solid top & bottom surfaces`);
        const thickMm = ((topSum / topN) - (botSum / botN)) * 1000;
        assert.ok(thickMm > 0.25 && thickMm < 0.85, `${label} ${side} ${f}: solid thickness ${thickMm.toFixed(2)} mm`);
        assert.ok(checked > 15 && buried === 0, `${label} ${side} ${f}: 0 buried center verts (buried=${buried}/${checked})`);
        const avgClear = clearSum / checked;
        assert.ok(avgClear > 0.30 && avgClear < 1.35, `${label} ${side} ${f}: avg conformal clearance ${avgClear.toFixed(2)} mm`);
        assert.ok(maxClear > 0.20 && maxClear < 1.15, `${label} ${side} ${f}: max center clearance ${maxClear.toFixed(2)} mm`);
        assert.equal(edgeNoHit, 0, `${label} ${side} ${f}: zero lateral nail vertices overhanging fingertip (${edgeNoHit})`);
        assert.ok(maxEdgeClear < 1.05, `${label} ${side} ${f}: full-footprint lateral clearance ${maxEdgeClear.toFixed(2)} mm`);
      }
    }
    if (dispose) character.dispose();
  }
});

test('nail textures: lunula, rosy vascular nail bed, sheer ivory free edge, keratin striations & complexion adaptation', () => {
  const fair = createNailTextures([0.62, 0.39, 0.29], true);
  const dark = createNailTextures([0.14, 0.07, 0.04], true);
  const male = createNailTextures([0.55, 0.34, 0.24], false);

  assert.equal(fair.map.image.width, 512);
  assert.equal(fair.bumpMap.image.width, 512);
  assert.equal(fair.roughnessMap.image.width, 512);

  const px = (tex, u, v) => {
    const S = tex.image.width;
    const x = Math.round(u * (S - 1)), y = Math.round(v * (S - 1));
    const o = (y * S + x) * 4;
    return [tex.image.data[o], tex.image.data[o + 1], tex.image.data[o + 2]];
  };

  // Lunula (v=0.10) is brighter/paler than mid nail bed (v=0.48), and free edge (v=0.92) is brighter & less red
  const lun = px(fair.map, 0.5, 0.10);
  const bed = px(fair.map, 0.5, 0.48);
  const tip = px(fair.map, 0.5, 0.92);
  assert.ok((lun[0] + lun[1] + lun[2]) > (bed[0] + bed[1] + bed[2]) + 10, `lunula brighter than nail bed (${lun} vs ${bed})`);
  assert.ok((tip[0] + tip[1] + tip[2]) > (bed[0] + bed[1] + bed[2]) + 25, `ivory free edge brighter than nail bed (${tip} vs ${bed})`);
  assert.ok((bed[0] - bed[2]) > (tip[0] - tip[2]) + 12, 'nail bed is rosier than ivory free edge');

  // Complexion adaptation: dark-skinned person has natural warm brown-rose nail bed (never Caucasian pink)
  const darkBed = px(dark.map, 0.5, 0.48);
  const darkTip = px(dark.map, 0.5, 0.92);
  assert.ok(darkBed[0] < bed[0] - 55, `nail bed adapts to skin tone (dark=${darkBed[0]} vs fair=${bed[0]})`);
  assert.ok(darkBed[0] < 165, `dark skin nail bed stays natural melanated tone, not Caucasian pink (${darkBed})`);
  assert.ok(tip[0] < 228 && darkTip[0] < 185, `free edge stays sheer translucent ivory, not chalky white (${tip} / ${darkTip})`);

  // Roughness map: female nail apex is smoother than male nail apex, and cuticle root is rougher than apex
  const fApexR = px(fair.roughnessMap, 0.5, 0.45)[0];
  const fCutR = px(fair.roughnessMap, 0.5, 0.02)[0];
  const mApexR = px(male.roughnessMap, 0.5, 0.45)[0];
  assert.ok(fCutR > fApexR + 30, `cuticle rougher than nail apex (${fCutR} vs ${fApexR})`);
  assert.ok(mApexR > fApexR + 18, `male nail more matte than female nail (${mApexR} vs ${fApexR})`);

  // Bump map contains fine longitudinal keratin striation variation across U
  let bMin = 255, bMax = 0;
  for (let x = 160; x < 352; x++) {
    const v = fair.bumpMap.image.data[(256 * 512 + x) * 4];
    if (v < bMin) bMin = v;
    if (v > bMax) bMax = v;
  }
  assert.ok(bMax - bMin > 45, `longitudinal keratin striations range ${bMin}..${bMax}`);
});

test('anatomy sculpting: thenar/hypothenar pads vs central palmar hollow, dorsal knuckles/tendons & recessed nail beds', () => {
  const person = decodePerson(people.model, sampleDNA(55), { kind: 'woman', age: 34, bmi: 24 });
  const raw = restBody(people.rig, people.bodies.female, person);
  const sculpted = new Float32Array(raw.positions);
  const hands = sculptRealisticHands(sculpted, people.faces, people.rig, raw.joints, { sex: 'female', age: 34, seed: 55 });

  const H = hands.left;
  const bHand = H.handBoneIdx;
  const bWrist = H.twist3Idx;
  const avgShiftDorsal = (pred) => {
    let sum = 0, n = 0;
    for (let v = 0; v < people.rig.vertices; v++) {
      let wh = 0;
      for (let k = 0; k < 4; k++) {
        const bi = people.rig.skinIndex[v * 4 + k];
        if (bi === bHand || bi === bWrist) wh += people.rig.skinWeight[v * 4 + k];
      }
      if (wh < 0.35) continue;
      const [uH, vH, hD] = H.toPalmUV(raw.positions[v * 3], raw.positions[v * 3 + 1], raw.positions[v * 3 + 2]);
      if (!pred(uH, vH, hD)) continue;
      const dx = sculpted[v * 3] - raw.positions[v * 3];
      const dy = sculpted[v * 3 + 1] - raw.positions[v * 3 + 1];
      const dz = sculpted[v * 3 + 2] - raw.positions[v * 3 + 2];
      sum += dx * H.dorsal[0] + dy * H.dorsal[1] + dz * H.dorsal[2];
      n++;
    }
    assert.ok(n > 3, `matched ${n} vertices`);
    return (sum / n) * 1000;
  };

  // Palmar: thenar pad bulges outward (-dorsal), central palmar cup recesses inward (+dorsal)
  const thenarD = avgShiftDorsal((u, v, d) => d < -0.005 && Math.hypot(u - 0.64, v - 0.34) < 0.28);
  const cupD = avgShiftDorsal((u, v, d) => d < -0.005 && Math.hypot(u + 0.04, v - 0.44) < 0.25);
  assert.ok(thenarD < -0.45, `thenar pad bulges palmarly (${(-thenarD).toFixed(2)} mm)`);
  assert.ok(cupD > 0.30, `central palmar hollow recesses inward (${cupD.toFixed(2)} mm)`);

  // Dorsal: middle MCP knuckle & ulnar styloid rise dorsally (+dorsal)
  const mcpD = avgShiftDorsal((u, v, d) => d > 0.005 && Math.hypot(u - 0.21, v - 0.94) < 0.16);
  const ulnarD = avgShiftDorsal((u, v, d) => d > 0.004 && Math.hypot(u + 0.45, v + 0.02) < 0.16);
  assert.ok(mcpD > 0.25, `dorsal MCP knuckle raised +${mcpD.toFixed(2)} mm`);
  assert.ok(ulnarD > 0.20, `ulnar styloid raised +${ulnarD.toFixed(2)} mm`);

  // Distal phalanx nail bed recessed relative to proximal cuticle lip on left index finger
  const F = H.fingers.index;
  const sg = F.segs[2];
  const b3 = F.bones[2];
  let bedSum = 0, bedN = 0, cutSum = 0, cutN = 0;
  for (let v = 0; v < people.rig.vertices; v++) {
    let w3 = 0;
    for (let k = 0; k < 4; k++) if (people.rig.skinIndex[v * 4 + k] === b3) w3 += people.rig.skinWeight[v * 4 + k];
    if (w3 < 0.45) continue;
    const rx = raw.positions[v * 3], ry = raw.positions[v * 3 + 1], rz = raw.positions[v * 3 + 2];
    const dp = [rx - sg.origin[0], ry - sg.origin[1], rz - sg.origin[2]];
    const al = dp[0] * sg.along[0] + dp[1] * sg.along[1] + dp[2] * sg.along[2];
    const lat = dp[0] * sg.side[0] + dp[1] * sg.side[1] + dp[2] * sg.side[2] - F.cS;
    const dH = dp[0] * sg.dorsal[0] + dp[1] * sg.dorsal[1] + dp[2] * sg.dorsal[2] - F.cD;
    if (dH < 0.0025 || Math.abs(lat) > F.nailWidth * 0.42) continue;
    const shift = (sculpted[v * 3] - rx) * sg.dorsal[0] + (sculpted[v * 3 + 1] - ry) * sg.dorsal[1] + (sculpted[v * 3 + 2] - rz) * sg.dorsal[2];
    const vBed = (al - F.nailStart) / Math.max(0.004, F.nailEndAttached - F.nailStart);
    if (vBed > 0.20 && vBed < 0.78) { bedSum += shift; bedN++; }
    else if (vBed > -0.34 && vBed < 0.02) { cutSum += shift; cutN++; }
  }
  assert.ok(bedN > 4 && cutN > 1, `nail bed (${bedN}) & cuticle (${cutN}) verts found`);
  assert.ok((bedSum / bedN) < (cutSum / cutN) - 0.00025, 'nail bed is recessed behind proximal cuticle lip');
});

test('hand skin attributes: palmar lighter than dorsal, dry velvety satin roughness/oil, continuous coordinates & zero pores', () => {
  const { body } = dancer.character.meshes;
  const g = body.geometry;
  const hc = g.getAttribute('handCoord');
  const fc = g.getAttribute('fingerCoord');
  const sp = g.getAttribute('skinParam');
  const col = g.getAttribute('color');
  const idx = g.index.array;
  const n = g.getAttribute('position').count;

  assert.ok(hc && hc.count === n && hc.itemSize === 4, 'body has vec4 handCoord');
  assert.ok(fc && fc.count === n && fc.itemSize === 4, 'body has vec4 fingerCoord');

  let palmLum = 0, palmR = 0, palmOil = 0, palmN = 0;
  let dorsLum = 0, dorsR = 0, dorsOil = 0, dorsTrans = 0, dorsN = 0;
  let webTrans = 0, webN = 0;
  let maxHandMicro = 0;

  for (let i = 0; i < n; i++) {
    const uH = hc.getX(i), vH = hc.getY(i), dF = hc.getZ(i), hM = hc.getW(i);
    const vF = fc.getX(i), fM = fc.getZ(i);
    assert.ok(Number.isFinite(uH) && Number.isFinite(vH) && Number.isFinite(dF) && Number.isFinite(hM));
    assert.ok(Number.isFinite(vF) && Number.isFinite(fM));
    if (hM < 0.90) continue;

    const rough = sp.getX(i), trans = sp.getY(i), oil = sp.getZ(i), micro = sp.getW(i);
    assert.ok(rough >= 0.44 && rough <= 0.85, `hand roughness ${rough}`);
    assert.ok(oil >= 0.02 && oil <= 0.06, `hand oil stays low/dry-satin (${oil})`);
    assert.ok(trans >= 0.08 && trans <= 0.42, `hand translucency localized (${trans})`);
    maxHandMicro = Math.max(maxHandMicro, Math.abs(micro));

    const lum = col.getX(i) + col.getY(i) + col.getZ(i);
    if (dF < -0.55 && vH > 0.15 && vH < 0.85) {
      palmLum += lum; palmR += rough; palmOil += oil; palmN++;
    } else if (dF > 0.55 && vH > 0.15 && vH < 0.85) {
      dorsLum += lum; dorsR += rough; dorsOil += oil; dorsTrans += trans; dorsN++;
    }
    if (fM > 0.7 && vF > 2.4) {
      webTrans += trans; webN++;
    }
  }

  assert.ok(palmN > 50 && dorsN > 50 && webN > 30, `sampled palm=${palmN}, dors=${dorsN}, tips=${webN}`);
  assert.ok(maxHandMicro < 0.05, `facial pores suppressed on hands (max micro=${maxHandMicro})`);
  assert.ok((palmLum / palmN) > (dorsLum / dorsN) * 1.07, 'palmar skin is noticeably lighter than dorsal skin');
  assert.ok((dorsR / dorsN) > (palmR / palmN) + 0.04, 'dorsal hand is slightly drier/more matte than glabrous palm');
  assert.ok((webTrans / webN) > (dorsTrans / dorsN) + 0.08, 'thin fingertips have higher SSS translucency than thick dorsum');
  assert.ok(body.material.bumpScale < 0.02, `legacy body bumpScale calibrated low (${body.material.bumpScale}) so hands stay noise-free`);

  // Verify no sharp cliff discontinuity in fingerMask across any single hand triangle
  let maxMaskJump = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    if (hc.getW(a) < 0.5 && hc.getW(b) < 0.5 && hc.getW(c) < 0.5) continue;
    const mA = fc.getZ(a), mB = fc.getZ(b), mC = fc.getZ(c);
    maxMaskJump = Math.max(maxMaskJump, Math.abs(mA - mB), Math.abs(mB - mC), Math.abs(mC - mA));
  }
  assert.ok(maxMaskJump <= 1.0, `fingerMask smoothly bounded (${maxMaskJump.toFixed(2)})`);

  // Verify skin-anchored palm UV symmetry even on asymmetric dancer DNA (left vs right within 0.04)
  const hands = measureHands(dancer.character.rest.positions, people.faces, people.rig, dancer.character.rest.joints);
  const palmVMax = (side) => {
    const H = hands[side];
    let hi = -9;
    for (let v = 0; v < people.rig.vertices; v++) {
      let wh = 0;
      for (let k = 0; k < 4; k++) if (people.rig.skinIndex[v * 4 + k] === H.handBoneIdx) wh += people.rig.skinWeight[v * 4 + k];
      if (wh >= 0.5) hi = Math.max(hi, H.toPalmUV(dancer.character.rest.positions[v * 3], dancer.character.rest.positions[v * 3 + 1], dancer.character.rest.positions[v * 3 + 2])[1]);
    }
    return hi;
  };
  const vL = palmVMax('left'), vR = palmVMax('right');
  assert.ok(Math.abs(vL - vR) < 0.04, `skin-anchored palm UV symmetric despite DNA asymmetry (L=${vL.toFixed(2)}, R=${vR.toFixed(2)})`);

  // Verify deep dark skin gets realistic lighter glabrous palm contrast vs dark dorsum
  const darkChar = buildHuman(people, { kind: 'woman', seed: 55, age: 34, bmi: 23, params: { skin: '#4a2b1c' } });
  const dHC = darkChar.meshes.body.geometry.getAttribute('handCoord');
  const dCol = darkChar.meshes.body.geometry.getAttribute('color');
  let dPalm = 0, dPalmN = 0, dDors = 0, dDorsN = 0;
  for (let i = 0; i < dHC.count; i++) {
    if (dHC.getW(i) < 0.90) continue;
    const vH = dHC.getY(i), dF = dHC.getZ(i);
    const l = dCol.getX(i) + dCol.getY(i) + dCol.getZ(i);
    if (dF < -0.55 && vH > 0.15 && vH < 0.85) { dPalm += l; dPalmN++; }
    else if (dF > 0.55 && vH > 0.15 && vH < 0.85) { dDors += l; dDorsN++; }
  }
  assert.ok((dPalm / dPalmN) > (dDors / dDorsN) * 1.45, `dark-skin palm clearly lighter than dorsum (${((dPalm / dPalmN) / (dDors / dDorsN)).toFixed(2)}x)`);
  darkChar.dispose();
});

test('shaders & dance scene compatibility: GLSL expansion, uniform derivatives, and scene.bin correspondence', () => {
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));

  for (const [label, mat] of [
    ['bodySkin', dancer.character.meshes.body.material],
    ['fingerNails', dancer.character.meshes.fingerNails.material],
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
    if (label === 'bodySkin') {
      assert.ok(fs.includes('hbEvalHandDetail'), 'body skin includes hand micro-anatomy shader');
      // Derivatives inside hbEvalHandDetail must appear before the early hMask return
      const fnIdx = fs.indexOf('vec4 hbEvalHandDetail');
      const fwIdx = fs.indexOf('fwidth( handC.xy )', fnIdx);
      const retIdx = fs.indexOf('if ( hMask < 0.005 ) return', fnIdx);
      assert.ok(fnIdx > 0 && fwIdx > fnIdx && fwIdx < retIdx, 'fwidth derivatives hoisted into uniform control flow');
    }
  }

  // Verify baked dance/out/scene.bin matches sculpted rest positions identically when both sculpts run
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
      const n = Number(buf.readBigInt64LE(o + 28));
      if (name === 'skinRest') {
        skinRest = new Float32Array(buf.buffer.slice(buf.byteOffset + o + 36, buf.byteOffset + o + 36 + n * 4));
        break;
      }
      o += 36 + n * 4;
    }
    assert.ok(skinRest, 'found skinRest in scene.bin');
    sculptRealisticFace(skinRest, people.rig, bakedDancer.character.rest.joints, people.paint, bakedDancer.character.params);
    sculptRealisticHands(skinRest, people.faces, people.rig, bakedDancer.character.rest.joints, bakedDancer.character.params);

    const R0 = bakedDancer.character.rest.positions;
    let maxHandDiff = 0;
    const handBoneSet = new Set(people.rig.names.map((n, i) => [n, i]).filter(([n]) => n.includes('hand') || n.includes('Hand')).map(([, i]) => i));
    for (let v = 0; v < people.rig.vertices; v++) {
      let hw = 0;
      for (let k = 0; k < 4; k++) if (handBoneSet.has(people.rig.skinIndex[v * 4 + k])) hw += people.rig.skinWeight[v * 4 + k];
      if (hw < 0.5) continue;
      maxHandDiff = Math.max(maxHandDiff, Math.hypot(skinRest[v * 3] - R0[v * 3], skinRest[v * 3 + 1] - R0[v * 3 + 1], skinRest[v * 3 + 2] - R0[v * 3 + 2]));
    }
    assert.ok(maxHandDiff < 1e-5, `baked scene.bin hands match actor rest mesh (max ${(maxHandDiff * 1000).toFixed(4)} mm)`);
    bakedDancer.character.dispose();
  }
});

test('web continuity, smooth nail tip apex, concave U smile line, per-digit lunula & fist biomechanics', () => {
  const { rig, faces } = people;
  const g = dancer.character.meshes.body.geometry;
  const hc = g.getAttribute('handCoord');
  const fc = g.getAttribute('fingerCoord');
  const si = g.getAttribute('skinIndex');
  const sw = g.getAttribute('skinWeight');
  const pos = g.getAttribute('position');
  const idx = g.index.array;
  const hands = measureHands(dancer.character.rest.positions, faces, rig, dancer.character.rest.joints);

  // 1. Interdigital web continuity: unsigned uEdge >= 0 everywhere; multi-finger web triangles stay >= 0.85
  let minWebU = 9, webTris = 0;
  const domF = new Int8Array(pos.count).fill(-1);
  for (let i = 0; i < pos.count; i++) {
    assert.ok(fc.getY(i) >= 0, `fingerCoord.y is unsigned uEdge (${fc.getY(i)})`);
    const side = hc.getW(i) > 0.5 ? (pos.getX(i) >= 0 ? 'left' : 'right') : null;
    if (!side) continue;
    const H = hands[side];
    let best = -1, bw = 0;
    for (let k = 0; k < 4; k++) {
      const info = H.fingerBoneToInfo.get(si.array[i * 4 + k]);
      if (info && !(info.fi === 0 && info.seg === 0) && sw.array[i * 4 + k] > bw) {
        bw = sw.array[i * 4 + k];
        best = info.fi;
      }
    }
    if (bw > 0.05) domF[i] = best;
  }
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const fa = domF[a], fb = domF[b], fcI = domF[c];
    if ((fa >= 0 && fb >= 0 && fa !== fb) || (fb >= 0 && fcI >= 0 && fb !== fcI) || (fcI >= 0 && fa >= 0 && fcI !== fa)) {
      const maxVF = Math.max(fc.getX(a), fc.getX(b), fc.getX(c));
      if (maxVF < 0.40) {
        webTris++;
        minWebU = Math.min(minWebU, fc.getY(a), fc.getY(b), fc.getY(c));
      }
    }
  }
  assert.ok(webTris > 20, `checked ${webTris} multi-finger web triangles`);
  assert.ok(minWebU >= 0.90, `interdigital web triangles never cross uEdge=0 (min uEdge=${minWebU.toFixed(2)})`);

  // 2. Proximal pinky MCP skin weights on body geometry cleanly attenuated & sum to 1.0 (zero seesaw beak!)
  for (let i = 0; i < pos.count; i++) {
    const s = sw.array[i * 4] + sw.array[i * 4 + 1] + sw.array[i * 4 + 2] + sw.array[i * 4 + 3];
    assert.ok(Math.abs(s - 1) < 1e-4, `body vertex ${i} skin weight sum ${s}`);
  }
  const Lp = hands.left.fingers.pinky;
  const rawP1 = Lp.rawJoints[0];
  let maxFarProxPinkyW = 0;
  for (let i = 0; i < pos.count; i++) {
    let wp = 0;
    for (let k = 0; k < 4; k++) if (si.array[i * 4 + k] === Lp.bones[0]) wp += sw.array[i * 4 + k];
    if (wp <= 0) continue;
    const al = (pos.getX(i) - rawP1[0]) * Lp.segs[0].along[0]
      + (pos.getY(i) - rawP1[1]) * Lp.segs[0].along[1]
      + (pos.getZ(i) - rawP1[2]) * Lp.segs[0].along[2];
    if (al < -0.005) maxFarProxPinkyW = Math.max(maxFarProxPinkyW, wp);
  }
  assert.ok(maxFarProxPinkyW < 0.05, `proximal pinky MCP weight suppressed behind pivot (${maxFarProxPinkyW.toFixed(3)})`);

  // 3. Nail tip-apex smoothness (zero V-notch), genuine per-digit lunulaWeight & concave U smile line
  const nailsG = dancer.character.meshes.fingerNails.geometry;
  const nPos = nailsG.getAttribute('position');
  const nUV = nailsG.getAttribute('uv');
  const nNrm = nailsG.getAttribute('normal');
  const nLun = nailsG.getAttribute('lunulaWeight');
  const nSI = nailsG.getAttribute('skinIndex');
  assert.ok(nLun && nLun.count === nPos.count, 'fingerNails carries per-vertex lunulaWeight attribute');
  const lunByFinger = FINGERS.map((f) => {
    const b3 = hands.left.fingers[f].bones[2];
    for (let i = 0; i < nPos.count; i++) if (nSI.array[i * 4] === b3) return nLun.getX(i);
    return -1;
  });
  for (let fi = 0; fi < 4; fi++) {
    assert.ok(lunByFinger[fi] > lunByFinger[fi + 1], `lunulaWeight strictly decreases ${FINGERS[fi]}(${lunByFinger[fi]}) > ${FINGERS[fi + 1]}(${lunByFinger[fi + 1]})`);
  }
  assert.ok(lunByFinger[0] >= 0.95 && lunByFinger[4] <= 0.05, `thumb clear (${lunByFinger[0]}), pinky absent (${lunByFinger[4]})`);

  // Check top-surface free-edge apex ring has smooth dome (no center V-dip!) on left index & middle nails
  for (const f of ['index', 'middle', 'ring']) {
    const F = hands.left.fingers[f];
    const sg = F.segs[2];
    const tipPts = [];
    for (let i = 0; i < nPos.count; i++) {
      if (nSI.array[i * 4] !== F.bones[2]) continue;
      const dn = nNrm.getX(i) * sg.dorsal[0] + nNrm.getY(i) * sg.dorsal[1] + nNrm.getZ(i) * sg.dorsal[2];
      if (dn > 0.6 && nUV.getY(i) > 0.995) {
        const dp = [nPos.getX(i) - sg.origin[0], nPos.getY(i) - sg.origin[1], nPos.getZ(i) - sg.origin[2]];
        const h = dp[0] * sg.dorsal[0] + dp[1] * sg.dorsal[1] + dp[2] * sg.dorsal[2];
        tipPts.push({ u: nUV.getX(i), h });
      }
    }
    tipPts.sort((a, b) => a.u - b.u);
    assert.ok(tipPts.length >= 15, `${f}: tip apex ring sampled (${tipPts.length} verts)`);
    const midH = tipPts[tipPts.length >> 1].h;
    const edgeH = 0.5 * (tipPts[0].h + tipPts[tipPts.length - 1].h);
    assert.ok(midH >= edgeH - 0.0001 && (midH - edgeH) * 1000 < 0.35, `${f}: smooth tip dome without V-notch (mid-edge=${((midH - edgeH) * 1000).toFixed(3)} mm)`);
  }

  // Concave U-shaped smile line: at v=0.83, lateral edge (u=0.90) is already free-edge ivory while center (u=0.50) is still rosy bed
  const fairTex = createNailTextures([0.62, 0.39, 0.29], true);
  const px = (u, v) => {
    const S = fairTex.map.image.width;
    const o = (Math.round(v * (S - 1)) * S + Math.round(u * (S - 1))) * 4;
    return fairTex.map.image.data[o] + fairTex.map.image.data[o + 1] + fairTex.map.image.data[o + 2];
  };
  assert.ok(px(0.90, 0.83) > px(0.50, 0.83) + 18, `concave U smile line: sides at v=0.83 brighter than center (${px(0.90, 0.83)} vs ${px(0.50, 0.83)})`);

  // 4. Symmetric left/right finger spread & collision-free fist convergence + thumb opposition
  //    verified against actual 3D skinned vertex clearance across average, heavy & slim hands
  const fistCases = [
    { label: 'default woman', opts: { kind: 'woman', seed: 55, age: 34, bmi: 23 } },
    {
      label: 'large-handed heavy man',
      opts: (() => {
        const dna = new Array(DNA_DIMENSIONS).fill(0);
        dna[GENE.region] = 1; dna[GENE.hand] = 2.2;
        return { kind: 'man', dna, age: 48, bmi: 34 };
      })(),
    },
    {
      label: 'small-handed slim woman',
      opts: (() => {
        const dna = new Array(DNA_DIMENSIONS).fill(0);
        dna[GENE.region] = 1; dna[GENE.hand] = -2.2;
        return { kind: 'woman', dna, age: 26, bmi: 19 };
      })(),
    },
  ];
  const segDistMm = (px, py, pz, A, B) => {
    const ux = B.x - A.x, uy = B.y - A.y, uz = B.z - A.z, l2 = ux * ux + uy * uy + uz * uz || 1e-9;
    const t = Math.max(0, Math.min(1, ((px - A.x) * ux + (py - A.y) * uy + (pz - A.z) * uz) / l2));
    return Math.hypot(px - (A.x + ux * t), py - (A.y + uy * t), pz - (A.z + uz * t)) * 1000;
  };
  const vTmp = new THREE.Vector3(), vOut = new THREE.Vector3(), mBone = new THREE.Matrix4();

  for (const { label, opts } of fistCases) {
    const testChar = buildHuman(people, { ...opts, outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } } });
    const jPos = (n) => new THREE.Vector3().setFromMatrixPosition(testChar.human.byName[n].matrixWorld);
    const bodyG = testChar.meshes.body.geometry;
    const bPos = bodyG.getAttribute('position'), bSI = bodyG.getAttribute('skinIndex'), bSW = bodyG.getAttribute('skinWeight');
    const cHands = measureHands(testChar.rest.positions, faces, rig, testChar.rest.joints);

    const thumbDists = {};
    for (const side of SIDES) {
      if (label === 'default woman') {
        testChar.human.setHand(side, { curl: -1, spread: 0 });
        testChar.human.solve(); testChar.group.updateMatrixWorld(true);
        const d0 = jPos(`${side}_hand_index_3`).distanceTo(jPos(`${side}_hand_pinky_3`));
        testChar.human.setHand(side, { curl: -1, spread: 1 });
        testChar.human.solve(); testChar.group.updateMatrixWorld(true);
        const d1 = jPos(`${side}_hand_index_3`).distanceTo(jPos(`${side}_hand_pinky_3`));
        assert.ok(d1 > d0 + 0.015, `${side} spread=1 fans fingers outward (${(d0 * 1000).toFixed(1)} -> ${(d1 * 1000).toFixed(1)} mm)`);
      }

      testChar.human.setHand(side, { curl: 1, spread: 0 });
      testChar.human.solve(); testChar.group.updateMatrixWorld(true); testChar.skeleton.update();

      const i2 = jPos(`${side}_hand_index_2`), i3 = jPos(`${side}_hand_index_3`);
      const m2 = jPos(`${side}_hand_middle_2`);
      const t3 = jPos(`${side}_hand_thumb_3`);
      const fistIM = i2.distanceTo(m2) * 1000;
      const fistThumbToIndexMid = t3.distanceTo(i2.clone().lerp(i3, 0.5)) * 1000;
      thumbDists[side] = fistThumbToIndexMid;

      if (label === 'default woman') {
        assert.ok(fistIM < 18.5, `${side} fist fingers converge snugly (I-M PIP gap=${fistIM.toFixed(1)} mm)`);
        assert.ok(fistThumbToIndexMid > 20 && fistThumbToIndexMid < 42, `${side} thumb wraps cleanly outside curled index (${fistThumbToIndexMid.toFixed(1)} mm)`);
      }

      // Compute actual posed 3D skinned thumb vertices vs skin-anchored posed index/middle phalanges
      // (skin-anchored endpoints are 100% invariant to DNA left/right arm-length asymmetry!)
      const bm = testChar.skeleton.boneMatrices;
      const posePt = (pt, boneIdx) => new THREE.Vector3(...pt).applyMatrix4(mBone.fromArray(bm, boneIdx * 16));
      const fIdx = cHands[side].fingers.index;
      const fMid = cHands[side].fingers.middle;
      const sI2 = posePt(fIdx.segs[1].origin, fIdx.bones[1]);
      const sI3 = posePt(fIdx.segs[1].end, fIdx.bones[1]);
      const sM2 = posePt(fMid.segs[1].origin, fMid.bones[1]);
      const sM3 = posePt(fMid.segs[1].end, fMid.bones[1]);

      const bThumb = new Set([2, 3].map((k) => rig.names.indexOf(`${side}_hand_thumb_${k}`)));
      const bIdx = new Set([1, 2, 3].map((k) => rig.names.indexOf(`${side}_hand_index_${k}`)));
      let iRadSum = 0, iRadN = 0, minI = Infinity, minM = Infinity;
      const skinVert = (vi) => {
        vTmp.set(bPos.getX(vi), bPos.getY(vi), bPos.getZ(vi));
        let ox = 0, oy = 0, oz = 0;
        for (let k = 0; k < 4; k++) {
          const ww = bSW.array[vi * 4 + k];
          if (ww <= 0) continue;
          mBone.fromArray(bm, bSI.array[vi * 4 + k] * 16);
          vOut.copy(vTmp).applyMatrix4(mBone);
          ox += vOut.x * ww; oy += vOut.y * ww; oz += vOut.z * ww;
        }
        return [ox, oy, oz];
      };
      const thumbCoords = [];
      for (let vi = 0; vi < bPos.count; vi++) {
        let wt = 0, wi = 0;
        for (let k = 0; k < 4; k++) {
          const b = bSI.array[vi * 4 + k], w = bSW.array[vi * 4 + k];
          if (bThumb.has(b)) wt += w;
          if (bIdx.has(b)) wi += w;
        }
        if (wi > 0.55) {
          const [ox, oy, oz] = skinVert(vi);
          const d = segDistMm(ox, oy, oz, sI2, sI3);
          if (d < 14) { iRadSum += d; iRadN++; }
        }
        if (wt > 0.55) thumbCoords.push(skinVert(vi));
      }
      const fingerRad = iRadN ? iRadSum / iRadN : 7.5;
      for (const [ox, oy, oz] of thumbCoords) {
        minI = Math.min(minI, segDistMm(ox, oy, oz, sI2, sI3) - fingerRad);
        minM = Math.min(minM, segDistMm(ox, oy, oz, sM2, sM3) - fingerRad);
      }
      assert.ok(minI > 0 && minM > 0, `${label} ${side}: zero thumb-to-index/middle clipping (minI=${minI.toFixed(1)} mm, minM=${minM.toFixed(1)} mm)`);
    }
    assert.ok(Math.abs(thumbDists.left - thumbDists.right) < 2.0, `${label}: symmetric left/right fist thumb wrap (${thumbDists.left.toFixed(1)} vs ${thumbDists.right.toFixed(1)} mm)`);
    testChar.dispose();
  }
});
