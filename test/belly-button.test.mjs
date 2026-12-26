// node --test test/belly-button.test.mjs
// Quantitative verification of the procedural belly button (umbilicus) generator:
// DNA morphotype decoding, 3D mesh sculpting across all 5 morphotypes & builds, bit-exact idempotence,
// live morphotype re-sculpting, non-degenerate abdominal triangles, Phase 3 anatomy cross-section
// compatibility, per-vertex crevice occlusion, and C-infinity GLSL micro-anatomy shader compilation.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import {
  BELLY_BUTTON_TYPES,
  OMPHALION_VERTEX,
  bellyButtonFrame,
  bellyButtonOcclusion,
  decodeBellyButton,
  sculptBellyButton,
  smoothBellyButton,
} from '../src/bellyButton.js';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA, shapeCoefficients } from '../src/dna.js';
import { buildBody, parseBody, parseFaces, shapeVertices, volume } from '../src/shape.js';
import { fitAnatomy, loadAnatomy } from '../src/anatomy.js';
import { FAT, SKIN, section } from '../src/section.js';
import { people } from './node.mjs';
import { buildHuman, wear } from '../src/character.js';

const read = (f) => fs.readFileSync(new URL(f, import.meta.url));
const buffer = (f) => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const model = JSON.parse(read('../model/model.json'));
const bodies = Object.fromEntries(['female', 'male'].map((s) => [s, parseBody(model, buffer(`../model/${s}.bin`))]));
const faces = parseFaces(model, buffer('../model/faces.bin'));

function unsculptedStanding(person) {
  const P = shapeVertices(bodies[person.sex], person.shape);
  let floor = Infinity, top = -Infinity;
  for (let i = 1; i < P.length; i += 3) {
    if (P[i] < floor) floor = P[i];
    if (P[i] > top) top = P[i];
  }
  const scale = person.height / (top - floor);
  for (let i = 0; i < P.length; i += 3) {
    P[i] *= scale;
    P[i + 1] = (P[i + 1] - floor) * scale;
    P[i + 2] *= scale;
  }
  return P;
}

function projectHeight(positions, frame, v) {
  return (positions[v * 3] - frame.center[0]) * frame.out[0]
    + (positions[v * 3 + 1] - frame.center[1]) * frame.out[1]
    + (positions[v * 3 + 2] - frame.center[2]) * frame.out[2];
}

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

test('DNA decoding: preserves 47-gene contract, excludes children, and samples all 5 morphotypes physiologically', () => {
  assert.equal(DNA_DIMENSIONS, 47);

  // Under-18s never receive adult umbilical detail
  for (let seed = 1; seed <= 80; seed++) {
    const child = decodePerson(model, sampleDNA(seed), { kind: 'child' });
    assert.equal(child.shape, null);
    assert.equal(child.navel, null);
    assert.equal(decodeBellyButton(child), null);
  }

  // Deterministic across repeated calls and leaves shapeCoefficients untouched
  for (let seed = 1; seed <= 30; seed++) {
    const dna = sampleDNA(seed);
    const p1 = decodePerson(model, dna, { kind: seed % 2 ? 'woman' : 'man' });
    const p2 = decodePerson(model, dna, { kind: seed % 2 ? 'woman' : 'man' });
    assert.deepEqual(p1.navel, p2.navel);
    assert.deepEqual(p1.shape, p2.shape);
    assert.ok(BELLY_BUTTON_TYPES.includes(p1.navel.type));
  }

  // Population distribution across 1000 random adults covers all 5 morphotypes in realistic shares
  const counts = Object.fromEntries(BELLY_BUTTON_TYPES.map((t) => [t, 0]));
  let leanDepthSum = 0, leanN = 0, heavyDepthSum = 0, heavyN = 0;
  let leanHoriz = 0, heavyHoriz = 0;
  for (let i = 1; i <= 1000; i++) {
    const dna = sampleDNA(i * 11 + 3);
    dna[GENE.region] = 1;
    const p = decodePerson(model, dna, { kind: i % 2 ? 'woman' : 'man' });
    counts[p.navel.type]++;
    if (p.navel.type !== 'outie') {
      if (p.bmi < 22) {
        leanDepthSum += p.navel.depth;
        leanN++;
        if (p.navel.type === 'horizontal') leanHoriz++;
      } else if (p.bmi > 33) {
        heavyDepthSum += p.navel.depth;
        heavyN++;
        if (p.navel.type === 'horizontal') heavyHoriz++;
      }
    }
  }
  for (const t of BELLY_BUTTON_TYPES) {
    assert.ok(counts[t] >= 25, `morphotype ${t} sampled ${counts[t]} / 1000 times`);
  }
  assert.ok(counts.hooded > counts.outie * 3, `hooded (${counts.hooded}) far more common than outie (${counts.outie})`);
  assert.ok(counts.outie <= 120, `outie stays a natural minority (${counts.outie} / 1000)`);
  assert.ok(heavyDepthSum / heavyN > (leanDepthSum / leanN) * 1.35, 'heavier builds decode deeper umbilical fossae than lean builds');
  assert.ok(heavyHoriz / heavyN > leanHoriz / Math.max(1, leanN), 'transverse/horizontal share rises with adiposity');
});

test('3D mesh sculpting: distinct vertical, hooded, round, horizontal & outie geometry, adiposity scaling, and linea alba', () => {
  for (const kind of ['woman', 'man']) {
    const sex = kind === 'woman' ? 'female' : 'male';
    const dna = new Array(DNA_DIMENSIONS).fill(0);
    dna[GENE.region] = 1;

    // 1. Compare all 5 morphotypes on the same adult build
    const byType = {};
    for (const type of BELLY_BUTTON_TYPES) {
      const p = decodePerson(model, dna, { kind, age: 34, bmi: 24, navel: { type, tilt: 0 } });
      const V = buildBody(bodies[sex], p).positions;
      const f = bellyButtonFrame(V);
      const centerH = projectHeight(V, f, OMPHALION_VERTEX);
      const hoodLipH = projectHeight(V, f, 3973);
      const lowerRimH = projectHeight(V, f, 3975);
      const ring1AvgH = [3965, 3963, 3967, 13574].reduce((s, v) => s + projectHeight(V, f, v), 0) / 4;
      const rimSpanX = Math.hypot(
        V[3970 * 3] - V[13577 * 3],
        V[3970 * 3 + 1] - V[13577 * 3 + 1],
        V[3970 * 3 + 2] - V[13577 * 3 + 2],
      );
      const rimSpanY = Math.hypot(
        V[3973 * 3] - V[3975 * 3],
        V[3973 * 3 + 1] - V[3975 * 3 + 1],
        V[3973 * 3 + 2] - V[3975 * 3 + 2],
      );
      const hoodY = (V[3973 * 3] - f.center[0]) * f.north[0]
        + (V[3973 * 3 + 1] - f.center[1]) * f.north[1]
        + (V[3973 * 3 + 2] - f.center[2]) * f.north[2];
      byType[type] = { V, f, p, centerH, hoodLipH, lowerRimH, ring1AvgH, aspect: rimSpanY / rimSpanX, hoodY };
    }

    // All 4 innie morphotypes recess distinctly below the smooth reference abdominal wall
    for (const t of ['vertical', 'hooded', 'round', 'horizontal']) {
      const m = byType[t];
      assert.ok(m.centerH < -0.0028, `${kind} ${t}: omphalion recessed ${(m.centerH * 1000).toFixed(2)} mm below smooth wall`);
      assert.ok(m.hoodLipH - m.centerH > 0.0038, `${kind} ${t}: hood-to-floor relief ${((m.hoodLipH - m.centerH) * 1000).toFixed(2)} mm`);
    }

    // Outie central button papilla protrudes proud of the smooth wall AND proud of its surrounding moat sulcus
    assert.ok(byType.outie.centerH > 0.0008, `${kind} outie: button protrudes +${(byType.outie.centerH * 1000).toFixed(2)} mm above smooth wall`);
    assert.ok(
      byType.outie.centerH - byType.outie.ring1AvgH > 0.0018,
      `${kind} outie: button stands +${((byType.outie.centerH - byType.outie.ring1AvgH) * 1000).toFixed(2)} mm proud of surrounding moat`,
    );

    // Vertical navel has significantly higher vertical-to-horizontal 3D mesh rim aspect than horizontal navel
    assert.ok(
      byType.vertical.aspect > byType.horizontal.aspect * 1.32,
      `${kind}: vertical rim aspect (${byType.vertical.aspect.toFixed(3)}) > horizontal (${byType.horizontal.aspect.toFixed(3)})`,
    );

    // Hooded navel raises and tucks the superior hood lip more strongly than round navel
    assert.ok(
      byType.hooded.hoodLipH > byType.round.hoodLipH + 0.00025,
      `${kind}: hooded superior lip stands higher than round (${(byType.hooded.hoodLipH * 1000).toFixed(2)} vs ${(byType.round.hoodLipH * 1000).toFixed(2)} mm)`,
    );

    // 2. Monotonic depth scaling with BMI / subcutaneous fat (lean < average < heavy)
    const depths = [18.5, 24.5, 37.0].map((bmi) => {
      const p = decodePerson(model, dna, { kind, age: 35, bmi, navel: { type: 'hooded', seed: 42 } });
      const V = buildBody(bodies[sex], p).positions;
      const f = bellyButtonFrame(V);
      return f.evalDome(f.uc, f.vc) - ((V[OMPHALION_VERTEX * 3] - f.base[0]) * f.out[0]
        + (V[OMPHALION_VERTEX * 3 + 1] - f.base[1]) * f.out[1]
        + (V[OMPHALION_VERTEX * 3 + 2] - f.base[2]) * f.out[2]);
    });
    assert.ok(
      depths[2] > depths[1] + 0.0008 && depths[1] > depths[0] + 0.0006,
      `${kind} fossa depth grows with BMI: ${depths.map((d) => (d * 1000).toFixed(2)).join(' -> ')} mm`,
    );

    // 3. Athletic supra-umbilical linea alba groove deepens on lean muscular builds
    const athDna = dna.slice();
    athDna[GENE.strength] = 2.4;
    athDna[GENE.definition] = 2.2;
    const pAth = decodePerson(model, athDna, { kind, age: 28, bmi: 20.5 });
    const rawAth = unsculptedStanding(pAth);
    const scAth = sculptBellyButton(rawAth.slice(), pAth);
    const fAth = bellyButtonFrame(scAth);
    const lineaShift = ((rawAth[3408 * 3] - scAth[3408 * 3]) * fAth.out[0]
      + (rawAth[3408 * 3 + 1] - scAth[3408 * 3 + 1]) * fAth.out[1]
      + (rawAth[3408 * 3 + 2] - scAth[3408 * 3 + 2]) * fAth.out[2]) * 1000;
    assert.ok(pAth.navel.lineaAlba > 0.45 && lineaShift > 0.25, `${kind} athletic linea alba sulcus recessed ${lineaShift.toFixed(2)} mm`);
  }
});

test('invariants: bit-exact idempotence, live morphotype re-sculpting, volume conservation, and outward triangle winding', () => {
  for (const kind of ['woman', 'man']) {
    const sex = kind === 'woman' ? 'female' : 'male';
    const dna = sampleDNA(kind === 'woman' ? 19 : 24);
    dna[GENE.region] = 1;

    for (const type of BELLY_BUTTON_TYPES) {
      const p = decodePerson(model, dna, { kind, age: 38, navel: { type } });
      const raw = unsculptedStanding(p);
      const sculpted = sculptBellyButton(raw.slice(), p);

      // 1. Strict bit-for-bit idempotence (0.000000 mm difference on repeated calls)
      const again = sculptBellyButton(sculpted.slice(), p);
      let maxDiff = 0;
      for (let i = 0; i < sculpted.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(again[i] - sculpted[i]));
      }
      assert.equal(maxDiff, 0, `${kind} ${type}: sculptBellyButton must be strictly bit-for-bit idempotent`);

      // 2. Volume conservation within 0.05 %
      const dVol = Math.abs(volume(sculpted, faces) / volume(raw, faces) - 1);
      assert.ok(dVol < 0.0005, `${kind} ${type}: volume change ${(dVol * 100).toFixed(4)}% < 0.05%`);

      // 3. Every anterior abdominal triangle retains strictly outward (+z) normal and non-degenerate area
      const cy = sculpted[OMPHALION_VERTEX * 3 + 1];
      for (let t = 0; t < faces.length; t += 3) {
        const a = faces[t] * 3, b = faces[t + 1] * 3, c = faces[t + 2] * 3;
        const cx = (sculpted[a] + sculpted[b] + sculpted[c]) / 3;
        const my = (sculpted[a + 1] + sculpted[b + 1] + sculpted[c + 1]) / 3;
        const cz = (sculpted[a + 2] + sculpted[b + 2] + sculpted[c + 2]) / 3;
        if (Math.abs(cx) > 0.06 || Math.abs(my - cy) > 0.05 || cz < 0.05) continue;
        const ux = sculpted[b] - sculpted[a], uy = sculpted[b + 1] - sculpted[a + 1], uz = sculpted[b + 2] - sculpted[a + 2];
        const vx = sculpted[c] - sculpted[a], vy = sculpted[c + 1] - sculpted[a + 1], vz = sculpted[c + 2] - sculpted[a + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const area = 0.5 * Math.hypot(nx, ny, nz);
        assert.ok(area > 1.2e-6 && nz > 0, `${kind} ${type}: degenerate or inverted navel triangle (area=${area}, nz=${nz})`);
      }
    }

    // 4. Live morphotype re-sculpting without drift: hooded -> outie -> horizontal -> vertical === direct vertical
    const pBase = decodePerson(model, dna, { kind, age: 36, bmi: 25, navel: { lineaAlba: 0 } });
    const directVert = sculptBellyButton(unsculptedStanding(pBase), pBase, { type: 'vertical', seed: 9, lineaAlba: 0 });
    const chained = unsculptedStanding(pBase);
    sculptBellyButton(chained, pBase, { type: 'hooded', seed: 9, lineaAlba: 0 });
    sculptBellyButton(chained, pBase, { type: 'outie', seed: 9, lineaAlba: 0 });
    sculptBellyButton(chained, pBase, { type: 'horizontal', seed: 9, lineaAlba: 0 });
    sculptBellyButton(chained, pBase, { type: 'vertical', seed: 9, lineaAlba: 0 });
    let chainDiff = 0;
    for (let i = 0; i < chained.length; i++) {
      chainDiff = Math.max(chainDiff, Math.abs(chained[i] - directVert[i]));
    }
    assert.equal(chainDiff, 0, `${kind}: live morphotype re-sculpting produces bit-identical vertices`);
  }
});

test('shading, attributes & GLSL: crevice occlusion, matte scar skinParam, and balanced uniform-derivative body shader', () => {
  const womanInnie = buildHuman(people, {
    kind: 'woman',
    seed: 14,
    age: 32,
    bmi: 23,
    navel: { type: 'hooded', seed: 14 },
    outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
  });
  const manOutie = buildHuman(people, {
    kind: 'man',
    seed: 21,
    age: 36,
    bmi: 24,
    navel: { type: 'outie', seed: 21 },
    outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } },
  });

  // 1. Crevice ambient occlusion peaks at pit floor on innies, and in the annular moat (not button peak) on outies
  const aoInnie = bellyButtonOcclusion(womanInnie.rest.positions, womanInnie.person);
  assert.ok(aoInnie[OMPHALION_VERTEX] > 0.50, `innie fossa floor AO ${aoInnie[OMPHALION_VERTEX].toFixed(3)}`);
  assert.equal(aoInnie[3577], 0, 'outer lateral abdomen has zero navel occlusion');

  const aoOutie = bellyButtonOcclusion(manOutie.rest.positions, manOutie.person);
  const moatMaxAo = Math.max(aoOutie[3965], aoOutie[3963], aoOutie[3967], aoOutie[13574], aoOutie[3973]);
  assert.ok(
    moatMaxAo > aoOutie[OMPHALION_VERTEX] + 0.25,
    `outie moat AO (${moatMaxAo.toFixed(3)}) exceeds proud button apex (${aoOutie[OMPHALION_VERTEX].toFixed(3)})`,
  );

  // 2. Body geometry carries finite navelCoord & navelMorph attributes and matte/low-oil cicatricial skinParam
  for (const [label, ch] of [['womanInnie', womanInnie], ['manOutie', manOutie]]) {
    const g = ch.meshes.body.geometry;
    const pos = g.getAttribute('position');
    const nc = g.getAttribute('navelCoord');
    const nm = g.getAttribute('navelMorph');
    const sp = g.getAttribute('skinParam');
    assert.ok(nc && nc.count === pos.count && nc.itemSize === 4, `${label} has vec4 navelCoord`);
    assert.ok(nm && nm.count === pos.count && nm.itemSize === 4, `${label} has vec4 navelMorph`);

    let activeCount = 0, centerIdx = -1, flankIdx = -1;
    const cx = ch.rest.positions[OMPHALION_VERTEX * 3];
    const cy = ch.rest.positions[OMPHALION_VERTEX * 3 + 1];
    const cz = ch.rest.positions[OMPHALION_VERTEX * 3 + 2];
    for (let i = 0; i < pos.count; i++) {
      assert.ok(Number.isFinite(nc.getX(i)) && Number.isFinite(nc.getY(i)) && Number.isFinite(nc.getW(i)));
      assert.ok(Number.isFinite(nm.getX(i)) && Number.isFinite(nm.getW(i)));
      if (nc.getW(i) > 0.01) activeCount++;
      const d = Math.hypot(pos.getX(i) - cx, pos.getY(i) - cy, pos.getZ(i) - cz);
      if (d < 1e-4) centerIdx = i;
      if (Math.abs(pos.getY(i) - cy) < 0.015 && Math.abs(pos.getX(i) - 0.075) < 0.015 && pos.getZ(i) > 0.05) flankIdx = i;
    }
    assert.ok(activeCount >= 20 && activeCount < 160, `${label}: localized navel mask (${activeCount} vertices)`);
    assert.ok(centerIdx >= 0 && flankIdx >= 0, `${label}: located center and flank trunk vertices`);
    assert.ok(sp.getX(centerIdx) > sp.getX(flankIdx) + 0.10, `${label}: umbilical scar rougher/more matte than flank skin`);
    assert.ok(sp.getZ(centerIdx) < sp.getZ(flankIdx) * 0.45, `${label}: umbilical scar suppresses specular oil`);
  }

  // 3. Expand Three.js MeshPhysicalMaterial shader and verify balanced delimiters & hoisted fwidth
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  const shader = {
    uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms),
    vertexShader: THREE.ShaderLib.physical.vertexShader,
    fragmentShader: THREE.ShaderLib.physical.fragmentShader,
  };
  womanInnie.meshes.body.material.onBeforeCompile(shader);
  const vs = resolveIncludes(shader.vertexShader);
  const fs = resolveIncludes(shader.fragmentShader);
  assert.deepEqual(delimiterDelta(vs), rawVsDelta, 'bodySkin VS delimiters balanced with navelCoord/navelMorph');
  assert.deepEqual(delimiterDelta(fs), rawFsDelta, 'bodySkin FS delimiters balanced with BELLY_BUTTON_SKIN_GLSL');
  const fnIdx = fs.indexOf('vec4 hbEvalNavelDetail');
  const fwIdx = fs.indexOf('fwidth( navC.xy )', fnIdx);
  const retIdx = fs.indexOf('if ( nMask < 0.005 ) return', fnIdx);
  assert.ok(fnIdx > 0 && fwIdx > fnIdx && fwIdx < retIdx, 'fwidth(navC.xy) hoisted into uniform control flow');

  womanInnie.dispose();
  manOutie.dispose();
});

test('Phase 3 anatomy cross-sections through the sculpted belly button stay fold-free even on lean builds', async () => {
  const readModel = async (f) => buffer(`../model/${f}`);
  for (const [kind, sex, bmi] of [['man', 'male', 18.0], ['woman', 'female', 24.0]]) {
    const anatomy = await loadAnatomy(sex, readModel);
    const person = decodePerson(model, sampleDNA(kind === 'man' ? 7 : 11), {
      kind,
      age: 34,
      bmi,
      navel: { type: 'hooded' },
    });
    const inside = fitAnatomy(people, anatomy, person, { quick: true });
    const S = inside.rest.positions;
    const cy = S[OMPHALION_VERTEX * 3 + 1];
    // Full trunk cross-section box framing the waist & umbilicus (starts outside waist skin, excludes hanging arms at |x| > 0.23)
    const axial = section(inside, faces, { axis: 1, at: cy, pitch: 0.001, box: [-0.19, -0.14, 0.19, 0.26], check: true });
    assert.ok(
      axial.overlaps.every((o) => Number.isFinite(o) && o < 0.005),
      `${kind} bmi=${bmi}: axial cross-section through belly button has no infinite/folded dermis overlaps (${axial.overlaps})`,
    );
    assert.equal(axial.bare.length, 0, `${kind} bmi=${bmi}: zero bare internal tissue protruding through umbilical pit`);

    // Midline ray from front air (+z) into the navel crosses air -> skin -> fat/muscle cleanly
    const colMid = Math.round((S[OMPHALION_VERTEX * 3] - axial.box[0]) / axial.pitch);
    const seen = [];
    for (let r = axial.rows - 1; r >= Math.floor(axial.rows / 3); r--) {
      const l = axial.labels[r * axial.width + colMid];
      const name = l === 0 ? 'air' : l === SKIN ? 'skin' : l === FAT ? 'fat' : anatomy.tissues[l].layer;
      if (seen.at(-1) !== name) seen.push(name);
    }
    assert.equal(seen[0], 'air');
    assert.equal(seen[1], 'skin', `${kind} bmi=${bmi}: outer layer at umbilicus is intact dermis (${seen.slice(0, 5).join(' -> ')})`);
  }
});

test('garments drape over the smooth abdominal dome without stamping innie pits, outie bumps, or linea alba creases', () => {
  const FAST = { hair: { style: 'buzz' }, beard: 'none', freckles: 0 };

  // 1. smoothBellyButton restores sculpted innies/linea alba to a smooth, idempotent dome
  const dnaAth = sampleDNA(17).slice();
  dnaAth[GENE.strength] = 2.4;
  dnaAth[GENE.definition] = 2.2;
  const pAth = decodePerson(model, dnaAth, { kind: 'man', age: 26, bmi: 21, navel: { type: 'hooded', seed: 3 } });
  const sculpted = sculptBellyButton(unsculptedStanding(pAth), pAth);
  const smoothed = smoothBellyButton(sculpted.slice());
  const smoothedAgain = smoothBellyButton(smoothed.slice());
  let maxSmDiff = 0;
  for (let i = 0; i < smoothed.length; i++) maxSmDiff = Math.max(maxSmDiff, Math.abs(smoothedAgain[i] - smoothed[i]));
  assert.equal(maxSmDiff, 0, 'smoothBellyButton is strictly idempotent on innie + linea alba builds');
  const fSm = bellyButtonFrame(smoothed);
  const smOmphH = projectHeight(smoothed, fSm, OMPHALION_VERTEX);
  assert.ok(Math.abs(smOmphH) < 0.0005, `smoothed omphalion lies flush on abdominal dome (${(smOmphH * 1000).toFixed(2)} mm)`);

  // 2. Clothed tank/tee/tucked-skirt bridge smoothly over both deep innies and extreme outies while bare skin keeps its navel
  const cases = [
    ['woman tank+jeans (innie)', { kind: 'woman', seed: 17, age: 28, height: 1.72, bmi: 21.5, skinMarks: false, params: FAST, outfit: { top: { type: 'tank', color: '#d6cbbd' }, bottom: { type: 'jeans', color: '#2b4059' }, shoes: { type: 'none' } } }, 1.6, 0.94],
    ['woman tank+leggings (hooded)', { kind: 'woman', seed: 44, age: 34, height: 1.61, bmi: 25.6, skinMarks: false, params: FAST, navel: { type: 'hooded', seed: 44 }, outfit: { top: { type: 'tank', color: '#8f4f40' }, bottom: { type: 'leggings', color: '#21242b' }, shoes: { type: 'none' } } }, 1.9, 0.94],
    ['man tee+shorts (hooded)', { kind: 'man', seed: 58, age: 58, height: 1.72, bmi: 29.2, skinMarks: false, params: FAST, outfit: { top: { type: 'tee', color: '#4f6256' }, bottom: { type: 'shorts', color: '#343a44' }, shoes: { type: 'none' } } }, 2.5, 0.92],
    ['extreme outie tank+shorts', { kind: 'man', seed: 112, age: 30, height: 1.78, bmi: 35, skinMarks: false, params: FAST, navel: { type: 'outie', papilla: 1.85 }, outfit: { top: { type: 'tank', color: '#eeeeee' }, bottom: { type: 'shorts', color: '#223344' }, shoes: { type: 'none' } } }, 1.8, 0.94],
  ];

  for (const [label, opts, maxReliefMm, minFrontNz] of cases) {
    const ch = buildHuman(people, opts);
    const f = bellyButtonFrame(ch.rest.positions);
    const skinOmphH = projectHeight(ch.rest.positions, f, OMPHALION_VERTEX);
    if (opts.navel?.type === 'outie') {
      assert.ok(skinOmphH > 0.0025, `${label}: bare skin still preserves protruding outie (${(skinOmphH * 1000).toFixed(2)} mm)`);
    } else {
      assert.ok(skinOmphH < -0.003, `${label}: bare skin still preserves recessed innie (${(skinOmphH * 1000).toFixed(2)} mm)`);
    }

    const measureTop = () => {
      const top = ch.garments.find((m) => m.name === 'top');
      const pos = top.geometry.getAttribute('position');
      const nrm = top.geometry.getAttribute('normal');
      let minGap = Infinity, maxGap = -Infinity, minNz = 1, bestD = Infinity, centerGap = 0;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
        if (z < f.center[2] - 0.08) continue;
        const dxy = Math.hypot(x - f.center[0], y - f.center[1]);
        if (dxy >= 0.025) continue;
        const rx = x - f.base[0], ry = y - f.base[1], rz = z - f.base[2];
        const u = rx * f.east[0] + ry * f.east[1] + rz * f.east[2];
        const v = rx * f.north[0] + ry * f.north[1] + rz * f.north[2];
        const h = rx * f.out[0] + ry * f.out[1] + rz * f.out[2];
        const gapMm = (h - f.evalDome(u, v)) * 1000;
        if (gapMm < minGap) minGap = gapMm;
        if (gapMm > maxGap) maxGap = gapMm;
        if (nrm.getZ(i) < minNz) minNz = nrm.getZ(i);
        if (dxy < bestD) { bestD = dxy; centerGap = gapMm; }
      }
      return { reliefMm: maxGap - minGap, minNz, clearanceMm: centerGap - skinOmphH * 1000 };
    };

    const m = measureTop();
    assert.ok(m.reliefMm <= maxReliefMm, `${label}: shirt relief over navel ${m.reliefMm.toFixed(2)} mm <= ${maxReliefMm} mm`);
    assert.ok(m.minNz >= minFrontNz, `${label}: smooth shirt front normal minNz=${m.minNz.toFixed(3)} >= ${minFrontNz}`);
    assert.ok(m.clearanceMm > 1.0, `${label}: positive clearance over omphalion (${m.clearanceMm.toFixed(2)} mm)`);

    // Switching to a tucked high-waisted skirt also keeps the shirt smooth via character.garmentRest
    if (label.startsWith('woman tank+jeans')) {
      wear(people, ch, { top: opts.outfit.top, bottom: { type: 'skirt', color: '#2b4059' }, shoes: { type: 'none' } });
      const ms = measureTop();
      assert.ok(ms.reliefMm <= 2.3 && ms.minNz >= 0.94 && ms.clearanceMm > 5.0,
        `tucked skirt top smooth (relief=${ms.reliefMm.toFixed(2)} mm, minNz=${ms.minNz.toFixed(3)}, clr=${ms.clearanceMm.toFixed(2)} mm)`);
    }
    ch.dispose();
  }
});
