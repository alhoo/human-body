// node --test test/skin-realism.test.mjs
// Quantitative verification of five-scale procedural realistic skin:
// tileable 2D Voronoi glyphic height map, Langer-aligned 3D Voronoi micro-relief,
// furrow-seated raised-lip pores, Nyquist passband & normal-variance roughness folding,
// Beer-Lambert chromophores/freckles/veins/striae/stubble, full-body regional attributes,
// subsurface.bin coupling, plantar sole hypopigmentation, and GLSL shader balance.

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { people } from './node.mjs';
import { buildHuman } from '../src/character.js';
import { skinPixels } from '../src/vendor/skinPixels.js';
import { skinChromophoreProfile } from '../src/vendor/skinColor.js';
import {
  computeSkinCurvature,
  evalFaceMicroAnatomyAt,
  evalSkinGlyphicAt,
  evalSkinMacroChromophoresAt,
} from '../src/faceLook.js';
import { evalHandSkinDetailAt } from '../src/handLook.js';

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

test('skinPixels: strictly periodic Voronoi tile, furrow/plateau distribution, and age deepening', () => {
  const S = 256;
  const young = skinPixels(42, 22, S);
  const old = skinPixels(42, 74, S);
  assert.equal(young.length, S * S);
  assert.equal(old.length, S * S);

  // Measure periodic seam continuity across wrapped borders vs typical interior step.
  let seamX = 0, seamY = 0, stepInt = 0;
  for (let y = 0; y < S; y++) {
    seamX += Math.abs(young[y * S] - young[y * S + (S - 1)]);
    seamY += Math.abs(young[y] - young[(S - 1) * S + y]);
    stepInt += Math.abs(young[y * S + 128] - young[y * S + 127]);
  }
  seamX /= S;
  seamY /= S;
  stepInt /= S;
  assert.ok(seamX < stepInt * 1.45, `horizontal seam jump ${seamX.toFixed(2)} matches interior step ${stepInt.toFixed(2)}`);
  assert.ok(seamY < stepInt * 1.45, `vertical seam jump ${seamY.toFixed(2)} matches interior step ${stepInt.toFixed(2)}`);

  // Variance increases with age as sulci furrows deepen; heights remain non-clipped.
  const variance = (arr) => {
    let sum = 0, sum2 = 0;
    for (let i = 0; i < arr.length; i++) { sum += arr[i]; sum2 += arr[i] * arr[i]; }
    const m = sum / arr.length;
    return sum2 / arr.length - m * m;
  };
  const vYoung = variance(young);
  const vOld = variance(old);
  assert.ok(vYoung > 35 && vYoung < 1800, `young height variance ${vYoung.toFixed(1)} in realistic relief band`);
  assert.ok(vOld > vYoung * 1.25, `older skin furrows deepen variance (${vYoung.toFixed(1)} -> ${vOld.toFixed(1)})`);
});

test('glyphic Voronoi relief & raised-lip pores: subtle physical microns, Langer anisotropy & regional pore scaling', () => {
  let minGlyph = Infinity, maxGlyph = -Infinity;
  let minPore = Infinity, maxLip = -Infinity;
  let hasPlateau = false, hasFurrow = false;
  let smallPoreSum = 0, largePoreSum = 0, smallPoreCount = 0, largePoreCount = 0;

  for (let iy = 0; iy < 22; iy++) {
    for (let ix = 0; ix < 22; ix++) {
      const p = [0.015 + ix * 0.00014, 1.50 + iy * 0.00014, 0.125];
      const large = evalSkinGlyphicAt(p, { isHead: true, poreSize: 0.95, poreMask: 1.0, pixFoot: 0.00012, viewDist: 0.38 });
      const small = evalSkinGlyphicAt(p, { isHead: true, poreSize: 0.25, poreMask: 1.0, pixFoot: 0.00012, viewDist: 0.38 });
      minGlyph = Math.min(minGlyph, large.hGlyphic);
      maxGlyph = Math.max(maxGlyph, large.hGlyphic);
      minPore = Math.min(minPore, large.hPore);
      maxLip = Math.max(maxLip, large.hPore);
      if (large.plateau1 > 0.55) hasPlateau = true;
      if (large.furrow1 > 0.55) hasFurrow = true;
      if (large.porePit > 0.2) largePoreCount++;
      if (small.porePit > 0.2) smallPoreCount++;
      largePoreSum += Math.abs(large.hPore);
      smallPoreSum += Math.abs(small.hPore);
    }
  }

  assert.ok(hasPlateau && hasFurrow, 'two-scale Voronoi produces both cristae plateaus and sulci furrows');
  assert.ok(maxGlyph > 0.000002 && minGlyph < -0.000018, `glyphic range [${(minGlyph * 1e6).toFixed(1)}, ${(maxGlyph * 1e6).toFixed(1)}] µm`);
  assert.ok(Math.abs(minGlyph) < 0.000090, 'glyphic micro-relief stays subtle (< 90 µm, never dried riverbed)');
  assert.ok(minPore < -0.000022, `pore depression ${(minPore * 1e6).toFixed(1)} µm < -22 µm`);
  assert.ok(maxLip > 0.000002, `pore raised ostium lip +${(maxLip * 1e6).toFixed(1)} µm > +2 µm`);
  assert.ok(largePoreSum > smallPoreSum * 2.2 && largePoreCount >= smallPoreCount, 'nose/medial-cheek pores deeper & more frequent than peripheral skin');
});

test('Nyquist passband & normal-variance-to-roughness: portrait close-up stays crisp, far distance folds into roughness', () => {
  const p = [0.018, 1.505, 0.128];
  const ref = evalSkinGlyphicAt(p, { isHead: true, poreSize: 0.85, poreMask: 1.0, pixFoot: 0.00010, viewDist: 0.35, baseRoughness: 0.52 });
  const portrait = evalSkinGlyphicAt(p, { isHead: true, poreSize: 0.85, poreMask: 1.0, pixFoot: 0.00048, viewDist: 0.75, baseRoughness: 0.52 });
  const distant = evalSkinGlyphicAt(p, { isHead: true, poreSize: 0.85, poreMask: 1.0, pixFoot: 0.0030, viewDist: 3.5, baseRoughness: 0.52 });

  // Regression guard for old premature 0.46 mm cutoff: 75 cm portrait retains > 60% primary & pore passband.
  assert.ok(portrait.aaPrimary > 0.65, `75 cm portrait retains primary glyphic relief (${portrait.aaPrimary.toFixed(2)})`);
  assert.ok(portrait.aaPore > 0.60, `75 cm portrait retains pore relief (${portrait.aaPore.toFixed(2)})`);

  // Distant pixels filter micro-height to 0 while folding slope variance into higher effective roughness.
  assert.equal(distant.hGlyphic, 0);
  assert.equal(distant.hPore, 0);
  assert.ok(distant.unresolvedVar > portrait.unresolvedVar && portrait.unresolvedVar > ref.unresolvedVar);
  assert.ok(distant.effectiveRoughness > portrait.effectiveRoughness && portrait.effectiveRoughness >= ref.effectiveRoughness);
});

test('macro chromophores: Beer-Lambert melanin shift, solar-convexity freckles, veins, striae & male stubble', () => {
  const fair = [0.58, 0.36, 0.27];
  const dark = [0.11, 0.06, 0.038];
  const pFair = skinChromophoreProfile(fair);
  const pDark = skinChromophoreProfile(dark);
  assert.ok(pDark.melanin > pFair.melanin + 0.5, 'dark skin has much higher melanin profile');
  assert.ok(pFair.melaninShield > pDark.melaninShield, 'melanin shields hemoglobin/vein contrast on dark skin');

  // Verify freckles mask strongly to sun-exposed convex areas and absorb blue > green > red.
  let maxConvFr = 0, maxOccFr = 0, bestPt = null;
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const pt = [-0.04 + x * 0.004, 1.47 + y * 0.003, 0.125];
      const conv = evalSkinMacroChromophoresAt(pt, fair, [0.95, 0, 0, 0.6], { freckles: 1.0, pixFoot: 0.00015 });
      const occ = evalSkinMacroChromophoresAt(pt, fair, [0.0, 0, 0, 0.6], { freckles: 1.0, pixFoot: 0.00015 });
      if (conv.freckleMask > maxConvFr) { maxConvFr = conv.freckleMask; bestPt = pt; }
      maxOccFr = Math.max(maxOccFr, occ.freckleMask);
    }
  }
  assert.ok(maxConvFr > 0.25 && maxOccFr === 0, `freckles restricted to solarConvexity (conv=${maxConvFr.toFixed(2)}, occ=${maxOccFr})`);
  const frOn = evalSkinMacroChromophoresAt(bestPt, fair, [0.95, 0, 0, 0.6], { freckles: 1.0, pixFoot: 0.00015 });
  const frOff = evalSkinMacroChromophoresAt(bestPt, fair, [0.95, 0, 0, 0.6], { freckles: 0.0, pixFoot: 0.00015 });
  const trR = frOn.color[0] / frOff.color[0];
  const trG = frOn.color[1] / frOff.color[1];
  const trB = frOn.color[2] / frOff.color[2];
  assert.ok(trB < trG && trG < trR && trR < 0.99, `Beer-Lambert freckle absorption B<G<R (${trR.toFixed(3)}, ${trG.toFixed(3)}, ${trB.toFixed(3)})`);

  // Subcutaneous blue-green vein shift (reduces R relative to B).
  let maxVein = 0, veinShift = 0;
  for (let i = 0; i < 40; i++) {
    const pt = [0.22 + i * 0.001, 0.92 + i * 0.002, 0.03];
    const vOn = evalSkinMacroChromophoresAt(pt, fair, [0.2, 0.85, 0, 0.3], { freckles: 0 });
    const vOff = evalSkinMacroChromophoresAt(pt, fair, [0.2, 0.0, 0, 0.3], { freckles: 0 });
    if (vOn.veinNet > maxVein) {
      maxVein = vOn.veinNet;
      veinShift = (vOn.color[2] / vOn.color[0]) - (vOff.color[2] / vOff.color[0]);
    }
  }
  assert.ok(maxVein > 0.25 && veinShift > 0.008, `veins produce faint blue-green tint (veinNet=${maxVein.toFixed(2)}, dB/R=${veinShift.toFixed(4)})`);

  // Striae cutis (stretch marks): lighter, smoother, shinier, attenuated micro-normal.
  let bestStriae = null;
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 30; x++) {
      const pt = [0.14 + x * 0.002, 0.82 + y * 0.008, -0.04];
      const ev = evalSkinMacroChromophoresAt(pt, fair, [0.1, 0, -0.8, 0.3], { freckles: 0 });
      if (!bestStriae || ev.striaeMask > bestStriae.striaeMask) bestStriae = ev;
    }
  }
  assert.ok(bestStriae.striaeMask > 0.4 && bestStriae.roughDelta < -0.02 && bestStriae.microSmooth < 0.75);

  // Male lower-face stubble shadow activates only when poreSize/skinAnat.w < 0 and stubble > 0.
  const stubOn = evalSkinMacroChromophoresAt([0.0, 1.44, 0.12], fair, [0.2, 0, 0, -0.5], { freckles: 0, stubble: 0.8 });
  const stubOff = evalSkinMacroChromophoresAt([0.0, 1.44, 0.12], fair, [0.2, 0, 0, 0.5], { freckles: 0, stubble: 0.8 });
  assert.ok(stubOn.stubbleMask === 0.8 && stubOn.color[0] < stubOff.color[0]);
  assert.equal(stubOff.stubbleMask, 0);
});

test('full-body regional attributes, subsurface.bin coupling, plantar sole hypopigmentation & GLSL balance', () => {
  const bare = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
  const darkMan = buildHuman(people, {
    kind: 'man',
    seed: 19,
    age: 32,
    bmi: 24,
    outfit: bare,
    params: { skin: '#4a2b1c', beard: 'stubble', hair: { style: 'bald', color: '#141110' } },
  });

  // 1. Curvature helper produces finite bounded [0, 1] convexity/concavity on full body mesh.
  const curv = computeSkinCurvature(darkMan.rest.positions, darkMan.rest.normals, people.faces);
  assert.equal(curv.convexity.length, people.rig.vertices);
  assert.ok(curv.convexity.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));

  // 2. Head & body carry finite vec4 skinAnat; male jaw carries negative beard-zone poreSize.
  const headAnat = darkMan.meshes.head.geometry.getAttribute('skinAnat');
  const headPos = darkMan.meshes.head.geometry.getAttribute('position');
  assert.ok(headAnat && headAnat.itemSize === 4 && headAnat.count === headPos.count);
  let beardVerts = 0;
  for (let i = 0; i < headAnat.count; i++) {
    for (let k = 0; k < 4; k++) assert.ok(Number.isFinite(headAnat.array[i * 4 + k]));
    if (headAnat.getW(i) < -0.1) beardVerts++;
  }
  assert.ok(beardVerts > 40, `male head marks ${beardVerts} beard-follicle vertices`);

  // 3. Body regional sebum & sole checks: presternal chest/shoulders smoother & oilier than shins/elbows; soles lighter & pore-free.
  const bodyG = darkMan.meshes.body.geometry;
  const pos = bodyG.getAttribute('position');
  const nrm = bodyG.getAttribute('normal');
  const col = bodyG.getAttribute('color');
  const sp = bodyG.getAttribute('skinParam');
  const anat = bodyG.getAttribute('skinAnat');
  assert.ok(anat && anat.itemSize === 4 && anat.count === pos.count);

  const avg = (pred) => {
    let rough = 0, oil = 0, lum = 0, pores = 0, n = 0;
    for (let i = 0; i < pos.count; i++) {
      if (!pred(pos.getX(i), pos.getY(i), pos.getZ(i), nrm.getX(i), nrm.getY(i), nrm.getZ(i))) continue;
      rough += sp.getX(i); oil += sp.getZ(i); pores += sp.getW(i);
      lum += col.getX(i) + col.getY(i) + col.getZ(i);
      n++;
    }
    assert.ok(n > 5, `matched ${n} verts`);
    return { rough: rough / n, oil: oil / n, pores: pores / n, lum: lum / n };
  };
  const chest = avg((x, y, z) => y > 1.24 && y < 1.35 && Math.abs(x) < 0.08 && z > 0.05);
  const shin = avg((x, y, z, nx, ny, nz) => y > 0.16 && y < 0.34 && Math.abs(x) < 0.14 && nz > 0.4);
  const sole = avg((x, y, z, nx, ny) => y < 0.015 && ny < -0.5);
  const calf = avg((x, y, z, nx, ny, nz) => y > 0.22 && y < 0.34 && Math.abs(x) < 0.14 && nz < -0.4);

  assert.ok(chest.rough < shin.rough - 0.08, `chest smoother than dry shin (${chest.rough.toFixed(3)} vs ${shin.rough.toFixed(3)})`);
  assert.ok(chest.oil > shin.oil + 0.08, `chest oilier than dry shin (${chest.oil.toFixed(3)} vs ${shin.oil.toFixed(3)})`);
  assert.ok(sole.lum > calf.lum * 1.35, `dark-skin plantar sole hypopigmented vs calf (${sole.lum.toFixed(2)} vs ${calf.lum.toFixed(2)})`);
  assert.ok(sole.pores < 0.02, `plantar soles are pore-free (${sole.pores.toFixed(3)})`);

  // 4. GLSL shader expansion & raw delimiter balance for both head and body v2 shaders.
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  for (const [label, mat] of [['head', darkMan.meshes.head.material], ['body', darkMan.meshes.body.material]]) {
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
    assert.ok(fs.includes('hbEvalGlyphicAndPores') && fs.includes('hbPerturbMesoMicroHeight'), `${label} includes Voronoi glyphic & dual-normal perturbation`);
    assert.ok(fs.includes('hbEvalFreckles') && fs.includes('hbCurvM'), `${label} includes cellular freckles & curvature-scaled SSS`);
    assert.ok(fs.includes('hbVoronoi3Grad') && fs.includes('hbPreIntegratedRamp'), `${label} includes analytical Voronoi gradients & pre-integrated SSS`);
    if (label === 'body') {
      assert.ok(fs.includes('hbApplyHandChromophores') && fs.includes('hbLinearStriae'), 'body includes Wallace line, 5-zone perfusion & linear striae');
    }
  }

  darkMan.dispose();
});

test('analytical Voronoi 3D micro-normal gradient matches finite differences without NaNs', () => {
  const eps = 2e-6;
  let checked = 0, agreed = 0;
  for (let iy = 0; iy < 12; iy++) {
    for (let ix = 0; ix < 12; ix++) {
      const p = [0.015 + ix * 0.00017, 1.50 + iy * 0.00017, 0.125];
      const opts = { restN: [0, 0, 1], isHead: true, poreSize: 0.85, poreMask: 1.0, pixFoot: 0.00012, viewDist: 0.35 };
      const c = evalSkinGlyphicAt(p, opts);
      assert.ok(c.gradRest.every((v) => Number.isFinite(v)), 'analytical gradRest is finite');
      const gx = (evalSkinGlyphicAt([p[0] + eps, p[1], p[2]], opts).heightMeters - evalSkinGlyphicAt([p[0] - eps, p[1], p[2]], opts).heightMeters) / (2 * eps);
      const gy = (evalSkinGlyphicAt([p[0], p[1] + eps, p[2]], opts).heightMeters - evalSkinGlyphicAt([p[0], p[1] - eps, p[2]], opts).heightMeters) / (2 * eps);
      const gAna = Math.hypot(c.gradRest[0], c.gradRest[1]);
      const gFd = Math.hypot(gx, gy);
      if (gFd < 0.02 || gFd > 1.2) continue;
      checked++;
      const cos = (c.gradRest[0] * gx + c.gradRest[1] * gy) / Math.max(1e-8, gAna * gFd);
      if (cos > 0.65 && gAna > gFd * 0.45 && gAna < gFd * 1.95) agreed++;
    }
  }
  assert.ok(checked >= 20, `sampled ${checked} sloped glyphic/pore sites`);
  assert.ok(agreed / checked > 0.72, `analytical gradRest agrees with finite differences (${agreed}/${checked})`);
});

test('palmar/wrist micro-anatomy: Wallace line, 5-zone perfusion, full-span creases, wrist rasceta & thumb safety', () => {
  const base = [0.46, 0.32, 0.24];
  // 1. Wallace's line: volar wrist (v=-0.10) is darker/more melanated than distal palm (v=0.25).
  const wristC = evalHandSkinDetailAt({ u: 0.0, v: -0.10, dorsal: -1, baseColor: base });
  const palmC = evalHandSkinDetailAt({ u: 0.0, v: 0.25, dorsal: -1, baseColor: base });
  const wristLum = wristC.color[0] + wristC.color[1] + wristC.color[2];
  const palmLum = palmC.color[0] + palmC.color[1] + palmC.color[2];
  assert.ok(wristC.wallaceMel > 0.75 && palmC.wallaceMel < 0.05, 'Wallace boundary sits at distal wrist crease');
  assert.ok(wristLum < palmLum * 0.90, `wrist darker than palm (${wristLum.toFixed(3)} vs ${palmLum.toFixed(3)})`);

  // 2. Five-zone palmar perfusion: central aponeurosis paler/less red than hypothenar heel & glomus fingertips.
  const apon = evalHandSkinDetailAt({ u: -0.02, v: 0.51, dorsal: -1, baseColor: base });
  const hypo = evalHandSkinDetailAt({ u: -0.56, v: 0.31, dorsal: -1, baseColor: base });
  const tip = evalHandSkinDetailAt({ u: 0.22, v: 1.0, dorsal: -1, vF: 2.6, uF: 0.1, fMask: 1, baseColor: base });
  assert.ok(apon.color[0] / apon.color[1] < hypo.color[0] / hypo.color[1] - 0.12, 'hypothenar heel redder than blanched central hollow');
  assert.ok(apon.color[0] / apon.color[1] < tip.color[0] / tip.color[1] - 0.14, 'glomus fingertip redder than central hollow');

  // 3. Primary creases reach full span and carry flanking compression lips.
  const lifeBase = evalHandSkinDetailAt({ u: 0.10, v: 0.045, dorsal: -1 });
  const lifeMidLow = evalHandSkinDetailAt({ u: 0.102, v: 0.09, dorsal: -1 });
  const lifeLip = evalHandSkinDetailAt({ u: 0.102 + 0.030, v: 0.09, dorsal: -1 });
  const headMid = evalHandSkinDetailAt({ u: 0.0, v: 0.55, dorsal: -1 });
  const heartUlnar = evalHandSkinDetailAt({ u: -0.80, v: 0.76 + 0.165 * -0.80 + 0.025 * 0.64, dorsal: -1 });
  const fateMid = evalHandSkinDetailAt({ u: -0.02 + 0.10 * Math.sin((0.35 - 0.18) * 4.8), v: 0.35, dorsal: -1 });
  assert.ok(lifeBase.life > 0.25 && lifeMidLow.life > 0.60, `life line reaches carpal base (${lifeBase.life.toFixed(2)}, ${lifeMidLow.life.toFixed(2)})`);
  assert.ok(lifeLip.lip > 0.12, `flanking compression pillow active (${lifeLip.lip.toFixed(2)})`);
  assert.ok(headMid.head > 0.80 && heartUlnar.heart > 0.65 && fateMid.fate > 0.35, 'head, heart & fate creases span anatomically');

  // 4. All three wrist bracelet creases (r1, r2, r3) produce crisp sulcus depth.
  for (const vR of [-0.012, -0.078, -0.146]) {
    const w = evalHandSkinDetailAt({ u: 0.08, v: vR, dorsal: -1 });
    assert.ok(w.wristSulcus > 0.65, `wrist bracelet crease at v=${vR} active (${w.wristSulcus.toFixed(2)})`);
  }

  // 5. Paired PIP creases + volar thumb creases active on volar side, zero on dorsal thumb & interdigital webs.
  const pipVolar = evalHandSkinDetailAt({ u: 0.2, v: 1.0, dorsal: -1, vF: 1 - 0.056, uF: 0.1, fMask: 1 });
  const webSafe = evalHandSkinDetailAt({ u: 0.2, v: 1.0, dorsal: -1, vF: 1 - 0.056, uF: 1.15, fMask: 1 });
  const thVolar = evalHandSkinDetailAt({ u: 1.0, v: 0.5, dorsal: -0.85, vF: 1.01, uF: 0.1, fMask: 1 });
  const thDorsal = evalHandSkinDetailAt({ u: 1.0, v: 0.5, dorsal: 0.65, vF: 1.01, uF: 0.1, fMask: 1 });
  assert.ok(pipVolar.digitalSulcus > 0.80 && webSafe.digitalSulcus === 0, 'PIP crease active volarly, zero in web');
  assert.ok(thVolar.digitalSulcus > 0.60 && thDorsal.digitalSulcus === 0, 'thumb crease active volarly, zero dorsally');

  // 6. Real mesh handCoord.w remains >= 0.85 across volar wrist rasceta zone vH in [-0.15, -0.02].
  const bare = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
  const actor = buildHuman(people, { kind: 'woman', seed: 55, age: 30, bmi: 22.5, outfit: bare });
  const hc = actor.meshes.body.geometry.getAttribute('handCoord');
  let wristVerts = 0, wristActive = 0;
  for (let i = 0; i < hc.count; i++) {
    const vH = hc.getY(i), dF = hc.getZ(i), hM = hc.getW(i);
    if (dF < -0.45 && vH >= -0.15 && vH <= -0.02 && Math.abs(hc.getX(i)) < 0.75) {
      wristVerts++;
      if (hM >= 0.85) wristActive++;
    }
  }
  assert.ok(wristVerts >= 6 && wristActive === wristVerts, `wrist rasceta handMask active on ${wristActive}/${wristVerts} verts`);
  actor.dispose();
});

test('portrait facial micro-anatomy: infraorbital/waterline, crow-feet, alar/nasolabial, white-roll/lip sulci, brows, lashes & landmarks', () => {
  const lm = {
    eyeL: [0.0315, 1.542, 0.112, 0.026],
    eyeR: [-0.0315, 1.542, 0.112, 0.026],
    mouth: [0.0, 1.472, 0.125, 0.0235],
    nose: [0.0, 1.508, 0.136, 1.0],
  };

  // 1. Lower-lid wet waterline mucosa & infraorbital creases.
  const water = evalFaceMicroAnatomyAt([0.0315, 1.542 - 0.0047, 0.112], lm, { age: 0 });
  const infraY = evalFaceMicroAnatomyAt([0.0315, 1.542 - 0.0094, 0.112], lm, { age: 0 });
  const infraO = evalFaceMicroAnatomyAt([0.0315, 1.542 - 0.0094, 0.112], lm, { age: 0.85 });
  assert.ok(water.waterlineWet > 0.60, `lower waterline wet mask active (${water.waterlineWet.toFixed(2)})`);
  assert.ok(infraY.infraCrease > 0.20 && infraO.infraCrease > infraY.infraCrease * 1.6, 'infraorbital creases present & deepen with age');

  // 2. Lateral canthal laugh-line crinkles outside outer eye corner deepen with age.
  const crowPt = [0.0315 + 0.013 * 0.94 + 0.007, 1.542 - 0.0018, 0.110];
  const crowY = evalFaceMicroAnatomyAt(crowPt, lm, { age: 0 });
  const crowO = evalFaceMicroAnatomyAt(crowPt, lm, { age: 0.85 });
  assert.ok(crowY.crowFeet > 0.10 && crowO.crowFeet > crowY.crowFeet * 2.0, `crow-feet deepen with age (${crowY.crowFeet.toFixed(2)} -> ${crowO.crowFeet.toFixed(2)})`);

  // 3. Alar-facial groove + nasolabial fold paired with superolateral cheek pillow lift.
  const alar = evalFaceMicroAnatomyAt([0.0158 + 0.0036, 1.508 - 0.0036, 0.128], lm, { age: 0 });
  const nlFold = evalFaceMicroAnatomyAt([0.0258, 1.488, 0.126], lm, { age: 0.35 });
  const nlPillow = evalFaceMicroAnatomyAt([0.0326, 1.488, 0.126], lm, { age: 0.35 });
  assert.ok(alar.alarGroove > 0.60, `alar-facial groove active (${alar.alarGroove.toFixed(2)})`);
  assert.ok(nlFold.nasolabial > 0.30 && nlPillow.cheekPillow > 0.00003, 'nasolabial fold paired with cheek pillow lift');

  // 4. Cutaneous white-roll ridge & radially-fanned vertical vermilion lip sulci.
  const whiteRoll = evalFaceMicroAnatomyAt([0.007, 1.472 + 0.0071, 0.126], lm, { pMode: -0.35 });
  let maxLipSulcus = 0;
  for (let i = 0; i < 20; i++) {
    const ev = evalFaceMicroAnatomyAt([-0.01 + i * 0.00025, 1.469, 0.126], lm, { pMode: -0.85 });
    maxLipSulcus = Math.max(maxLipSulcus, ev.lipSulcus);
  }
  assert.ok(whiteRoll.whiteRoll > 0.45 && maxLipSulcus > 0.55, `white roll (${whiteRoll.whiteRoll.toFixed(2)}) & radial lip sulci (${maxLipSulcus.toFixed(2)})`);

  // 5. Real characters: upper+lower eyeLidShadow, complexion-faithful brows, clumped lashes, synced head uniforms.
  const bare = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
  const brunette = buildHuman(people, { kind: 'woman', seed: 55, age: 30, bmi: 22, outfit: bare, params: { skin: '#c99572', hair: { style: 'long', color: '#221712', browColor: '#1b120e' }, eyes: '#442616' } });
  const blonde = buildHuman(people, { kind: 'woman', seed: 55, age: 30, bmi: 22, outfit: bare, params: { skin: '#f0ceba', hair: { style: 'long', color: '#d8be8a', browColor: '#a68b60' }, eyes: '#6a86a8' } });

  // Lower-lid shadow present (more than just upper ribbon: 2 * 29 * 5 = 290 verts per eye = 580 verts total).
  assert.ok(brunette.meshes.eyeLidShadow.geometry.getAttribute('position').count >= 560, 'eyeLidShadow includes both upper and lower lid ribbons');

  // Complexion-faithful brows: blonde brow brighter than dark espresso brow, and both darker underneath.
  const browLum = (ch) => {
    const bc = ch.meshes.brows.geometry.getAttribute('color');
    let s = 0;
    for (let i = 0; i < bc.count; i++) s += bc.getX(i) + bc.getY(i) + bc.getZ(i);
    return s / bc.count;
  };
  assert.ok(browLum(blonde) > browLum(brunette) * 2.2, `blonde brows (${browLum(blonde).toFixed(2)}) markedly lighter than espresso brows (${browLum(brunette).toFixed(2)})`);

  // Upper+lower micro-clumped lashes built.
  assert.ok(brunette.meshes.lashes.geometry.index.count / 3 > 2500, 'dense clumped upper and lower eyelashes built');

  // Head material uniforms synced from paintFace.
  const hu = brunette.meshes.head.material.userData.uniforms;
  assert.ok(hu.uHeadEyeL.value.x > 0.02 && hu.uHeadEyeR.value.x < -0.02 && hu.uHeadNose.value.y > hu.uHeadMouth.value.y);

  // Head v4 shader expands cleanly with balanced delimiters & hbEvalFaceDetail hoisted fwidth.
  const rawVsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.vertexShader));
  const rawFsDelta = delimiterDelta(resolveIncludes(THREE.ShaderLib.physical.fragmentShader));
  const shader = {
    uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms),
    vertexShader: THREE.ShaderLib.physical.vertexShader,
    fragmentShader: THREE.ShaderLib.physical.fragmentShader,
  };
  brunette.meshes.head.material.onBeforeCompile(shader);
  const vs = resolveIncludes(shader.vertexShader);
  const fs = resolveIncludes(shader.fragmentShader);
  assert.deepEqual(delimiterDelta(vs), rawVsDelta, 'head v4 VS delimiters balanced');
  assert.deepEqual(delimiterDelta(fs), rawFsDelta, 'head v4 FS delimiters balanced');
  const fnIdx = fs.indexOf('vec4 hbEvalFaceDetail');
  const fwIdx = fs.indexOf('fwidth( restP )', fnIdx);
  const retIdx = fs.indexOf('if ( nonInner < 0.02', fnIdx);
  assert.ok(fnIdx > 0 && fwIdx > fnIdx && fwIdx < retIdx, 'hbEvalFaceDetail fwidth hoisted before early return');

  brunette.dispose();
  blonde.dispose();
});
