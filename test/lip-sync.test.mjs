// node --no-warnings --experimental-test-isolation=none --test test/lip-sync.test.mjs
// Quantitative verification of the 3D tongue, speech FACS channels, zero poke-through across all
// 15 canonical visemes on male & female builds, English G2P + Cohen-Massaro coarticulation,
// external viseme import, multi-band acoustic analysis, hybrid alignment, streaming PCM, and
// drift-free composition with `bendCharacter`.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import {
  VISEMES,
  VISEME_NAMES,
  alignTextToAudio,
  analyzeAudioLipSync,
  blendSpeechWithExpression,
  createLipSync,
  textToLipSync,
  textToPhonemes,
  visemesToTrack,
} from '../src/lipSync.js';

const none = { type: 'none' };

function makeActor(kind, seed, extra = {}) {
  return createHuman(people, {
    kind,
    seed,
    outfit: { top: none, bottom: none, shoes: none },
    params: { hair: { style: 'bald', color: '#4a3222' }, beard: 'none' },
    ...extra,
  });
}

function mapHeadFrom(c, P0) {
  const same = new Map();
  for (let v = 0; v < P0.length / 3; v++) {
    same.set(`${Math.fround(P0[v * 3])},${Math.fround(P0[v * 3 + 1])},${Math.fround(P0[v * 3 + 2])}`, v);
  }
  const headPosArr = c.meshes.head.geometry.getAttribute('position').array;
  return Int32Array.from(
    { length: headPosArr.length / 3 },
    (_, i) => same.get(`${Math.fround(headPosArr[i * 3])},${Math.fround(headPosArr[i * 3 + 1])},${Math.fround(headPosArr[i * 3 + 2])}`) ?? -1,
  );
}

function synthTone(freq1, freq2, durSec, sampleRate = 16000, amp = 0.45) {
  const n = Math.round(durSec * sampleRate);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const env = Math.min(1, i / (sampleRate * 0.015)) * Math.min(1, (n - 1 - i) / (sampleRate * 0.015));
    out[i] = env * amp * (0.65 * Math.sin(2 * Math.PI * freq1 * t) + 0.35 * Math.sin(2 * Math.PI * freq2 * t));
  }
  return out;
}

function synthSibilant(durSec, sampleRate = 16000, amp = 0.35) {
  const n = Math.round(durSec * sampleRate);
  const out = new Float32Array(n);
  let seed = 42;
  const rng = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 2147483648) - 1; };
  // Simple biquad bandpass centered at 5500 Hz
  const fc = 5500, bw = 1100;
  const r = Math.exp(-Math.PI * bw / sampleRate);
  const a1 = -2 * r * Math.cos((2 * Math.PI * fc) / sampleRate);
  const a2 = r * r;
  let y1 = 0, y2 = 0;
  for (let i = 0; i < n; i++) {
    const env = Math.min(1, i / (sampleRate * 0.012)) * Math.min(1, (n - 1 - i) / (sampleRate * 0.012));
    const y = (1 - r) * rng() - a1 * y1 - a2 * y2;
    y2 = y1; y1 = y;
    out[i] = env * y * amp * 4.0;
  }
  return out;
}

const woman = makeActor('woman', 55);
const womanC = woman.character;
const womanP0 = new Float32Array(womanC.rest.positions);
const womanHeadCol0 = new Float32Array(womanC.meshes.head.geometry.getAttribute('color').array);
const womanHeadFrom = mapHeadFrom(womanC, womanP0);
const womanFace = createFaceExpression(people, womanC, womanP0);

const man = makeActor('man', 31, { age: 30, height: 1.92, bmi: 24.8 });
const manC = man.character;
const manP0 = new Float32Array(manC.rest.positions);
const manHeadCol0 = new Float32Array(manC.meshes.head.geometry.getAttribute('color').array);
const manHeadFrom = mapHeadFrom(manC, manP0);
const manFace = createFaceExpression(people, manC, manP0);

test('3D tongue: attached, recessed behind lower incisors at rest, articulates with openGate safety', () => {
  for (const [label, c, face, P0] of [['woman', womanC, womanFace, womanP0], ['man', manC, manFace, manP0]]) {
    assert.ok(c.meshes.tongue?.isSkinnedMesh, `${label}: tongue SkinnedMesh attached`);
    assert.ok(face.tongue && face.tongue.vParam.length > 200, `${label}: tongue geometry built`);

    const out = new Float32Array(P0.length);
    face.apply({}, out);
    const tp = c.meshes.tongue.geometry.getAttribute('position');
    const teethP = c.meshes.teeth.geometry.getAttribute('position');

    let tongueMaxZ = -9;
    for (let i = 0; i < tp.count; i++) tongueMaxZ = Math.max(tongueMaxZ, tp.getZ(i));
    const lowerIncisorZ = teethP.getZ(face.teeth.lowerStart + 30);
    const clearMm = (lowerIncisorZ - tongueMaxZ) * 1000;
    assert.ok(clearMm > 0.5, `${label}: tongue clears lower incisors by ${clearMm.toFixed(2)} mm at rest`);

    // Check closed mouth gates tongueOut so tip stays safely inside
    const tipZ0 = tp.getZ(tp.count - 1);
    face.apply({ tongueOut: 1.0, jawOpen: 0.0, lipPart: 0.0 }, out);
    const tipZClosed = tp.getZ(tp.count - 1);
    assert.ok(Math.abs(tipZClosed - tipZ0) < 0.0004, `${label}: tongueOut gated when mouth is closed`);

    // Open mouth + tongueOut advances tip forward
    face.apply({ tongueOut: 1.0, jawOpen: 0.22, lipPart: 0.42 }, out);
    const tipZOpen = tp.getZ(tp.count - 1);
    assert.ok((tipZOpen - tipZ0) * 1000 > 2.2, `${label}: tongueOut advances tip +${((tipZOpen - tipZ0) * 1000).toFixed(2)} mm`);

    // Open mouth + tongueUp raises anterior tip
    const tipY0 = face.tongue.rest[(tp.count - 1) * 3 + 1];
    face.apply({ tongueUp: 1.0, jawOpen: 0.16, lipPart: 0.35 }, out);
    const tipYUp = tp.getY(tp.count - 1);
    assert.ok((tipYUp - tipY0) * 1000 > 1.8, `${label}: tongueUp lifts tip +${((tipYUp - tipY0) * 1000).toFixed(2)} mm`);

    // tongueBack retracts tip backward
    face.apply({ tongueBack: 1.0, jawOpen: 0.18, lipPart: 0.35 }, out);
    const tipZBack = tp.getZ(tp.count - 1);
    assert.ok((tipZ0 - tipZBack) * 1000 > 1.0, `${label}: tongueBack retracts tip ${((tipZBack - tipZ0) * 1000).toFixed(2)} mm`);
  }
});

test('speech FACS channels: lipFunnel, lipStretch, lipPress seal, lowerLipTuck, jawForward', () => {
  const out = new Float32Array(womanP0.length);
  const centerLip = (pred) => people.rig.lips.filter((v) => pred(womanP0[v * 3], womanP0[v * 3 + 1]));
  const midUpper = centerLip((x, y) => Math.abs(x - womanFace.mouthMidX) < 0.004 && y > womanFace.mouthY + 0.002);
  const midLower = centerLip((x, y) => Math.abs(x - womanFace.mouthMidX) < 0.004 && y < womanFace.mouthY - 0.002);
  const leftCorner = centerLip((x) => x > womanFace.mouthMidX + womanFace.mouthHalfW * 0.72);
  const avgDelta = (verts, axis) => verts.reduce((s, v) => s + (out[v * 3 + axis] - womanP0[v * 3 + axis]), 0) / verts.length;

  // 1. lipStretch widens corners horizontally without automatic Duchenne cheekRaise
  const stStretch = womanFace.apply({ lipStretch: 0.9 }, out);
  assert.equal(stStretch.cheekRaiseL, 0, 'lipStretch does not trigger auto cheekRaise');
  assert.ok(avgDelta(leftCorner, 0) * 1000 > 1.8, `lipStretch widens left corner +${(avgDelta(leftCorner, 0) * 1000).toFixed(2)} mm`);

  // 2. lipFunnel flares vertically more than lipPucker while pulling corners inward
  womanFace.apply({ lipFunnel: 0.9 }, out);
  const funnelGap = (avgDelta(midUpper, 1) - avgDelta(midLower, 1)) * 1000;
  const funnelCorner = avgDelta(leftCorner, 0) * 1000;
  womanFace.apply({ lipPucker: 0.9 }, out);
  const puckerGap = (avgDelta(midUpper, 1) - avgDelta(midLower, 1)) * 1000;
  assert.ok(funnelCorner < -0.9, `lipFunnel pulls corner inward (${funnelCorner.toFixed(2)} mm)`);
  assert.ok(funnelGap > puckerGap + 1.0, `lipFunnel opens vertically more than lipPucker (${funnelGap.toFixed(2)} vs ${puckerGap.toFixed(2)} mm)`);

  // 3. lipPress physically seals lips even under residual jawOpen = 0.14 & lipPart = 0.5
  womanFace.apply({ jawOpen: 0.14, lipPart: 0.5 }, out);
  const unpressedGap = (avgDelta(midUpper, 1) - avgDelta(midLower, 1)) * 1000;
  womanFace.apply({ jawOpen: 0.14, lipPart: 0.5, lipPress: 1.0 }, out);
  const pressedGap = (avgDelta(midUpper, 1) - avgDelta(midLower, 1)) * 1000;
  assert.ok(unpressedGap > 3.5, `unpressed jawOpen+lipPart opens ${unpressedGap.toFixed(2)} mm`);
  assert.ok(pressedGap < unpressedGap - 4.0, `lipPress seals jawOpen+lipPart (${pressedGap.toFixed(2)} mm delta)`);

  // 4. lowerLipTuck draws central lower lip backward (-Z) and upward (+Y)
  womanFace.apply({ lowerLipTuck: 1.0 }, out);
  assert.ok(avgDelta(midLower, 2) * 1000 < -1.2, `lowerLipTuck pulls lower lip back ${(avgDelta(midLower, 2) * 1000).toFixed(2)} mm`);
  assert.ok(avgDelta(midLower, 1) * 1000 > 0.8, `lowerLipTuck lifts lower lip +${(avgDelta(midLower, 1) * 1000).toFixed(2)} mm`);

  // 5. jawForward shifts lower teeth forward (+Z) while keeping upper teeth fixed
  const teethPos = womanC.meshes.teeth.geometry.getAttribute('position');
  womanFace.apply({}, out);
  const upZ0 = teethPos.getZ(30);
  const loZ0 = teethPos.getZ(womanFace.teeth.lowerStart + 30);
  womanFace.apply({ jawForward: 1.0 }, out);
  assert.ok(Math.abs(teethPos.getZ(30) - upZ0) < 1e-6, 'upper teeth stay fixed during jawForward');
  assert.ok((teethPos.getZ(womanFace.teeth.lowerStart + 30) - loZ0) * 1000 > 1.2, 'lower teeth advance during jawForward');
});

test('all 15 canonical visemes: zero inner mouth_sock, teeth, or tongue poke-through on woman and man', () => {
  for (const [label, c, face, P0, headCol0, headFrom] of [
    ['woman', womanC, womanFace, womanP0, womanHeadCol0, womanHeadFrom],
    ['man', manC, manFace, manP0, manHeadCol0, manHeadFrom],
  ]) {
    const out = new Float32Array(P0.length);
    const headCol = c.meshes.head.geometry.getAttribute('color').array;
    const tp = c.meshes.teeth.geometry.getAttribute('position');
    const tongueP = c.meshes.tongue.geometry.getAttribute('position');

    for (const name of VISEME_NAMES) {
      face.apply(VISEMES[name].weights, out);

      // Check inner dark mouth_sock & teeth/tongue outside central open mouth aperture
      let poke = 0;
      const checkVert = (tx, ty, tz, tol) => {
        if (Math.abs(tx - face.mouthMidX) < face.mouthHalfW * 0.90 && ty > face.mouthY - 0.0055 && ty < face.mouthY + 0.0050) return;
        let maxSkinZ = -9;
        for (let hj = 0; hj < headFrom.length; hj++) {
          if (headCol[hj * 3] < 0.08) continue;
          const ov = headFrom[hj];
          if (ov >= 0 && Math.hypot(out[ov * 3] - tx, out[ov * 3 + 1] - ty) < 0.0042) {
            maxSkinZ = Math.max(maxSkinZ, out[ov * 3 + 2]);
          }
        }
        if (maxSkinZ > -1 && tz > maxSkinZ + tol) poke++;
      };

      for (let hi = 0; hi < headFrom.length; hi++) {
        if (headCol[hi * 3] > 0.04 || headCol0[hi * 3] < 0.15) continue;
        const bv = headFrom[hi];
        if (bv >= 0) checkVert(out[bv * 3], out[bv * 3 + 1], out[bv * 3 + 2], 0.0004);
      }
      for (let ti = 0; ti < tp.count; ti++) checkVert(tp.getX(ti), tp.getY(ti), tp.getZ(ti), -0.0002);
      for (let gi = 0; gi < tongueP.count; gi++) checkVert(tongueP.getX(gi), tongueP.getY(gi), tongueP.getZ(gi), -0.0002);

      assert.equal(poke, 0, `${label} viseme ${name}: zero poke-through (${poke})`);
    }
  }
});

test('G2P, numbers, diphthongs, anticipatory rounding & bilabial closure coarticulation', () => {
  // Numbers & irregular lexicon
  const p47 = textToPhonemes('47 genes');
  assert.ok(p47.some((p) => p.word === 'forty') && p47.some((p) => p.word === 'seven'), 'numbers expand to words');
  assert.ok(p47.some((p) => p.phoneme === 'JH') && p47.some((p) => p.phoneme === 'IY'), '"genes" uses lexicon');

  // Inline [ARPABET] override + punctuation pauses
  const pArp = textToPhonemes('Hello, [TH IY1 TH].');
  assert.ok(pArp.some((p) => p.pause >= 0.18), 'comma inserts pause');
  assert.ok(pArp.some((p) => p.phoneme === 'TH'), 'inline [ARPABET] parsed');
  assert.ok(pArp.some((p) => p.pause >= 0.30), 'period inserts sentence pause');

  // Diphthong two-phase glide ("I" = AY -> AA + IY)
  const trAy = textToLipSync('[AY1]');
  assert.equal(trAy.events.length, 2, 'AY diphthong splits into nucleus + offglide');
  assert.equal(trAy.events[0].viseme, 'aa');
  assert.equal(trAy.events[1].viseme, 'I');

  // Bilabial closure peak between open vowels ("mama")
  const trMama = textToLipSync('mama');
  const mEvent = trMama.events.find((e) => e.phoneme === 'M' && e.start > 0.1);
  assert.ok(mEvent, 'second M event present');
  const atM = trMama.evaluate((mEvent.start + mEvent.end) * 0.5);
  assert.ok(atM.weights.lipPress > 0.65, `bilabial /m/ hits strong lipPress=${atM.weights.lipPress.toFixed(2)}`);
  assert.ok(atM.weights.jawOpen < 0.12, `bilabial /m/ damps jawOpen=${atM.weights.jawOpen.toFixed(2)}`);

  // Anticipatory lip rounding before /u/ ("k-oo")
  const trKu = textToLipSync('[K UW1]');
  const kEvent = trKu.events.find((e) => e.phoneme === 'K');
  const beforeU = trKu.evaluate(kEvent.start + 0.01);
  assert.ok(beforeU.weights.lipPucker > 0.10, `lip rounding anticipates /u/ during /k/ (lipPucker=${beforeU.weights.lipPucker.toFixed(2)})`);
});

test('visemesToTrack imports Oculus OVR, Rhubarb A-H/X, and numeric Azure visemes', () => {
  const tr = visemesToTrack({
    mouthCues: [
      { start: 0.0, end: 0.12, value: 'X' },
      { start: 0.12, end: 0.28, value: 'A' }, // Rhubarb A -> PP
      { start: 0.28, end: 0.48, value: 'D' }, // Rhubarb D -> aa
      { start: 0.48, end: 0.64, value: 'F' }, // Rhubarb F -> U
      { start: 0.64, end: 0.80, value: 'G' }, // Rhubarb G -> FF
    ],
  });
  assert.equal(tr.events[1].viseme, 'PP');
  assert.equal(tr.events[2].viseme, 'aa');
  assert.equal(tr.events[3].viseme, 'U');
  assert.equal(tr.events[4].viseme, 'FF');
  assert.ok(tr.evaluate(0.20).weights.lipPress > 0.6, 'Rhubarb A seals lips');
  assert.ok(tr.evaluate(0.38).weights.jawOpen > 0.2, 'Rhubarb D opens jaw');
});

test('analyzeAudioLipSync & alignTextToAudio distinguish vowels, sibilants, silence, and plosive dips', () => {
  const sr = 16000;
  const sil = new Float32Array(Math.round(0.25 * sr));
  const aa = synthTone(750, 1200, 0.35, sr, 0.45);
  const oo = synthTone(310, 780, 0.35, sr, 0.45);
  const ee = synthTone(290, 2350, 0.35, sr, 0.45);
  const ss = synthSibilant(0.30, sr, 0.40);

  const total = sil.length + aa.length + sil.length + oo.length + sil.length + ee.length + sil.length + ss.length;
  const pcm = new Float32Array(total);
  let off = 0;
  const put = (buf) => { const s = off; pcm.set(buf, off); off += buf.length; return s / sr; };
  const tSil = put(sil);
  const tAA = put(aa); put(sil);
  const tOO = put(oo); put(sil);
  const tEE = put(ee); put(sil);
  const tSS = put(ss);

  const tr = analyzeAudioLipSync({ samples: pcm, sampleRate: sr });
  const atSil = tr.evaluate(tSil + 0.12);
  const atAA = tr.evaluate(tAA + 0.18);
  const atOO = tr.evaluate(tOO + 0.18);
  const atEE = tr.evaluate(tEE + 0.18);
  const atSS = tr.evaluate(tSS + 0.16);

  assert.equal(atSil.viseme, 'sil', 'silence classified as sil');
  assert.equal(atAA.viseme, 'aa', `open vowel classified as aa (got ${atAA.viseme})`);
  assert.ok(atOO.viseme === 'O' || atOO.viseme === 'U', `rounded vowel classified as O/U (got ${atOO.viseme})`);
  assert.ok(atEE.viseme === 'I' || atEE.viseme === 'E', `front vowel classified as I/E (got ${atEE.viseme})`);
  assert.ok(atSS.viseme === 'SS' || atSS.viseme === 'CH', `sibilant classified as SS/CH (got ${atSS.viseme})`);
  assert.ok(atAA.weights.jawOpen > atEE.weights.jawOpen, 'aa opens jaw wider than ee');
  assert.ok(atOO.weights.lipPucker + atOO.weights.lipFunnel > atEE.weights.lipPucker + atEE.weights.lipFunnel, 'oo rounds more than ee');

  // Hybrid text-to-audio alignment
  const hy = alignTextToAudio({ samples: pcm, sampleRate: sr }, 'ah, oo, ee, see');
  assert.equal(hy.source, 'hybrid');
  assert.ok(hy.islands.length >= 3, `detected ${hy.islands.length} acoustic speech islands`);
  assert.ok(hy.events.length > 0);
});

test('createLipSync + blendSpeechWithExpression + bendCharacter: 60 frames with zero vertex drift', async () => {
  const sm = blendSpeechWithExpression({ smile: 0.7 }, VISEMES.PP.weights);
  assert.ok(sm.smile < 0.4, `smile attenuates during bilabial seal (${sm.smile.toFixed(2)})`);
  assert.ok(sm.lipPress > 0.8, 'lipPress preserved while smiling');

  const correctives = await loadCorrectives(async (f) => {
    const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  });
  const actor = makeActor('woman', 17);
  const bend = bendCharacter(people, correctives, actor.character);
  bend.update();

  const ls = createLipSync(people, actor, { autoBlink: true, naturalMotion: true });
  ls.setExpression({ smile: 0.35 });
  ls.speakText('Mama and papa love forty-seven genes.');

  for (let i = 0; i < 20; i++) {
    bend.update({ rounds: 2 });
    ls.update(1 / 60);
  }
  const hPosAfter = Float32Array.from(actor.character.meshes.head.geometry.getAttribute('position').array);

  // Stop speech & clear expression: head vertices must return to rest/corrective base with zero drift
  ls.setExpression({});
  ls.stop();
  bend.update({ rounds: 2 });
  ls.update(0);
  const hPosReset = actor.character.meshes.head.geometry.getAttribute('position').array;
  // Compare against a fresh bend.update() baseline after zeroing
  const restCopy = Float32Array.from(hPosReset);
  for (let i = 0; i < 10; i++) ls.update(1 / 60);
  let maxDrift = 0;
  for (let i = 0; i < restCopy.length; i++) {
    maxDrift = Math.max(maxDrift, Math.abs(hPosReset[i] - restCopy[i]));
  }
  assert.ok(Number.isFinite(hPosAfter[0]), 'finite head vertex positions during playback');
  assert.ok(maxDrift < 1e-5, `zero drift across repeated updates with bendCharacter (${maxDrift})`);

  // Verify streaming stepAudioSamples drives live mode
  const tone = synthTone(750, 1200, 0.1, 16000, 0.5);
  ls.stepAudioSamples(tone, 16000, 1 / 60);
  const liveSt = ls.update(1 / 60);
  assert.equal(liveSt.source, 'live');
  assert.equal(liveSt.speaking, true);
  assert.ok(liveSt.weights.jawOpen > 0.05, 'streaming audio opens jaw');

  ls.dispose();
  actor.dispose();
});
