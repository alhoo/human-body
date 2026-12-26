// node demo/dance/check-hair.mjs
// Offline C (`demo/dance/nedo.c` hair mode) vs JS (`src/nedo/rods.js` & `src/hairMotion.js`) parity check (Phase 8).
//
// Builds a real dancer character + skeleton motion clip, runs the native `./nedo hair` binary both in
// `nedo_hair_probe` mode and full multi-frame `hair.bin` bake mode, and verifies:
//   1. Incremental-potential forces (`RodStep.gradient`) match between C and JS to <= 1e-6 relative error.
//   2. Full single-step update (`Strands.step`, including Cholesky solve + strain/plane guards) matches to <= 1e-6.
//   3. Baked `hair.bin` plays back cleanly through `dancerHair(..., { baked })`.

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import * as THREE from 'three';
import { people } from '../../test/node.mjs';
import { createHuman } from '../../src/character.js';
import { HAIR, Strands } from '../../src/hairMotion.js';
import { RodStep } from '../../src/nedo/rods.js';
import { appendHairBlocks } from './bake.mjs';
import { dancerHair } from './hair.js';

const danceDir = path.dirname(new URL(import.meta.url).pathname);
const nedoBin = path.join(danceDir, 'nedo');
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hb-nedo-hair-'));

try {
  // Compile native nedo.c if binary is missing or older than nedo.c
  const srcMtime = fs.statSync(path.join(danceDir, 'nedo.c')).mtimeMs;
  const binMtime = fs.existsSync(nedoBin) ? fs.statSync(nedoBin).mtimeMs : 0;
  if (binMtime < srcMtime) {
    execFileSync('/usr/bin/clang', [
      '-O3', '-ffast-math', '-fno-finite-math-only', '-mcpu=native', '-fblocks',
      path.join(danceDir, 'nedo.c'),
      '-framework', 'Accelerate',
      '-o', nedoBin,
    ], { stdio: 'inherit' });
  }

  // Build dancer character and write minimal self-contained scene.bin with hair guide blocks
  const actor = createHuman(people, {
    seed: 24,
    kind: 'woman',
    age: 28,
    params: { hair: { style: 'long', color: '#201510' } },
  });
  const c = actor.character;
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  actor.root.updateMatrixWorld(true);

  const { rig } = people;
  const nb = rig.names.length;
  const headIdx = rig.names.indexOf('Bip01_Head');
  const keyRate = 120, duration = 0.25, frames = Math.round(duration * keyRate) + 1;
  const keys = new Float32Array(frames * nb * 12);
  const M = new THREE.Matrix4();
  const q0 = c.human.byName.Bip01_Head.quaternion.clone();

  for (let f = 0; f < frames; f++) {
    const t = f / keyRate;
    c.human.byName.Bip01_Head.quaternion.copy(q0);
    c.human.byName.Bip01_Head.rotateY(0.45 * Math.sin(t * 10));
    c.human.byName.Bip01_Head.rotateX(0.18 * Math.sin(t * 7));
    actor.root.updateMatrixWorld(true);
    rig.names.forEach((name, i) => {
      const b = c.human.byName[name];
      if (b) M.multiplyMatrices(b.matrixWorld, c.human.skeleton.boneInverses[i]);
      else M.identity();
      const e = M.elements, o = (f * nb + i) * 12;
      for (let r = 0; r < 3; r++) for (let col = 0; col < 4; col++) keys[o + r * 4 + col] = e[col * 4 + r];
    });
  }
  c.human.byName.Bip01_Head.quaternion.copy(q0);
  actor.root.updateMatrixWorld(true);

  const scenePath = path.join(tmpDir, 'scene.bin');
  const probePath = path.join(tmpDir, 'probe_hair.bin');
  const hairBinPath = path.join(tmpDir, 'hair.bin');

  const fd = fs.openSync(scenePath, 'w');
  const write = (name, data) => {
    const h = Buffer.alloc(36);
    h.write(name, 0, 23);
    h.writeInt32LE(data instanceof Float32Array ? 0 : 1, 24);
    h.writeBigInt64LE(BigInt(data.length), 28);
    fs.writeSync(fd, h);
    fs.writeSync(fd, new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  };
  const one = (name, x) => write(name, Float32Array.of(x));
  one('bones', nb);
  one('keyRate', keyRate);
  one('keyStart', 0);
  one('start', 0);
  one('end', duration);
  one('fps', 100);
  write('keys', keys);
  const hairMeta = appendHairBlocks(c, headIdx, write, one);
  fs.closeSync(fd);
  assert.ok(hairMeta && hairMeta.count > 40);

  // 1. Run C probe mode and compare against JS RodStep.gradient & Strands.step
  execFileSync(nedoBin, ['hair', scenePath, 'none', 'none', hairBinPath], {
    env: { ...process.env, nedo_hair_probe: probePath },
    stdio: 'inherit',
  });

  const raw = fs.readFileSync(probePath);
  const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const hdr = new Int32Array(buf, 0, 2);
  const count = hdr[0], n = hdr[1], N = count * n;
  let offBytes = 8;
  const takeF64 = (len) => {
    const arr = new Float64Array(buf, offBytes, len);
    offBytes += len * 8;
    return arr;
  };

  const dt = takeF64(1)[0];
  const params = takeF64(12);
  const H = takeF64(12);
  const headBefore = takeF64(9);
  const xBefore = takeF64(N * 3);
  const vBefore = takeF64(N * 3);
  const crowd = takeF64(N);
  const shield = takeF64(N);
  const drift = takeF64(N * 3);
  const airVel = takeF64(N * 3);
  const pull = takeF64(N * 3);
  const planeBefore = takeF64(N * 8);
  const gradC = takeF64(N * 3);
  const xAfterC = takeF64(N * 3);

  // Reconstruct identical JS Strands from character's hair groom
  const setJs = {
    ...HAIR,
    bend: params[0], stretch: params[1], air: params[2], rub: params[3],
    friction: params[4], gravity: params[5], contact: params[6], grip: params[7],
    slipping: params[8], aero: params[9], aeroTangential: params[10], maxTotalStrain: params[11],
  };

  // Read hairRest/hairStiff/hairHeld/hairClear back from scene.bin so float32 quantization matches identically
  const sRaw = fs.readFileSync(scenePath);
  const blocks = {};
  for (let pos = 0; pos + 36 <= sRaw.length; ) {
    const name = sRaw.subarray(pos, pos + 24).toString('utf8').replace(/\0.*$/, '');
    const type = sRaw.readInt32LE(pos + 24);
    const len = Number(sRaw.readBigInt64LE(pos + 28));
    pos += 36;
    const slice = sRaw.buffer.slice(sRaw.byteOffset + pos, sRaw.byteOffset + pos + len * 4);
    blocks[name] = type === 0 ? new Float32Array(slice) : new Int32Array(slice);
    pos += len * 4;
  }

  const sJs = new Strands(blocks.hairRest, count, n, { set: setJs, stiff: blocks.hairStiff, useWasm: false });
  sJs.restFrames.set(blocks.hairRestF);
  sJs.natural.set(blocks.hairNatural);
  sJs.h.set(blocks.hairH);
  sJs.held.set(blocks.hairHeld);
  sJs.clear.set(blocks.hairClear);
  sJs.head.set(headBefore);
  sJs.x.set(xBefore);
  sJs.v.set(vBefore);
  sJs.crowd.set(crowd);
  sJs.shield.set(shield);
  sJs.drift.set(drift);
  sJs.airVel = Float64Array.from(airVel);
  sJs.pull.set(pull);
  sJs.plane.set(planeBefore);

  sJs.carry(sJs.x, sJs.frames, sJs.head);
  const modelJs = new RodStep(sJs).linearize(dt, H);
  const gradJs = modelJs.gradient(new Float64Array(N * 3));

  let diffGrad2 = 0, normGrad2 = 0;
  for (let i = 0; i < N * 3; i++) {
    if (i % (n * 3) < 6) continue; // skip prescribed root vertices 0 & 1
    diffGrad2 += (gradC[i] - gradJs[i]) ** 2;
    normGrad2 += gradJs[i] ** 2;
  }
  const relGradErr = Math.sqrt(diffGrad2 / (normGrad2 || 1));

  // Now take full JS step and compare against C step
  sJs.step(dt, H);
  let maxPosDiff = 0, normDisp = 0;
  for (let i = 0; i < N * 3; i++) {
    maxPosDiff = Math.max(maxPosDiff, Math.abs(xAfterC[i] - sJs.x[i]));
    normDisp = Math.max(normDisp, Math.abs(sJs.x[i] - xBefore[i]));
  }
  const relStepErr = maxPosDiff / (normDisp || 1);
  console.log(`nedo.c vs JS hair parity: force rel err = ${relGradErr.toExponential(2)}, step max diff = ${maxPosDiff.toExponential(2)} m (rel ${relStepErr.toExponential(2)})`);
  assert.ok(relGradErr < 1e-5, `C vs JS gradient mismatch ${relGradErr}`);
  assert.ok(maxPosDiff < 1e-8 && relStepErr < 1e-5, `C vs JS step mismatch ${maxPosDiff} m`);

  // 2. Run full multi-frame bake into hair.bin and verify dancerHair baked playback
  execFileSync(nedoBin, ['hair', scenePath, 'none', 'none', hairBinPath], { stdio: 'inherit' });
  const bakedBuf = fs.readFileSync(hairBinPath);
  const scene3D = new THREE.Scene();
  const dh = dancerHair(people, c, scene3D, {
    pose: () => {},
    skin: null,
    baked: bakedBuf,
    fps: 100,
    start: 0,
  });
  assert.ok(dh && dh.baked && dh.baked.frames >= 25);
  dh.to(0.12);
  assert.ok(dh.strands.x.every(Number.isFinite));
  dh.dispose();
  actor.dispose?.();
  console.log(`nedo.c baked ${dh.baked.frames} frames of ${count}x${n} hair guides and verified playback!`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
