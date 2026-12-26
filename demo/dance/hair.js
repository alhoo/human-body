// Hair of the dancer: plays back offline-baked `hair.bin` guide trajectories when provided,
// or simulates on the way against the posed skin and dress.
import { createHairMotion } from '../../src/hairMotion.js';

/**
 * `pose(t)` puts body, bones and skin to time t; `skin(out)` gives the skin in world metres; `over`: points of the dress at rest.
 * Optional `baked`: `{ frames, fps, start, count, points, positions }` (or `ArrayBuffer` from `nedo hair ... hair.bin`).
 */
export function dancerHair(people, character, scene, { pose, skin, over = [], step = 1 / 60, warm = 1.2, baked = null, fps = 100, start = 0 }) {
  const hair = createHairMotion(people, character, { guides: 260, rate: 240, exact: true, skin, over, useSdf: false });
  if (!hair) return null;
  scene.add(hair.group);

  let bakeData = null;
  if (baked) {
    if (baked instanceof ArrayBuffer || ArrayBuffer.isView(baked)) {
      const buf = baked instanceof ArrayBuffer ? baked : baked.buffer.slice(baked.byteOffset, baked.byteOffset + baked.byteLength);
      const hdr = new Int32Array(buf, 0, 2);
      const count = hdr[0], points = hdr[1], stride = count * points * 3;
      const positions = new Float32Array(buf, 8);
      bakeData = { count, points, stride, frames: Math.floor(positions.length / stride), fps, start, positions };
    } else if (baked.positions) {
      const stride = baked.count * baked.points * 3;
      bakeData = { ...baked, stride, frames: baked.frames ?? Math.floor(baked.positions.length / stride), fps: baked.fps ?? fps, start: baked.start ?? start };
    }
  }

  let now = null;
  return Object.assign(hair, {
    baked: bakeData,
    invalidate() { now = null; },
    to(t) {
      if (bakeData && bakeData.count === hair.strands.count && bakeData.points === hair.strands.n && bakeData.frames > 0) {
        pose(t);
        const u = (t - bakeData.start) * bakeData.fps;
        const k = Math.floor(u), f = u - k;
        const w0 = -0.5 * f + f * f - 0.5 * f * f * f;
        const w1 = 1 - 2.5 * f * f + 1.5 * f * f * f;
        const w2 = 0.5 * f + 2 * f * f - 1.5 * f * f * f;
        const w3 = -0.5 * f * f + 0.5 * f * f * f;
        const { stride, frames, positions } = bakeData;
        const cl = (idx) => Math.max(0, Math.min(frames - 1, idx)) * stride;
        const o0 = cl(k - 1), o1 = cl(k), o2 = cl(k + 1), o3 = cl(k + 2);
        const X = hair.strands.x;
        for (let i = 0; i < stride; i++) {
          X[i] = w0 * positions[o0 + i] + w1 * positions[o1 + i] + w2 * positions[o2 + i] + w3 * positions[o3 + i];
        }
        // Refresh head rotation for root Bishop frame alignment and reconstruct ribbon meshes
        const headBone = character.human.byName.Bip01_Head;
        const headIdx = people.rig.names.indexOf('Bip01_Head');
        const e = headBone.matrixWorld.clone().multiply(character.human.skeleton.boneInverses[headIdx]).elements;
        const unit = Math.cbrt(Math.abs(e[0] * (e[5] * e[10] - e[6] * e[9]) - e[4] * (e[1] * e[10] - e[2] * e[9]) + e[8] * (e[1] * e[6] - e[2] * e[5]))) || 1;
        hair.strands.head.set([e[0] / unit, e[4] / unit, e[8] / unit, e[1] / unit, e[5] / unit, e[9] / unit, e[2] / unit, e[6] / unit, e[10] / unit]);
        hair.syncCpu();
        hair.group.matrix.makeScale(unit, unit, unit);
        hair.group.matrixWorldNeedsUpdate = true;
        now = t;
        return;
      }
      if (now === null || t < now || t - now > 0.2) { now = Math.max(0, t - warm); pose(now); hair.reset(); hair.settle(now > 0 ? 0.3 : 1.5); }
      while (now < t - 1e-6) { const next = Math.min(t, now + step); pose(next); hair.update(next - now, { draw: next > t - 1e-6 }); now = next; }
    },
  });
}
