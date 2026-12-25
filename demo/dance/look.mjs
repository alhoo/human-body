// How far the soft tissue moves against the bones, by place, and how it settles after the last step.
import fs from 'node:fs';
const load = (p) => { const b = fs.readFileSync(p), out = {}; for (let o = 0; o < b.length;) { const name = b.toString('latin1', o, o + 24).replace(/\0.*$/s, ''), type = b.readInt32LE(o + 24), n = Number(b.readBigInt64LE(o + 28)), at = b.buffer.slice(b.byteOffset + o + 36, b.byteOffset + o + 36 + n * 4); out[name] = type ? new Int32Array(at) : new Float32Array(at); o += 36 + n * 4; } return out; };
export { load };
if (process.argv[1]?.endsWith('look.mjs')) {
  const s = load('out/scene.bin'), b = fs.readFileSync('out/tissue.bin'), N = b.readInt32LE(0), D = new Float32Array(b.buffer.slice(b.byteOffset + 4)), F = D.length / N / 3, R = s.nodeRest, fps = s.fps[0], keyRate = s.keyRate[0], lead = Math.round(-s.start[0] * fps);
  let maxY = 0; for (let i = 1; i < R.length; i += 3) if (R[i] > maxY) maxY = R[i];
  const sc = maxY / 1.66;
  const spots = { belly: [0, 0.96 * sc, 1], breast: [0.072, 1.185 * sc, 1], buttock: [0.078, 0.87 * sc, -1], 'thigh, inside': [0.055, 0.72 * sc, 0], 'thigh, outside': [0.155, 0.74 * sc, 0], calf: [0.09, 0.35 * sc, -1], 'upper arm': [0.27, 1.21 * sc, -1], flank: [0.115, 0.98 * sc, 0.04] };
  const freeze1 = lead + Math.round(6.7 * fps), freeze2 = lead + Math.round(13.8 * fps), stride = Math.max(1, Math.round(fps / 10));
  for (const [name, [x, y, z]] of Object.entries(spots)) {
    let best = -1, far = -9; for (let i = 0; i < N; i++) if (Math.hypot(R[i * 3] - x, R[i * 3 + 1] - y) < 0.028 && !s.nodePin[i] && s.nodeHold[i] < 250) { const q = z ? z * R[i * 3 + 2] : -Math.abs(R[i * 3 + 2] - 0.0); if (q > far) { far = q; best = i; } }
    if (best < 0) { console.log(name, 'none'); continue; }
    // where the point is, as seen from the nearest bone it hangs on
    const nb = s.bones[0], per = s.nodePer[0], K = s.keys; let near = 9, bone = 0; for (let i = 0; i < N; i++) if (s.nodeHold[i] >= 300 || s.nodePin[i]) { const d = Math.hypot(R[i * 3] - R[best * 3], R[i * 3 + 1] - R[best * 3 + 1], R[i * 3 + 2] - R[best * 3 + 2]); if (d < near && s.nodeWeight[i * per] > 0.999) { near = d; bone = s.nodeBone[i * per]; } }
    const at = (f) => { const kf = Math.min(K.length / nb / 12 - 1, Math.round((f * keyRate) / fps)), o = kf * nb, p = [0, 1, 2].map((k) => D[(f * N + best) * 3 + k]), r = R.subarray(best * 3, best * 3 + 3); for (let q = best * per; q < best * per + per; q++) { const w = s.nodeWeight[q], m = (o + s.nodeBone[q]) * 12; if (w) for (let k = 0; k < 3; k++) p[k] += w * (K[m + k * 4] * r[0] + K[m + k * 4 + 1] * r[1] + K[m + k * 4 + 2] * r[2] + K[m + k * 4 + 3]); } const m = (o + bone) * 12, d = [0, 1, 2].map((k) => p[k] - K[m + k * 4 + 3]); return [0, 1, 2].map((k) => (K[m + k] * d[0] + K[m + 4 + k] * d[1] + K[m + 8 + k] * d[2] - r[k]) * 1000); }, mean = [0, 0, 0]; for (let f = lead; f < F; f++) at(f).forEach((v, k) => { mean[k] += v / (F - lead); }); let rms = 0, most = 0, up = 0; for (let f = lead; f < F; f++) { const d = Math.hypot(...at(f).map((v, k) => v - mean[k])); rms += d * d / (F - lead); if (d > most) { most = d; up = f; } }
    const hw = Math.round(0.25 * fps); let quick = 0; for (let f = lead + hw; f < F - hw; f++) { const m = [0, 0, 0]; for (let q = -hw; q <= hw; q++) at(f + q).forEach((v, k) => { m[k] += v / (2 * hw + 1); }); quick += at(f).reduce((t, v, k) => t + (v - m[k]) ** 2, 0) / (F - lead - 2 * hw); }
    const tail1 = [], f1End = Math.min(F - 1, freeze1 + fps); for (let f = freeze1; f <= f1End; f += stride) tail1.push((at(f)[1] - at(f1End)[1]).toFixed(1));
    const tail2 = []; for (let f = freeze2; f < F; f += stride) tail2.push((at(f)[1] - at(F - 1)[1]).toFixed(1));
    console.log(name.padEnd(15), `${(near * 100).toFixed(0)} cm from bone`, '| moves', Math.sqrt(rms).toFixed(1), 'mm rms,', most.toFixed(0), 'mm at most; fast bounce', Math.sqrt(quick).toFixed(1), 'mm rms; peak @', ((up - lead) / fps).toFixed(1), 's | freeze1 (6.7s):', tail1.slice(0, 8).join(' '), '| freeze2 (13.8s):', tail2.slice(0, 8).join(' '));
  }
}
