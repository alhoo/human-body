// Flesh at the dancer's joints: the learned correctives on top of the simulated skin, where the dress does not lie. The dress was simulated on the skin
// without them, so under and beside it the skin stays as it was.
import { createCorrective, loadCorrectives } from '../../src/correctives.js';

/** `add(M, first, X)`: M: movement of all bones of the bake, the rig's from `first` on; X: skin, changed in place. */
export async function dancerFlesh(people, character, clothRest, { rounds = 16 } = {}) {
  const learned = await loadCorrectives(async (f) => (await fetch(new URL(`../../model/${f}`, import.meta.url))).arrayBuffer()), { rig } = people, S = character.rest.positions, core = createCorrective(people, learned, character.person, S, character.rest.joints), nv = rig.vertices, n = core.used.length;
  let hem = 9, top = -9; for (let i = 1; i < clothRest.length; i += 3) { hem = Math.min(hem, clothRest[i]); top = Math.max(top, clothRest[i]); }
  const cell = 0.05, grid = new Map(), key = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`, fade = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }; for (let i = 0; i < clothRest.length; i += 3) { const k = key(clothRest[i], clothRest[i + 1], clothRest[i + 2]); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
  const armBone = rig.names.map((b) => /Clavicle|UpperArm|Forearm|Hand|arm|elbow|shoulder/i.test(b)), bare = new Float32Array(n);
  core.used.forEach((v, u) => {
    const [x, y, z] = S.subarray(v * 3, v * 3 + 3); let d = cell; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) for (const i of grid.get(key(x + a * cell, y + b * cell, z + c * cell)) ?? []) d = Math.min(d, Math.hypot(clothRest[i] - x, clothRest[i + 1] - y, clothRest[i + 2] - z));
    let arm = 0; for (let k = v * 4; k < v * 4 + 4; k++) if (armBone[rig.skinIndex[k]]) arm += rig.skinWeight[k]; const below = fade(0.01, 0.07, hem - y), above = fade(0, 0.03, y - top); bare[u] = fade(0.012, 0.045, d) * Math.max(fade(0.35, 0.8, arm), below, above);
  });
  const own = new Float32Array(rig.names.length * 12), { skinIndex: K, skinWeight: W } = rig;
  return { core, bare, add(M, first, X) {
    own.set(M.subarray(first * 12, first * 12 + own.length)); core.update(own, { rounds }); const Y = core.moved;
    for (let u = 0; u < n; u++) { const w = bare[u]; if (!w) continue; const v = core.used[u], o = v * 3, x = S[o], y = S[o + 1], z = S[o + 2]; let a = 0, b = 0, c = 0; for (let k = v * 4; k < v * 4 + 4; k++) { const q = W[k], m = K[k] * 12; if (!q) continue; a += q * (own[m] * x + own[m + 1] * y + own[m + 2] * z + own[m + 3]); b += q * (own[m + 4] * x + own[m + 5] * y + own[m + 6] * z + own[m + 7]); c += q * (own[m + 8] * x + own[m + 9] * y + own[m + 10] * z + own[m + 11]); } X[o] += w * (Y[o] - a); X[o + 1] += w * (Y[o + 1] - b); X[o + 2] += w * (Y[o + 2] - c); }
    return X;
  } };
}
