// The C solver of the dress against the JavaScript port of the reference (experiments/nedo): forces and the network's updates.
//   nedo_probe=out/probe.bin ./nedo cloth out/scene.bin out/tissue.bin out/none.bin; node check.mjs
import fs from 'node:fs';
import { NedoNetwork, buildClothModel, buildMeshGraph, evaluatePotential } from '../../nedo/nedo-engine.js';
import { load } from './look.mjs';
const s = load('out/scene.bin'), raw = fs.readFileSync('out/probe.bin'), all = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)), n = s.clothRest.length, N = n / 3, P = Object.fromEntries(['density', 'tri_ke', 'tri_ka', 'edge_ke', 'friction'].map((k) => [k, s[k][0]]));
const wb = fs.readFileSync(new URL('../../nedo/nedo-weights.bin', import.meta.url)), net = new NedoNetwork(JSON.parse(fs.readFileSync(new URL('../../nedo/nedo-weights.json', import.meta.url))), wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.length));
const model = buildClothModel({ rest: s.clothRest, faces: s.clothFaces, pinned: new Uint8Array(N), material: P, physics: { dt: s.dt[0], damping_rate: 0, self_contact_stiffness: 0 } }), graph = buildMeshGraph(s.clothEdges, N), take = (o, m = n) => all.slice(o, o + m), x = take(0), inert = take(n), history = { lastGradient: new Float32Array(n), lastUpdate: new Float32Array(n), logScale: new Float32Array(3).fill(Math.log(1e-4)) };
const off = (a, b) => { let d = 0, t = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; t += b[i] ** 2; } return Math.sqrt(d / t); };
for (let it = 0, o = 2 * n; it < 3; it++) {
  const g = take(o), up = take(o + n), ls = take(o + 2 * n, 3), G = new Float32Array(n), U = new Float32Array(n), R = new Float32Array(n), L = new Float32Array(3); o += 2 * n + 3;
  evaluatePotential(model, x, inert, s.clothRest, G); net.forward(g, history, new Uint8Array(N), graph, U, R, L);
  console.log(`pass ${it + 1}: forces differ by ${(100 * off(g, G)).toExponential(1)} %, updates by ${(100 * off(up, U)).toExponential(1)} %, log scale ${[...ls].map((v) => v.toFixed(4))} and ${[...L].map((v) => v.toFixed(4))}`);
  history.lastGradient.set(R); history.lastUpdate.set(up); history.logScale.set(ls); for (let i = 0; i < n; i++) x[i] += up[i];
}
