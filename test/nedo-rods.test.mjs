// node --test nedo-rods.test.mjs      The NeDO rod core: one energy, two optimisers, checked against each other and the original solver
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { HAIR, Strands } from '../src/hairMotion.js';
import { RodStep } from '../src/nedo/rods.js';
import { scenarios } from './fixtures/strandsScenarios.mjs';

const golden = JSON.parse(fs.readFileSync(new URL('./fixtures/strands-golden.json', import.meta.url), 'utf8'));
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - (b ? b[i] : 0))); return m; };

/** A Strands of scenario `sc`, run to frame `k`, with the model linearised for the step k -> k + 1. */
function stateAt(sc, k, set = sc.set) {
  const S = new Strands(sc.rest, sc.count, sc.n, { set, stiff: sc.stiff ?? null }); sc.push?.(S);
  for (let f = 0; f < k; f++) { sc.prepare?.(S, f); S.step(sc.dt, sc.head(f)); }
  sc.prepare?.(S, k); S.carry(S.x, S.frames, S.head);
  return { S, M: new RodStep(S).linearize(sc.dt, sc.head(k)) };
}

/** The same scenario with friction inside the hair, as for steps four times as long. */
const lossy = (sc) => ({ ...sc, name: `${sc.name} + loss`, set: { ...sc.set, loss: 4 * sc.dt } });

test('the gradient is the derivative of the energy', () => {
  for (const sc of [...scenarios(), ...scenarios().map(lossy)]) {
    const { M } = stateAt(sc, 30), N = M.d.length, G = new Float64Array(N);
    let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2e-3;
    for (let i = 0; i < N; i++) M.d[i] = rnd();
    M.gradient(G); // also puts the held points where they end
    const d0 = Float64Array.from(M.d), n = M.S.n; let worst = 0, scale = 0;
    for (let i = 0; i < N; i += 7) {
      if (i % (n * 3) < 6) continue; // held
      const e = 1e-7; M.d.set(d0); M.d[i] += e; const Ep = M.energy(); M.d.set(d0); M.d[i] -= e; const Em = M.energy();
      const fd = (Ep - Em) / (2 * e); worst = Math.max(worst, Math.abs(fd - G[i])); scale = Math.max(scale, Math.abs(G[i]));
    }
    console.log(sc.name, 'gradient vs finite differences', (worst / scale).toExponential(2));
    assert.ok(worst / scale < 1e-5, `${sc.name}: ${worst / scale}`);
  }
});

test('one Newton step of the core is the step of the original hair solver (from recorded states)', () => {
  for (const sc of scenarios()) {
    let worst = 0;
    for (const rec of golden[sc.name]) {
      const S = new Strands(sc.rest, sc.count, sc.n, { set: sc.set, stiff: sc.stiff ?? null });
      sc.prepare?.(S, rec.k); S.x.set(rec.x); S.v.set(rec.v); S.head.set(rec.head); S.plane.set(rec.plane);
      S.step(sc.dt, sc.head(rec.k)); worst = Math.max(worst, maxAbs(S.x, rec.after));
    }
    // the core bends against e_k - Q e_k-1 exactly; the original used unit tangents scaled by the rest length. The two differ by
    // the stretch, which the solver keeps near 1e-5
    console.log(sc.name, 'largest difference to the original solver in one step', (worst * 1e6).toFixed(3), 'um');
    assert.ok(worst < 2e-5, `${sc.name}: ${worst} m`);
  }
});

test('Vertex Block Descent converges to the Newton step of the same energy', () => {
  // with hair's real stretch stiffness (1e5) the chain is stiff and Gauss-Seidel sweeps converge slowly (see the plan); the
  // correctness of the sweeps is checked here with a softer stretch, where they must reach Newton to machine precision
  const soft = { ...HAIR, stretch: HAIR.stretch * 1e-3 };
  for (const sc of [...scenarios(), ...scenarios().map(lossy)]) {
    const { M } = stateAt(sc, 40, { ...sc.set, stretch: soft.stretch });
    M.newton(1); const ref = Float64Array.from(M.d), scale = maxAbs(ref);
    M.linearize(sc.dt, sc.head(40)); M.vbd(sc.set.loss ? 3000 : 800, { linear: true }); // friction makes the equations stiffer, and the sweeps slower
    const err = maxAbs(M.d, ref) / scale; console.log(sc.name, 'linear VBD vs Newton, relative', err.toExponential(2));
    assert.ok(err < 1e-9, `${sc.name}: ${err}`);
  }
});

test('nonlinear VBD and iterated Newton find the same minimum, where the gradient vanishes', () => {
  const sc = scenarios().find((s) => s.name === 'contact'), set = { ...sc.set, stretch: HAIR.stretch * 1e-3 };
  const { M } = stateAt(sc, 40, set); const G = new Float64Array(M.d.length), n = M.S.n;
  const freeMax = (g) => { let m = 0; for (let i = 0; i < g.length; i++) if (i % (n * 3) >= 6) m = Math.max(m, Math.abs(g[i])); return m; }; // held points carry the reaction of the head
  M.newton(6); const ref = Float64Array.from(M.d), gN = freeMax(M.gradient(G));
  M.linearize(sc.dt, sc.head(40)); M.vbd(1500); const gV = freeMax(M.gradient(G));
  const err = maxAbs(M.d, ref) / maxAbs(ref); console.log('nonlinear: VBD vs Newton', err.toExponential(2), 'gradient Newton', gN.toExponential(1), 'VBD', gV.toExponential(1));
  assert.ok(err < 1e-6); assert.ok(gN < 1e-6 && gV < 1e-6);
});

test('the hair solver can run on VBD and stays finite and in length (soft enough stretch)', () => {
  for (const sc of scenarios()) {
    const S = new Strands(sc.rest, sc.count, sc.n, { set: sc.set, stiff: sc.stiff ?? null, solver: 'vbd', iterations: 20 }); sc.push?.(S);
    for (let k = 0; k < sc.frames; k++) { sc.prepare?.(S, k); S.step(sc.dt, sc.head(k)); }
    assert.ok(S.x.every(Number.isFinite), sc.name); assert.ok(S.strain(true) < 0.02, `${sc.name} stretch ${S.strain(true)}`);
  }
});

test('quadratic aerodynamic drag and DER twist gradients match finite differences', () => {
  const n = 12, count = 2, rest = new Float64Array(count * n * 3);
  for (let s = 0; s < count; s++) {
    for (let i = 0; i < n; i++) {
      const ang = i * 0.45 + s;
      rest.set([0.008 * Math.cos(ang) + 0.03 * s, -0.006 * i, 0.008 * Math.sin(ang)], (s * n + i) * 3);
    }
  }
  const set = { ...HAIR, aero: 0.65, aeroTangential: 0.1, twist: HAIR.bend * 0.7 };
  const S = new Strands(rest, count, n, { set, useWasm: false });
  for (let i = 0; i < count * n; i++) {
    S.drift[i * 3] = 3.5; S.drift[i * 3 + 1] = -0.8; S.drift[i * 3 + 2] = 1.4;
    S.shield[i] = 0.4 + 0.6 * ((i % n) / n);
  }
  const H = [1, 0, 0, 0.001, 0, 1, 0, 0, 0, 0, 1, 0];
  S.carry(S.x, S.frames, S.head);
  const M = new RodStep(S).linearize(1 / 120, H);
  let seed = 19;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 8e-4;
  for (let i = 0; i < M.d.length; i++) M.d[i] = rnd();
  const G = new Float64Array(M.d.length);
  M.gradient(G);
  const d0 = Float64Array.from(M.d);
  let worst = 0, scale = 0;
  for (let i = 0; i < M.d.length; i += 3) {
    if (i % (n * 3) < 6) continue;
    const e = 1e-7;
    M.d.set(d0); M.d[i] += e; const Ep = M.energy();
    M.d.set(d0); M.d[i] -= e; const Em = M.energy();
    const fd = (Ep - Em) / (2 * e);
    worst = Math.max(worst, Math.abs(fd - G[i]));
    scale = Math.max(scale, Math.abs(G[i]));
  }
  console.log('aero + DER twist gradient vs FD', (worst / scale).toExponential(2));
  assert.ok(worst / scale < 2e-5, `aero+DER gradient err ${worst / scale}`);
});

test('DER twist reproduces Kirchhoff super-helix axial extension within 5%', () => {
  // Uniform helix with top half-turn clamped, two interior measurement turns carrying constant axial force F,
  // and bottom full turn carrying balanced distributed load F (zero net lateral moment about central axis).
  const R = 0.010, alpha = 0.22, perTurn = 28;
  const totalTurns = 4; // 0.5 held + 0.5 buffer + 2 interior measurement turns + 1 loaded bottom turn
  const n = totalTurns * perTurn + 1;
  const dPhi = (2 * Math.PI) / perTurn;
  const h = (R * dPhi) / Math.cos(alpha), dy = -h * Math.sin(alpha);
  const rest = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const phi = i * dPhi;
    rest[i * 3] = R * Math.cos(phi);
    rest[i * 3 + 1] = i * dy;
    rest[i * 3 + 2] = R * Math.sin(phi);
  }

  const B = 2.0e-3, C = 1.4e-3;
  const set = { ...HAIR, gravity: 0, bend: B, twist: C, stretch: 5e5, air: 8, rub: 0, curl: 0 };
  const strands = new Strands(rest, 1, n, { set, useWasm: false });
  for (let i = 0; i <= perTurn / 2; i++) strands.held[i] = 1e6;

  const F = 5e-5;
  const loadStart = n - perTurn;
  for (let i = loadStart; i < n; i++) {
    const m = i === n - 1 ? 0.5 * strands.h[0] : strands.h[0];
    strands.pull[i * 3 + 1] = -(F / perTurn) / m;
  }
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  for (let step = 0; step < 1200; step++) strands.step(1 / 180, I);

  // Measure axial extension between interior turn 1 [perTurn .. 2*perTurn-1] and turn 2 [2*perTurn .. 3*perTurn-1]
  // where 100% of axial force F acts across exact arc-length L_turn = perTurn * h
  let dyTurn1 = 0, dyTurn2 = 0;
  for (let k = 0; k < perTurn; k++) {
    const i1 = perTurn + k, i2 = 2 * perTurn + k;
    dyTurn1 += rest[i1 * 3 + 1] - strands.x[i1 * 3 + 1];
    dyTurn2 += rest[i2 * 3 + 1] - strands.x[i2 * 3 + 1];
  }
  dyTurn1 /= perTurn;
  dyTurn2 /= perTurn;
  const extSim = dyTurn2 - dyTurn1;
  const Lturn = perTurn * strands.h[0];
  const extTheory = F * Lturn * R * R * ((Math.cos(alpha) ** 2) / C + (Math.sin(alpha) ** 2) / B);
  const relErr = Math.abs(extSim / extTheory - 1);
  console.log('super-helix extension sim', (extSim * 1e6).toFixed(4), 'um vs Kirchhoff theory', (extTheory * 1e6).toFixed(4), 'um (err', (relErr * 100).toFixed(2), '%)');
  assert.ok(relErr < 0.05, `super-helix error ${(relErr * 100).toFixed(2)}% > 5%`);
});

test('WASM SIMD rod solver matches JS Newton to machine precision and ClosedRodStep gradient matches FD', async () => {
  const { loadHairRodsWasm } = await import('../src/nedo/rodsWasm.js');
  const { ClosedRodStep } = await import('../src/nedo/closedRod.js');
  await loadHairRodsWasm();

  for (const sc of [...scenarios(), ...scenarios().map(lossy)]) {
    const set = { ...sc.set, aero: 0.45, aeroTangential: 0.08 };
    const sJs = new Strands(sc.rest, sc.count, sc.n, { set, stiff: sc.stiff ?? null, useWasm: false });
    const sWasm = new Strands(sc.rest, sc.count, sc.n, { set, stiff: sc.stiff ?? null, useWasm: true });
    sc.push?.(sJs); sc.push?.(sWasm);
    for (let k = 0; k < 40; k++) {
      sc.prepare?.(sJs, k); sc.prepare?.(sWasm, k);
      const H = sc.head(k);
      sJs.step(sc.dt, H);
      sWasm.step(sc.dt, H);
    }
    const diff = maxAbs(sJs.x, sWasm.x);
    console.log(sc.name, 'WASM vs JS after 40 steps', diff.toExponential(2), 'm');
    assert.ok(diff < 1e-11, `${sc.name} WASM diff ${diff}`);
  }

  // ClosedRodStep gradient vs FD (with IPC lagged normal friction load so potential is exact)
  const N = 16, mass = new Float64Array(N).fill(0.0004), hRest = 0.01;
  const closed = new ClosedRodStep({ nodes: N, mass, hRest, ks: 28, kb: 0.05, contactRadius: 0.004, contactK: 2600, friction: 0.12, aero: 0.35, lagFrictionLoad: true });
  const x0 = new Float64Array(N * 3), pos = new Float64Array(N * 3), inert = new Float64Array(N * 3);
  const hasC = new Uint8Array(N), cp = new Float64Array(N * 3), cn = new Float64Array(N * 3), windV = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    const th = (i / N) * Math.PI * 2;
    x0[i * 3] = 0.03 * Math.cos(th); x0[i * 3 + 1] = 0.01 * Math.sin(2 * th); x0[i * 3 + 2] = 0.03 * Math.sin(th);
    pos[i * 3] = x0[i * 3] + 0.0004 * Math.sin(i); pos[i * 3 + 1] = x0[i * 3 + 1] - 0.0003; pos[i * 3 + 2] = x0[i * 3 + 2] + 0.0002 * Math.cos(i);
    inert.set(x0.subarray(i * 3, i * 3 + 3), i * 3);
    hasC[i] = i % 3 === 0 ? 1 : 0;
    cp[i * 3] = pos[i * 3]; cp[i * 3 + 1] = pos[i * 3 + 1] - 0.002; cp[i * 3 + 2] = pos[i * 3 + 2];
    cn[i * 3 + 1] = 1;
    windV[i * 3] = 4.0;
  }
  const grad = new Float64Array(N * 3);
  const dt = 1 / 120, invDt2 = 1 / (dt * dt), eps = 0.008 * dt;
  closed.evaluateGradient(pos, x0, inert, hasC, cp, cn, 0.0001, eps, invDt2, grad, true, windV, dt);
  let worst = 0, scale = 0;
  for (let i = 0; i < N * 3; i += 5) {
    const e = 1e-7, pSave = pos[i];
    pos[i] = pSave + e; const Ep = closed.energy(pos, x0, inert, hasC, cp, cn, 0.0001, eps, invDt2, windV, dt);
    pos[i] = pSave - e; const Em = closed.energy(pos, x0, inert, hasC, cp, cn, 0.0001, eps, invDt2, windV, dt);
    pos[i] = pSave;
    const fd = (Ep - Em) / (2 * e);
    worst = Math.max(worst, Math.abs(fd - grad[i]));
    scale = Math.max(scale, Math.abs(grad[i]));
  }
  console.log('ClosedRodStep gradient vs FD', (worst / scale).toExponential(2));
  assert.ok(worst / scale < 1e-5);
});

test('no energy gain over 60 s of free swing', () => {
  const n = 20, L = 0.38, rest = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) rest[i * 3 + 1] = -(L * i) / (n - 1);
  const set = { ...HAIR, air: 0, rub: 0, curl: 0 };
  const S = new Strands(rest, 1, n, { set, useWasm: true });
  for (let i = 2; i < n; i++) S.v[i * 3] = 0.45 * (i / (n - 1));
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dt = 1 / 120;
  const mechEnergy = () => {
    let E = 0; const h = S.h[0];
    for (let i = 2; i < n; i++) {
      const m = i === n - 1 ? 0.5 * h : h, o = i * 3;
      const v2 = S.v[o] ** 2 + S.v[o + 1] ** 2 + S.v[o + 2] ** 2;
      E += 0.5 * m * v2 + m * set.gravity * (S.x[o + 1] - rest[o + 1]);
    }
    return E;
  };
  const E0 = mechEnergy();
  for (let step = 0; step < 60 * 120; step++) S.step(dt, I);
  const E60 = mechEnergy();
  console.log('60s undamped swing E0', E0.toExponential(4), 'E60', E60.toExponential(4));
  assert.ok(Number.isFinite(E60) && E60 <= E0 * 1.001, `energy grew from ${E0} to ${E60}`);
});

test('twisting hair with friction inside: iterated Newton ends where the gradient vanishes', () => {
  const sc = scenarios().find((s) => s.name === 'contact'), set = { ...sc.set, stretch: HAIR.stretch * 1e-3, twist: HAIR.bend * 0.7, loss: 4 * sc.dt };
  const { M } = stateAt(sc, 20, set), G = new Float64Array(M.d.length), n = M.S.n, free = () => { let m = 0; M.gradient(G); for (let i = 0; i < G.length; i++) if (i % (n * 3) >= 6) m = Math.max(m, Math.abs(G[i])); return m; };
  const g0 = free(); M.newton(12); const g1 = free(); console.log('twist + loss: gradient', g0.toExponential(1), '->', g1.toExponential(1)); assert.ok(M.more > 0 && g1 < 1e-3 * g0);
});
