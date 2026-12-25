// node --test experiments/human-body/human-body.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DNA_DIMENSIONS, GENE, NEW_AXES, V1_DIMENSIONS, decodePerson, sampleDNA, shapeCoefficients, upgradeDNA } from '../src/dna.js';
import { breastCleftOcclusion, buildBody, glutealCleftOcclusion, parseBody, parseFaces, sculptBreastCleft, sculptGlutealCleft, shapeJoints, shapeVertices, volume } from '../src/shape.js';
import { decodeBody, sampleDNA as sampleV1 } from '../src/vendor/population.js';

const read = (f) => readFileSync(new URL(f, import.meta.url));
const buffer = (f) => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const model = JSON.parse(read('../model/model.json')), fixtures = JSON.parse(read('fixtures.json'));
const bodies = Object.fromEntries(['female', 'male'].map((s) => [s, parseBody(model, buffer(`../model/${s}.bin`))]));
const faces = parseFaces(model, buffer('../model/faces.bin'));
const mesh = (p) => { const b = buildBody(bodies[p.sex], p); assert.ok(Math.abs(b.scale - 1) < 0.012, `scale ${b.scale}`); return b.positions; };
const height = (V) => { let lo = Infinity, hi = -Infinity; for (let i = 1; i < V.length; i += 3) { if (V[i] < lo) lo = V[i]; if (V[i] > hi) hi = V[i]; } return hi - lo; };
const stats = (x) => { const m = x.reduce((a, b) => a + b, 0) / x.length; return [m, Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length)]; };

test('layout: new genes come after the 22 of version 1 and never move', () => {
  assert.equal(GENE.region, 0); assert.equal(GENE.pigment, 10); assert.equal(GENE.breast, 22); assert.equal(GENE.r12, 46);
  assert.equal(DNA_DIMENSIONS, 47); assert.equal(new Set(NEW_AXES).size, NEW_AXES.length);
  for (const k of model.axes) assert.ok(k in GENE, k);
  assert.throws(() => upgradeDNA(new Array(30).fill(0)), RangeError);
});

test('version 1 vectors decode to the same person, with a body', () => {
  for (let seed = 1; seed <= 3000; seed++) {
    const v1 = sampleV1(seed, V1_DIMENSIONS), old = decodeBody(v1), p = decodePerson(model, v1);
    for (const k of ['kind', 'sex', 'age', 'height', 'bmi', 'tone']) assert.equal(p[k], old[k], `${k}, seed ${seed}`);
    assert.equal(p.version, 1);
    assert.equal(p.shape === null, old.kind === 'child');
    if (p.shape) assert.ok(p.shape.every(Number.isFinite));
    assert.deepEqual(sampleDNA(seed).slice(0, V1_DIMENSIONS), v1);
  }
});

test('children never get a body from the adult model', () => {
  for (let seed = 1; seed < 400; seed++) {
    const p = decodePerson(model, sampleDNA(seed), { kind: 'child' });
    assert.equal(p.shape, null); assert.equal(p.axes, undefined); assert.ok(p.age < 18);
  }
});

test('the browser builds the bodies that Python built', () => {
  let worst = 0;
  for (const f of fixtures.bodies) {
    const V = shapeVertices(bodies[f.sex], shapeCoefficients(model, f.sex, f.body, f.axes, f.skew));
    f.vertices.forEach((v, i) => f.positions[i].forEach((x, c) => { worst = Math.max(worst, Math.abs(V[v * 3 + c] - x)); }));
  }
  assert.ok(worst < 5e-5, `${worst * 1000} mm`);
});

test('meshes have the height and weight in the DNA', () => {
  let h = 0, w = 0;
  const bias = [];
  for (let seed = 1; seed <= 60; seed++) {
    const p = decodePerson(model, sampleDNA(seed), { kind: seed % 2 ? 'woman' : 'man' }), V = mesh(p);
    h = Math.max(h, Math.abs(height(V) - p.height));
    bias.push(volume(V, faces) / p.weight);
    const J = shapeJoints(model, p.sex, p.shape);
    assert.ok(J.every((q) => q[1] > -0.02 && q[1] < p.height));
  }
  const [m, sd] = stats(bias);
  w = Math.max(...bias.map((x) => Math.abs(x / m - 1)));
  assert.ok(h < 1e-5, `height off by ${h * 1000} mm`);
  assert.ok(m > 0.96 && m < 1.0, `${m} litres per kg`); // about 1.02 kg/l
  assert.ok(w < 0.035 && sd < 0.012, `weight off by ${w * 100}%`);
});

test('extreme genes stay human', () => {
  for (const sex of ['female', 'male']) for (const k of [...model.axes, 'stature', 'mass', 'asymmetry']) for (const v of [-3.5, 3.5]) {
    const dna = new Array(DNA_DIMENSIONS).fill(0); dna[GENE[k]] = v;
    const p = decodePerson(model, dna, { kind: sex === 'female' ? 'woman' : 'man' }), V = mesh(p);
    assert.ok(Math.abs(height(V) - p.height) < 1e-5, `${sex} ${k} ${v}: height off by ${(height(V) - p.height) * 1000} mm`);
    assert.ok(Math.abs(volume(V, faces) / p.weight - 0.98) < 0.06, `${sex} ${k} ${v}: ${volume(V, faces) / p.weight} l/kg`);
    assert.ok(p.fat > 0.03 && p.fat < 0.6);
  }
});

test('random US adults match NHANES 2017-18 at the same ages', () => {
  for (const sex of ['female', 'male']) {
    const ref = fixtures.nhanes[sex], rows = [];
    for (let i = 0; i < 6000; i++) {
      const dna = sampleDNA(i * 7 + 1); dna[GENE.region] = 1; // the earlier 'Japan' share has its own tables
      const p = decodePerson(model, dna, { kind: sex === 'female' ? 'woman' : 'man', age: ref.ages[i % ref.ages.length] });
      rows.push([p.height, p.weight, p.bmi, p.tape.waist_girth_iliac, p.tape.hip_girth, p.tape.arm_girth]);
    }
    ref.keys.forEach((k, j) => {
      const [m, sd] = stats(rows.map((r) => r[j]));
      assert.ok(Math.abs(m / ref.mean[j] - 1) < 0.03, `${sex} ${k} mean ${m} vs ${ref.mean[j]}`);
      assert.ok(Math.abs(sd / ref.sd[j] - 1) < 0.05, `${sex} ${k} sd ${sd} vs ${ref.sd[j]}`);
    });
  }
});

test('intergluteal cleft separates left and right gluteus maximus across sexes and builds without folding', () => {
  const cases = [
    ['woman', { mass: -1.8 }],
    ['woman', {}],
    ['woman', { mass: 2.0, waistHip: -1.5 }],
    ['woman', { mass: 2.0, asymmetry: 2.5 }],
    ['man', { mass: -1.6 }],
    ['man', {}],
    ['man', { mass: 2.0 }],
  ];
  const grooves = [];
  for (const [kind, genes] of cases) {
    const dna = new Array(DNA_DIMENSIONS).fill(0);
    dna[GENE.region] = 1;
    for (const [k, v] of Object.entries(genes)) dna[GENE[k]] = v;
    const p = decodePerson(model, dna, { kind, age: 35 });
    const V = mesh(p);
    // Midline (3378) sits distinctly anterior (+z) to the flanking gluteal peaks (3547 / 13160)
    const cheekZ = Math.min(V[3547 * 3 + 2], V[13160 * 3 + 2]);
    const groove = V[3378 * 3 + 2] - cheekZ;
    assert.ok(groove > 0.018 && groove < 0.06, `${kind} ${JSON.stringify(genes)}: groove ${(groove * 1000).toFixed(1)} mm`);
    grooves.push(groove);
    // Sculpting is idempotent
    const again = sculptGlutealCleft(V.slice());
    let diff = 0;
    for (let i = 0; i < V.length; i++) diff = Math.max(diff, Math.abs(again[i] - V[i]));
    assert.equal(diff, 0, `${kind} cleft sculpting must be idempotent`);
    // Crevice occlusion peaks at cleft floor and vanishes on outer cheeks
    const ao = glutealCleftOcclusion(V);
    assert.ok(ao[3378] > 0.45 && ao[3378] <= 1, `cleft floor ao ${ao[3378]}`);
    assert.equal(ao[3847], 0, 'outer cheek has zero cleft occlusion');
    // Every triangle in the rear gluteal patch retains outward (-z) orientation and non-degenerate area
    for (let t = 0; t < faces.length; t += 3) {
      const a = faces[t] * 3, b = faces[t + 1] * 3, c = faces[t + 2] * 3;
      const cx = (V[a] + V[b] + V[c]) / 3, cy = (V[a + 1] + V[b + 1] + V[c + 1]) / 3, cz = (V[a + 2] + V[b + 2] + V[c + 2]) / 3;
      if (Math.abs(cx) > 0.08 || cy < 0.74 || cy > 0.94 || cz > -0.06) continue;
      const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2];
      const vx = V[c] - V[a], vy = V[c + 1] - V[a + 1], vz = V[c + 2] - V[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const area = 0.5 * Math.hypot(nx, ny, nz);
      assert.ok(area > 2e-5 && nz < 0, `degenerate or flipped gluteal tri (${area}, nz=${nz})`);
    }
  }
  // Fuller builds have deeper intergluteal grooves than lean builds
  assert.ok(grooves[2] > grooves[1] && grooves[1] > grooves[0], `woman groove scaling: ${grooves.slice(0, 3).map((x) => (x * 1000).toFixed(1))}`);
  assert.ok(grooves[6] > grooves[5] && grooves[5] > grooves[4], `man groove scaling: ${grooves.slice(4, 7).map((x) => (x * 1000).toFixed(1))}`);
});

test('female intermammary cleft and inframammary fold remove sports-bra bridging without affecting men or flat chests', () => {
  const build = (kind, genes = {}, age = 35) => {
    const dna = new Array(DNA_DIMENSIONS).fill(0);
    dna[GENE.region] = 1;
    for (const [k, v] of Object.entries(genes)) dna[GENE[k]] = v;
    const p = decodePerson(model, dna, { kind, age });
    const raw = mesh(p), sculpted = sculptBreastCleft(raw.slice(), p);
    return { p, raw, sculpted };
  };
  // Men and flat-chested women remain untouched
  for (const [kind, genes] of [['man', {}], ['man', { breast: 2.2 }], ['woman', { breast: -2.2 }]]) {
    const { raw, sculpted, p } = build(kind, genes);
    let maxDiff = 0;
    for (let i = 0; i < raw.length; i++) maxDiff = Math.max(maxDiff, Math.abs(sculpted[i] - raw[i]));
    assert.equal(maxDiff, 0, `${kind} ${JSON.stringify(genes)} should not get sculpted breast cleft`);
    const ao = breastCleftOcclusion(sculpted, p);
    assert.equal(ao[3432], 0, `${kind} ${JSON.stringify(genes)} should have zero breast cleft occlusion`);
  }
  const clefts = [];
  for (const [genes, age, minCleft] of [
    [{ mass: -1.8 }, 35, 0.012],
    [{}, 35, 0.020],
    [{ breast: 2.2 }, 35, 0.036],
    [{ mass: 2.0 }, 35, 0.038],
    [{ mass: 2.0, breast: 2.0 }, 35, 0.065],
    [{ mass: 1.0, breast: 1.8 }, 70, 0.050],
    [{ mass: 1.5, breast: 1.2, asymmetry: 2.5 }, 35, 0.030],
  ]) {
    const { p, raw, sculpted } = build('woman', genes, age);
    const cleft = Math.max(sculpted[2633 * 3 + 2], sculpted[12314 * 3 + 2]) - sculpted[3432 * 3 + 2];
    assert.ok(cleft >= minCleft, `woman ${JSON.stringify(genes)} age=${age}: cleft ${(cleft * 1000).toFixed(1)} mm < ${minCleft * 1000}`);
    clefts.push(cleft);
    // Preserves total volume closely (< 0.25%)
    const dVol = Math.abs(volume(sculpted, faces) / volume(raw, faces) - 1);
    assert.ok(dVol < 0.0025, `volume shift ${(dVol * 100).toFixed(3)}%`);
    // Strictly idempotent
    const again = sculptBreastCleft(sculpted.slice(), p);
    let diff = 0;
    for (let i = 0; i < sculpted.length; i++) diff = Math.max(diff, Math.abs(again[i] - sculpted[i]));
    assert.equal(diff, 0, `breast cleft sculpting must be idempotent for ${JSON.stringify(genes)}`);
    // Non-degenerate triangles across the front chest
    for (let t = 0; t < faces.length; t += 3) {
      const a = faces[t] * 3, b = faces[t + 1] * 3, c = faces[t + 2] * 3;
      const cx = (sculpted[a] + sculpted[b] + sculpted[c]) / 3, cy = (sculpted[a + 1] + sculpted[b + 1] + sculpted[c + 1]) / 3, cz = (sculpted[a + 2] + sculpted[b + 2] + sculpted[c + 2]) / 3;
      if (Math.abs(cx) > 0.14 || cy < 1.0 || cy > 1.26 || cz < 0.08) continue;
      const ux = sculpted[b] - sculpted[a], uy = sculpted[b + 1] - sculpted[a + 1], uz = sculpted[b + 2] - sculpted[a + 2];
      const vx = sculpted[c] - sculpted[a], vy = sculpted[c + 1] - sculpted[a + 1], vz = sculpted[c + 2] - sculpted[a + 2];
      const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
      assert.ok(area > 5e-6, `degenerate chest triangle (${area})`);
    }
  }
  assert.ok(clefts[4] > clefts[2] && clefts[2] > clefts[1] && clefts[1] > clefts[0], `cleft scaling: ${clefts.slice(0, 5).map((x) => (x * 1000).toFixed(1))}`);
});
