// Dumps the current character generator's base bodies for tools/human-body/bodies.py, plus a few bodies
// shaped by the real shapeCharacter() so that the numpy version can be checked against it.
//   node tools/human-body/export_current.mjs
// Runs the real modules in headless Chrome; files are served by request interception, so no server is needed.
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const OUT = join(ROOT, 'tools/human-body/work/current');
const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.html': 'text/html' };
const PAGE = `<!doctype html><script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>`;

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('page:', e.message));
  await page.route('**/*', async (route) => {
    const path = decodeURIComponent(new URL(route.request().url()).pathname);
    if (path === '/') return route.fulfill({ contentType: 'text/html', body: PAGE });
    const file = normalize(join(ROOT, path));
    if (!file.startsWith(ROOT)) return route.abort();
    try {
      return await route.fulfill({ contentType: TYPES[extname(file)] ?? 'application/octet-stream', body: await readFile(file) });
    } catch { return route.fulfill({ status: 404, body: '' }); }
  });
  await page.goto('http://human-body.test/');
  for (const sex of ['female', 'male']) {
    const { meta, arrays } = await page.evaluate(async (sex) => {
      const dir = '/experiments/character-generator/';
      const { loadBase } = await import(dir + 'bases.js');
      const { shapeCharacter } = await import(dir + 'body.js');
      const { paramsFromDNA, characterDNA } = await import(dir + 'params.js');
      const { smoothScalar } = await import(dir + 'geometry.js');
      const base = await loadBase(sex);
      const kind = sex === 'female' ? 'woman' : 'man';
      const samples = [];
      const arrays = {};
      const put = (name, a) => {
        const u = new Uint8Array(a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength));
        let s = '';
        for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768));
        arrays[name] = [a.constructor.name, btoa(s)];
      };
      for (let k = 0; k < 6; k++) {
        const params = paramsFromDNA(characterDNA(1000 + k), { kind, seed: 1000 + k, sex });
        const shaped = shapeCharacter(base, params);
        const { height, fat, muscle, frame, reach, leg, hand, age, bmi } = params;
        samples.push({ height, fat, muscle, frame, reach, leg, hand, age, bmi, joints: shaped.joints });
        put(`sample${k}_body`, new Float32Array(shaped.bodyPos));
        put(`sample${k}_head`, new Float32Array(shaped.headPos));
      }
      // Fat and muscle are per-vertex amounts, averaged over welded vertices and smoothed: a linear step,
      // so each mask can be smoothed on its own.
      const { M, welded, adj } = base.masks;
      const n = base.body.positions.length / 3, nW = welded.positions.length / 3;
      const cnt = new Float32Array(nW);
      for (let i = 0; i < n; i++) cnt[welded.map[i]]++;
      const names = Object.keys(M);
      const all = new Float32Array(names.length * n);
      names.forEach((key, m) => {
        const d = new Float32Array(nW);
        for (let i = 0; i < n; i++) d[welded.map[i]] += M[key][i];
        for (let i = 0; i < nW; i++) d[i] /= cnt[i] || 1;
        smoothScalar(d, adj, 6, 0.6);
        for (let i = 0; i < n; i++) all[m * n + i] = d[welded.map[i]];
      });
      put('masks', all);
      put('positions', new Float32Array(base.body.positions));
      put('indices', new Uint32Array(base.body.indices));
      put('skinIndex', new Uint32Array(base.body.skinIndex));
      put('skinWeight', new Float32Array(base.body.skinWeight));
      const level = base.head.fine;
      put('headIndices', new Uint32Array(level.indices));
      const meta = { sex, names, joints: base.joints, top: base.landmarks.top, H: base.landmarks.H, crotchY: base.crotchY, samples };
      return { meta, arrays };
    }, sex);
    await writeFile(join(OUT, `${sex}.json`), JSON.stringify({ meta, arrays }));
    console.log(sex, meta.names.length, 'masks', Object.keys(arrays).length, 'arrays');
  }
} finally {
  await browser.close();
}
