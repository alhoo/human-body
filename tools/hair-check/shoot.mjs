// Screenshot regression for hair: renders tools/hair-check/index.html headless for each case, saves a PNG and a small grey
// image, and compares the grey image with a saved baseline. Zero dependencies: Chrome is driven over the DevTools protocol.
//
//   node tools/hair-check/shoot.mjs                          shoot the default cases into out/hair-check/
//   node tools/hair-check/shoot.mjs --write                  also save the grey images as the baseline (tools/hair-check/baseline/)
//   node tools/hair-check/shoot.mjs --check                  exit 1 if a case differs from its baseline by more than the threshold
//   node tools/hair-check/shoot.mjs --case bob:44:woman      only this case (style:seed:kind), may repeat
//   CHROME_PATH=... THRESHOLD=4                              mean absolute grey difference allowed (0..255), default 3
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const OUT = path.join(ROOT, 'out', 'hair-check'), BASE = path.join(ROOT, 'tools', 'hair-check', 'baseline');
const args = process.argv.slice(2), cases = args.flatMap((a, i) => (args[i - 1] === '--case' ? [a] : []));
const DEFAULT_CASES = ['long:24:woman', 'long:55:woman', 'bob:44:woman', 'sidepart:31:man', 'crop:58:man', 'ponytail:17:woman', 'bun:9:woman'];
const COLOR = { long: '#5b3a24', bob: '#1b1614', sidepart: '#231914', crop: '#5c5852' };
const THRESHOLD = Number(process.env.THRESHOLD ?? 3);
const CHROME = [process.env.CHROME_PATH, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/opt/homebrew/bin/chromium', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean).find((p) => fs.existsSync(p));
if (!CHROME) throw new Error('No Chrome/Chromium found. Set CHROME_PATH.');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.bin': 'application/octet-stream', '.wasm': 'application/wasm' };

const server = http.createServer((req, res) => {
  const p = path.resolve(ROOT, `.${decodeURIComponent(new URL(req.url, 'http://x').pathname)}`);
  if (!p.startsWith(ROOT + path.sep) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[path.extname(p)] ?? 'application/octet-stream', 'cache-control': 'no-store' }); fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port, profile = fs.mkdtempSync(path.join(os.tmpdir(), 'hb-hair-'));
const chrome = spawn(CHROME, ['--headless=new', '--no-first-run', '--use-gl=angle', '--use-angle=metal', '--enable-gpu', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
  '--disable-background-timer-throttling', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsUrl = await new Promise((resolve, reject) => {
  let buf = ''; const t = setTimeout(() => reject(new Error('Chrome did not start')), 25000);
  chrome.stderr.on('data', (d) => { buf += d; const m = /DevTools listening on (ws:\/\/\S+)/.exec(buf); if (m) { clearTimeout(t); resolve(m[1]); } });
});

function cdpConnect(url) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url); let id = 1; const pending = new Map();
    ws.addEventListener('message', (e) => { const m = JSON.parse(String(e.data)); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); if (m.error) p.rej(new Error(m.error.message)); else p.res(m.result); } });
    ws.addEventListener('error', reject);
    ws.addEventListener('open', () => resolve({ send: (method, params = {}, sessionId) => new Promise((res, rej) => { const i = id++; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params, sessionId })); }), close: () => ws.close() }));
  });
}

let failures = 0;
const cdp = await cdpConnect(wsUrl);
try {
  fs.mkdirSync(OUT, { recursive: true }); if (args.includes('--write')) fs.mkdirSync(BASE, { recursive: true });
  for (const cs of cases.length ? cases : DEFAULT_CASES) {
    const [style, seed, kind = 'woman'] = cs.split(':'), name = cs.replaceAll(':', '-');
    const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
    const send = (m, p) => cdp.send(m, p, sessionId);
    await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
    await send('Page.navigate', { url: `http://127.0.0.1:${port}/tools/hair-check/index.html?style=${style}&seed=${seed}&kind=${kind}&color=${encodeURIComponent(COLOR[style] ?? '#3b281c')}` });
    const t0 = Date.now(); let title = '';
    while (title !== 'ready' && Date.now() - t0 < 120000) { await new Promise((r) => setTimeout(r, 500)); title = (await send('Runtime.evaluate', { expression: 'document.title', returnByValue: true })).result.value; }
    if (title !== 'ready') { console.log(`${cs}: page did not become ready`); failures++; continue; }
    const shot = await send('Page.captureScreenshot', { format: 'png' }); fs.writeFileSync(path.join(OUT, `${name}.png`), Buffer.from(shot.data, 'base64'));
    const luma = (await send('Runtime.evaluate', { expression: 'window.hairCheck.luma(320)', returnByValue: true })).result.value;
    fs.writeFileSync(path.join(OUT, `${name}.json`), JSON.stringify(luma));
    let note = '';
    const basePath = path.join(BASE, `${name}.json`);
    if (args.includes('--write')) { fs.writeFileSync(basePath, JSON.stringify(luma)); note = 'baseline written'; }
    else if (fs.existsSync(basePath)) {
      const b = JSON.parse(fs.readFileSync(basePath, 'utf8')), A = Buffer.from(b.data, 'base64'), B = Buffer.from(luma.data, 'base64'); let sum = 0;
      for (let i = 0; i < A.length; i++) sum += Math.abs(A[i] - B[i]);
      const mad = sum / A.length; note = `mean grey difference ${mad.toFixed(2)}`;
      if (mad > THRESHOLD) { note += ` > ${THRESHOLD}  FAIL`; failures++; }
    } else note = 'no baseline';
    console.log(`${cs}: ${((Date.now() - t0) / 1000).toFixed(1)} s, ${note}`);
    await cdp.send('Target.closeTarget', { targetId });
  }
} finally {
  cdp.close(); server.close();
  await new Promise((r) => { chrome.once('exit', r); chrome.kill(); setTimeout(r, 3000); }); // Chrome still writes its profile while closing
  try { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* temp dir, the OS cleans it */ }
}
if (args.includes('--check') && failures) process.exit(1);
