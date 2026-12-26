// Records demo/showcase.html, the 73-second musical "Forty-Seven Genes", shot by shot in headless Chrome.
//
//   node tools/record-showcase.mjs                     every shot that is not in out/film/shots yet, then the finished film
//   node tools/record-showcase.mjs --shots sprint,snip only these shots, anew        --assemble   only cut, mix and encode
//   node tools/record-showcase.mjs --at 3.2,17.5       stills of the film at these times (out/film/stills)
//   node tools/record-showcase.mjs --twitches           no pictures: lists every bone that jumps from one frame to the next (--shots, --least 3 mm)
//     --fps 60 (all shots of a film must have the same)
//     --size 960x540  --quality 0.5 (share of the samples)  --workers 2  --log  --engine <dir with src/ and model/>  --out <dir>
//
//     --crf 18 (quality of the picture)  --sound mix.wav  --film out.mp4
//
// Every shot is encoded once, as it will be seen, and the film is those files end to end: a retake costs one shot and not the film.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), arg = (n, d) => { const i = process.argv.indexOf(`--${n}`); return i < 0 ? d : (process.argv[i + 1]?.startsWith('--') ? true : process.argv[i + 1] ?? true); };
const [W, H] = String(arg('size', '1920x1080')).split('x').map(Number), FPS = Number(arg('fps', 60)), QUALITY = Number(arg('quality', 1)), ENGINE = path.resolve(arg('engine', ROOT)), OUT = path.resolve(arg('out', path.join(ROOT, 'out', 'film'))), SHOTS = path.join(OUT, 'shots'), WORKERS = Number(arg('workers', 1)), LOG = arg('log') !== undefined;
const CHROME = [process.env.CHROME_PATH, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/opt/homebrew/bin/chromium', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((p) => p && fs.existsSync(p)); if (!CHROME) throw new Error('No Chrome found: set CHROME_PATH');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.mp3': 'audio/mpeg', '.css': 'text/css' };
fs.mkdirSync(SHOTS, { recursive: true });
const X264 = ['-c:v', 'libx264', '-preset', 'slow', '-crf', String(arg('crf', 18)), '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-g', String(2 * FPS), '-x264-params', 'open-gop=0', '-video_track_timescale', '30000', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv'];

/** Percent left in the battery of a Mac that is not plugged in, else 100. */
function battery() { if (process.platform !== 'darwin') return 100; try { const said = execFileSync('pmset', ['-g', 'batt'], { encoding: 'utf8', timeout: 5000 }); return /discharging/.test(said) ? Number(said.match(/(\d+)%/)?.[1] ?? 100) : 100; } catch { return 100; } }
/** Waits while the disk is nearly full or the battery nearly empty: a render must never take the last of the computer it runs on. */
async function room(least = Number(arg('room', 1000))) {
  for (let told = false; battery() < Number(arg('battery', 25)); told = true) { if (!told) console.log(`waiting: ${battery()} % of battery left, plug the computer in`); await new Promise((r) => setTimeout(r, 20000)); }
  for (let told = false; ; await new Promise((r) => setTimeout(r, 15000))) { const d = fs.statfsSync(OUT), free = Math.round((d.bavail * d.bsize) / 1e6); if (free > least) return; if (!told) console.log(`waiting: ${free} MB free on the disk, ${least} MB wanted`); told = true; }
}
const sinks = new Map(); // key of a frame -> what to do with its bytes
const server = http.createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (req.method === 'POST') { const parts = []; req.on('data', (d) => parts.push(d)); req.on('end', async () => { await sinks.get(p)?.(Buffer.concat(parts)); res.end('ok'); }); return; }
  const base = /^\/(src|model)\//.test(p) ? ENGINE : ROOT, file = path.resolve(base, `.${p}`);
  if (!file.startsWith(base + path.sep) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[path.extname(file)] ?? 'application/octet-stream', 'content-length': fs.statSync(file).size, 'cache-control': 'no-store' }); fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r)); const port = server.address().port;

const connect = (url) => new Promise((resolve, reject) => {
  const ws = new WebSocket(url), waiting = new Map(), on = []; let id = 0; ws.onerror = reject;
  ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); if (m.error) w.no(new Error(m.error.message)); else w.yes(m.result); } else on.forEach((f) => f(m)); };
  ws.onopen = () => resolve({ on: (f) => on.push(f), close: () => ws.close(), send: (method, params = {}) => new Promise((yes, no) => { waiting.set(++id, { yes, no }); ws.send(JSON.stringify({ id, method, params })); }) });
});
const run = (cmd, args) => new Promise((yes, no) => { const p = spawn(cmd, args, { stdio: ['ignore', 'inherit', 'inherit'] }); p.once('close', (c) => (c ? no(new Error(`${cmd} ended with ${c}`)) : yes())); });

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'hb-film-')); let chrome;
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(s, () => { if (chrome) { try { chrome.kill('SIGKILL'); } catch { /* gone already */ } } setTimeout(() => { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(130); }, 400); });
async function browser() {
  chrome = spawn(CHROME, ['--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-component-update', '--disable-background-networking', '--disable-gpu-shader-disk-cache', '--disk-cache-size=1', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--use-gl=angle', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  const ws = await new Promise((yes, no) => { let s = ''; chrome.stderr.on('data', (d) => { s += d; const m = /DevTools listening on (ws:\S+)/.exec(s); if (m) yes(m[1]); }); chrome.once('exit', () => no(new Error(`Chrome ended: ${s.slice(-300)}`))); });
  return { cdp: await connect(ws), at: /:(\d+)\//.exec(ws)[1] };
}
async function tab(b, n) {
  const { targetId } = await b.cdp.send('Target.createTarget', { url: 'about:blank', newWindow: true }), list = await (await fetch(`http://127.0.0.1:${b.at}/json/list`)).json(), page = await connect(list.find((t) => t.id === targetId).webSocketDebuggerUrl);
  await page.send('Runtime.enable'); await page.send('Page.enable');
  page.on((m) => { if (m.method === 'Runtime.exceptionThrown') console.error(`[${n}]`, m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); if (m.method === 'Runtime.consoleAPICalled' && (LOG ? /error|warning|info/ : /error|warning/).test(m.params.type)) console.error(`[${n}]`, m.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 600)); });
  await page.send('Page.navigate', { url: `http://127.0.0.1:${port}/demo/showcase.html?record=1&fps=${FPS}&size=${W}x${H}&quality=${QUALITY}` });
  const run = async (expression) => { const r = await page.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result?.value; };
  for (const end = Date.now() + 90000; ; ) { if (await run('Boolean(window.film)')) break; if (Date.now() > end) throw new Error('The stage did not open'); await new Promise((r) => setTimeout(r, 150)); }
  const frame = (t, to, live = true, next = null) => new Promise((yes, no) => { const key = `/sink/${n}/${t}`; sinks.set(key, async (b_) => { sinks.delete(key); await to(b_); yes(); }); run(`window.film.send(${t}, ${JSON.stringify(key)}, ${live}, ${next})`).catch(no); });
  return { run, frame, close: async () => { page.close(); await b.cdp.send('Target.closeTarget', { targetId }).catch(() => {}); } };
}

try {
  const stills = arg('at'), only = arg('shots'), still = arg('twitches') !== undefined, started = Date.now(); let shots = null;
  if (arg('assemble') === undefined || stills) {
    const b = await browser(), first = await tab(b, 0); shots = await first.run('window.film.shots'); const twice = shots.map((s) => s.id).filter((id, i, all) => all.indexOf(id) !== i); if (twice.length) throw new Error(`Two shots are called ${twice}: one would overwrite the other`);
    if (still) {
      let n = 0, w = first, act = null; for (const s of shots.filter((x) => !only || String(only).split(',').includes(x.id))) { if (act !== null && act !== s.act) { await w.close(); w = await tab(b, 1 + s.act); } act = s.act; for (const f of await w.run(`window.film.twitches('${s.id}', ${Number(arg('least', 3)) / 1000})`)) { n++; console.log(`${f.shot.padEnd(9)} frame ${String(f.frame).padStart(3)}  ${f.who.padEnd(9)} ${f.bone.padEnd(14)} ${f.mm} mm`); } } console.log(`${n} twitches`);
    } else if (stills) {
      const dir = path.join(OUT, 'stills'), times = String(stills).split(',').map(Number); fs.mkdirSync(dir, { recursive: true }); const tabs = [first]; while (tabs.length < Math.min(WORKERS, times.length)) tabs.push(await tab(b, tabs.length)); let next = 0;
      let pages = tabs.length;
      await Promise.all(tabs.map(async (w) => { while (next < times.length) { const t = times[next++], t0 = Date.now(); for (let go = 1; ; go++) { try { await w.frame(t, (d) => fs.writeFileSync(path.join(dir, `${t.toFixed(2).padStart(5, '0')}.jpg`), d), false); break; } catch (e) { if (go === 3) throw e; console.log(`${t.toFixed(2)} s: ${String(e.message).split('\n')[0]}, once more`); await w.close(); w = await tab(b, pages++); } } console.log(`${t.toFixed(2)} s, ${Date.now() - t0} ms`); } }));
    } else {
      const mine = shots.filter((s) => (only ? String(only).split(',').includes(s.id) : !fs.existsSync(path.join(SHOTS, `${s.id}.mp4`)))).sort((p, q) => (WORKERS > 1 ? (q.b - q.a) - (p.b - p.a) : p.first - q.first)), all = mine.reduce((n, s) => n + s.frames, 0); let done = 0;
      const tabs = [first]; while (tabs.length < Math.min(WORKERS, mine.length)) tabs.push(await tab(b, tabs.length)); console.log(`${mine.length} shots, ${all} frames, ${tabs.length} tabs`);
      let pages = tabs.length;
      /** One shot into its own file; an unfinished one is never left behind. */
      const shoot = async (w, s) => {
        const file = path.join(SHOTS, `${s.id}.mp4`), part = `${file}.part.mp4`, t0 = Date.now(), ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-', ...X264, '-vf', 'scale=out_color_matrix=bt709:out_range=tv', part], { stdio: ['pipe', 'inherit', 'inherit'] }), ended = new Promise((yes, no) => ff.once('close', (c) => (c ? no(new Error(`ffmpeg ended with ${c}`)) : yes()))); ended.catch(() => {}); ff.stdin.on('error', () => {});
        try {
          for (let k = 0; k < s.frames; k++) { if (k % 10 === 0) await room(); await w.frame((s.first + k) / FPS, (d) => new Promise((r) => (ff.stdin.write(d) ? r() : ff.stdin.once('drain', r))), true, k + 1 < s.frames ? (s.first + k + 1) / FPS : null); }
          await w.run('window.film.sound()'); ff.stdin.end(); await ended; fs.renameSync(part, file); done += s.frames;
        } catch (e) { ff.kill('SIGKILL'); await ended.catch(() => {}); fs.rmSync(part, { force: true }); throw e; }
        console.log(`${s.id.padEnd(12)} ${s.frames} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s   ${done}/${all}, ${((Date.now() - started) / 1000).toFixed(0)} s in all`);
      };
      await Promise.all(tabs.map(async (w) => {
        let act = null; const anew = async () => { await w.close(); w = await tab(b, pages++); };
        while (mine.length) {
          const s = mine.shift(); if (act !== null && s.act !== act) await anew(); act = s.act; // each act starts with an empty graphics memory
          for (let go = 1; ; go++) { try { await shoot(w, s); break; } catch (e) { if (go === 3) throw e; console.log(`${s.id}: ${String(e.message).split('\n')[0]}, once more`); await anew(); } }
        }
      }));
    }
    fs.writeFileSync(path.join(OUT, 'shots.json'), JSON.stringify(shots)); b.cdp.close();
  }
  if (!stills && !still && (arg('assemble') !== undefined || !only)) {
    shots ??= JSON.parse(fs.readFileSync(path.join(OUT, 'shots.json'))); const missing = shots.filter((s) => !fs.existsSync(path.join(SHOTS, `${s.id}.mp4`))); if (missing.length) throw new Error(`Not shot yet: ${missing.map((s) => s.id)}`);
    const list = path.join(OUT, 'cut.txt'), film = path.resolve(arg('film', path.join(ROOT, 'site', 'media', 'showcase.mp4'))), sound = [arg('sound'), path.join(OUT, 'mix.wav'), path.join(ROOT, 'site', 'media', 'soundtrack.mp3')].find((f) => f && fs.existsSync(f)), length = shots.at(-1).b;
    fs.writeFileSync(list, shots.map((s) => `file '${path.join(SHOTS, `${s.id}.mp4`)}'`).join('\n')); console.log(`sound: ${path.relative(ROOT, sound)}`);
    await run('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, '-i', sound, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-t', String(length), '-movflags', '+faststart', film]);
    console.log(`${film}: ${(fs.statSync(film).size / 1e6).toFixed(1)} MB`);
  }
} finally { if (chrome && chrome.exitCode === null && chrome.signalCode === null) { const gone = new Promise((r) => chrome.once('exit', r)); chrome.kill('SIGKILL'); await gone; } server.closeAllConnections?.(); server.close(); fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); }
process.exit(process.exitCode ?? 0); // an open connection to the browser would keep the process alive
