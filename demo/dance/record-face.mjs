// Records a 15-second 1080p (30 fps, 1x real-time) medium-portrait video of the dancer in satin,
// framed to showcase her facial expressions, occasional eye contact, bashful shy-outs, flowing hair,
// hands, and upper satin dress across all seven dance sections.
//
// Usage:
//   node record-face.mjs [out/dance-face.mp4] [fps=30] [from=0] [to=15]
//   node record-face.mjs out/face-frame.jpg [t1=2.3] [t2 ...]
import http from 'node:http';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');

const rawOut = process.argv[2] ?? 'out/dance-face.mp4';
const outFile = path.resolve(__dirname, rawOut);
const isStill = /\.(jpe?g|png)$/i.test(outFile);
const stillTimes = isStill
  ? (process.argv.length > 3 ? process.argv.slice(3).map(Number) : [2.3])
  : [];
const [fps = 30, from = 0, to = 15] = isStill
  ? [30, stillTimes[0] ?? 0, 15]
  : process.argv.slice(3).map(Number);

const SHOT = {
  dress: 'satin',
  only: 'body',
  cam: [0.0, 1.45, 1.50],
  target: [0.0, 1.42, 0.10],
  fov: 26,
  trackHip: 0.65,
};

function checkPort(port) {
  return new Promise((resolve) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/experiments/human-body/dance/index.html', timeout: 1000, agent: false }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
  });
}

let serverProc = null;
let port = 8833;
if (!(await checkPort(port))) {
  port = 8849;
  serverProc = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1', '--directory', repoRoot], {
    stdio: 'ignore',
  });
  let up = false;
  for (let attempt = 0; attempt < 15; attempt++) {
    if (await checkPort(port)) { up = true; break; }
    await new Promise((r) => setTimeout(r, 120));
  }
  if (!up) {
    serverProc.kill();
    throw new Error('Local HTTP server unreachable on 127.0.0.1');
  }
}

try {
  const browser = await chromium.launch({
    channel: 'chrome',
    args: ['--headless=new', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
  });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on('pageerror', (e) => console.error('pageerror:', e.message));
  page.on('console', (m) => { if (m.type() === 'error') console.error('console.error:', m.text()); });

  await page.goto(`http://127.0.0.1:${port}/experiments/human-body/dance/index.html?ratio=1&only=body&dress=satin&t=${from}`);
  await page.waitForFunction(() => document.title === 'ready', null, { timeout: 180000 });

  // Apply medium-portrait camera and prime frame `from` so binocular gaze locks onto the portrait lens
  await page.evaluate(({ opts, t0 }) => {
    window.dance.setShot(opts);
    window.dance.show(t0);
  }, { opts: SHOT, t0: from });

  if (isStill) {
    const ext = path.extname(outFile);
    const stem = outFile.slice(0, -ext.length);
    for (let idx = 0; idx < stillTimes.length; idx++) {
      const t = stillTimes[idx];
      const dst = stillTimes.length === 1 ? outFile : `${stem}_${idx}${ext}`;
      await page.evaluate((x) => {
        window.dance.show(x);
        window.dance.show(x);
      }, t);
      await page.screenshot({ path: dst, type: ext.toLowerCase() === '.png' ? 'png' : 'jpeg', quality: ext.toLowerCase() === '.png' ? undefined : 92 });
      console.log(`Saved preview (t=${t}s):`, dst);
    }
    await browser.close();
  } else {
    const total = Math.round((to - from) * fps);
    const ff = spawn('ffmpeg', [
      '-y', '-loglevel', 'error',
      '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
      outFile,
    ], { stdio: ['pipe', 'inherit', 'inherit'] });

    const clock = Date.now();
    for (let k = 0; k < total; k++) {
      const t = from + k / fps;
      const b64 = await page.evaluate((x) => {
        window.dance.show(x);
        return document.getElementById('view').toDataURL('image/jpeg', 0.95).slice(23);
      }, t);
      const buf = Buffer.from(b64, 'base64');
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      if (k % 30 === 0 || k === total - 1) {
        process.stderr.write(`\r${k + 1}/${total} frames (${((Date.now() - clock) / (k + 1)).toFixed(0)} ms/frame)   `);
      }
    }
    ff.stdin.end();
    await new Promise((r) => ff.on('close', r));
    await browser.close();
    console.log(`\n${outFile}: ${total} frames (${(total / fps).toFixed(2)} s), ${((Date.now() - clock) / 1000).toFixed(1)} s`);
  }
} finally {
  serverProc?.kill();
}
